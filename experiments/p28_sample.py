"""Native V0 batched Gumbel sampling, keeping the compact GPU logprob path."""


def install():
    import torch
    from vllm.model_executor.layers import sampler

    original = sampler.Sampler.forward

    def simple(g, i):
        p = g.sampling_params
        return (
            not g.is_prompt
            and g.do_sample
            and len(g.seq_ids) == 1
            and g.sample_indices == [i]
            and g.generator is None
            and p.seed is None
            and p.n == 1
            and p.logprobs == 0
            and p.prompt_logprobs is None
            and p.temperature == 1.0
            and p.top_p == 1.0
            and p.top_k == -1
            and p.min_p == 0
            and p.min_tokens == 0
            and p.repetition_penalty == 1.0
            and p.frequency_penalty == 0.0
            and p.presence_penalty == 0.0
            and not p.logits_processors
        )

    def forward(self, logits, sampling_metadata):
        sm = sampling_metadata
        groups = sm.seq_groups
        if (
            not groups
            or self.include_gpu_probs_tensor
            or sm.skip_sampler_cpu_output
            or logits.ndim != 2
            or logits.size(0) != len(groups)
            or logits.size(1) >= 2**24
            or not all(simple(g, i) for i, g in enumerate(groups))
        ):
            return original(self, logits, sm)
        self.p28_calls = getattr(self, "p28_calls", 0) + 1
        x = logits.float()
        probs = torch.softmax(x, dim=-1)
        lp = torch.log_softmax(x, dim=-1)
        # In V0 RANDOM draws a single [active rows, vocab] matrix per step.
        ids = sampler._multinomial(probs, 1, None)
        values = lp.gather(1, ids)
        ranks = (lp > values).sum(1, keepdim=True, dtype=torch.int32) + 1
        compact = torch.cat([ids.float(), values, ranks.float()], dim=1).tolist()
        results = []
        logs = []
        for token, value, rank in compact:
            k = int(token)
            results.append(([k], [0]))
            logs.append([{k: sampler.Logprob(value, int(rank))}])
        return sampler._build_sampler_output(
            results, sm, [None] * len(groups), logs, None
        )

    sampler.Sampler.forward = forward
