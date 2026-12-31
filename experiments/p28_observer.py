"""Read-only observations for pilots, disabled for the timed runs."""

import json
import os
from pathlib import Path


def install():
    import torch
    from vllm.model_executor.layers import sampler

    orig = sampler.Sampler.forward

    def observe(self, logits, sampling_metadata):
        sm = sampling_metadata
        n = getattr(self, "p28_seen", 0)
        if (
            n >= 48
            or not sm.seq_groups
            or sm.seq_groups[0].sampling_params.max_tokens != 1280
        ):
            return orig(self, logits, sm)
        before = torch.cuda.get_rng_state().tolist()
        dims = list(logits.shape)
        seqs = [
            [
                g.seq_ids[0],
                len(g.seq_data[g.seq_ids[0]].prompt_token_ids),
                g.sample_indices,
                g.sampling_params.seed,
            ]
            for g in sm.seq_groups
        ]
        values, idx = logits.float().topk(3, dim=1)
        output = orig(self, logits, sm)
        after = torch.cuda.get_rng_state().tolist()
        rows = (
            [[o.samples[0].output_token if o.samples else None] for o in output.outputs]
            if output.outputs
            else []
        )
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        with (
            Path(os.environ["P28_OBSERVE"])
            / f"{rank}-{os.environ['CUDA_VISIBLE_DEVICES']}.trace"
        ).open("a") as f:
            print(
                json.dumps(
                    [n, before, after, dims, seqs, idx.tolist(), values.tolist(), rows]
                ),
                file=f,
            )
        self.p28_seen = n + 1
        return output

    sampler.Sampler.forward = observe


if os.getenv("P28_NATIVE"):
    install()
