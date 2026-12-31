import unittest
from types import SimpleNamespace

from experiments.p23_ops import eligible, validate_targets


class GuardTests(unittest.TestCase):
    def test_exact_adapter(self):
        cfg = {"target_modules": ["v_proj", "q_proj"], "r": 8, "bias": "none"}
        keys = [
            f"base_model.model.model.layers.{layer}.self_attn.{module}.lora_{side}.weight"
            for layer in range(28)
            for module in ["q_proj", "v_proj"]
            for side in "AB"
        ]
        validate_targets(cfg, keys)
        for invalid in (keys[:-1], keys + [keys[0].replace("q_proj", "k_proj")]):
            with self.assertRaises(ValueError):
                validate_targets(cfg, invalid)
        for override in (
            {"r": 4},
            {"use_dora": True},
            {"target_modules": ["q_proj"]},
            {"modules_to_save": ["lm_head"]},
        ):
            with self.assertRaises(ValueError):
                validate_targets({**cfg, **override}, keys)

    def test_sampling_fallback(self):
        params = {
            "n": 1,
            "seed": 0,
            "logprobs": 0,
            "prompt_logprobs": None,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "min_p": 0.0,
            "min_tokens": 0,
            "repetition_penalty": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "logits_processors": [],
        }
        group = SimpleNamespace(
            sampling_params=SimpleNamespace(**params),
            is_prompt=False,
            do_sample=True,
            seq_ids=[8],
            sample_indices=[2],
            generator=object(),
        )
        self.assertTrue(eligible(group, 2))
        self.assertFalse(eligible(group, 0))
        for override in (
            {"temperature": 0.7},
            {"logprobs": None},
            {"repetition_penalty": 1.01},
            {"seed": None},
            {"top_p": 0.9},
            {"n": 2},
            {"logits_processors": [object()]},
        ):
            group.sampling_params = SimpleNamespace(**{**params, **override})
            self.assertFalse(eligible(group, 2))
        group.sampling_params = SimpleNamespace(**params)
        group.is_prompt = True
        self.assertFalse(eligible(group, 2))
