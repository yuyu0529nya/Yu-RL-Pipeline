"""Prepare a private v0.2.0 checkout. SGLang and CP are not used in this run."""

import hashlib
import shutil
import sys
from pathlib import Path

src, train, dst = map(Path, sys.argv[1:])
for file, digest in {
    train: "058a41d5a4dcda80e5c5ef13d42851bc008fe0cea67be77c311638b2f94c8d33",
    src
    / "slime/backends/fsdp_utils/actor.py": "3b9725e3df4c1f588c260b75c5357a74bf2923157cf4fb7c819af58bdd5d1fca",
    src
    / "slime/ray/rollout.py": "287d4f32c70dc0caf87abf94d8f46e536a508ba8a8f3adabb96dd68fb6135d30",
}.items():
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Expected pinned slime v0.2.0 source: {file}")

p = dst / "slime"
shutil.copytree(src / "slime", p, ignore=shutil.ignore_patterns("__pycache__", "._*"))


def change(file, pairs):
    path = p / file
    text = path.read_text()
    for a, b in pairs:
        assert a in text, a
        text = text.replace(a, b)
    path.write_text(text)


change(
    "ray/train_actor.py", [("from torch_memory_saver import torch_memory_saver", "")]
)
for file in ["utils/tracking_utils.py", "utils/wandb_utils.py"]:
    change(file, [("import wandb\n", "")])
change(
    "ray/rollout.py",
    [
        (
            "from slime.backends.sglang_utils.sglang_engine import SGLangEngine",
            "from experiments.long_slime import engines",
        ),
        ("        _start_router(args)", "        assert not args.offload_rollout"),
        ("        init_http_client(args)", ""),
        (
            "self.num_new_engines = init_rollout_engines(args, pg, self.all_rollout_engines)",
            "self.all_rollout_engines = engines(args, pg)\n        self.data_source.engines = self.all_rollout_engines\n        self.num_new_engines = len(self.all_rollout_engines)",
        ),
    ],
)
change(
    "backends/fsdp_utils/actor.py",
    [
        (
            "from ring_flash_attn import substitute_hf_flash_attn, update_ring_flash_attn_params",
            "from peft import PeftModel",
        ),
        (
            "from .update_weight_utils import UpdateWeightFromDistributed, UpdateWeightFromTensor",
            "from experiments.long_slime import Publish as UpdateWeightFromTensor",
        ),
        (
            "        model.train()\n\n        if args.gradient_checkpointing:",
            """        assert args.colocate and args.context_parallel_size==1
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
        model.config.use_cache=False
        model.train()

        if args.gradient_checkpointing:""",
        ),
        (
            "attn_implementation=self.args.attn_implementation,",
            "attn_implementation=self.args.attn_implementation, dtype=torch.bfloat16,",
        ),
        (
            "model.gradient_checkpointing_enable()",
            'model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})',
        ),
        (
            "    for module in modules:",
            """    # Separate FP32 trainable LoRA weights from frozen BF16 layers.
    for name, sub in model.named_modules():
        if isinstance(sub, torch.nn.Linear) and sub.weight.requires_grad:
            fully_shard(sub, **fsdp_kwargs)
    for module in modules:""",
        ),
        (
            "layer_cls_to_wrap = model._no_split_modules",
            "layer_cls_to_wrap = list(model.base_model.model._no_split_modules)",
        ),
        ("allow_compile=not self.args.true_on_policy_mode", "allow_compile=False"),
        (
            '        model_args = {\n            "input_ids": input_ids,',
            """        # SDPA requires an explicit block-causal mask to prevent packed
        # responses seeing tokens from other sequences.
        input_ids,position_ids=input_ids.cuda(),position_ids.cuda()
        block=position_ids[0].eq(0).long().cumsum(0)
        valid=(block[:,None]==block[None,:]).tril_()
        mask=torch.zeros_like(valid,dtype=torch.bfloat16).masked_fill_(~valid,-torch.inf)
        model_args = {
            "input_ids": input_ids,""",
        ),
        ('"attention_mask": None,', '"attention_mask": mask[None,None],'),
        (
            "            grad_norm = float(grad_norm)",
            """            grad_norm = float(grad_norm)
            if dist.get_rank()==0:
                print("SLIME_GRAD",grad_norm,flush=True)""",
        ),
    ],
)
text = train.read_text()
text = (
    "import ray,time,json,os\n" + text[text.index("from slime.ray.placement_group") :]
)
text = text.replace(
    "from slime.utils.arguments import parse_args",
    "from experiments.long_slime import config",
)
text = text.replace(
    "    args = parse_args()",
    """    args=config()
    ray.init(address="local",num_cpus=32,num_gpus=6,include_dashboard=False,object_store_memory=4294967296)""",
)
text = text.replace(
    "    # create the actor and critic models",
    "    ray.get(rollout_manager.get_rollout_engines_and_lock.remote())\n    # create the actor and critic models",
)
text = text.replace(
    "        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))",
    """        t0=time.perf_counter()
        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))
        t1=time.perf_counter()""",
)
text = text.replace(
    "        if args.save_interval is not None",
    "        t2=time.perf_counter()\n        if args.save_interval is not None",
)
text = text.replace(
    "        if args.eval_interval is not None and (",
    """        t3=time.perf_counter()
        with open(args.out+"/steps.jsonl","a") as f:
            print(json.dumps(dict(step=rollout_id+1,gen=t1-t0,train=t2-t1,publish=t3-t2,seconds=t3-t0)),file=f)
        if args.eval_interval is not None and (""",
)
text = text.replace(
    "    ray.get(rollout_manager.dispose.remote())",
    """    if os.getenv("SLIME_EVAL"):
        from pathlib import Path
        from experiments.long_eval import evaluate
        pool,_,_=ray.get(rollout_manager.get_rollout_engines_and_lock.remote())
        folder=Path(args.out)
        evaluate(pool,folder.parent,[("initial",Path(args.adapter)),(folder.name,folder/"v8")],
                 filename=folder.name+"/heldout.json")
    ray.get(rollout_manager.dispose.remote())""",
)
(dst / "train.py").write_text(text)

change(
    "utils/__init__.py",
    [
        ("from .arguments import parse_args", ""),
        ('__all__ = ["parse_args"]', "__all__ = []"),
    ],
)
change(
    "backends/fsdp_utils/actor.py",
    [
        (
            """        log_probs_full = torch.log_softmax(shifted_logits, dim=-1)
        probs = torch.softmax(shifted_logits, dim=-1)
        entropy = -(probs * log_probs_full).sum(dim=-1)""",
            """        # Entropy is logging-only (coefficient zero). Bound peak memory.
        with torch.no_grad():
            entropy = torch.cat([-(z.softmax(-1)*z.log_softmax(-1)).sum(-1)
                                 for z in shifted_logits.split(128)] )""",
        ),
        (
            "if temperature is not None:",
            "if temperature is not None and temperature != 1.0:",
        ),
    ],
)
