"""Synchronous disk publication for the pinned AReaL 0.5.1 backend."""

import time


def publish_paused(actor, rollout, meta, version, rank):
    """Keep sampling paused until the caller has also finished its rank barrier."""
    assert version >= 0 and meta.type == "disk" and meta.use_lora
    assert actor.get_version() == rollout.get_version() == max(0, version - 1)
    rollout.pause()
    # The FSDP writer and SGLang reader both key their disk rendezvous by
    # get_version(). The initial load also needs its own unique key (0).
    actor.set_version(version)
    rollout.set_version(version)
    actor.update_weights(meta)
    if rank == 0:
        # Only rank 0 connects the servers. In 0.5.1 the completion callback
        # updates RemoteInfEngine, after the underlying future becomes ready.
        deadline = time.monotonic() + 10
        while not rollout._engine.lora_initialized:
            if time.monotonic() >= deadline:
                raise RuntimeError("SGLang has not confirmed the initial LoRA load")
            time.sleep(0.01)
