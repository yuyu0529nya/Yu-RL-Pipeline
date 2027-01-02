"""Even the initial AReaL LoRA load must have a unique rendezvous key."""

import json
import os
import pickle
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.p423_launcher import run
from experiments.p423_publish import publish_paused
from experiments.p423_reward import item, score


class RewardTests(unittest.TestCase):
    def test_process_pool_entrypoint(self):
        row = {"x": [5, 6], "gold": {"answer": "private"}}
        fn, data = pickle.loads(pickle.dumps((score, item([row], 0))))
        self.assertIs(fn, score)
        self.assertEqual(data["ids"], [5, 6])
        with self.assertRaises(AssertionError):
            fn("", "", [5, 7], [], **data)


class TrainerExitTests(unittest.TestCase):
    class Event(Exception):
        pass

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.event = self.Event()
        self.event.run_name = "yu-airline_" + self.root.name
        self.event.worker_type = "trainer"
        self.event.host = "local"
        self.event.reason = "COMPLETED"
        self.launcher = SimpleNamespace(
            JobException=self.Event,
            JobState=SimpleNamespace(COMPLETED="COMPLETED"),
            main=Mock(side_effect=self.event),
        )
        for rank in range(3):
            (self.root / f"rank{rank}.done").write_text(
                json.dumps(dict(rank=rank, version=2, updates=2))
            )
        (self.root / "v2").mkdir()
        (self.root / "v2/adapter_model.safetensors").write_bytes(b"test")

    def record(self, code):
        script = Path(__file__).resolve().parents[1] / "experiments/p423_torchrun.sh"
        env = dict(
            os.environ,
            P423_RUN=str(self.root),
            P423_TORCHRUN="/bin/sh",
            CUDA_VISIBLE_DEVICES="3,6,7",
        )
        rc = subprocess.run(["bash", str(script), "-c", f"exit {code}"], env=env)
        self.assertEqual(rc.returncode, code)
        self.assertEqual((self.root / "torchrun.rc").read_text().strip(), str(code))

    def test_completed_requires_all_ranks(self):
        self.record(0)
        with patch("builtins.print"):
            run(self.launcher, self.root, 2)
        (self.root / "rank1.done").unlink()
        with self.assertRaises(FileNotFoundError):
            run(self.launcher, self.root, 2)

    def test_nonzero_torchrun(self):
        self.record(7)
        with self.assertRaises(RuntimeError):
            run(self.launcher, self.root, 2)

    def test_unexpected_event(self):
        self.record(0)
        for key, value in [
            ("worker_type", "llm_server"),
            ("run_name", "other"),
            ("reason", "FAILED"),
            ("host", "other"),
        ]:
            with patch.object(self.event, key, value), self.assertRaises(self.Event):
                run(self.launcher, self.root, 2)


class Versioned:
    def __init__(self):
        self.version = 0
        self.paused = False
        self._engine = SimpleNamespace(lora_initialized=False)

    def set_version(self, version):
        self.version = version

    def get_version(self):
        return self.version

    def pause(self):
        self.paused = True


class DiskUpdateTests(unittest.TestCase):
    def setUp(self):
        self.actor, self.rollout = Versioned(), Versioned()
        self.meta = SimpleNamespace(type="disk", use_lora=True)

    def test_unique_rendezvous_and_pause(self):
        seen = []

        def update(meta):
            self.assertIs(meta, self.meta)
            self.assertTrue(self.rollout.paused)
            self.assertEqual(self.actor.version, self.rollout.version)
            seen.append(self.actor.version)
            self.rollout._engine.lora_initialized = True

        self.actor.update_weights = update
        for step in range(25):
            publish_paused(self.actor, self.rollout, self.meta, step, 0)
            self.assertTrue(self.rollout.paused)
            self.rollout.paused = False
        self.assertEqual(seen, list(range(25)))
        with self.assertRaises(AssertionError):
            publish_paused(self.actor, self.rollout, self.meta, 24, 0)

    def test_fail_closed(self):
        self.actor.update_weights = lambda meta: None
        with patch("experiments.p423_publish.time.monotonic", side_effect=[0, 11]):
            with self.assertRaises(RuntimeError):
                publish_paused(self.actor, self.rollout, self.meta, 0, 0)
        self.assertTrue(self.rollout.paused)

    def test_nonzero_rank_waits_at_barrier_only(self):
        self.actor.update_weights = lambda meta: None
        publish_paused(self.actor, self.rollout, self.meta, 0, 1)
        self.assertTrue(self.rollout.paused)
