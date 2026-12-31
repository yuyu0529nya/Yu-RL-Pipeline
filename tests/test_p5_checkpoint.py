import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.p5_checkpoint import (
    ADAPTER,
    PAYLOAD,
    commit,
    digest,
    prepare,
    restore_adam,
    save_adam,
    sha,
    verify,
    write,
)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.root = self.folder / "job"
        self.config = {"world": 2, "seed": 11, "steps": 3, "order": "first"}
        self.assertEqual(prepare(self.root, self.config, False), 0)
        (self.folder / ADAPTER).write_bytes(b"peft")
        write(self.folder / "adapter_config.json", {})
        self.streams = [[16, 99], [99, 16]]
        self.record = {
            "step": 1,
            "adapter": sha(self.folder / ADAPTER),
            "streams": list(map(digest, self.streams)),
        }

    def checkpoint(self, **kw):
        commit(
            self.root,
            self.config,
            self.record,
            self.streams,
            self.folder,
            lambda p: p.write_bytes(b"state"),
            **kw,
        )

    def test_fresh_run_collision_and_changed_resume_inputs(self):
        with self.assertRaises(FileExistsError):
            prepare(self.root, self.config, False)
        self.checkpoint()
        self.assertEqual(prepare(self.root, self.config, True), 1)
        for key, value in [
            ("world", 3),
            ("seed", 22),
            ("steps", 4),
            ("order", "other"),
        ]:
            with self.assertRaisesRegex(ValueError, "configuration"):
                prepare(self.root, {**self.config, key: value}, True)

    def test_process_dies_before_commit_and_retries(self):
        self.checkpoint()
        # Kill the child writer without running Python cleanup handlers.
        code = """
import os, sys
from pathlib import Path
from experiments.p5_checkpoint import commit, read
root = Path(sys.argv[1])
first = root / 'step-000001'
record = read(first / 'record.json')
record['step'] = 2
commit(root, read(root / 'config.json'), record, read(first / 'streams.json'),
       first, lambda p: p.write_bytes(b'partial'), lambda _: os._exit(86))
"""
        child = subprocess.run(
            [sys.executable, "-c", code, str(self.root)],
            cwd=Path(__file__).resolve().parents[1],
            check=False,
        )
        self.assertEqual(child.returncode, 86)
        self.assertEqual(prepare(self.root, self.config, True), 1)
        self.assertEqual(len(list(self.root.glob(".pending-*"))), 1)
        self.record["step"] = 2
        self.checkpoint()
        self.assertEqual(prepare(self.root, self.config, True), 2)
        self.assertEqual(verify(self.root / "step-000002", self.config, 2), self.record)
        with self.assertRaises(OSError):
            self.checkpoint()

    def test_fail_closed_on_corrupt_payload(self):
        self.checkpoint()
        for name in (*PAYLOAD, "manifest.json"):
            file = self.root / "step-000001" / name
            original = file.read_bytes()
            file.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                prepare(self.root, self.config, True)
            file.write_bytes(original)
        self.assertEqual(prepare(self.root, self.config, True), 1)

    def test_no_gap_and_no_published_incomplete_stream(self):
        self.streams.reverse()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.checkpoint()
        self.assertEqual(prepare(self.root, self.config, True), 0)
        self.streams.reverse()
        self.record["step"] = 2
        self.checkpoint()
        with self.assertRaisesRegex(ValueError, "gap"):
            prepare(self.root, self.config, True)

    def test_storage_error_preserves_previous_state(self):
        self.checkpoint()
        self.record["step"] = 2

        def full(_):
            raise OSError("disk full")

        with self.assertRaisesRegex(OSError, "disk full"):
            commit(self.root, self.config, self.record, self.streams, self.folder, full)
        self.assertEqual(prepare(self.root, self.config, True), 1)

    def test_model_and_adam_continue_in_fresh_instance(self):
        import hashlib

        import torch
        from safetensors.torch import save_file

        from experiments.p5_report import check_saved_state

        torch.manual_seed(24)

        def create():
            model = torch.nn.Linear(3, 2)
            return model, torch.optim.AdamW(model.parameters(), lr=0.001)

        def advance(model, optimizer):
            optimizer.zero_grad(set_to_none=True)
            model(torch.arange(3, dtype=torch.float32)).square().sum().backward()
            optimizer.step()

        source, original = create()
        advance(source, original)
        save_file(source.state_dict(), self.folder / ADAPTER)
        save_adam(source, original, self.folder / "optimizer.pt", 1)
        tensors = list(source.parameters())
        raw = [x.detach().numpy().tobytes() for x in tensors]
        combined = hashlib.sha256()
        for param, data in zip(tensors, raw, strict=True):
            combined.update(data)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                combined.update(original.state[param][key].numpy().tobytes())
        record = {
            "step": 1,
            "lr": 0.001,
            "weights": hashlib.sha256(b"".join(raw)).hexdigest(),
            "state": combined.hexdigest(),
        }
        check_saved_state(self.folder, record)
        with self.assertRaisesRegex(ValueError, "saved tensors"):
            check_saved_state(self.folder, dict(record, state="0" * 64))
        recovered, restored = create()
        restore_adam(recovered, restored, self.folder, 1, 0.001)
        for _ in range(2):
            advance(source, original)
            advance(recovered, restored)
            for p, q in zip(source.parameters(), recovered.parameters(), strict=True):
                self.assertTrue(torch.equal(p, q))
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    self.assertTrue(
                        torch.equal(original.state[p][key], restored.state[q][key])
                    )
        with self.assertRaisesRegex(ValueError, "layout"):
            restore_adam(recovered, restored, self.folder, 2, 0.001)
        with self.assertRaisesRegex(ValueError, "clock"):
            restore_adam(recovered, restored, self.folder, 1, 0.1)


if __name__ == "__main__":
    unittest.main()
