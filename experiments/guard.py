"""Supervise only our child process group on explicitly named idle GPUs."""

import os
import signal
import subprocess
import sys
import time


def free():
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
        ],
        text=True,
    )
    return min(map(int, raw.splitlines()))


if __name__ == "__main__":
    for _ in range(3):
        if free() < 44000:
            sys.exit("needs idle L40S")
        time.sleep(1)
    job = subprocess.Popen(sys.argv[1:], start_new_session=True)
    try:
        while job.poll() is None:
            if free() < 5500:
                raise RuntimeError("free VRAM below 5500 MiB")
            time.sleep(1)
    finally:
        if job.poll() is None:
            os.killpg(job.pid, signal.SIGTERM)
            try:
                job.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(job.pid, signal.SIGKILL)
    sys.exit(job.returncode)
