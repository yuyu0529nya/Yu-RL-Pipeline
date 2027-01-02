"""Offline release check. No model, CUDA, network or third-party packages needed."""

import argparse
import hashlib
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
REPLAYS = [
    ("p5_report",),
    ("p421_replay",),
    ("p42_replay", "slime"),
    ("p42_replay", "areal"),
    ("p43_replay",),
    ("p44_replay",),
    ("p34_report",),
    ("p32_report",),
    ("p211_report", "p31"),
    ("p211_report", "p211"),
]


def integrity(root):
    n = 0
    manifests = sorted((root / "results").rglob("checks.sha256"))
    if not manifests:
        raise ValueError("No checks.sha256 files in results/")
    for file in manifests:
        seen = set()
        for line in file.read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            path = (file.parent / name.lstrip("*")).resolve()
            if not path.is_relative_to(root) or path in seen:
                raise ValueError(f"Invalid manifest entry {file}: {name}")
            seen.add(path)
            with path.open("rb") as f:
                h = hashlib.sha256()
                for chunk in iter(lambda: f.read(2**20), b""):
                    h.update(chunk)
                actual = h.hexdigest()
            if actual != expected:
                raise ValueError(f"Checksum mismatch: {path.relative_to(root)}")
            n += 1
        if not seen:
            raise ValueError(f"Empty manifest: {file}")
    print(f"OK  {n} files in {len(manifests)} checksum manifests", flush=True)


def links(root):
    n = 0
    for page in [root / "README.md", *sorted((root / "docs").glob("*.md"))]:
        for target in re.findall(r"\]\(([^)\n]+)\)", page.read_text()):
            url = urlsplit(target)
            if url.scheme or url.netloc or not url.path:
                continue
            path = (page.parent / unquote(url.path)).resolve()
            if not path.is_relative_to(root) or not path.exists():
                raise ValueError(f"Broken local link in {page.name}: {target}")
            n += 1
    print(f"OK  {n} local Markdown file links", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="skip P2/P3/P4 metric replays"
    )
    args = parser.parse_args()
    if sys.version_info[:2] < (3, 10):  # noqa: UP036 - runs outside the installed package
        parser.error(
            "Use Python 3.10+ (3.12 recommended for historical CSV comparisons)"
        )
    if sys.version_info[:2] != (3, 12) and not args.quick:
        print(
            "Historical CSV replays use Python 3.12. Floating-point formatting can differ.",
            flush=True,
        )
    start = time.perf_counter()
    integrity(ROOT)
    links(ROOT)
    for module, *extra in REPLAYS[:1] if args.quick else REPLAYS:
        # Ignore user site packages and PYTHONPATH. Do not leave bytecode in the checkout.
        cmd = [
            sys.executable,
            "-E",
            "-S",
            "-B",
            "-m",
            f"experiments.{module}",
            *extra,
            "--verify",
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"OK  offline verification in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
