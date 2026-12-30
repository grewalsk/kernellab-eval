"""Obtain the exact public inputs or verify files already present. No account required."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent


def check(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(
            f"Different SHA-256 for {path.name}. Kept any existing file unchanged."
        )


def fetch(folder, name, entry, verify_only=False):
    base = Path(folder).expanduser().resolve()
    path = (base / name).resolve()
    url = entry["url"]
    location = urlparse(url)
    if not path.is_relative_to(base) or (location.scheme, location.netloc) not in {
        ("https", "huggingface.co"),
        ("https", "archive.ics.uci.edu"),
    }:
        raise ValueError(f"Unexpected input location for {name}")
    if path.exists() or verify_only:
        check(path, entry["sha256"])
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmpdir:
            temp = Path(tmpdir) / "download"
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--connect-timeout",
                    "30",
                    "--max-time",
                    "1200",
                    "--retry",
                    "2",
                    "--output",
                    str(temp),
                    url,
                ],
                check=True,
            )
            check(temp, entry["sha256"])
            os.link(temp, path)
    print(f"verified  {name}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["qwen", "smol"], nargs="?", default="qwen")
    p.add_argument("--dest", type=Path, default="assets")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    files = json.loads((ROOT / (args.model + ".json")).read_text())
    for name, item in files.items():
        fetch(args.dest, name, item, args.verify_only)


if __name__ == "__main__":
    main()
