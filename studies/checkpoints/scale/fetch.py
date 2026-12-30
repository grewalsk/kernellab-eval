"""Retrieve the four official public training tables and verify each LFS digest."""

from pathlib import Path
import hashlib
import sys
import json
import subprocess
import tempfile
import os

R = Path(__file__).resolve().parent
PIN = json.loads((R / "source.json").read_bytes())


def checked(path, ref):
    with path.open("rb") as f:
        if (
            path.stat().st_size != ref["size"]
            or hashlib.file_digest(f, "sha256").hexdigest() != ref["sha256"]
        ):
            raise ValueError(path.name + " was not the pinned dataset")


def sources(base, fetch=False):
    if hashlib.sha256((R / "protocol.md").read_bytes()).hexdigest() != PIN["protocol"]:
        raise ValueError("Protocol drift")
    for item, ref in PIN["files"].items():
        filename = Path(item).name
        path = base / filename
        if fetch and not path.is_file():
            base.mkdir(parents=True, exist_ok=True)
            url = (
                "https://huggingface.co/datasets/"
                + PIN["path"]
                + "/resolve/"
                + PIN["sha"]
                + "/"
                + item
            )
            with tempfile.TemporaryDirectory(dir=base) as temp:
                target = Path(temp) / filename
                subprocess.run(
                    [
                        "curl",
                        "-qfsSL",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--max-filesize",
                        str(ref["size"]),
                        "--max-time",
                        "250",
                        "--retry",
                        "3",
                        "-o",
                        str(target),
                        url,
                    ],
                    check=True,
                )
                checked(target, ref)
                os.link(target, path)
        checked(path, ref)
        yield path


if __name__ == "__main__":
    for path in sources(Path(sys.argv[1]), True):
        print("Verified", path.name, flush=True)
