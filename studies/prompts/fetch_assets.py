"""Download only the pinned public files for a selected demonstration. No model code."""

from pathlib import Path
import argparse
import hashlib
import os
import json
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(base, verify_only):
    todo = json.loads((ROOT / "harness/qwen.json").read_bytes())
    tokenizer = "SmolLM2-135M-Instruct/tokenizer.json"
    todo[tokenizer] = json.loads((ROOT / "arc/assets.json").read_bytes())[tokenizer]
    for rel, item in todo.items():
        dest = base / rel
        if not dest.resolve().is_relative_to(base.resolve()) or not item[
            "url"
        ].startswith("https://huggingface.co/"):
            raise ValueError("Unexpected path or URL")
        if dest.exists() or verify_only:
            if digest(dest) != item["sha256"]:
                raise ValueError("Unexpected asset " + rel)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                partial = Path(temp) / "download"
                subprocess.run(
                    [
                        "curl",
                        "-q",
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--location",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--retry",
                        "2",
                        "--max-time",
                        "600",
                        "-o",
                        str(partial),
                        item["url"],
                    ],
                    check=True,
                )
                if digest(partial) != item["sha256"]:
                    raise ValueError("Wrong hash " + rel)
                os.link(partial, dest)
        print("Verified", rel, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    fetch(a.directory, a.verify_only)
