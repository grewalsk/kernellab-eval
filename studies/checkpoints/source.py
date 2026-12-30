"""Read only the pinned compressed prefix covering one seed of the public archive."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import sys
import json
import subprocess
import os
import tarfile
import io
import re

R = Path(__file__).resolve().parent
URL = "https://huggingface.co/datasets/allenai/DataDecide-eval-instances/resolve/23f3b2e186ca6c39026e3efa00e4af397680c075/models/dclm-baseline.tar.gz"
WIDTH = 16 * 1024 * 1024
SEED = "dclm-baseline/150M/seed-14/"


def need(x, why):
    if not x:
        raise ValueError(why)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def save(p, x):
    out = json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    if p.exists():
        need(p.read_bytes() == out, "File changed: " + p.name)
    else:
        with p.open("xb") as f:
            f.write(out)


class Download:
    def __init__(self, root):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.buf = io.BytesIO()
        self.pins = []
        self.expected = (
            load(R / "prefix.json")["chunks"] if (R / "prefix.json").exists() else None
        )

    def read(self, n):
        part = self.buf.read(n)
        if len(part) == n:
            return part
        i = len(self.pins)
        need(i < 54, "Unexpected archive layout")
        path = self.root / f"{i:03}.part"
        start = WIDTH * i
        if not path.is_file():
            with TemporaryDirectory(dir=self.root) as f:
                tmp = Path(f) / "chunk"
                code = subprocess.check_output(
                    [
                        "curl",
                        "-q",
                        "-fsSL",
                        "--range",
                        f"{start}-{start+WIDTH-1}",
                        "--max-filesize",
                        str(WIDTH),
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--retry",
                        "3",
                        "--max-time",
                        "110",
                        "-o",
                        str(tmp),
                        "-w",
                        "%{http_code}",
                        URL,
                    ]
                )
                need(code == b"206" and tmp.stat().st_size == WIDTH, "Range query")
                if self.expected is not None:
                    need(sha(tmp.read_bytes()) == self.expected[i], "Changed chunk")
                os.link(tmp, path)
        b = path.read_bytes()
        h = sha(b)
        need(
            len(b) == WIDTH and (self.expected is None or self.expected[i] == h),
            "Compressed prefix",
        )
        self.pins.append(h)
        self.buf = io.BytesIO(b)
        return part + self.buf.read(n - len(part))


def checkpoints(root):
    inp = Download(root)
    found = {}
    with tarfile.open(fileobj=inp, mode="r|gz") as archive:
        for member in archive:
            if member.name.startswith(SEED):
                m = re.fullmatch(r"step-(\d+)\.tar\.gz", member.name[len(SEED) :])
                need(
                    m and member.isfile() and member.size < 40000000, "Unexpected step"
                )
                step = int(m[1])
                need(step not in found, "Duplicate step")
                b = archive.extractfile(member).read()
                found[step] = sha(b)
                yield step, b
            elif found:
                break
    need(len(found) > 2, "Incomplete seed")
    save(
        R / "prefix.json",
        dict(
            url=URL,
            chunk_size=WIDTH,
            chunks=inp.pins,
            members={str(k): v for k, v in found.items()},
        ),
    )


if __name__ == "__main__":
    for step, buf in checkpoints(Path(sys.argv[1])):
        print(step, len(buf), flush=True)
        if step == 0:
            with tarfile.open(fileobj=io.BytesIO(buf), mode="r|gz") as t:
                for node in t:
                    if node.isfile() and (
                        "-predictions.jsonl" in node.name
                        and "mmlu" not in node.name
                        or "arc_challenge-metrics.json" in node.name
                    ):
                        print(" -", node.name)
                        if "metrics.json" in node.name:
                            print(
                                "Keys",
                                list(json.loads(t.extractfile(node).read()).keys())[
                                    :24
                                ],
                            )
