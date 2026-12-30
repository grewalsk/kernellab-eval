"""Optional fetch and read-only conversion of public Arrow records. Never calls dataset code."""

import json
import hashlib
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def load(name):
    return json.loads((ROOT / name).read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack(x):
    return json.dumps(
        x, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode()


def asset(dest, meta, online):
    if not dest.exists():
        if not online:
            raise FileNotFoundError(dest)
        domain = meta["url"].split("/")[2]
        need(
            domain in ("files.pythonhosted.org", "huggingface.co"), "Unexpected origin"
        )
        content = subprocess.check_output(
            [
                "curl",
                "-q",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "2",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-time",
                "120",
                meta["url"],
            ]
        )
        need(sha(content) == meta["sha256"], "Download hash")
        with dest.open("xb") as f:
            f.write(content)
    need(sha(dest.read_bytes()) == meta["sha256"], str(dest))


def build(base, online=False):
    import pyarrow

    spec = load("sources.json")
    if online:
        base.mkdir(exist_ok=True, parents=True)
    asset(base / "lm_eval.whl", load("pin.json"), online)
    rows = []
    for subj, info in spec.items():
        path = base / (subj + ".arrow")
        asset(path, info, online)
        src = pyarrow.ipc.open_stream(str(path)).read_all().to_pylist()
        need(len(src) == info["count"], "Row count")
        for ix, row in enumerate(src):
            q = row["question"]
            choices = row["choices"]
            a = row["answer"]
            need(
                type(q) is str and len(choices) == 4 and type(a) is int and 0 <= a < 4,
                "Schema",
            )
            rows.append(
                dict(
                    id=subj + "/" + str(ix),
                    subject=subj,
                    question=q,
                    choices=choices,
                    answer=a,
                )
            )
    out = pack(rows)
    target = base / "redux.json"
    if target.exists():
        need(out == target.read_bytes(), "Existing question file differs")
    else:
        with target.open("xb") as f:
            f.write(out)
    print(len(rows), sha(out))


if __name__ == "__main__":
    build(Path(sys.argv[1]), "--fetch" in sys.argv[2:])
