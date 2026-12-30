from variant import MODEL
import datetime
import itertools
import random
from prepare_data import ROOT, load, need, sha, pack

files = "protocol.md chat.json variant.py chat_inputs.py qwen.json config.json prepare_data.py sources.json pin.json scorer.py scan.json inputs.json adapter.py reference.py runner.py design.py trial.py report.py execute.sh ../local.sh ../arc/assets.json".split()


def fingerprint():
    return {r: sha((ROOT / r).read_bytes()) for r in files}


def configuration():
    lock = load("lock.json")
    need(fingerprint() == lock["files"], "Experiment lock changed")
    return dict(load("config.json"), model_name=MODEL)


def order(cfg, p):
    arms = list(cfg["arms"])
    perms = list(itertools.permutations(arms))
    count = cfg["jobs"]
    seq = []
    rng = random.Random(cfg["seed"])
    while len(seq) < count:
        rng.shuffle(perms)
        seq.extend(perms)
    blocks = list(range(count))
    random.Random(cfg["seed"] * 100 + p).shuffle(blocks)
    for block in blocks:
        a = list(seq[block])
        pos = p % len(a)
        yield block, a[pos:] + a[:pos]


if __name__ == "__main__":
    cfg = load("config.json")
    m = load("inputs.json")
    need(
        cfg["jobs"] * cfg["width"] == len(m["test"])
        and len(m["development"]) >= cfg["width"],
        "Size",
    )
    need(
        all(
            len(set(p[j][i] for p in [dict(order(cfg, k)) for k in range(3)])) == 3
            for i in range(3)
            for j in range(cfg["jobs"])
        ),
        "Crossover",
    )
    with (ROOT / "lock.json").open("xb") as f:
        f.write(
            pack(
                dict(
                    at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    files=fingerprint(),
                )
            )
        )
