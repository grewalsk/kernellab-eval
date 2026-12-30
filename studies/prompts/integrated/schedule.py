"""Design and protocol fingerprint. The RNG stream does not depend on model outputs."""

import random
from panel import R, H, sha, read, write, need
from datetime import datetime, timezone

ARMS = ["full", "native", "auto", "cap"]
SEED = 455701
REPEATS = 4


def order(index):
    rng = random.Random(SEED)
    initial = {}
    for sub in sorted(read(R / "panel.json")["test"]):
        a = list(ARMS)
        rng.shuffle(a)
        initial[sub] = a[index:] + a[:index]
    names = list(initial)
    random.Random(SEED * 100 + index).shuffle(names)
    return [(sub, initial[sub]) for sub in names]


def fingerprints():
    files = "protocol.md panel.py panel.json schedule.py benchmark.py validate.py summary.py launch.sh packages.txt ../local.sh".split()
    return {k: sha((R / k).read_bytes()) for k in files} | {
        "../harness/lock.json": sha((H / "lock.json").read_bytes())
    }


def check():
    for k, v in read(H / "lock.json")["files"].items():
        need(sha((H / k).read_bytes()) == v, "Shared file changed")
    spec = read(R / "lock.json")
    need(spec["files"] == fingerprints(), "Integration lock changed")
    return sha((R / "lock.json").read_bytes())


if __name__ == "__main__":
    runs = [dict(order(k)) for k in range(REPEATS)]
    for s in runs[0]:
        for j in range(REPEATS):
            need({r[s][j] for r in runs} == set(ARMS), "Crossover")
    write(
        R / "lock.json",
        dict(at=datetime.now(timezone.utc).isoformat(), files=fingerprints()),
    )
    print(check())
