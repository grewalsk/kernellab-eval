from pathlib import Path
import sys
import json
from datetime import datetime, timezone

C = Path(__file__).resolve().parent
P = C.parent
INTEGRATION = P / "integrated"
sys.path.insert(0, str(INTEGRATION))
sys.path.insert(1, str(P))
from panel import read, write, need, sha
from schedule import check as checked_source

TEXT = {
    "unchanged": "",
    "concise": "Give just the letter of your chosen answer, with no additional text.\n\n",
    "explain": "Consider the alternatives carefully. Give your chosen letter first, then briefly explain your reasoning.\n\n",
}
ROUTES = ["all", "alphabetical", "cheapest"]
N = 3


def sequence(i):
    candidates = list(TEXT)
    for pos in range(3):
        key = candidates[(pos + i) % 3]
        shift = (i + candidates.index(key)) % 3
        yield key, ROUTES[shift:] + ROUTES[:shift]


def prior():
    p = read(INTEGRATION / "oracle.json")
    need(
        p["verified"] and p["mismatches"] == 0 and p["lock"] == checked_source(),
        "Old proof drift",
    )
    tasks = sorted(read(INTEGRATION / "panel.json")["test"])
    totals = {t: 0 for t in tasks}
    old = {}
    baseline = {}
    for n in range(4):
        f = INTEGRATION / "raw" / f"p{n}.jsonl"
        need(sha(f.read_bytes()) == p["files"][f.name], "Old result changed")
        rows = [json.loads(s) for s in f.read_text().splitlines()]
        need(sorted(x["key"] for x in rows[1:-1]) == tasks, "Old coverage")
        for row in rows[1:-1]:
            k = row["key"]
            ex = row["data"]["full"]
            native = row["data"]["native"]
            need(
                ex["correct"] == native["correct"] and ex["labels"] == native["labels"],
                "Original mismatch",
            )
            totals[k] += native["elapsed_ns"]
            score = (sum(ex["correct"]), len(ex["ids"]))
            need(score == old.setdefault(k, score), "Old score changed")
            baseline[k] = native
    return old, totals, baseline


def spec():
    files = "protocol.md design.py execute.py launch.sh ../integrated/lock.json ../integrated/oracle.json ../release.py".split()
    return {k: sha((C / k).read_bytes()) for k in files}


def check():
    f = C / "lock.json"
    need(read(f)["files"] == spec(), "Protocol drift")
    return sha(f.read_bytes())


if __name__ == "__main__":
    old, cost, _ = prior()
    need(len(old) == 6 and sum(a for a, n in old.values()) == 51, "Reference")
    for k in TEXT:
        for j in range(3):
            need({dict(sequence(i))[k][j] for i in range(N)} == set(ROUTES), "Order")
    write(
        C / "lock.json", dict(at=datetime.now(timezone.utc).isoformat(), files=spec())
    )
    print(check(), sorted(cost, key=cost.get))
