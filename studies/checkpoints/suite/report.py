"""Compare strictly causal rolling gate implementations with an independent exhaustive table."""

import json
import sys
from fractions import Fraction
from pathlib import Path

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent))
from source import need, sha, load

sys.path.insert(1, str(R.parent.parent / "gate"))
from decision import rank, schedule
from collections import Counter

STRATEGIES = ["alphabetical", "smallest", "history"]


def train_on_previous_seed(train, floor):
    rates = {}
    for task, points in train.items():
        steps = sorted(int(x) for x in points if int(x) > 0)
        counts = [points[str(i)]["bits"].count("1") for i in steps]
        n = points[str(steps[0])]["n"]
        total = sum(
            100 * (a - b) > floor * n
            for a, b in zip(counts[:-1], counts[1:], strict=True)
        )
        rates[task] = Fraction(total + 1, n)
    return sorted(sorted(train), key=rates.__getitem__, reverse=True)


def verify(grid):
    need(
        set(grid) == {"arc_challenge", "arc_easy", "boolq", "hellaswag", "winogrande"},
        "Tasks",
    )
    for task, points in grid.items():
        need(
            sorted(map(int, points))[:-1] == list(range(0, 37501, 1250))
            and max(map(int, points)) in (38157, 38750),
            "Steps",
        )
        for data in points.values():
            bits = data["bits"]
            need(
                len(bits) == data["n"] == points["0"]["n"]
                and data["question_key_digest"] == points["0"]["question_key_digest"],
                "Identity",
            )
            need(
                set(bits) <= {"0", "1"}
                and abs(data["score"] - bits.count("1") / len(bits)) < 1e-12,
                "Score",
            )


def reference(grid, steps, tol):
    # The full comparator uses exact rational accuracies, independent of count bounds.
    prev = steps[0]
    info = {
        k: {s: Fraction(v["bits"].count("1"), v["n"]) for s, v in d.items()}
        for k, d in grid.items()
    }
    results = []
    for now in steps[1:]:
        failures = [
            k for k in info if info[k][prev] - info[k][now] > Fraction(tol, 100)
        ]
        results.append(
            dict(source=prev, test=now, approval=not failures, failures=failures)
        )
        if not failures:
            prev = now
    return results


def run(grid, steps, tolerance, mode, tasks, batches, sizes):
    first = steps[0]
    base = {k: grid[k][first]["bits"].count("1") for k in tasks}
    logs = []
    for step in steps[1:]:
        costs = Counter()
        bad = None
        known = {}
        for k in tasks:
            zeros = 0
            min_score = base[k] - tolerance * sizes[k] // 100
            for group in batches[k]:
                answers = grid[k][step]["bits"]
                zeros += sum(answers[i] == "0" for i in group)
                costs[k] += len(group)
                if mode != "alphabetical" and sizes[k] - zeros < min_score:
                    break
            if sizes[k] - zeros < min_score:
                bad = dict(task=k, highest_possible=sizes[k] - zeros, minimum=min_score)
                break
            need(costs[k] == sizes[k], "Successful tasks need full scores")
            known[k] = sizes[k] - zeros
        logs.append(
            dict(
                source=first, test=step, approval=bad is None, counts=costs, reason=bad
            )
        )
        if bad is None:
            need(known.keys() == sizes.keys(), "Missing approved scores")
            first = step
            base = known
    return logs


def study():
    need(
        sha((R / "protocol.md").read_bytes())
        == "7e3ddbea5380fdef8d0beed80399a3b044036bf7a06bb1eafc709d94908997f7",
        "Design changed",
    )
    train = load(R.parent / "panels.json")
    test = load(R / "panels.json")
    for grid in (train, test):
        verify(grid)
    for k in train:
        need(
            train[k]["1250"]["model_hash"] != test[k]["1250"]["model_hash"]
            and train[k]["1250"]["question_key_digest"]
            == test[k]["1250"]["question_key_digest"],
            "Wrong models",
        )
    first = sorted(test)
    # The two seeds have the same number of releases but different terminal step labels.
    steps = sorted((step for step in test[first[0]] if int(step) > 0), key=int)
    need(len(steps) == 31 and steps[-1] == "38157", "Seed-15 terminal step")
    sizes = {k: test[k][steps[0]]["n"] for k in first}
    batches = {k: schedule(rank(list(range(n))), 16) for k, n in sizes.items()}
    n = sum(sizes.values())
    total = n * len(steps)
    result = {}
    receipts = {}
    for tol in [2, 1, 0]:
        truth = reference(test, steps, tol)
        receipts[str(tol)] = {"exhaustive": truth}
        orders = dict(
            alphabetical=first,
            smallest=sorted(first, key=sizes.__getitem__),
            history=train_on_previous_seed(train, tol),
        )
        policies = {}
        for name in STRATEGIES:
            logs = run(test, steps, tol, name, orders[name], batches, sizes)
            for decision, ref in zip(logs, truth, strict=True):
                for field in ["source", "test", "approval"]:
                    need(decision[field] == ref[field], "Changed approval history")
                cost = sum(decision["counts"].values())
                if decision["approval"]:
                    need(
                        cost == n and decision["reason"] is None,
                        "Incomplete approved report",
                    )
                else:
                    reason = decision["reason"]
                    need(
                        reason["task"] in ref["failures"]
                        and reason["highest_possible"] < reason["minimum"],
                        "Invalid refusal",
                    )
            used = n + sum(sum(x["counts"].values()) for x in logs)
            policies[name] = dict(
                order=orders[name],
                used=used,
                skipped=total - used,
                saved_pct=100 * (1 - used / total),
            )
            receipts[str(tol)][name] = logs
        add = 100 * (1 - policies["history"]["used"] / policies["smallest"]["used"])
        result[str(tol)] = dict(
            policies=policies,
            baseline=n,
            full=total,
            history_if_new=total,
            history_extra_pct=add,
            approvals=sum(r["approval"] for r in truth),
            trials=len(truth),
            mismatches=0,
            gate=policies["history"]["saved_pct"] >= 10 and add >= 5,
        )
    return result, receipts


if __name__ == "__main__":
    stats, receipts = study()
    if len(sys.argv) > 1:
        dest = Path(sys.argv[1])
        if dest.exists():
            need(load(dest) == receipts, "Certificate drift")
        else:
            with dest.open("x") as f:
                json.dump(receipts, f, sort_keys=True, separators=(",", ":"))
    print(json.dumps(stats, allow_nan=False, sort_keys=True, indent=2))
