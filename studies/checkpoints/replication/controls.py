"""Second seed and controls. Verify the ordered transcript of every deployment."""

import json
import sys
import itertools
from pathlib import Path
from statistics import median

R = Path(__file__).resolve().parent
P = R.parent
sys.path.insert(0, str(P))
sys.path.insert(0, str(P / "suite"))
from source import need, load, sha
from report import train_on_previous_seed, reference, run, rank, schedule


def cost_diagnostic(grid, truth, sizes, batches, tol):
    # Hindsight is never used in the deployed policies below.
    costs = []
    for r in truth:
        here = {}
        for t, n in sizes.items():
            if t not in r["failures"]:
                here[t] = n
                continue
            old = grid[t][r["source"]]["bits"].count("1")
            current = grid[t][r["test"]]["bits"]
            minimum = old - tol * n // 100
            visited = 0
            left = n
            for batch in batches[t]:
                visited += len(batch)
                left -= sum(current[i] == "0" for i in batch)
                if left < minimum:
                    break
            need(left < minimum, "Invalid refusal")
            here[t] = visited
        costs.append(here)
    table = []
    for order in itertools.permutations(sorted(sizes)):
        charged = sum(sizes.values())
        for item, values in zip(truth, costs, strict=True):
            for t in order:
                charged += values[t]
                if t in item["failures"]:
                    break
        table.append((charged, order))
    return sorted(table)


def compare(grid, training, tol):
    tasks = sorted(grid)
    steps = sorted([s for s in grid[tasks[0]] if int(s) > 0], key=int)
    sizes = {t: grid[t][steps[0]]["n"] for t in tasks}
    n = sum(sizes.values())
    for t in tasks:
        need(set(grid[t]) == {"0", *steps}, "Step overlap")
        for s in steps:
            row = grid[t][s]
            need(
                row["n"] == sizes[t] == len(row["bits"])
                and set(row["bits"]) <= {"0", "1"},
                "Bits",
            )
            need(
                row["question_key_digest"]
                == training[t]["1250"]["question_key_digest"],
                "Task alignment",
            )
            need(
                abs(row["bits"].count("1") / sizes[t] - row["score"]) < 1e-12, "Metric"
            )
    truth = reference(grid, steps, tol)
    groups = {t: schedule(rank(list(range(sizes[t]))), 16) for t in tasks}
    risk = train_on_previous_seed(training, tol)
    small = sorted(tasks, key=sizes.__getitem__)
    orders = {
        "alphabetical": tasks,
        "smallest": small,
        "history": risk,
        "history_end": risk,
        "boolq_first": ["boolq"] + [t for t in small if t != "boolq"],
    }
    policy = {}
    logs = {"exhaustive": truth}
    total = n * len(steps)
    for name, order in orders.items():
        mode = "alphabetical" if name in ("alphabetical", "history_end") else "bounded"
        y = run(grid, steps, tol, mode, order, groups, sizes)
        logs[name] = y
        used = n
        for x, r in zip(y, truth, strict=True):
            need(
                all(x[f] == r[f] for f in ["source", "test", "approval"]),
                "Rolling decision changed",
            )
            reasons = r["failures"]
            expected = next((t for t in order if t in reasons), None)
            if expected:
                need(
                    expected == x["reason"]["task"]
                    and x["reason"]["minimum"] > x["reason"]["highest_possible"],
                    "Refusal",
                )
            else:
                need(
                    x["counts"] == sizes and not x["reason"],
                    "Incomplete approved report",
                )
            used += sum(x["counts"].values())
        policy[name] = dict(
            order=order,
            used=used,
            skipped=total - used,
            saved_pct=100 * (1 - used / total),
        )
    result = dict(
        full=total,
        baseline=n,
        approvals=sum(r["approval"] for r in truth),
        trials=len(truth),
        mismatches=0,
        policies=policy,
        history_extra_pct=100
        * (1 - policy["history"]["used"] / policy["smallest"]["used"]),
        vs_hand_pct=100
        * (1 - policy["history"]["used"] / policy["boolq_first"]["used"]),
        within_task_pct=100
        * (1 - policy["history"]["used"] / policy["history_end"]["used"]),
        last_step=steps[-1],
    )
    result["gate"] = (
        policy["history"]["saved_pct"] >= 10 and result["history_extra_pct"] >= 5
    )
    if tol == 2:
        table = cost_diagnostic(grid, truth, sizes, groups, tol)
        need(len(table) == 120, "Order count")
        for key in ["history", "smallest", "boolq_first"]:
            need(
                dict((order, bill) for bill, order in table)[tuple(orders[key])]
                == policy[key]["used"],
                "Cost cross-check",
            )
        result["hindsight"] = dict(
            minimum=table[0][0],
            median=median(x[0] for x in table),
            best_order=table[0][1],
            tying_or_beating=sum(x[0] <= policy["history"]["used"] for x in table),
        )
        result["first_failures"] = {
            t: sum(
                x["reason"] is not None and x["reason"]["task"] == t
                for x in logs["history"]
            )
            for t in tasks
        }
    return result, logs


def study():
    need(
        sha((R / "protocol.md").read_bytes())
        == "1f1c3276c90c308eb303c48fca8f4219f89b4d4a2b0aa409bff4f3e5e0622d36",
        "Design",
    )
    train = load(P / "panels.json")
    test1 = load(P / "suite/panels.json")
    test2 = load(R / "panels.json")
    need(
        len({g["boolq"]["1250"]["model_hash"] for g in [train, test1, test2]}) == 3,
        "Seed overlap",
    )
    original = load(P / "suite/numbers.json")
    out = {}
    receipts = {}
    for seed, data in [("15", test1), ("2", test2)]:
        out[seed] = {}
        receipts[seed] = {}
        for tol in [2, 1, 0]:
            report, logs = compare(data, train, tol)
            if seed == "15":
                for k in ["alphabetical", "smallest", "history"]:
                    need(
                        original[str(tol)]["policies"][k] == report["policies"][k],
                        "First replay differs",
                    )
            out[seed][str(tol)] = report
            receipts[seed][str(tol)] = logs
    return out, receipts


if __name__ == "__main__":
    stats, receipts = study()
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if path.exists():
            need(load(path) == receipts, "Receipt changed")
        else:
            with path.open("x") as f:
                json.dump(receipts, f, sort_keys=True, separators=(",", ":"))
    print(json.dumps(stats, allow_nan=False, sort_keys=True, indent=2))
