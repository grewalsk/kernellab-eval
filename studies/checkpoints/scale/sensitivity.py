"""Compare the full development cycle with a fresh start near the end of training."""

import hashlib
from fractions import Fraction
import json
from collections import Counter
from fetch import R, PIN
from report import load, need, reference, execute, percentage


def audit(table, tasks, sizes, rank):
    idx = {k: i + 1 for i, k in enumerate(tasks)}
    amounts = Counter()
    failures = Counter()
    small = sorted(tasks, key=sizes.__getitem__)
    strategies = {
        "history": rank,
        "alphabetical": sorted(tasks),
        "boolq_first": ["boolq"] + [k for k in small if k != "boolq"],
        "smallest": small,
    }
    n = sum(sizes.values())
    approved = trials = full = 0
    for mix, size, seed, rows in table:
        need(mix != "DCLM-Baseline", "Training history leaked")
        truth = reference(rows, tasks, sizes, idx, 2)
        approved += sum(not bad for a, b, bad in truth)
        full += len(rows) * n
        trials += len(truth)
        for key, plan in strategies.items():
            cost, why = execute(rows, idx, sizes, 2, plan, truth)
            if key == "history":
                failures.update(why)
            amounts[key] += cost
    return dict(
        runs=len(table),
        decisions=trials,
        approved=approved,
        rejected=trials - approved,
        first_failures=failures,
        full=full,
        used=amounts,
        saved_pct={k: percentage(v, full) for k, v in amounts.items()},
        mismatches=0,
    )


def report():
    need(
        hashlib.sha256((R / "robustness.md").read_bytes()).hexdigest()
        == load(R / "sensitivity_lock.json")["sha"],
        "Plan changed",
    )
    test = load(R / "counts.json")
    alt = load(R / "alternate.json")
    need(alt["source"] == test["source"] == PIN["sha"], "Source")
    for a, b in zip(test["cohort"], alt["cohort"], strict=True):
        need(
            a[:3] == b[:3] and [r[0] for r in a[3]] == [r[0] for r in b[3]],
            "Window misaligned",
        )
    tracked = load(R / "numbers.json")["primary"]
    rank = tracked["orders"]["history"]
    tasks = test["tasks"]
    sizes = test["sizes"]
    old = alt["guide"]
    need(
        len(old) == 30 and [r[0] for r in old] == list(range(1250, 37501, 1250)),
        "Profile",
    )
    prior = {
        t: Fraction(
            1
            + sum(
                100 * (a[i] - b[i]) > 2 * sizes[t]
                for a, b in zip(old[:-1], old[1:], strict=True)
            ),
            sizes[t],
        )
        for i, t in enumerate(tasks, 1)
    }
    rank2 = sorted(sorted(tasks), key=prior.__getitem__, reverse=True)
    result = {"primary_metric_fields": alt["mapping"]}
    for label, source, plan in [
        ("per_character", test, rank),
        ("publisher", alt, rank2),
    ]:
        access = {}
        result[label] = dict(order=plan, results=access)
        for scope, selected in [
            ("all", None),
            ("large", ["530M", "750M", "1B"]),
            ("1B", ["1B"]),
        ]:
            data = [r for r in source["cohort"] if not selected or r[1] in selected]
            access[scope] = {}
            for window in ["full", "late", "pair"]:
                sub = []
                for name, size, seed, steps in data:
                    limit = {
                        "full": len(steps),
                        "late": max(2, (len(steps) + 3) // 4),
                        "pair": 2,
                    }[window]
                    sub.append([name, size, seed, steps[-limit:]])
                access[scope][window] = audit(sub, tasks, sizes, plan)
    original = result["per_character"]["results"]["all"]["full"]
    need(
        all(
            original["used"][k] == tracked["policies"][k]["used"]
            for k in original["used"]
        ),
        "Main replay changed",
    )
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
