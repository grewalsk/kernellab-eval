"""Replay frozen task scores. No learned order sees unexecuted future results."""

import json
import sys
import hashlib
import statistics
import itertools
from collections import Counter
from fractions import Fraction
from pathlib import Path
from fetch import PIN, R


def load(p):
    return json.loads(p.read_bytes())


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def reference(steps, names, sizes, idx, tol):
    # Form exact, independently evaluated per-test pass masks and future baselines.
    previous = steps[0]
    result = []
    for row in steps[1:]:
        bad = tuple(
            t for t in names if 100 * (previous[idx[t]] - row[idx[t]]) > tol * sizes[t]
        )
        result.append((previous[0], row[0], bad))
        if not bad:
            previous = row
    return result


def execute(steps, idx, sizes, tol, order, truth, online=False):
    prior = steps[0]
    used = sum(sizes.values())
    failures = {t: 0 for t in sizes}
    seq = list(order)
    for row, (expected_old, expected_step, bad) in zip(steps[1:], truth, strict=True):
        need(prior[0] == expected_old and row[0] == expected_step, "Wrong incumbent")
        reason = None
        for task in seq:
            i = idx[task]
            used += sizes[task]
            if row[i] < prior[i] - (tol * sizes[task] // 100):
                reason = task
                failures[task] += 1
                break
        need(
            (reason is None) == (len(bad) == 0) and (reason is None or reason in bad),
            "Decision changed",
        )
        if reason is None:
            prior = row
        elif online:
            seq = sorted(
                sorted(sizes),
                key=lambda t: Fraction(failures[t] + 1, sizes[t]),
                reverse=True,
            )
    return used, failures


def percentage(a, b):
    return 100 * (1 - a / b)


def breakouts(rows, strategies):
    full = sum(x["full"] for x in rows)
    totals = {k: sum(x["policies"][k] for x in rows) for k in strategies}
    control = min(totals[k] for k in ("smallest", "boolq_first") if k in totals)
    n = sum(r["trials"] for r in rows)
    approved = sum(r["approvals"] for r in rows)
    result = dict(
        runs=len(rows),
        decisions=n,
        approved=approved,
        rejected=n - approved,
        full=full,
        policies={},
    )
    for k in strategies:
        used = totals[k]
        per_run = [percentage(r["policies"][k], r["full"]) for r in rows]
        quartiles = (
            statistics.quantiles(per_run, n=4, method="inclusive")
            if len(rows) > 1
            else [per_run[0]] * 3
        )
        result["policies"][k] = dict(
            used=used,
            skipped=full - used,
            saved_pct=percentage(used, full),
            vs_simple=percentage(used, control),
            quartiles=quartiles,
            no_savings=sum(r == 0 for r in per_run),
            above_ten=sum(r >= 10 for r in per_run),
            within_bar=percentage(used, full) >= 10 and percentage(used, control) >= 5,
        )
    return result


def lower_bound(dist, sizes, initial):
    def cost(order, bad):
        value = 0
        for t in order:
            value += sizes[t]
            if t in bad:
                break
        return value

    amounts = []
    for plan in itertools.permutations(sorted(sizes)):
        amounts.append(
            (
                initial + sum(count * cost(plan, bad) for bad, count in dist.items()),
                plan,
            )
        )
    best, order = min(amounts)
    return dict(
        order=order,
        used=best,
        orders=len(amounts),
        tied=sum(v == best for v, _ in amounts),
    )


def study(table, tol=2, omit=False):
    tasks = table["tasks"]
    idx = {t: i + 1 for i, t in enumerate(tasks)}
    sizes = {k: table["sizes"][k] for k in tasks if not (omit and k == "boolq")}
    panel = load(R.parent / "replication/numbers.json")
    rank = [
        t for t in panel["2"][str(tol)]["policies"]["history"]["order"] if t in sizes
    ]
    small = sorted(sorted(sizes), key=sizes.__getitem__)
    strategies = {
        "alphabetical": sorted(sizes),
        "smallest": small,
        "history": rank,
        "adaptive": small,
    }
    if not omit:
        strategies["boolq_first"] = ["boolq"] + [t for t in small if t != "boolq"]
    need(
        all(sorted(a) == sorted(sizes) for a in strategies.values()),
        "Plan omitted tasks",
    )
    one = sum(sizes.values())
    outcomes = Counter()
    first = {k: Counter() for k in strategies}
    receipts = []
    for data, params, seed, steps in table["cohort"]:
        need(data != "DCLM-Baseline" and len(steps) >= 2, "Training data leaked")
        truth = reference(steps, sorted(sizes), sizes, idx, tol)
        outcomes.update(bad for prev, step, bad in truth)
        row = dict(
            data=data,
            params=params,
            seed=seed,
            full=len(steps) * one,
            trials=len(truth),
            approvals=sum(not v for a, b, v in truth),
            signature=digest(truth),
            policies={},
        )
        for k, plan in strategies.items():
            used, failures = execute(
                steps, idx, sizes, tol, plan, truth, online=k == "adaptive"
            )
            first[k].update(failures)
            row["policies"][k] = used
        receipts.append(row)
    result = breakouts(receipts, strategies)
    result["first_failures"] = first
    result["orders"] = strategies
    result["mixtures"] = len({r["data"] for r in receipts})
    result["size_groups"] = len({r["params"] for r in receipts})
    result["outcomes_digest"] = digest(receipts)
    result["wrong_decisions"] = 0
    result["retrospective"] = lower_bound(outcomes, sizes, len(receipts) * one)
    result["retrospective"]["saved_pct"] = percentage(
        result["retrospective"]["used"], result["full"]
    )
    need(
        all(sum(x.values()) == result["rejected"] for x in first.values()),
        "Decision coverage",
    )
    need(
        min(result["policies"][k]["used"] for k in strategies if k != "adaptive")
        >= result["retrospective"]["used"],
        "Invalid lower bound",
    )
    if tol == 2 and not omit:
        for field in ["params", "data"]:
            result["by_" + field] = {
                group: breakouts([r for r in receipts if r[field] == group], strategies)
                for group in sorted({r[field] for r in receipts})
            }
    return result, receipts


def report(path=None):
    need(
        hashlib.sha256((R / "protocol.md").read_bytes()).hexdigest() == PIN["protocol"],
        "Changed protocol",
    )
    table = load(R / "counts.json")
    need(
        table["source"] == PIN["sha"] and len(table["aliases"]) == 3,
        "Missing cross-check",
    )
    panel = load(R.parent / "panels.json")
    need(
        table["tasks"] == sorted(panel)
        and table["sizes"] == {t: v["1250"]["n"] for t, v in panel.items()},
        "Unknown task size",
    )
    keys = set()
    for data, size, seed, steps in table["cohort"]:
        need((data, size, seed) not in keys, "Duplicate trajectory")
        keys.add((data, size, seed))
        ids = [r[0] for r in steps]
        need(sorted(set(ids)) == ids and min(ids) > 0, "Nonchronological replay")
        for row in steps:
            need(
                all(
                    type(v) is int and 0 <= v <= table["sizes"][k]
                    for v, k in zip(row[1:], table["tasks"], strict=True)
                ),
                "Score drift",
            )
    for alias, mapping in table["aliases"].items():
        folder = {"2": "replication", "14": "", "15": "suite"}[mapping["seed"]]
        original = load(R.parent / folder / "panels.json")
        for step in mapping["steps_in_common"]:
            values = [original[t][str(step)]["bits"].count("1") for t in table["tasks"]]
            need(values == mapping["matches"][str(step)], "Alias mismatch")
    primary, r = study(table)
    if path:
        if path.exists():
            need(load(path) == r, "Changed receipt")
        else:
            with path.open("x") as f:
                json.dump(r, f, sort_keys=True, separators=(",", ":"))
    return dict(
        primary=primary,
        one=study(table, 1)[0],
        zero=study(table, 0)[0],
        without_boolq=study(table, 2, True)[0],
        stats=table["stats"],
    )


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]) if len(sys.argv) > 1 else None),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
