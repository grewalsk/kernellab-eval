"""Reconstruct every decision and execution order without model dependencies."""

import sys
import json
from pathlib import Path
from fractions import Fraction
from collections import Counter
from design import (
    C,
    N,
    INTEGRATION,
    TEXT,
    ROUTES,
    check,
    read,
    need,
    prior,
    sequence,
    sha,
)


def saved(reference, challenger):
    return 100 * (1 - sum(challenger) / sum(reference))


def summarize(times, measures):
    result = {}
    for route in ROUTES:
        values = times[route]
        result[route] = dict(
            mean_s=sum(values) / N / 1e9,
            observed_s=[x / 1e9 for x in values],
            engine_s=sum(measures[route]) / N / 1e9,
        )
    stats = {}
    for a, b in [
        ("alphabetical", "all"),
        ("cheapest", "all"),
        ("cheapest", "alphabetical"),
    ]:
        p = saved(times[b], times[a])
        individual = [
            100 * (1 - y / x) for x, y in zip(times[b], times[a], strict=True)
        ]
        stats[a + "_vs_" + b] = dict(
            saved_pct=p,
            process_pct=individual,
            passed=p >= 10 and min(individual) > 0,
            engine_pct=saved(measures[b], measures[a]),
        )
    return dict(costs=result, comparisons=stats)


def summary(raw, oracle):
    frozen = check()
    ref = read(oracle)
    need(
        ref["verified"]
        and ref["mismatches"] == 0
        and ref["lock"] == frozen
        and ref["script"] == sha((C / "verify.py").read_bytes()),
        "Verification drift",
    )
    old, prior_costs, baseline = prior()
    tasks = sorted(old)
    cheapest = sorted(tasks, key=prior_costs.get)
    elapsed = {t: {k: [] for k in ROUTES} for t in TEXT}
    engines = {t: {k: [] for k in ROUTES} for t in TEXT}
    facts = {}
    panel = read(INTEGRATION / "panel.json")["test"]
    processes = set()
    counts = Counter()
    decisions = 0
    copies = {}
    verdicts = {}
    for i in range(N):
        path = raw / f"p{i}.jsonl"
        need(sha(path.read_bytes()) == ref["files"][path.name], "Raw file drift")
        log = [json.loads(s) for s in path.read_text().splitlines()]
        meta = log[0]
        processes.add(meta["pid"])
        need(
            meta["kind"] == "meta"
            and meta["version"] == "0.4.13"
            and meta["threads"] == 2
            and meta["i"] == i
            and meta["lock"] == frozen
            and meta["native_setup"] > 0
            and meta["library_files"] > 0
            and log[-1]["kind"] == "end",
            "Host or incomplete",
        )
        expected = [(v, r) for v, routes in sequence(i) for r in routes]
        need([(x["variant"], x["route"]) for x in log[1:-1]] == expected, "Wrong order")
        for record in log[1:-1]:
            if record["route"] != "all":
                continue
            var = record["variant"]
            need(
                [k for k, r in record["visits"]] == tasks, "Incomplete full evaluation"
            )
            for k, r in record["visits"]:
                key = (var, k)
                fixed = {f: x for f, x in r.items() if f != "elapsed_ns"}
                need(copies.setdefault(key, fixed) == fixed, "Full run changed")
                if var == "unchanged":
                    need(
                        all(value == baseline[k][f] for f, value in fixed.items()),
                        "Unchanged control changed",
                    )
        for record in log[1:-1]:
            variant = record["variant"]
            route = record["route"]
            order = cheapest if route == "cheapest" else tasks
            full = {k: [sum(copies[variant, k]["correct"]), 16] for k in tasks}
            failed = [
                t
                for t in order
                if Fraction(*full[t]) + Fraction(2, 100) < Fraction(*old[t])
            ]
            visits = record["visits"]
            expected = (
                order
                if route == "all" or not failed
                else order[: order.index(failed[0]) + 1]
            )
            need([k for k, r in visits] == expected, "Early stop boundary")
            for k, r in visits:
                need(
                    r["elapsed_ns"] > 0 and r["ids"] == [x["id"] for x in panel[k]],
                    "Observation",
                )
                need(
                    {f: x for f, x in r.items() if f != "elapsed_ns"}
                    == copies[variant, k],
                    "Scheduled result differs",
                )
                counts[route] += 16
            reason = None
            if failed and route != "all":
                t = failed[0]
                right = full[t][0]
                required = old[t][0]
                need(right < required, "Failure bound")
                reason = dict(
                    task=t,
                    previous=required,
                    total=16,
                    seen=16,
                    correct=right,
                    required=required,
                    best_possible=right,
                )
            ran = 16 * len(visits)
            info = dict(
                approved=not failed,
                ran=ran,
                skipped=96 - ran,
                reason=reason,
                next_baseline=full if not failed else None,
            )
            need(
                record["result"] == info
                and verdicts.setdefault((variant, route), info) == info,
                "Verdict differs",
            )
            decisions += 1
            facts.setdefault(
                variant,
                dict(
                    approved=not failed,
                    full_scores=full,
                    failures=sorted(failed),
                    routes={},
                ),
            )["routes"][route] = dict(
                asked=ran,
                order=expected,
                first_failure=reason["task"] if reason else None,
            )
            task_ns = sum(r["elapsed_ns"] for k, r in visits)
            need(record["wall_ns"] >= task_ns > 0, "Timing boundary")
            elapsed[variant][route].append(record["wall_ns"] + meta["native_setup"])
            engines[variant][route].append(task_ns + meta["native_setup"])
    need(
        counts == ref["counts"]
        and len(processes) == N
        and decisions == N * len(TEXT) * len(ROUTES),
        "Coverage",
    )
    for k in tasks:
        for key in ["prompt_sha256", "input_sha256"]:
            sets = [set(copies[v, k][key]) for v in TEXT]
            need(len(set.union(*sets)) == len(TEXT) * 16, "Prompt intervention absent")
    all_stats = {}
    for label, names in [(v, [v]) for v in TEXT] + [
        ("edits", ["concise", "explain"]),
        ("all_prompts", list(TEXT)),
    ]:

        def collect(times):
            return {
                route: [sum(times[t][route][i] for t in names) for i in range(N)]
                for route in ROUTES
            }

        all_stats[label] = summarize(collect(elapsed), collect(engines))
    return dict(
        facts=facts,
        previous=old,
        cheapest=cheapest,
        verified_items=sum(counts.values()),
        decisions=decisions,
        mismatches=0,
        statistics=all_stats,
    )


if __name__ == "__main__":
    args = list(map(Path, sys.argv[1:])) or [C / "raw", C / "oracle.json"]
    print(json.dumps(summary(*args), sort_keys=True, indent=2, allow_nan=False))
