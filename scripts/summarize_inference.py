"""Summarize a locked replay. The resampling unit is an entire input call.

Repeat checks with distinct seeds. Each call carries all of its paired timings
from every process. Percentile intervals describe this replay, conditional on
the selected deployment. They do not measure generalization to another GPU.
"""

import argparse
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
import random
import statistics

ROLES = ("stock", "candidate")


def _percentile(sorted_values, p):
    return sorted_values[ceil(len(sorted_values) * p) - 1]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(docs, *, seed=20261230, resamples=10000):
    _require(docs and resamples >= 100, "Require a replay and at least 100 draws")
    base = docs[0]
    ref = base["reference"]["quality"]
    _require(ref["accepted"], "Reference failed its quality floor")
    passed, labeled, prompts = ref["passed"], ref["checked"], ref["prompts"]
    _require(
        all(type(n) is int for n in (passed, labeled, prompts))
        and 0 <= passed <= labeled <= prompts
        and prompts > 0,
        "Invalid label counts",
    )
    _require(ref["score"] == (passed / labeled if labeled else None), "Incorrect task score")
    misses = ref["failed_items"]
    _require(
        len(misses) == labeled - passed
        and all(
            isinstance(m, list)
            and len(m) == 2
            and all(type(n) is int for n in m)
            and 0 <= m[1] < min(prompts, 32)
            for m in misses
        )
        and len(set(map(tuple, misses))) == len(misses),
        "Inconsistent failed labels",
    )
    by_case = defaultdict(list)
    rows = []
    seeds = set()
    scores = None
    previous_cases = None
    score_shape = None
    for doc in docs:
        _require(doc["accepted"], "Cannot pool a failed replay")
        _require(doc["seed"] not in seeds, "Repeated process seed")
        seeds.add(doc["seed"])
        for k in (
            "against",
            "release",
            "fingerprint",
            "workload",
            "equivalence",
            "control_plan",
        ):
            _require(doc[k] == base[k], f"Mixed {k}")
        if base["against"] == "release":
            for k in (
                "control_release",
                "control_fingerprint",
                "ordered_requests",
                "widths",
                "min_quality",
            ):
                _require(doc[k] == base[k], f"Mixed {k}")
            _require(doc["equivalence"] == "scores", "Cross-release comparison needs scores")
            _require(
                doc["release"] != doc["control_release"],
                "Identical deployments",
            )
            _require(
                doc["comparison"]["plan"] == doc["selected_plan"] != doc["control_plan"],
                "Inconsistent plans",
            )
            _require(
                sum(doc["widths"]) == ref["prompts"]
                and len(doc["widths"]) == len(doc["reference"]["rows"]),
                "Request widths disagree",
            )
            _require(
                all(type(k) is int and 1 <= k <= 32 for k in doc["widths"]), "Invalid width"
            )
            _require(
                doc["changed_score_frames"] == {"control": 0, "candidate": 0},
                "Score proof missing",
            )
            _require(not doc.get("failure"), "Failed comparison")
        _require(doc["reference"]["quality"] == ref, "Inconsistent reference checks")
        trial = doc["comparison"]
        _require(not trial["rejected"], "Ineligible trial")
        _require(trial["plan"] == base["comparison"]["plan"], "Mixed inference plans")
        rounds = doc["rounds"]
        _require(rounds % 2 == 0 and rounds > 0, "Use complete, counterbalanced passes")
        cases = {r["case"] for r in doc["reference"]["rows"]}
        _require(
            cases and len(cases) == len(doc["reference"]["rows"]), "Duplicate or missing case"
        )
        _require(previous_cases is None or cases == previous_cases, "Inconsistent call IDs")
        previous_cases = cases
        _require(all(row[0] in cases for row in misses), "Unknown case in failed labels")
        expected = {(i, c) for i in range(rounds) for c in cases}
        order = defaultdict(list)
        for pair in trial["pairs"]:
            key = (pair["round"], pair["case"])
            _require(key in expected, "Unexpected or duplicate pair")
            expected.remove(key)
            order[pair["case"]].append(pair["first"])
            times = tuple(pair[role]["ns"] for role in ROLES)
            _require(all(t > 0 for t in times), "Invalid time")
            by_case[pair["case"]].append(times)
            rows.append(pair)
        _require(not expected, "Incomplete replay")
        for sequence in order.values():
            for role in ROLES:
                _require(sequence.count(role) == rounds // 2, "Uneven ordering")
        for role in ROLES:
            total = sum(p[role]["ns"] for p in trial["pairs"])
            _require(total == trial[role]["total_ns"], "Time total disagrees with raw pairs")
        _require(not any(doc.get("changed_score_frames", {}).values()), "Reported score drift")
        roles = ["candidate"] if doc["against"] == "serial" else ["candidate", "control"]
        for role in roles:
            confirmation = doc.get(role + "_confirmation")
            _require(confirmation, f"Missing {role} confirmation")
            _require(confirmation["calls"] == len(cases), "Incomplete call replay")
            _require(confirmation["tokens"] == ref["emitted_tokens"], "Incomplete token replay")
            _require(confirmation["prompts"] == ref["prompts"], "Incomplete prompt replay")
            _require(confirmation["checks_passed"] == ref["passed"], "Answer checks changed")
            _require(confirmation["checks_run"] == ref["checked"], "Missing answer checks")
            traces = confirmation["score_replays"]
            if doc["equivalence"] == "scores":
                _require(len(traces) == len(cases), "Missing score trace")
                _require(
                    sum(t["frames"] for t in traces) == confirmation["tokens"], "Missing frames"
                )
                _require(
                    all(
                        not t["different_frames"]
                        and t["frames"] > 0
                        and t["values"] > 0
                        and t["values"] % t["frames"] == 0
                        for t in traces
                    ),
                    "Score drift or invalid shape",
                )
                shape = tuple((t["frames"], t["values"]) for t in traces)
                _require(len({n // f for f, n in shape}) == 1, "Inconsistent vocabulary size")
                _require(
                    score_shape is None or score_shape == shape, "Inconsistent score shape"
                )
                score_shape = shape
            count = sum(t["values"] for t in traces)
            _require(scores in (None, count), "Inconsistent score count")
            scores = count

    clusters = [tuple(map(sum, zip(*by_case[k]))) for k in sorted(by_case)]
    cluster_count = len(clusters)
    rng = random.Random(seed)

    def gain(group):
        control, candidate = map(sum, zip(*group))
        return 100 * (1 - candidate / control)

    draws = sorted(gain(rng.choices(clusters, k=cluster_count)) for _ in range(resamples))
    result = dict(
        release=base["release"],
        workload=base["workload"],
        control=base["against"],
        processes=len(docs),
        seeds=sorted(seeds),
        pairs=len(rows),
        distinct_calls=cluster_count,
        prompts=ref["prompts"],
        tokens=ref["emitted_tokens"],
        score_values=scores,
        task_checks=ref["checked"],
        task_passes=ref["passed"],
        time_reduction_pct=gain(clusters),
        percentile_interval_pct=[_percentile(draws, p) for p in (0.025, 0.975)],
        bootstrap_seed=seed,
        bootstrap_draws=resamples,
        faster_calls=sum(c > x for c, x in clusters),
        faster_pairs=sum(r["candidate"]["ns"] < r["stock"]["ns"] for r in rows),
    )
    if base["against"] == "release":
        result.update(
            control_release=base["control_release"],
            stock_role="Other deployment",
            ordered_requests=base["ordered_requests"],
            control_budget_violations=sorted(
                {k for d in docs for k in d["control_budget_violations"]}
            ),
        )
    repeats = sum(d["rounds"] for d in docs)
    for role in ROLES:
        ns = sorted(row[role]["ns"] for row in rows)
        first = [row[role].get("first_token_ns") for row in rows]
        result[role] = {
            "mean_ms": statistics.mean(ns) / 1e6,
            "median_ms": statistics.median(ns) / 1e6,
            "p95_ms": _percentile(ns, 0.95) / 1e6,
            "first_token_p95_ms": _percentile(sorted(first), 0.95) / 1e6
            if all(first)
            else None,
            "tokens_per_s": 1e9 * ref["emitted_tokens"] * repeats / sum(ns),
            "prompts_per_s": 1e9 * ref["prompts"] * repeats / sum(ns),
        }
        # All completed work enters the numerator, including every wrong answer.
        # Partial labels cannot account for the full workload.
        if labeled == prompts and passed > 0:
            result[role]["ms_per_passing_answer"] = sum(ns) / (passed * repeats) / 1e6
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replays", type=Path, nargs="+")
    args = p.parse_args()
    print(json.dumps(summarize([json.loads(f.read_bytes()) for f in args.replays]), indent=2))


if __name__ == "__main__":
    main()
