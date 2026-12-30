"""Validate the two-plan replay and resample whole calls, separately by group size."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from kernellab.spec import parse_json
from scripts.mixed_replay import POLICIES, schedule
from scripts.summarize_inference import _percentile, _require

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ("single", "burst")


def positive(x):
    return type(x) is int and x > 0


def verify_calls(doc):
    """Check the trace, identities and full score coverage on each path."""
    _require(doc["matched"] is True, "An answer changed")
    _require(0 <= doc["window_ms"] <= 1000 and type(doc["seed"]) is int, "Invalid settings")
    for key, path in (
        ("router", "kernellab_profiles.py"),
        ("harness", "scripts/mixed_replay.py"),
    ):
        _require(doc[key] == sha256((ROOT / path).read_bytes()).hexdigest(), f"Changed {key}")
    _require(re.fullmatch(r"[0-9a-f]{64}", doc["workload"]), "Missing workload identity")
    for field, width in (("releases", 32), ("fingerprints", 64)):
        values = doc[field]
        _require(
            set(values) == set(CONTROLS) and len(set(values.values())) == 2, f"Invalid {field}"
        )
        for value in values.values():
            _require(
                len(value) == width and re.fullmatch(r"[0-9a-f]+", value), f"Invalid {field}"
            )
    cases = {}
    for call in doc["calls"]:
        key = call["case"]
        _require(positive(key) and key not in cases, "Invalid or duplicate call")
        _require(positive(call["width"]) and call["width"] <= 32, "Invalid call width")
        _require(
            positive(call["tokens"]) and call["tokens"] >= call["width"], "Insufficient tokens"
        )
        cases[key] = call
    widths = {row["width"] for row in cases.values()}
    _require(len(widths) == 2 and 1 in widths, "Need singles and full groups")
    q = doc["reference"]
    _require(q["accepted"] is True, "Reference failed quality checks")
    _require(
        q["emitted_tokens"] == sum(row["tokens"] for row in cases.values()), "Incomplete tokens"
    )
    _require(q["prompts"] == sum(row["width"] for row in cases.values()), "Missing prompts")
    _require(0 <= q["passed"] <= q["checked"] <= q["prompts"], "Invalid answer counts")
    _require(len(q["failed_items"]) == q["checked"] - q["passed"], "Missing check failures")
    expected_score = q["passed"] / q["checked"] if q["checked"] else None
    _require(q["score"] == expected_score, "Incorrect quality score")
    _require(set(doc["score_replays"]) == set(CONTROLS), "Missing score replay")
    vocab = set()
    for role in CONTROLS:
        for (i, call), audit in zip(cases.items(), doc["score_replays"][role], strict=True):
            _require(
                audit["case"] == i and audit["metric"] == "raw_logits",
                "Unexpected score record",
            )
            _require(audit["different_frames"] == 0, "Vocabulary scores differ")
            n = call["tokens"]
            _require(
                audit["frames"] == n and positive(audit["values"]) and audit["values"] % n == 0,
                "Missing scores or invalid vocabulary shape",
            )
            vocab.add(audit["values"] // n)
    _require(len(vocab) == 1, "Vocabulary width changed")
    return cases, max(widths), vocab.pop()


def check_row(row, width, batch, *, require_kernels, limit):
    for policy in POLICIES:
        entry = row[policy]
        route = {"auto": width, "single": 1, "burst": batch}[policy]
        _require(entry["width"] == route, "Unexpected plan for a request")
        timings = [entry[k] for k in ("client_ns", "generation_ns", "first_token_ns")]
        _require(
            all(map(positive, timings)) and timings[0] >= timings[1] >= timings[2],
            "Invalid client or generation time",
        )
        _require(
            positive(entry["peak_bytes"]) and (not limit or entry["peak_bytes"] <= limit),
            "Invalid or excessive measured peak",
        )
        dispatches = entry["kernel_dispatches"]
        _require(
            type(dispatches) is int and dispatches >= int(route in require_kernels),
            "Missing kernel execution",
        )


def describe(rows):
    result = {}
    for policy in POLICIES:
        samples = [r[policy] for r in rows]
        ns = sorted(r["client_ns"] for r in samples)
        first = sorted(r["first_token_ns"] for r in samples)
        result[policy] = {
            "calls": len(samples),
            "total_ns": sum(ns),
            "mean_ms": sum(ns) / len(ns) / 1e6,
            "p95_ms": _percentile(ns, 0.95) / 1e6,
            "first_token_p95_ms": _percentile(first, 0.95) / 1e6,
            "peak_mib": max(r["peak_bytes"] for r in samples) / 2**20,
        }
    return result


def intervals(cases, samples, seed, resamples):
    # Retain all policy orderings and repetitions of a sampled call together.
    strata = defaultdict(list)
    for key in sorted(cases):
        triple = tuple(sum(r[policy]["client_ns"] for r in samples[key]) for policy in POLICIES)
        strata[cases[key]["width"]].append(triple)
    rng = random.Random(seed)
    draws = {k: [] for k in CONTROLS}
    for _ in range(resamples):
        group = [t for w in sorted(strata) for t in rng.choices(strata[w], k=len(strata[w]))]
        auto, single, burst = map(sum, zip(*group, strict=True))
        for role, ns in (("single", single), ("burst", burst)):
            draws[role].append(100 * (1 - auto / ns))
    result = {}
    for k, data in draws.items():
        data.sort()
        result[k] = [_percentile(data, p) for p in (0.025, 0.975)]
    return result


def summarize(doc, *, seed=20261230, resamples=10000, require_kernels=(), limit=None):
    _require(resamples >= 100, "Require at least 100 bootstrap draws")
    cases, batch, vocab = verify_calls(doc)
    canary = doc["canary_peak_bytes"]
    _require(positive(canary) and (not limit or canary <= limit), "Canary exceeded the budget")
    first = {}
    for key, call in cases.items():
        first.setdefault(call["width"], key)
    for row, (width, key) in zip(doc["warmups"], first.items(), strict=True):
        _require(row["case"] == key, "Unexpected warmup")
        check_row(row, width, batch, require_kernels=require_kernels, limit=limit)
    samples = defaultdict(list)
    for row, expected in zip(doc["trials"], schedule(cases, doc["seed"]), strict=True):
        _require(
            (row["pass"], row["case"], row["order"]) == expected, "Unbalanced replay order"
        )
        key = row["case"]
        check_row(row, cases[key]["width"], batch, require_kernels=require_kernels, limit=limit)
        samples[key].append(row)
    q = doc["reference"]
    summary = describe(doc["trials"])
    bounds = intervals(cases, samples, seed, resamples)
    for role in CONTROLS:
        other = summary[role]
        other["time_reduction_pct"] = 100 * (
            1 - summary["auto"]["total_ns"] / other["total_ns"]
        )
        other["percentile_interval_pct"] = bounds[role]
    counts = Counter(row["width"] for row in cases.values())
    return {
        "releases": doc["releases"],
        "workload": doc["workload"],
        "seed": doc["seed"],
        "window_ms": doc["window_ms"],
        "distinct_calls": len(cases),
        "individual": counts[1],
        "grouped": counts[batch],
        "width": batch,
        "prompts": q["prompts"],
        "tokens": q["emitted_tokens"],
        "score_values": q["emitted_tokens"] * vocab,
        "task_checks": q["checked"],
        "task_passes": q["passed"],
        "bootstrap_seed": seed,
        "bootstrap_draws": resamples,
        "warmups": len(doc["warmups"]) * len(POLICIES),
        "canary_peak_mib": canary / 2**20,
        "policies": summary,
        "by_width": {
            str(w): describe([row for row in doc["trials"] if cases[row["case"]]["width"] == w])
            for w in sorted(counts)
        },
    }


def verified(doc, direct, **options):
    """Two independent framework loads must also reproduce the original answers."""
    q = doc["reference"]
    _require(set(direct) == set(CONTROLS), "Require an independent check for both plans")
    for key in CONTROLS:
        d = direct[key]
        _require(
            d["reference"] == "mlx_lm.stream_generate" and d["release"] == doc["releases"][key],
            "Wrong independent reference or deployment",
        )
        _require(d["workload"] == doc["workload"], "Different replay workload")
        _require(d["matched"] is True and not d["different"], "Independent generation changed")
        _require(
            d["prompts"] == q["prompts"]
            and d["tokens"] == q["emitted_tokens"]
            and d["calls"] == len(doc["calls"]),
            "Incomplete independent generation",
        )
        _require(
            d["checks"] == q["checked"]
            and d["candidate_passed"] == d["reference_passed"] == q["passed"],
            "Independent answer checks changed",
        )
    return summarize(doc, **options)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("http", type=Path, help="JSON output of scripts.mixed_replay")
    cli.add_argument("--single", type=Path, required=True, help="Independent single-plan check")
    cli.add_argument("--burst", type=Path, required=True, help="Independent burst-plan check")
    args = cli.parse_args()
    try:
        doc = parse_json(args.http.read_bytes())
        direct = {k: parse_json(getattr(args, k).read_bytes()) for k in CONTROLS}
        result = verified(doc, direct)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
