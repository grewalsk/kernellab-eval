"""Recompute the changing-load HTTP comparison on CPU from its raw timings."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from kernellab.spec import Plan, parse_json
from scripts.client_results import check, validate_labels, _stats, _verify_trial


ROLES = ("single", "burst", "varying")
TRACE = "0c1a362dd84ef4ff136c66b035bc942d8e82e0cde8fd32fcc50280c503635bc4"


def sources():
    script = Path(__file__).resolve().parent
    paths = [
        script / f"{name}.py"
        for name in ("client_results", "client_replay", "varying_results", "varying_replay")
    ]
    paths.extend(
        script.parent / f"kernellab_{name}.py" for name in ("profiles", "traffic", "varying")
    )
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}


# The HTTP experiment at 00e2230 used the original batch-four router.
# Later versions also allow two distinct width-one plans. For the historical
# replay only, pin every byte including the original measurement source hashes.
ARCHIVED_SHA256 = "784f356b508c52f1d0f2fef990b09a0e7608c7a77dcf5382db4600ba9d8344d8"


def _recorded(doc):
    if doc["sources"] == sources():
        return True
    raw = (
        json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    return sha256(raw).hexdigest() == ARCHIVED_SHA256


def schedule():
    """One endpoint per pass and policy. Warm it, then alternate four phases."""
    rng = random.Random(739)
    for number in range(3):
        order = list(range(256))
        rng.shuffle(order)
        for role in ROLES[number:] + ROLES[:number]:
            jobs = [
                {
                    "role": role,
                    "clients": 8,
                    "pass": -1,
                    "phase": -1,
                    "slices": [[i] for i in range(8)],
                }
            ]
            for phase in range(4):
                clients = 8 if (phase + number) % 2 else 1
                chunk = order[64 * phase : 64 * (phase + 1)]
                jobs.append(
                    dict(
                        role=role,
                        clients=clients,
                        phase=phase,
                        slices=[chunk[i::clients] for i in range(clients)],
                        **{"pass": number},
                    )
                )
            yield jobs


def summarize(doc, single, burst, *, deadline_ms=500):
    check(
        _recorded(doc) and doc["matched"] is True,
        "Replay source or answer mismatch",
    )
    check(
        doc["workload"] == TRACE
        and doc["window_ms"] == 5
        and doc["seed"] == 739
        and doc["peak_limit"] == 1024 * 2**20
        and doc["min_quality"] == 0.75
        and doc["deadline_ms"] == 500
        and 0 < deadline_ms <= 86_400_000,
        "Changed protocol",
    )
    check(
        doc["sizes"] == [1] * 256
        and doc["caps"] == [6] * 256
        and len(doc["positive"]) == 256
        and all(type(v) is bool for v in doc["positive"])
        and sum(doc["positive"]) == 128,
        "Wrong review split",
    )
    check(
        single == {**burst, "release": doc["releases"]["single"]}
        and burst["release"] == doc["releases"]["burst"] != single["release"],
        "Independent model loads differ",
    )
    validate_labels({**doc, "release": single["release"]}, single)
    plans = {role: Plan.read(doc["plans"][role]) for role in ROLES[:2]}
    check(
        plans["single"] == Plan()
        and plans["burst"].batch == 4
        and plans["burst"].cache == "fresh"
        and plans["burst"].engine == "compiled"
        and plans["burst"].kernels,
        "Expected the retained reference and the four-review plan",
    )
    timed = defaultdict(list)
    needed = set()
    for job, trial in zip(
        (j for session in schedule() for j in session), doc["trials"], strict=True
    ):
        role = job["role"]
        check(role == trial["role"] and job["phase"] == trial["phase"], "Wrong policy or phase")
        plan = plans["single" if role == "single" else "burst"]
        # The general HTTP verifier checks closed-loop order, queue and client
        # timers, memory, batch size and coverage of every request in the phase.
        kind = "selected" if any(g["kernels"] for g in trial["groups"]) else "plain"
        _verify_trial(doc, {**job, "role": kind}, {**trial, "role": kind}, plan, set())
        lookup = {r["id"]: r for r in trial["rows"]}
        for g in trial["groups"]:
            ids = tuple(g["ids"])
            route = role
            if role == "varying":
                check(len(ids) in (1, 4), "Partial group on changing route")
                route = "single" if len(ids) == 1 else "burst"
            check(
                g["route"] == route and bool(g["kernels"]) == bool(plans[route].kernels),
                "Unexpected runner or kernel dispatch",
            )
            check(
                all(lookup[i]["route"] == route for i in ids),
                "HTTP response has the wrong release",
            )
            needed.add((route, ids))
        if job["pass"] >= 0:
            timed[role].append(trial)
    count = len(needed)
    for q in doc["audits"]:
        group = (q["role"], tuple(q["ids"]))
        check(group in needed, "Duplicate or unrelated score group")
        needed.remove(group)
        n = sum(doc["tokens"][i] for i in group[1])
        metric = "log_probabilities" if group[0] == "single" else "raw_logits"
        check(
            q["different_frames"] == 0
            and q["metric"] == metric
            and q["frames"] == n
            and q["values"] == 151936 * n,
            "Score comparison failed",
        )
    check(not needed, "Missing score comparison")
    check(
        {g["route"] for t in timed["varying"] for g in t["groups"]} == {"single", "burst"},
        "Both routes must be exercised",
    )
    results = {}
    for key, clients in (("all", None), ("1", 1), ("8", 8)):
        results[key] = {}
        for role in ROLES:
            trials = [t for t in timed[role] if not clients or clients == t["clients"]]
            stats = _stats(trials, doc["passed"], deadline_ms)
            stats["passes_ns"] = [
                _stats([t for t in trials if t["pass"] == i], doc["passed"], deadline_ms)[
                    "wall_ns"
                ]
                for i in range(3)
            ]
            results[key][role] = stats
    all_runs = results["all"]
    changing = all_runs["varying"]
    controls = {
        role: {
            "time_saved": 1 - changing["wall_ns"] / all_runs[role]["wall_ns"],
            "p95_difference_ms": changing["p95_ms"] - all_runs[role]["p95_ms"],
        }
        for role in ROLES[:2]
    }
    winner = all(
        v["time_saved"] >= 0.03 and v["p95_difference_ms"] <= 0 for v in controls.values()
    )
    labels = {
        name: sum(
            hit for hit, y in zip(doc["passed"], doc["positive"], strict=True) if y == flag
        )
        for name, flag in (("negative", False), ("positive", True))
    }
    return dict(
        passed=sum(doc["passed"]),
        by_class=labels,
        requests=sum(s["requests"] for s in all_runs.values()),
        deadline_ms=deadline_ms,
        results=results,
        comparisons=controls,
        qualified=winner,
        groups_verified=count,
        values_checked=sum(q["values"] for q in doc["audits"]),
    )


def verify(directory, *, deadline_ms=500):
    """Check process coverage, the independent forward pass and every timing."""

    def load(name):
        return parse_json((directory / f"{name}.json").read_bytes())

    doc = load("requests")
    stats = load("process")
    check(
        stats["record"] == sha256((directory / "requests.json").read_bytes()).hexdigest()
        and stats["stop"] == "exit"
        and stats["code"] == 0
        and 0 < stats["peak_observed"] <= stats["threshold"] == 2400 * 2**20
        and stats["samples"]
        and max(r[1] for r in stats["samples"]) <= stats["peak_observed"],
        "Footprint monitor failed",
    )
    result = summarize(doc, load("single"), load("burst"), deadline_ms=deadline_ms)
    proof = load("labels")
    for file in ("independent_reviews.py", "varying_labels.py"):
        check(
            sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()
            == proof["sources"][file],
            "Independent checker changed",
        )
    check(
        proof["workload"] == TRACE
        and proof["prompts"] == 256
        and proof["correct"] == result["passed"]
        and proof["tokens"] == sum(doc["tokens"]),
        "Independent totals differ",
    )
    for key, field in (
        ("passed", "correct"),
        ("positive", "positive"),
        ("tokens", "token_counts"),
    ):
        check(
            sha256(bytes(doc[key])).hexdigest() == proof[field + "_sha256"],
            "Label or length mismatch",
        )
    for label, total in result["by_class"].items():
        row = proof["confusion"][label]
        check(row[label] == total and sum(row.values()) == 128, "Class counts differ")
    return dict(result, process_peak_mib=stats["peak_observed"] / 2**20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--deadline-ms", type=float, default=500)
    opts = p.parse_args()
    try:
        print(
            json.dumps(
                verify(opts.directory, deadline_ms=opts.deadline_ms), indent=2, allow_nan=False
            )
        )
    except (ValueError, TypeError, KeyError, IndexError, OSError) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
