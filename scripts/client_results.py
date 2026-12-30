"""Verify a closed-loop replay and count correct answers by HTTP completion time."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import random

from kernellab.spec import Plan, parse_json

ROLES = ("serial", "no-kernels", "selected")


def check(value, why):
    if not value:
        raise ValueError(why)


def jobs(count, clients, seed):
    """Each arm occupies every timing position once at each concurrency."""
    check(count > 0 and clients and len(set(clients)) == len(clients), "Invalid client counts")
    rng = random.Random(seed)
    runs = []
    rotations = {}
    for n in clients:
        check(
            type(n) is int and 1 <= n <= 32 and count % n == 0,
            "Use 1 to 32 clients with equally sized slices",
        )
        rotations[n] = rng.sample(ROLES, len(ROLES))
        for role in rotations[n]:
            runs.append(
                {"clients": n, "pass": -1, "role": role, "slices": [[i] for i in range(n)]}
            )
    for r in range(len(ROLES)):
        order = list(range(count))
        rng.shuffle(order)
        for n in rng.sample(clients, len(clients)):
            roles = rotations[n]
            for role in roles[r:] + roles[:r]:
                runs.append(
                    {
                        "clients": n,
                        "pass": r,
                        "role": role,
                        "slices": [order[i::n] for i in range(n)],
                    }
                )
    return runs


def validate_labels(doc, direct):
    sizes, tokens, passed = doc["sizes"], doc["tokens"], doc["passed"]
    check(sizes and all(type(n) is int and 1 <= n <= 32 for n in sizes), "Invalid group sizes")
    n = sum(sizes)
    check(n == len(passed) == len(tokens) == len(doc["caps"]), "Incomplete request data")
    check(all(type(v) is bool for v in passed), "Invalid label vector")
    check(
        all(
            type(t) is int and type(c) is int and 1 <= t <= c <= 4096
            for t, c in zip(tokens, doc["caps"], strict=True)
        ),
        "Invalid generation length",
    )
    check(
        0 <= doc["min_quality"] <= 1 and sum(passed) / n >= doc["min_quality"],
        "Quality floor failed",
    )
    check(
        direct["matched"] is True
        and not direct["different"]
        and direct["reference"] == "mlx_lm.stream_generate"
        and direct["release"] == doc["release"]
        and direct["workload"] == doc["workload"]
        and direct["checks"] == direct["prompts"] == n
        and direct["tokens"] == sum(tokens)
        and direct["calls"] == len(sizes)
        and direct["reference_passed"] == direct["candidate_passed"] == sum(passed),
        "Independent labels or replies disagree",
    )


def _verify_trial(doc, job, trial, plan, needed):
    check(all(trial[k] == job[k] for k in ("role", "clients", "pass")), "Wrong trial order")
    rows = trial["rows"]
    expected = [i for ids in job["slices"] for i in ids]
    check([r["id"] for r in rows] == expected, "Incomplete or reordered requests")
    starts = {r["id"]: r for r in rows}
    check(min(r["start"] for r in rows) == 0, "Invalid start")
    for ids in job["slices"]:
        end = 0
        for i in ids:
            row = starts[i]
            check(
                row["start"] >= end and 0 <= row["queued"] < row["ns"], "Invalid client timing"
            )
            end = row["start"] + row["ns"]
    role = job["role"]
    width = 1 if role == "serial" or plan.cache != "fresh" else plan.batch
    groups = trial["groups"]
    check(sorted(i for g in groups for i in g["ids"]) == sorted(expected), "Missing dispatch")
    free_at = 0
    for g in groups:
        ids = tuple(g["ids"])
        check(1 <= len(ids) <= min(width, job["clients"]), "Impossible batch size")
        check(
            len({doc["caps"][i] for i in ids}) == 1, "Different generation limits in one batch"
        )
        check(
            g["ns"] > 0
            and 0 < g["peak"]
            and (doc["peak_limit"] is None or g["peak"] <= doc["peak_limit"]),
            "Timing or peak memory",
        )
        check(
            g["kernels"] >= 0 and (role == "selected" or g["kernels"] == 0), "Wrong kernel path"
        )
        events = [starts[i] for i in ids]
        check(all(r["width"] == len(ids) for r in events), "Wrong dispatch width")
        # One thread owns the GPU. All groups must fit in order, inside the
        # overlapping client intervals, after the observed queue delays.
        earliest = max(r["start"] + r["queued"] for r in events)
        latest = min(r["start"] + r["ns"] for r in events)
        free_at = max(free_at, earliest) + g["ns"]
        check(free_at <= latest, "Dispatch outside client timer")
        if role != "serial":
            needed.add((role, ids))
    if role == "selected" and job["pass"] >= 0:
        check(sum(g["kernels"] for g in groups) > 0, "No generated kernel ran")


def _stats(runs, passed, deadline_ms):
    span = sum(max(r["start"] + r["ns"] for r in trial["rows"]) for trial in runs)
    rows = [r for trial in runs for r in trial["rows"]]
    hits = [r for r in rows if passed[r["id"]]]
    ontime = sum(r["ns"] <= int(deadline_ms * 1e6) for r in hits)
    ns = sorted(r["ns"] for r in rows)
    return dict(
        wall_ns=span,
        requests=len(rows),
        correct=len(hits),
        on_time=ontime,
        correct_late=len(hits) - ontime,
        requests_per_s=len(rows) * 1e9 / span,
        correct_on_time_per_s=ontime * 1e9 / span,
        ms_per_correct_on_time=span / ontime / 1e6 if ontime else None,
        p95_ms=ns[ceil(len(ns) * 0.95) - 1] / 1e6,
        mean_ms=sum(ns) / len(ns) / 1e6,
        peak_mib=max(g["peak"] for trial in runs for g in trial["groups"]) / 2**20,
        dispatches=dict(
            sorted(Counter(len(g["ids"]) for t in runs for g in t["groups"]).items())
        ),
    )


def summarize(doc, direct, *, deadline_ms=None, vocab=None):
    validate_labels(doc, direct)
    check(doc["matched"] is True, "Response mismatch")
    source = Path(__file__).with_name("client_replay.py")
    check(sha256(source.read_bytes()).hexdigest() == doc["source"], "Client script differs")
    if deadline_ms is None:
        deadline_ms = doc["deadline_ms"]
    check(
        0 < deadline_ms <= 86_400_000
        and 0 < doc["deadline_ms"] <= 86_400_000
        and 0 <= doc["window_ms"] <= 1000,
        "Invalid deadline or window",
    )
    plan = Plan.read(doc["plan"])
    check(
        plan.batch >= 2
        and plan.engine == "compiled"
        and plan.kernels
        and plan.cache in ("fresh", "prefix", "block", "aligned"),
        "Unexpected inference plan",
    )
    schedule = jobs(len(doc["passed"]), doc["clients"], doc["seed"])
    needed = set()
    timed = defaultdict(list)
    for job, trial in zip(schedule, doc["trials"], strict=True):
        _verify_trial(doc, job, trial, plan, needed)
        if job["pass"] >= 0:
            timed[job["clients"], job["role"]].append(trial)
    count = len(needed)
    for audit in doc["audits"]:
        ids = tuple(audit["ids"])
        key = (audit["role"], ids)
        check(key in needed, "Duplicate or unrelated score replay")
        needed.remove(key)
        frames = sum(doc["tokens"][i] for i in ids)
        if vocab is None:
            vocab = audit["values"] // frames
        check(
            vocab > 0
            and audit["metric"] == "raw_logits"
            and audit["frames"] == frames
            and audit["values"] == frames * vocab
            and audit["different_frames"] == 0,
            "Score coverage or mismatch",
        )
    check(not needed, "Missing a score replay for a dispatched group")
    summary = {}
    for (n, role), runs in timed.items():
        stats = _stats(runs, doc["passed"], deadline_ms)
        stats["passes"] = [_stats([t], doc["passed"], deadline_ms) for t in runs]
        summary.setdefault(str(n), {})[role] = stats
    return dict(deadline_ms=deadline_ms, groups_audited=count, results=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--independent", type=Path, required=True)
    parser.add_argument("--deadline-ms", type=float)
    args = parser.parse_args()
    try:
        data = summarize(
            parse_json(args.record.read_bytes()),
            parse_json(args.independent.read_bytes()),
            deadline_ms=args.deadline_ms,
        )
        print(json.dumps(data, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
