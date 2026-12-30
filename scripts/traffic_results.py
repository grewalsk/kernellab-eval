"""Verify and summarize the three-policy service comparison on CPU."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from kernellab.spec import Plan, parse_json
from scripts.client_results import _stats, _verify_trial, check, jobs, validate_labels


def sources():
    root = Path(__file__).resolve().parent
    paths = [
        root / file
        for file in (
            "client_results.py",
            "client_replay.py",
            "traffic_replay.py",
            "traffic_results.py",
        )
    ]
    paths.append(root.parent / "kernellab_traffic.py")
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}


def schedule(n, clients, seed):
    return [
        {**job, "role": "prior" if job["role"] == "no-kernels" else job["role"]}
        for job in jobs(n, clients, seed)
    ]


def summarize(doc, selected, prior, *, vocab=None, deadline_ms=None):
    check(
        doc["matched"] is True and doc["sources"] == sources(),
        "Check the source revision or output equivalence",
    )
    validate_labels(doc, selected)
    check(
        doc["prior"] != doc["release"] and prior["release"] == doc["prior"],
        "Invalid prior deployment",
    )
    check({**prior, "release": selected["release"]} == selected, "Independent checks differ")
    deadline_ms = doc["deadline_ms"] if deadline_ms is None else deadline_ms
    check(
        0 < deadline_ms <= 86_400_000
        and 0 < doc["deadline_ms"] <= 86_400_000
        and 0 <= doc["window_ms"] <= 1000,
        "Invalid deadline or window",
    )
    plans = {
        "serial": Plan(),
        "prior": Plan.read(doc["prior_plan"]),
        "selected": Plan.read(doc["plan"]),
    }
    check(plans["selected"].cache == "fresh", "Client deployment cannot share cached prefixes")
    check(
        len(doc["positive"]) == len(doc["passed"])
        and all(type(k) is bool for k in doc["positive"]),
        "Invalid label vector",
    )
    expected = schedule(len(doc["tokens"]), doc["clients"], doc["seed"])
    timed = defaultdict(list)
    needed = set()
    for job, trial in zip(expected, doc["trials"], strict=True):
        role = job["role"]
        plan = plans[role]
        check(role == trial["role"], "Wrong policy order")
        # Reuse all the socket, queue and dispatch timing checks. Either of
        # the two saved plans may or may not use generated kernels.
        kind = "serial" if role == "serial" else ("selected" if plan.kernels else "plain")
        local = set()
        _verify_trial(doc, {**job, "role": kind}, {**trial, "role": kind}, plan, local)
        needed.update((role, ids) for _, ids in local)
        if job["pass"] >= 0:
            timed[job["clients"], role].append(trial)
    count = len(needed)
    for row in doc["audits"]:
        role = row["role"]
        group = tuple(row["ids"])
        check((role, group) in needed, "Duplicate or unrelated dispatch")
        needed.remove((role, group))
        frames = sum(doc["tokens"][i] for i in group)
        if vocab is None:
            vocab = row["values"] // frames
        metric = "log_probabilities" if plans[role].engine == "stock" else "raw_logits"
        check(
            vocab > 0
            and row["metric"] == metric
            and row["frames"] == frames
            and row["values"] == frames * vocab
            and row["different_frames"] == 0,
            "Incomplete or unequal score replay",
        )
    check(not needed, "Missing dispatch group audits")
    summary = {}
    for (n, role), trials in timed.items():
        result = _stats(trials, doc["passed"], deadline_ms)
        result["passes"] = [_stats([t], doc["passed"], deadline_ms) for t in trials]
        summary.setdefault(str(n), {})[role] = result
    labels = {}
    for name, positive in (("negative", False), ("positive", True)):
        values = [
            hit
            for hit, pos in zip(doc["passed"], doc["positive"], strict=True)
            if pos == positive
        ]
        labels[name] = dict(n=len(values), passed=sum(values))
    return dict(deadline_ms=deadline_ms, groups_audited=count, labels=labels, results=summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("requests", type=Path)
    p.add_argument(
        "--selected",
        type=Path,
        required=True,
        help="Independent check of the client deployment",
    )
    p.add_argument(
        "--prior", type=Path, required=True, help="Independent check of the ordinary deployment"
    )
    p.add_argument("--deadline-ms", type=float)
    args = p.parse_args()
    try:
        docs = [
            parse_json(path.read_bytes()) for path in (args.requests, args.selected, args.prior)
        ]
        print(
            json.dumps(
                summarize(*docs, deadline_ms=args.deadline_ms), indent=2, allow_nan=False
            )
        )
    except (ValueError, TypeError, IndexError, KeyError, OSError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
