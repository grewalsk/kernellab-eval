"""Recompute all contrasts with paired subject resampling. No ML dependencies."""

import sys
import json
import math
import random
from pathlib import Path
from collections import Counter
from panel import R, need, read, sha, pack
from schedule import ARMS, REPEATS, check, order


def quant(xs, u):
    return sorted(xs)[math.ceil(len(xs) * u) - 1]


def gain(a, b):
    return 100 * (1 - b / a)


def estimate(raw, reference):
    spec = check()
    ref = read(reference)
    need(
        ref["verified"]
        and ref["mismatches"] == 0
        and ref["lock"] == spec
        and ref["script"] == sha((R / "validate.py").read_bytes()),
        "Audit",
    )
    panel = read(R / "panel.json")["test"]
    subjects = sorted(panel)
    seen = {}
    setups = []
    data = []
    procs = set()
    for p in range(REPEATS):
        f = raw / f"p{p}.jsonl"
        need(sha(f.read_bytes()) == ref["files"][f.name], "Log changed")
        rows = [json.loads(s) for s in f.read_text().splitlines()]
        head = rows[0]
        need(
            head["kind"] == "meta"
            and head["lock"] == spec
            and head["i"] == p
            and head["model"] == "Qwen2.5-0.5B-Instruct"
            and head["threads"] == 2
            and head["versions"]["lm-eval"] == "0.4.13",
            "Version or process",
        )
        need(
            head["table"] == ref["table"]["sha256"] and head["library_files"] > 0,
            "Wrong lookup or library",
        )
        procs.add(head["pid"])
        costs = head["setup_ns"]
        need(
            costs["full"] == costs["cap"] == 0
            and min(costs["native"], costs["auto"]) > 0
            and all(head["warm"][k] > 0 for k in ARMS),
            "Setup",
        )
        setups.append(costs)
        run = {}
        need(rows[-1]["kind"] == "end", "Incomplete")
        for r, (key, arms) in zip(rows[1:-1], order(p), strict=True):
            need(
                r["kind"] == "pair"
                and r["order"] == arms
                and r["key"] == key
                and set(r["data"]) == set(ARMS),
                "Order",
            )
            d = r["data"]
            full = d["full"]
            truth = {v["id"]: v["target"] for v in panel[key]}
            need(
                full["ids"] == list(truth)
                and sorted(full["model_order"]) == sorted(truth)
                and len(set(full["input_sha256"]))
                == len(set(full["prompt_sha256"]))
                == 16,
                "Wrong sample",
            )
            for a in ARMS:
                x = d[a]
                need(
                    type(x["elapsed_ns"]) is int
                    and x["elapsed_ns"] > 0
                    and all(
                        x[k] == full[k]
                        for k in ["ids", "prompt_sha256", "input_sha256", "model_order"]
                    ),
                    "Different prompts",
                )
                need(
                    len(x["tokens"]) == 16
                    and len(set(map(len, x["tokens"]))) == 1
                    and 1 <= len(x["tokens"][0]) <= len(full["tokens"][0]) <= 256,
                    "Dimensions",
                )
                need(
                    all(
                        type(t) is int and 0 <= t < 151936
                        for y in x["tokens"]
                        for t in y
                    ),
                    "Invalid token",
                )
                if a == "full":
                    for uid, y in zip(x["model_order"], x["tokens"], strict=True):
                        need(ref["full_hashes"][uid] == sha(pack(y)), "Full traces")
                if a == "cap":
                    need(
                        x["tokens"] == [b[:1] for b in full["tokens"]],
                        "Invalid one-token route",
                    )
                else:
                    need(
                        all(x[k] == full[k] for k in ["labels", "correct", "metric"]),
                        "Mismatch",
                    )
                labels = [
                    next(
                        (c for c in txt.split("</s>", 1)[0] if c in "ABCD"), "[invalid]"
                    )
                    for txt in x["texts"]
                ]
                bits = [
                    v == right for v, right in zip(labels, truth.values(), strict=True)
                ]
                need(
                    labels == x["labels"]
                    and bits == x["correct"]
                    and x["metric"] == sum(bits) / len(bits),
                    "Scoring",
                )
                current = pack({k: v for k, v in x.items() if k != "elapsed_ns"})
                need(
                    seen.setdefault((key, a), current) == current,
                    "Repeated prediction drift",
                )
            run[key] = d
        data.append(run)
    need(
        len(procs) == REPEATS
        and all(ref["totals"][k] == len(subjects) * 16 * REPEATS for k in ARMS),
        "Missing process",
    )
    labels = {
        a: [v for sub in subjects for v in data[0][sub][a]["labels"]] for a in ARMS
    }
    bits = {
        a: [v for sub in subjects for v in data[0][sub][a]["correct"]] for a in ARMS
    }

    def changed(z):
        return sum(a != b for a, b in zip(z["full"], z["cap"], strict=True))

    need(
        changed(labels) == ref["cap_changed"]
        and len(labels["full"]) == ref["unique"] == 96,
        "Cap or sample size",
    )
    metrics = {}
    table = {}
    setup = {}
    for a in ARMS:
        t = [[run[s][a]["elapsed_ns"] for s in subjects] for run in data]
        table[a] = list(map(sum, zip(*t, strict=True)))
        pooled = sum(t, [])
        setup[a] = sum(v[a] for v in setups)
        per = [sum(row) + v[a] for row, v in zip(t, setups, strict=True)]
        metrics[a] = dict(
            total_ns=sum(per),
            warm_s=sum(pooled) / 1e9,
            mean_pass_s=sum(per) / 1e9 / REPEATS,
            per_process_s=[v / 1e9 for v in per],
            p95_s=quant(pooled, 0.95) / 1e9,
            setup_s=[v[a] / 1e9 for v in setups],
            rounds=sum(len(data[0][s][a]["tokens"][0]) for s in subjects),
            correct=sum(bits[a]),
            labels=Counter(labels[a]),
        )
    comparisons = {}
    for j, (a, b) in enumerate(
        [
            ("auto", "full"),
            ("native", "full"),
            ("auto", "native"),
            ("cap", "full"),
            ("auto", "cap"),
        ]
    ):
        rng = random.Random(79211 + j)
        scores = []
        for _ in range(20000):
            index = rng.choices(range(len(subjects)), k=len(subjects))
            scores.append(
                gain(
                    setup[b] + sum(table[b][i] for i in index),
                    setup[a] + sum(table[a][i] for i in index),
                )
            )
        lo, hi = quant(scores, 0.025), quant(scores, 0.975)
        left, right = metrics[a], metrics[b]
        pct = gain(right["total_ns"], left["total_ns"])
        tail = -gain(right["p95_s"], left["p95_s"])
        repeat = [
            gain(x, y)
            for x, y in zip(right["per_process_s"], left["per_process_s"], strict=True)
        ]
        supported = "cap" not in (a, b)
        comparisons[a + "_vs_" + b] = dict(
            saved_pct=pct,
            ci95_pct=[lo, hi],
            p95_change_pct=tail,
            per_process_pct=repeat,
            empirical_only=not supported,
            passed=supported and pct >= 10 and lo > 0 and tail <= 5 and min(repeat) > 0,
        )
    return dict(
        model=head["model"],
        subjects=subjects,
        versions=head["versions"],
        unique=ref["unique"],
        repeats=REPEATS,
        verified=True,
        metrics=metrics,
        vs=comparisons,
        cap_changed_predictions=changed(labels),
        cap_changed_correctness=changed(bits),
        scorer_requests=sum(ref["totals"].values()),
    )


if __name__ == "__main__":
    args = list(map(Path, sys.argv[1:])) or [R / "raw", R / "oracle.json"]
    print(json.dumps(estimate(*args), sort_keys=True, indent=2, allow_nan=False))
