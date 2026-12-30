"""Standard-library check of all requested score-only observations and paired estimates."""

from collections import Counter
from pathlib import Path
import sys
import re
import random
import math
import json
from prepare_data import load, need, sha, pack
from variant import LOGITS, RESULT
from design import configuration, order


def check(raw, oracle):
    cfg = configuration()
    inputs = load("inputs.json")["test"]
    guard = load("lock.json")
    ref = json.loads(oracle.read_bytes())
    need(
        ref["mismatches"] == 0
        and ref["verified"]
        and ref["script_sha256"] == guard["files"]["reference.py"],
        "Oracle check",
    )
    arms = cfg["arms"]
    metas = []
    procs = []
    seen = {}
    need(
        len({r["id"] for r in inputs}) == len(inputs) == cfg["width"] * cfg["jobs"],
        "Manifest",
    )
    for p in range(cfg["processes"]):
        f = raw / f"p{p}.jsonl"
        need(sha(f.read_bytes()) == ref["files"][f.name], "Changed raw file")
        it = iter(json.loads(s) for s in f.read_text().splitlines())
        h = next(it)
        metas.append(h)
        need(
            h["kind"] == "meta"
            and h["index"] == p
            and h["frozen"] == sha(pack(guard))
            and all(h[k] == v for k, v in cfg.items()),
            "Wrong setup",
        )
        s = h["setup"]
        need(
            s["auto"] == s["full"] + s["extra"]
            and min(s[k] for k in ["full", "manual", "auto", "common", "extra"]) > 0,
            "Setup charges",
        )
        for a in arms[p:] + arms[:p]:
            w = next(it)
            need(w["kind"] == "warm" and w["arm"] == a and w["time"] > 0, "Warmup")
        entries = {}
        for idx, (bi, seq) in enumerate(order(cfg, p)):
            r = next(it)
            need(
                r["kind"] == "pair"
                and r["ix"] == idx
                and r["job"] == bi
                and r["order"] == seq
                and not r["errors"],
                "Job order, correctness",
            )
            panel = inputs[bi * cfg["width"] : (bi + 1) * cfg["width"]]
            need(r["ids"] == [v["id"] for v in panel], "Wrong prompts")
            need(
                all(
                    set(r[k]) == set(seq)
                    for k in ["times", "tokens", "pred", "scores", "texts"]
                ),
                "Missing arm",
            )
            need(len(r["cap1"]) == len(panel), "One-token check")
            for a in seq:
                need(type(r["times"][a]) is int and r["times"][a] > 0, "Clock")
                need(
                    all(
                        len(r[k][a]) == len(panel)
                        for k in ["tokens", "pred", "scores", "texts"]
                    ),
                    "Batch size",
                )
                need(
                    len({len(t) for t in r["tokens"][a]}) == 1, "Rectangular generation"
                )
                for j, row in enumerate(panel):
                    text = r["texts"][a][j].partition("</s>")[0]
                    pred = next((ch for ch in text if ch in "ABCD"), "[invalid]")
                    need(pred == r["pred"][a][j] == r["pred"]["full"][j], "Filter")
                    need((pred == row["target"]) is r["scores"][a][j], "Exact match")
                    y = r["tokens"][a][j]
                    need(
                        1 <= len(y) <= cfg["limit"]
                        and all(type(x) is int and 0 <= x < LOGITS for x in y),
                        "IDs",
                    )
                    if a == "full":
                        mark = pack([y, pred, text, r["cap1"][j]])
                        need(
                            seen.setdefault(row["id"], mark) == mark,
                            "Full generation changed",
                        )
                need(
                    len(r["tokens"][a][0]) <= len(r["tokens"]["full"][0]), "Added work"
                )
            entries[bi] = r
        need(
            next(it)["kind"] == "complete" and next(it, None) is None,
            "Process incomplete",
        )
        procs.append(entries)
    need(
        len(seen) == len(inputs)
        and len({h["pid"] for h in metas}) == cfg["processes"]
        and len({h["setup"]["table"] for h in metas}) == 1,
        "Coverage",
    )
    need(
        ref["totals"]["scored_requests"] == cfg["processes"] * len(inputs) * len(arms),
        "Missing references",
    )
    return cfg, inputs, metas, procs


def quantile(x, q):
    return sorted(x)[math.ceil(len(x) * q) - 1]


def saving(a, b):
    return 100 * (1 - b / a)


def ci(x, y, startx, starty, seed):
    rng = random.Random(seed)
    obs = []
    for _ in range(20000):
        idx = rng.choices(range(len(x)), k=len(x))
        obs.append(
            saving(startx + sum(x[k] for k in idx), starty + sum(y[k] for k in idx))
        )
    return [quantile(obs, 0.025), quantile(obs, 0.975)]


def report(raw, oracle):
    cfg, inputs, metas, procs = check(raw, oracle)
    keys = {r["id"]: r["target"] for r in inputs}
    naive = []
    altered = []
    subject = {}
    frag = Counter()
    prefixes = []
    for j in range(cfg["jobs"]):
        r = procs[0][j]
        for uid, base, tiny, txt in zip(
            r["ids"], r["pred"]["full"], r["cap1"], r["texts"]["full"], strict=True
        ):
            txt = txt.split("</s>", 1)[0]
            frag["label_" + base] += 1
            group = subject.setdefault(uid.split("/")[0], Counter())
            for freq in (group, frag):
                freq["n"] += 1
                freq["correct"] += int(base == keys[uid])
                freq["invalid"] += int(base == "[invalid]")
                freq["one_token_diff"] += int(base != tiny)
                freq["one_token_correct"] += int(tiny == keys[uid])
            if tiny != base:
                naive.append(uid)
            if (tiny == keys[uid]) != (base == keys[uid]):
                altered.append(uid)
            found = re.search("[ABCD]", txt)
            word = re.search(r"\b[ABCD]\b", txt)
            if found and (
                (found.start() > 0 and re.match(r"\w", txt[found.start() - 1]))
                or (found.end() < len(txt) and re.match(r"\w", txt[found.end()]))
            ):
                frag["inside_word"] += 1
            if (word[0] if word else "[invalid]") != base:
                frag["word_boundary_would_change"] += 1
            explicit = re.search(r"\bAnswer\s*:\s*([A-D])\b", txt)
            if explicit and explicit[1] != base:
                frag["answer_colon_conflict"] += 1
            if tiny != base and len(prefixes) < 5:
                prefixes.append(dict(id=uid, full=base, cap1=tiny))
    metrics = {}
    totals = {}
    setup = {}
    for a in cfg["arms"]:
        rows = [[p[i]["times"][a] for i in range(cfg["jobs"])] for p in procs]
        pooled = list(map(sum, zip(*rows, strict=True)))
        times = [v for rep in rows for v in rep]
        cost = [m["setup"][a] for m in metas]
        totals[a] = pooled
        setup[a] = sum(cost)
        calls = [
            [len(rep[j]["tokens"][a][0]) for j in range(cfg["jobs"])] for rep in procs
        ]
        need(all(rep == calls[0] for rep in calls), "Different stop times")
        metrics[a] = dict(
            warm_s=sum(times) / 1e9,
            with_setup_s=(sum(times) + sum(cost)) / 1e9,
            p50_job_s=quantile(times, 0.5) / 1e9,
            p95_job_s=quantile(times, 0.95) / 1e9,
            setup_s=[x / 1e9 for x in cost],
            mean_job_s=sum(times) / 1e9 / len(times),
            per_process_s=[
                (sum(rep) + extra) / 1e9 for rep, extra in zip(rows, cost, strict=True)
            ],
            generation_rounds=sum(calls[0]),
            job_rounds=calls[0],
        )
    comparisons = {}
    for j, (arm, challenger) in enumerate(
        [("full", "auto"), ("manual", "auto"), ("full", "manual")]
    ):
        x, y = metrics[arm], metrics[challenger]
        gain = saving(x["with_setup_s"], y["with_setup_s"])
        bounds = ci(
            totals[arm], totals[challenger], setup[arm], setup[challenger], 17211 + j
        )
        warm_ci = ci(totals[arm], totals[challenger], 0, 0, 17211 + j)
        per = [
            saving(a, b)
            for a, b in zip(x["per_process_s"], y["per_process_s"], strict=True)
        ]
        tail = -saving(x["p95_job_s"], y["p95_job_s"])
        comparisons[arm if challenger == "auto" else "native"] = dict(
            saved_pct=gain,
            warm_saved_pct=saving(x["warm_s"], y["warm_s"]),
            ci95_pct=bounds,
            warm_ci_pct=warm_ci,
            per_process_pct=per,
            p95_change_pct=tail,
            speedup=x["with_setup_s"] / y["with_setup_s"],
            passed=gain >= 10 and min(per) > 0 and bounds[0] > 0 and tail <= 5,
        )
    return dict(
        cfg=cfg,
        measurements=metrics,
        native_vs_full=comparisons.pop("native"),
        auto_vs=comparisons,
        one_token_changed_predictions=len(naive),
        one_token_changed_scores=len(altered),
        examples=prefixes,
        subjects=subject,
        aggregate=frag,
        common_setup_s=[m["setup"]["common"] / 1e9 for m in metas],
        bootstrap_draws=20000,
        oracle=True,
    )


if __name__ == "__main__":
    loc = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULT / "raw"
    verify = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULT / "oracle.json"
    print(json.dumps(report(loc, verify), indent=2, sort_keys=True, allow_nan=False))
