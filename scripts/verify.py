"""Compare the package against the independent saved studies, without model downloads."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from kernellab_eval import evaluate_release
from kernellab_eval.benchmark import batch_benchmark, checkpoint_benchmark
from scripts.explorer import DEST, render

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROMPTS = ROOT / "studies" / "prompts"


def load(path: Path):
    return json.loads(path.read_bytes())


def digest(data) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def check(actual, expected, description: str) -> None:
    if actual != expected:
        raise ValueError(
            f"Mismatch in {description}: {str(actual)[:100]} != {str(expected)[:100]}"
        )


def verify_batches() -> None:
    study = load(RESULTS / "batch-decisions.json")
    expected = load(RESULTS / "batches.json")
    for drop in (2, 1, 0):
        trial = batch_benchmark(drop, detail=True)
        for name, policy in trial["policies"].items():
            correct = sum(
                seed[str(drop)]["policies"][name]["used"] for seed in expected.values()
            )
            check(policy["used"], correct, f"batch total for {name}")
        for seed, by_drop in study.items():
            logs = [r for r in trial["receipts"] if r["seed"] == seed]
            reference = by_drop[str(drop)]
            for row, i in zip(logs, range(len(reference["exhaustive"])), strict=True):
                truth = reference["exhaustive"][i]
                check(row["failures"], truth["failures"], "failed subjects")
                for key, result in row["routes"].items():
                    ref = reference[key][i]
                    for field, observed in [
                        ("source", row["baseline"]),
                        ("test", row["candidate"]),
                        ("approval", result["approved"]),
                    ]:
                        check(observed, ref[field], f"batch {key} {field}")
                    check(result["ran"], sum(ref["counts"].values()), "candidate work")
                    fail = result["reason"]
                    if fail:
                        check(fail["task"], ref["reason"]["task"], "first failure")
                        check(fail["required"], ref["reason"]["minimum"], "required score")
                        check(
                            fail["best_possible"],
                            ref["reason"]["highest_possible"],
                            "upper bound",
                        )
    print(
        "OK  Batch replay, 60 decisions at each of three thresholds and five orders", flush=True
    )


def verify_checkpoints() -> None:
    study = load(RESULTS / "checkpoints.json")
    for label, drop in [("primary", 2), ("one", 1), ("zero", 0), ("without_boolq", 2)]:
        ref = study[label]
        run = checkpoint_benchmark(drop, include_boolq=label != "without_boolq", detail=True)
        for name in ("runs", "decisions", "approved", "rejected", "full"):
            check(run[name], ref[name], f"{label} {name}")
        check(run["starting_orders"], ref["orders"], f"{label} orders")
        for name, policy in run["policies"].items():
            check(policy["used"], ref["policies"][name]["used"], f"{label} work {name}")
        summaries = []
        for tr in run["trajectories"]:
            outcomes = [
                (int(d["baseline"]), int(d["candidate"]), d["failures"]) for d in tr["receipts"]
            ]
            summaries.append(
                dict(
                    data=tr["data"],
                    params=tr["params"],
                    seed=tr["seed"],
                    full=tr["full"],
                    trials=tr["decisions"],
                    approvals=tr["approved"],
                    signature=digest(outcomes),
                    policies=tr["used"],
                )
            )
        if label == "primary":
            check(summaries, load(RESULTS / "trajectories.json"), "trajectory records")
        check(digest(summaries), ref["outcomes_digest"], f"{label} trajectory hash")
        print(
            f"OK  {label}, {run['decisions']:,} decisions across {run['runs']:,} runs",
            flush=True,
        )
        del run

    windows = load(RESULTS / "windows.json")["per_character"]["results"]["all"]
    for key in ["late", "pair"]:
        result = checkpoint_benchmark(window=key)
        for field in ("approved", "decisions", "full"):
            check(result[field], windows[key][field], f"{key} {field}")
        for name, expected in windows[key]["used"].items():
            check(result["policies"][name]["used"], expected, f"{key} {name} work")
        print(f"OK  Fresh baseline in {key} window", flush=True)


def verify_prompts() -> None:
    for directory, script in [("integrated", "summary.py"), ("prompt_ci", "report.py")]:
        path = PROMPTS / directory
        data = json.loads(subprocess.check_output([sys.executable, "-B", str(path / script)]))
        check(data, load(path / "numbers.json"), f"{directory} raw log summary")

    repeat = PROMPTS / "replication"
    checked = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(PROMPTS / "prompt_ci/report.py"),
                str(repeat / "raw"),
                str(repeat / "oracle.json"),
            ]
        )
    )
    check(checked, load(repeat / "numbers.json"), "repeat prompt summary")
    check(checked["facts"], data["facts"], "repeat route and score agreement")
    items = 0
    for process in range(3):
        path = Path("raw") / f"p{process}.jsonl"
        first, again = [
            [json.loads(line) for line in (directory / path).read_text().splitlines()][1:-1]
            for directory in (PROMPTS / "prompt_ci", repeat)
        ]
        for original, rerun in zip(first, again, strict=True):
            for key in ("variant", "route", "result"):
                check(original[key], rerun[key], f"prompt repeat {key}")
            for (task, a), (other, b) in zip(original["visits"], rerun["visits"], strict=True):
                check(task, other, "repeat task order")
                a.pop("elapsed_ns")
                b.pop("elapsed_ns")
                check(a, b, f"generated outputs for {task}")
                items += len(a["ids"])
    check(items, checked["verified_items"], "repeated item count")

    # The historical scripts use their recorded revision of evaluate_release.
    # Replay each live early exit once more using the current implementation.
    summary = load(PROMPTS / "prompt_ci/numbers.json")
    for variant, facts in summary["facts"].items():
        scores = facts["full_scores"]
        for key in ("alphabetical", "cheapest"):
            order = sorted(scores) if key == "alphabetical" else summary["cheapest"]
            route = facts["routes"][key]
            decision = evaluate_release(
                summary["previous"],
                lambda task, start, stop: scores[task][0],
                order=order,
                width=16,
                drop_points=2,
            )
            check(decision["approved"], facts["approved"], variant)
            check(decision["ran"], route["asked"], variant)
            failed = decision["reason"]
            check(failed and failed["task"], route["first_failure"], variant)
    print(
        f"OK  Two prompt runs, {summary['decisions']} decisions and {summary['verified_items']:,} scored items each",
        flush=True,
    )


if __name__ == "__main__":
    verify_prompts()
    verify_batches()
    verify_checkpoints()
    check(DEST.read_text(encoding="utf-8"), render(), "offline explorer")
    print("OK  Offline explorer matches the packaged scores")
