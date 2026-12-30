"""Count passing answers that arrived before a complete-call deadline.

Use a locked, fully labeled, independently checked warm generation replay.
All elapsed time is charged, including calls with late and incorrect answers.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from kernellab.spec import LabError, Plan, Workload, parse_json
from scripts.summarize_inference import summarize


def label_counts(expected, failed):
    """Count distinct checks by expected class, with the exact check's whitespace rule."""
    failures = {tuple(item) for item in failed}
    total, missed = Counter(), Counter()
    for case, checks in expected.items():
        for index, label in enumerate(checks):
            name = label.strip()
            total[name] += 1
            if (case, index) in failures:
                missed[name] += 1
    if sum(missed.values()) != len(failed):
        raise ValueError("Invalid failed label indices")
    return [dict(label=k, correct=total[k] - missed[k], count=total[k]) for k in sorted(total)]


def samples(raw, docs, independent, *, by_label=False):
    """Compute timing counts. Include expected label names only on explicit request."""
    calls = Workload.parse(raw, require_checks=True).calls
    sizes = {c.index: len(c.prompts) for c in calls}
    data = from_sizes(sizes, sha256(raw).hexdigest(), docs, independent)
    if by_label:
        if any(q.kind != "exact" for c in calls for q in c.checks):
            raise ValueError("Per-label accuracy requires exact checks on every prompt")
        data["labels"] = label_counts(
            {c.index: [q.value for q in c.checks] for c in calls},
            docs[0]["reference"]["quality"]["failed_items"],
        )
    return data


def check_floor(data, floor):
    """A separate replay gate. Repeated timings do not add independent examples."""
    if not 0 <= floor <= 1 or not data.get("labels"):
        raise ValueError("Choose a label floor between zero and one on an exact-label trace")
    lowest = min(row["correct"] / row["count"] for row in data["labels"])
    return dict(min_required=floor, lowest_accuracy=lowest, accepted=lowest >= floor)


def from_sizes(sizes, workload, docs, independent):
    """The published examples can also use pinned hashes and known group sizes."""
    info = summarize(docs)
    if info["control"] != "serial" or docs[0]["equivalence"] != "scores":
        raise ValueError("Use a score-verified serial comparison")
    if Plan.read(docs[0]["control_plan"]) != Plan():
        raise ValueError("Use serial generation as the control")
    if info["workload"] != workload or independent["workload"] != workload:
        raise ValueError("Use the same workload for labels, timing and independent generation")
    if (
        not sizes
        or not all(type(n) is int and 1 <= n <= 32 for n in sizes.values())
        or sum(sizes.values()) != info["prompts"]
        or info["task_checks"] != info["prompts"]
    ):
        raise ValueError("Every prompt requires a task check")
    if (
        independent["release"] != info["release"]
        or independent["matched"] is not True
        or independent["different"]
        or independent["calls"] != len(sizes)
        or independent["tokens"] != info["tokens"]
        or independent["checks"] != info["prompts"]
        or independent["prompts"] != info["prompts"]
        or independent["reference_passed"] != info["task_passes"]
        or independent["candidate_passed"] != info["task_passes"]
    ):
        raise ValueError("Independent generation does not confirm the timed answers")
    missed = Counter()
    for case, index in docs[0]["reference"]["quality"]["failed_items"]:
        if case not in sizes or not 0 <= index < sizes[case]:
            raise ValueError("Invalid prompt index in failed labels")
        missed[case] += 1
    if {row["case"] for row in docs[0]["reference"]["rows"]} != sizes.keys():
        raise ValueError("The workload and timing case numbers differ")
    repeats = sum(d["rounds"] for d in docs)
    rows = []
    for doc in docs:
        for pair in doc["comparison"]["pairs"]:
            i = pair["case"]
            rows.append([pair["stock"]["ns"], pair["candidate"]["ns"], sizes[i] - missed[i]])
    return {
        "distinct": info["prompts"],
        "passed": info["task_passes"],
        "tokens": info["tokens"],
        "scores": info["score_values"],
        "repeats": repeats,
        "rows": rows,
    }


def evaluate(data, deadline_ms):
    if not math.isfinite(deadline_ms) or not 0 < deadline_ms <= 86_400_000:
        raise ValueError("Choose a positive finite deadline of at most one day")
    limit = int(deadline_ms * 1e6)
    result = {
        "deadline_ms": deadline_ms,
        "attempts": data["distinct"] * data["repeats"],
        "passes": data["passed"] * data["repeats"],
    }
    for i, role in enumerate(("stock", "candidate")):
        elapsed = sum(row[i] for row in data["rows"])
        useful = sum(row[2] for row in data["rows"] if row[i] <= limit)
        result[role] = {
            "passing_on_time": useful,
            "passing_late": result["passes"] - useful,
            "warm_ns": elapsed,
            "ms_per_passing_on_time": elapsed / 1e6 / useful if useful else None,
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replays", type=Path, nargs="+", help="Matching serial comparisons")
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--independent", type=Path, required=True, help="verify_generation record")
    p.add_argument("--deadline-ms", type=float, required=True)
    p.add_argument(
        "--by-label", action="store_true", help="Include expected exact labels and their counts"
    )
    p.add_argument(
        "--min-per-label", type=float, help="Exit 2 below this accuracy for any expected label"
    )
    args = p.parse_args()
    try:
        data = samples(
            args.workload.read_bytes(),
            [parse_json(f.read_bytes()) for f in args.replays],
            parse_json(args.independent.read_bytes()),
            by_label=args.by_label or args.min_per_label is not None,
        )
        result = evaluate(data, args.deadline_ms)
        if args.by_label:
            result["labels"] = data["labels"]
        if args.min_per_label is not None:
            result["label_check"] = check_floor(data, args.min_per_label)
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.min_per_label is not None and not result["label_check"]["accepted"]:
            raise SystemExit(2)
    except (
        LabError,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
