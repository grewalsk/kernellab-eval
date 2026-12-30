"""Command line for saved reports. The Python callback API handles live inference."""

import argparse
import json
import sys

from .benchmark import batch_benchmark, checkpoint_benchmark, demo
from .replay import audit_files, check_file


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="kernellab-eval",
        description="Check binary accuracy requirements against stored scores. Defaults to demo.",
    )
    commands = root.add_subparsers(dest="action")
    output = argparse.ArgumentParser(add_help=False)
    output.add_argument("--json", action="store_true", help="Print a machine-readable result")
    config = argparse.ArgumentParser(add_help=False, parents=[output])
    config.add_argument(
        "--drop",
        metavar="POINTS",
        type=int,
        default=2,
        help="Maximum loss per task, in whole percentage points from 0 to 100 (default 2)",
    )
    commands.add_parser("demo", parents=[output], help="Inspect one recorded rejection")
    check = commands.add_parser(
        "check",
        parents=[config],
        help="Compare a single pair of saved scores",
        description="Read exactly two complete reports. Exit 0 for approval, 1 for rejection and 2 for invalid input.",
    )
    check.add_argument(
        "file", help="JSON Lines file with the baseline first and the candidate second"
    )
    replay = commands.add_parser(
        "replay", parents=[config], help="Compare test orders on a chronological score history"
    )
    replay.add_argument("file", help="JSON Lines file of complete reports, oldest first")
    replay.add_argument("--profile", help="Separate prior reports used to order tests")
    replay.add_argument(
        "--first", metavar="TASK", help="Also try this task before the rest, then run by size"
    )
    replay.add_argument(
        "--detail", action="store_true", help="Include each decision and reason in JSON output"
    )
    bench = commands.add_parser(
        "benchmark", parents=[config], help="Replay the public AI2 checkpoint scores"
    )
    selection = bench.add_mutually_exclusive_group()
    selection.add_argument(
        "--window",
        choices=("full", "late", "pair"),
        default="full",
        help="Use all checkpoints, the last quarter, or just the final pair in each run.",
    )
    selection.add_argument(
        "--batches", action="store_true", help="Use two runs with 16-question batches"
    )
    return root


def describe_check(result: dict) -> str:
    status = "APPROVED" if result["approved"] else "REJECTED"
    lines = [
        f"{status}  {result['baseline']!r} -> {result['candidate']!r}  "
        f"(allowed drop: {result['drop_points']} pp per task)",
    ]
    fail = result["reason"]
    if fail is not None:
        left = fail["total"] - fail["seen"]
        lines.extend(
            [
                f"{fail['task']}  {fail['correct']:,} correct after {fail['seen']:,} of {fail['total']:,} questions",
                f"At most {fail['correct']:,} + {left:,} = {fail['best_possible']:,} correct. "
                f"Required: {fail['required']:,}.",
            ]
        )
    lines.append(
        f"Replay only. Would score {result['ran']:,} candidate questions and skip {result['skipped']:,}."
    )
    return "\n".join(lines)


def describe_replay(result: dict) -> str:
    lines = [
        f"{result['decisions']:,} decisions checked against full scores  |  "
        f"{result['approved']:,} approved  |  {result['rejected']:,} rejected",
        f"Allowed drop: {result['drop_points']} pp per task. Starting baselines counted in full.",
        "",
        f"{'Order':<17}{'Questions':>15}{'Skipped':>15}{'Share':>10}",
        f"{'full evaluation':<17}{result['full']:>15,}{0:>15,}{'0.00%':>10}",
    ]
    for key, row in result["policies"].items():
        lines.append(
            f"{key:<17}{row['used']:>15,}{row['skipped']:>15,}{row['skipped_pct']:>9.2f}%"
        )
    lines.append("\nReplay only. Counts refer to questions, with no model calls.")
    if result["excluded_profile_questions"]:
        lines.append(
            f"Separate history excluded: {result['excluded_profile_questions']:,} questions."
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    command = parser()
    args = sys.argv[1:] if argv is None else argv
    opts = command.parse_args(args or ["demo"])
    try:
        if opts.action == "replay":
            if opts.detail and not opts.json:
                command.error("--detail requires --json")
            result = audit_files(
                opts.file,
                first=opts.first,
                profile=opts.profile,
                drop_points=opts.drop,
                detail=opts.detail,
            )
        elif opts.action == "check":
            result = check_file(opts.file, opts.drop)
        elif opts.action == "benchmark":
            result = (
                batch_benchmark(opts.drop)
                if opts.batches
                else checkpoint_benchmark(opts.drop, opts.window)
            )
        else:
            result = demo()
    except (ValueError, OSError) as error:
        command.error(str(error))
    if opts.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    elif opts.action in ("check", "demo"):
        print(describe_check(result))
    else:
        print(describe_replay(result))
    return int(opts.action == "check" and not result["approved"])
