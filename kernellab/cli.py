"""KernelLab command line."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .deployment import Runtime, deploy, ensure, rollback
from .registry import Registry
from .spec import LabError, Plan


def parser():
    cli = argparse.ArgumentParser(
        prog="kernellab", description="Profile, tune and serve local language models."
    )
    sub = cli.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        cmd = sub.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument("--state", default=".kernellab", help="Private deployment directory")
        return cmd

    tune = command("optimize", "Tune a model and activate a validated local release")
    tune.add_argument("--model", required=True, help="Local Hugging Face safetensors directory")
    tune.add_argument(
        "--gpu", default="auto", help="auto, metal, cuda:N or a matching device name"
    )
    tune.add_argument("--workload", required=True, help="Representative JSONL calls")
    tune.add_argument("--precision", choices=("checkpoint", "q4", "fp16"), default="checkpoint")
    tune.add_argument(
        "--equivalence",
        choices=("tokens", "scores"),
        default="scores",
        help="scores checks all vocabulary values as well as tokens and text (default)",
    )
    tune.add_argument("--rounds", type=int, default=2, help="Verification passes per call")
    tune.add_argument("--max-batch", type=int, default=8)
    tune.add_argument(
        "--verify-all",
        action="store_true",
        help="Benchmark every surviving candidate on the verification split",
    )
    tune.add_argument(
        "--min-gain", type=float, default=0.03, help="Minimum fractional time reduction"
    )
    tune.add_argument("--max-p95-ratio", type=float, default=1.05)
    tune.add_argument("--max-p95-ms", type=float)
    tune.add_argument("--max-peak-mib", type=float)
    tune.add_argument(
        "--max-first-token-ms", type=float, help="p95 time to the first token within a call"
    )
    tune.add_argument(
        "--include-compile",
        action="store_true",
        help="Also consider Transformers static-cache torch.compile on CUDA",
    )
    tune.add_argument(
        "--min-quality", type=float, help="Fraction of labeled prompts that must pass per split"
    )
    tune.add_argument("--seed", type=int, default=41)
    reuse = command("ensure", "Retune if the inputs or GPU changed")
    status = command("status", "Inspect the active release")
    undo = command("rollback", "Recheck and restore the previous release")
    run = command("run", "Generate answers using the active release")
    run.add_argument(
        "--prompt", action="append", required=True, help="Repeat to send one burst"
    )
    run.add_argument("--max-tokens", type=int, default=32)
    host = command("serve", "Run the local API and watch for model or hardware changes")
    host.add_argument("--port", type=int, default=8765)
    host.add_argument(
        "--batch-window-ms",
        type=float,
        help="Coalesce compatible single requests for up to this many milliseconds. Zero batches only queued work.",
    )
    host.add_argument(
        "--poll", type=float, default=5.0, help="Seconds between idle drift checks"
    )
    for live in (run, host):
        live.add_argument(
            "--shadow",
            action="store_true",
            help="Run a serial reference on every call and return its answer on any difference",
        )
    audit = command("check", "Replay the active plan on fresh calls without retuning")
    audit.add_argument("--workload", required=True)
    audit.add_argument("--rounds", type=int, default=2)
    audit.add_argument("--seed", type=int, default=73)
    audit.add_argument("--scores", action="store_true")
    audit.add_argument("--min-quality", type=float)
    audit.add_argument(
        "--against",
        choices=("serial", "batch", "no-kernels", "no-packing", "compile"),
        default="serial",
    )
    audit.add_argument("--output", type=Path)
    report = command("report", "Export an offline report for the active release")
    report.add_argument("--output", type=Path, default=Path("kernellab.html"))
    for c in (tune, reuse):
        c.add_argument("--force", action="store_true", help="Retune unchanged inputs")
    for c in (tune, reuse, undo, run, status):
        c.add_argument("--json", action="store_true", help="Machine-readable output")
    return cli


def summary(doc):
    device = doc["identity"]["device"]["name"]
    m = doc["metrics"]
    check = doc["confirmation"]
    quality = (
        f"{check['checks_passed']}/{check['checks_run']} checks passed"
        if check["checks_run"]
        else "no task labels"
    )
    print(f"Active release  {doc['id']}")
    print(f"Configuration   {Plan.read(doc['plan']).name} on {device}")
    print(
        f"Replay          {doc['relative_time']:.3f}× serial stock time · {m['prompts_per_second']:.2f} prompts/s"
    )
    print(f"Per call        p95 {m['p95_ms']:.1f} ms · peak {m['peak_mib']:.1f} MiB")
    print(
        f"Confirmation    {check['prompts']} prompts · {check['tokens']} identical tokens · {quality}"
    )
    if check["score_replays"]:
        count = sum(r["values"] for r in check["score_replays"])
        print(f"Score replay    {count:,} matching vocabulary values")
    if doc.get("audit"):
        check = doc["audit"]["confirmation"]
        print(
            f"Final audit     {check['prompts']} extra prompts · {check['tokens']} identical tokens · {doc['audit']['relative_time']:.3f}× serial stock time"
        )
        if check["checks_run"]:
            print(
                f"Audit quality   {check['checks_passed']}/{check['checks_run']} answer checks passed"
            )


def main(argv=None):
    args = vars(parser().parse_args(argv))
    action = args.pop("command")
    state = args.pop("state")
    as_json = args.pop("json", False)

    def log(message):
        print(message, file=sys.stderr, flush=True)

    try:
        if action == "optimize":
            doc = deploy(**args, state=state, log=log)
        elif action == "ensure":
            doc = ensure(state, log=log, **args)
        elif action == "rollback":
            doc = rollback(state)
        elif action == "status":
            doc = Registry(state).active()
        elif action == "run":
            with Runtime(state, log=log, shadow=args["shadow"]) as runtime:
                response = runtime.generate(args["prompt"], max_tokens=args["max_tokens"])
            if as_json:
                print(json.dumps(asdict(response), ensure_ascii=False))
            else:
                for answer in response.answers:
                    print(answer.text)
            return 0
        elif action == "check":
            from .check import check

            output = args.pop("output")
            if output and output.exists():
                raise LabError("Choose a new replay output path")
            result = check(**args, state=state)
            raw = json.dumps(result, indent=2, sort_keys=True)
            if output:
                with output.open("x", encoding="utf-8") as f:
                    f.write(raw + "\n")
                print(output)
                if result["accepted"]:
                    ratio = result["comparison"]["relative_time"]
                    print(f"Matched · {ratio:.3f}× control time")
                else:
                    if result.get("failure") == "score_mismatch":
                        differences = result["changed_score_frames"]
                        log(f"Changed score frames · {differences}")
                    log("Replay did not pass. See the recorded comparison.")
            else:
                print(raw)
            return 0 if result["accepted"] else 2
        elif action == "report":
            from .report import html

            output = args["output"]
            report_text = html(Registry(state))
            with output.open("x", encoding="utf-8") as f:
                f.write(report_text)
            print(output)
            return 0
        elif action == "serve":
            from .server import serve

            serve(state, log=log, **args)
            return 0
        if as_json:
            print(json.dumps(doc, sort_keys=True))
        else:
            summary(doc)
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, LabError, ImportError, RuntimeError, ValueError) as exc:
        log(f"KernelLab · {exc}")
        return 1
