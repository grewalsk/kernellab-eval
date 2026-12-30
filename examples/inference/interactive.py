"""Ask for a local checkpoint and traffic sample, then run the standard launcher."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shlex
import sys

from kernellab import LabError, identity
from kernellab.spec import Workload
import kernellab_start

HERE = Path(__file__).resolve().parent


def choose_path(label, default, *, model=False):
    while True:
        hint = f" [{default}]" if default else ""
        raw = input(f"{label}{hint}\n> ").strip()
        if not raw and default:
            raw = str(default)
        if not raw:
            print("Enter a path to continue, or press Ctrl-C to exit.")
            continue
        try:
            # A paste supplies a literal path. Terminal can quote or escape a drag.
            path = Path(raw).expanduser()
            if not path.exists():
                words = shlex.split(raw)
                if len(words) != 1:
                    raise ValueError("Choose one path")
                path = Path(words[0]).expanduser()
            path = path.absolute()  # Keep symlinks so checkpoint swaps remain visible.
            if model:
                if not path.is_dir() or not (path / "config.json").is_file():
                    raise ValueError("Choose a model directory containing config.json")
                if not any(path.glob("model*.safetensors")) or not any(
                    path.glob("tokenizer.*")
                ):
                    raise ValueError("The folder needs safetensors weights and a tokenizer")
            elif not (path.is_file() or path.is_dir()):
                raise ValueError("Choose a JSONL file or a paired workload directory")
            return path
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Check the path. {exc}")


def ask(label, default, valid):
    while True:
        choice = input(f"{label} [{default}]\n> ").strip().casefold() or default
        if valid(choice):
            return choice
        print("Choose one of the displayed options.")


def percentage(text):
    try:
        number = float(text)
        return math.isfinite(number) and 0 <= number <= 100
    except ValueError:
        return False


def select(options):
    gpu = identity.device(options.gpu)
    metal = gpu["backend"] == "metal"
    default = options.default_model.expanduser()
    print(f"\nKernelLab  /  {gpu['name']}  /  {'Metal' if metal else 'CUDA'}\n")
    print(
        "Paste a path or drag one item into this window. Return accepts the displayed default."
    )
    print("Only use trusted local model files. This command does not download weights.\n")
    model = choose_path("Model folder", default if default.is_dir() else None, model=True)
    workload = choose_path("Request file or folder", HERE / "questions.jsonl")
    paired = workload.is_dir()
    if paired and not metal:
        raise LabError("Use a single JSONL workload on NVIDIA")
    paths = [workload / f"{key}.jsonl" for key in ("single", "burst")] if paired else [workload]
    if not all(path.is_file() for path in paths):
        raise LabError("A paired workload directory needs single.jsonl and burst.jsonl")
    samples = [Workload.parse(path.read_bytes()) for path in paths]
    calls = [row for data in samples for row in data.calls]
    total = sum(len(row.prompts) for row in calls)
    labeled = sum(check is not None for row in calls for check in row.checks)
    print(f"\n{len(calls)} calls  ·  {total} prompts  ·  {labeled} answer checks")
    allowed = ["checkpoint", "fp16"]
    precision = "fp16"
    if metal:
        allowed.append("q4")
        precision = "q4" if model.name == "Qwen2.5-0.5B-Instruct" else "checkpoint"
    precision = ask("Precision (" + ", ".join(allowed) + ")", precision, allowed.__contains__)
    extra = []
    style = "pair" if paired else "calls"
    if metal and not paired:
        data = samples[0]
        maximum = min(
            32,
            *(
                sum(len(c.prompts) for c in split)
                for split in (data.tune, data.verify, data.audit)
                if split
            ),
        )
        print("Keep the calls as written, or simulate independent clients sharing the server.")

        def arrival(value):
            if value == "file":
                return True
            value = value.replace("–", "-")
            high = value.removeprefix("1-")
            low = 2 if value.startswith("1-") else 1
            return (
                high.isascii()
                and high.isdecimal()
                and len(high) <= 2
                and low <= int(high) <= maximum
            )

        if maximum > 1:
            print(f"Enter a range such as 1-{maximum} to tune for both quiet and busy periods.")
        mode = ask(f"Arrivals (file or a client count from 1 to {maximum})", "file", arrival)
        if mode != "file":
            mode = mode.replace("–", "-")
            if mode.startswith("1-"):
                style = "varying"
                extra.extend(["--varying-clients", str(int(mode[2:]))])
                print(f"Two searches, for one caller and for {int(mode[2:])} callers.")
            else:
                style = "clients"
                extra.extend(["--clients", str(int(mode))])
    if labeled == total:
        # The examples use the published 75% task threshold. A new trace keeps
        # the normal requirement that every supplied answer check must pass.
        sample_floor = (
            "75" if workload in (HERE / "questions.jsonl", HERE / "checked.jsonl") else "100"
        )
        minimum = ask("Minimum percent correct per split (0 to 100)", sample_floor, percentage)
        extra.extend(["--min-quality", str(float(minimum) / 100)])
    elif labeled:
        print("This sample has partial labels. All supplied answer checks must pass.")
    else:
        print("No task labels. KernelLab will check answer and vocabulary agreement only.")
    # Changing traffic or weights at these paths retunes in place. Other input
    # paths and incompatible deployment modes get separate directories.
    slot = sha256(json.dumps([str(model), str(workload), style]).encode()).hexdigest()[:20]
    state = options.root.expanduser().absolute() / slot
    if options.no_open:
        extra.append("--no-open")
    if options.shadow:
        extra.append("--shadow")
    print(f"\nSaved state  {state}")
    print("Keep this window open while serving. Ctrl-C stops the server.\n", flush=True)
    return [
        "--model",
        str(model),
        "--workload",
        str(workload),
        "--gpu",
        options.gpu,
        "--precision",
        precision,
        "--state",
        str(state),
        *extra,
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="auto", help="Use auto, metal or a specific CUDA device")
    p.add_argument("--default-model", type=Path, default=Path("assets/Qwen2.5-0.5B-Instruct"))
    p.add_argument(
        "--root", type=Path, default=Path("local/launches"), help="Parent of saved states"
    )
    p.add_argument("--no-open", action="store_true")
    p.add_argument("--shadow", action="store_true")
    options = p.parse_args(argv)
    try:
        return kernellab_start.main(select(options))
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")
        return 130
    except (LabError, OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f"KernelLab · {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
