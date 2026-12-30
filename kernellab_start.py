"""Optimize a model or reuse an existing release, then serve it on a local port."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import webbrowser

from kernellab import LabError
from kernellab.server import serve


def _folder_jobs(root, folder, options):
    """Validate both traces before starting either search. Keep raw requests in place."""
    from kernellab import identity
    from kernellab.cli import parser
    from kernellab.spec import Workload

    if (root / "active.json").exists():
        raise LabError("Choose a separate --state directory for the pair of deployments")
    jobs = []
    phases = {}
    for role in ("single", "burst"):
        path = folder / f"{role}.jsonl"
        if not path.is_file():
            raise LabError("A workload directory needs both single.jsonl and burst.jsonl")
        argv = [*options, "--workload", str(path)]
        settings = parser().parse_args(["optimize", *argv])
        if identity.is_cuda(settings.gpu):
            raise LabError("Workload folders currently require Apple silicon. Use --gpu metal.")
        if settings.equivalence != "scores" or settings.include_compile:
            raise LabError("Workload folders require Metal with score checks")
        workload = Workload.parse(
            path.read_bytes(), require_checks=settings.min_quality is not None
        )
        sizes = {len(c.prompts) for c in workload.calls}
        if role == "single" and sizes != {1}:
            raise LabError("Use one prompt per call in single.jsonl")
        if role == "burst" and (
            len(sizes) != 1 or min(sizes) <= 1 or max(sizes) > settings.max_batch
        ):
            raise LabError("Use one group size from 2 through --max-batch in burst.jsonl")
        for phase in ("tune", "verify", "audit"):
            for call in getattr(workload, phase):
                for prompt in call.prompts:
                    if phases.setdefault(prompt.strip(), phase) != phase:
                        raise LabError(
                            "Do not reuse a prompt across different selection splits"
                        )
        jobs.append((root / role, argv))
    if jobs[0][0].resolve() == jobs[1][0].resolve():
        raise LabError("Choose separate state paths for the two plans")
    return jobs


def _retarget(root, workload, options, log):
    """Rebind a trusted, copied deployment to this machine without relaxing gates."""
    from dataclasses import asdict

    from kernellab import Settings, identity
    from kernellab.registry import Registry

    if not (root / "active.json").is_file():
        raise LabError("Retarget a single saved deployment with an active release")
    cli = argparse.ArgumentParser(prog="kernellab-start --retarget", allow_abbrev=False)
    cli.add_argument("--model")
    cli.add_argument("--gpu", default="auto")
    args = cli.parse_args(options)
    prior = Registry(root).active()
    saved = asdict(Settings(**prior["settings"]))
    if args.model is not None:
        saved["model"] = args.model
    if workload is not None:
        saved["workload"] = str(workload)
    saved["gpu"] = args.gpu
    if saved["include_compile"] and not identity.is_cuda(args.gpu):
        log("Skipping the CUDA-only compiler candidate on Apple silicon")
        saved["include_compile"] = False
    if saved["precision"] == "q4" and identity.is_cuda(args.gpu):
        raise LabError("The NVIDIA backend cannot retain Q4. Start a new FP16 search.")
    log(f"Checking the saved policy from {prior['identity']['device']['name']}")
    flags = []
    for name, setting in saved.items():
        key = "--" + name.replace("_", "-")
        if setting is True:
            flags.append(key)
        elif setting is not False and setting is not None:
            flags.extend([key, str(setting)])
    return flags


def _queue_note(plan):
    if plan["cache"] != "fresh":
        return (
            "This plan reuses prompt prefixes inside one request. "
            "Independent HTTP requests stay separate even with a batching window."
        )
    if plan["batch"] == 1:
        return "The active plan processes one prompt at a time. The batching window is idle."
    return None


def main(argv=None):
    cli = argparse.ArgumentParser(
        prog="kernellab-start",
        description=__doc__,
        allow_abbrev=False,
        epilog=(
            "For a new release, add --model PATH --gpu auto --workload TRACE.jsonl. "
            "Tuning options are passed to kernellab optimize. "
            "See kernellab optimize --help for precision, quality and latency limits. "
            "Omit tuning options to open the current release."
        ),
    )
    cli.add_argument(
        "--retarget",
        action="store_true",
        help="Reuse one saved policy on this machine. Optionally supply --model, --workload and --gpu.",
    )
    cli.add_argument(
        "--clients",
        type=int,
        help="Select for 1–32 concurrent single-prompt clients on Apple silicon",
    )
    cli.add_argument(
        "--varying-clients",
        type=int,
        metavar="N",
        help="Select at 1 and N callers (2–32) and switch as the queue fills on Apple silicon",
    )
    cli.add_argument("--state", type=Path, default=Path(".kernellab"))
    cli.add_argument(
        "--workload",
        type=Path,
        metavar="PATH",
        help="JSONL calls or a Metal workload directory with single.jsonl and burst.jsonl",
    )
    cli.add_argument(
        "--single-state",
        type=Path,
        help="Optional Metal batch-one deployment to pair with a saved burst plan",
    )
    cli.add_argument("--port", type=int, default=0, help="Loopback port, or 0 for a free port")
    cli.add_argument("--batch-window-ms", type=float)
    cli.add_argument("--shadow", action="store_true")
    cli.add_argument("--no-open", action="store_true", help="Print the URL only")
    args, tune = cli.parse_known_args(argv)
    if not 0 <= args.port <= 65535:
        cli.error("Choose a local port between 0 and 65535")
    if args.batch_window_ms is not None and not 0 <= args.batch_window_ms <= 1000:
        cli.error("Use a batch window between 0 and 1000 ms")
    folder = args.workload.expanduser() if args.workload is not None else None
    paired = folder is not None and folder.is_dir()
    if args.retarget and (paired or args.single_state is not None):
        cli.error("Retarget one saved release at a time using a JSONL file")
    if paired and args.single_state is not None:
        cli.error("A workload directory chooses both deployments. Omit --single-state.")
    root = args.state.expanduser()
    varying = args.varying_clients is not None
    roots = (root / "single/traffic", root / "burst/traffic")
    found = [(path / "active.json").is_file() for path in roots]
    use_pair = varying or any(found)
    if use_pair:
        if args.clients is not None or args.retarget or paired or args.single_state is not None:
            cli.error(
                "Use --varying-clients with a single JSONL workload and a dedicated state"
            )
        if any(
            (path / "active.json").exists()
            for path in (root, root / "traffic", root / "single", root / "burst")
        ):
            cli.error("Choose a separate state for varying clients")
        if roots[0].resolve() == roots[1].resolve():
            cli.error("Choose separate state paths for the two client loads")
        if varying:
            if not 2 <= args.varying_clients <= 32 or folder is None:
                cli.error("Choose 2 to 32 clients and specify --model and --workload")
            if args.batch_window_ms is None:
                args.batch_window_ms = 5.0
        elif not all(found) or folder is not None or tune:
            cli.error(
                "Repeat --varying-clients N with the model and workload to update this pair"
            )
    client_mode = args.clients is not None
    saved_clients = (root / "traffic" / "active.json").is_file()
    if (
        saved_clients
        and not client_mode
        and (args.retarget or folder is not None or tune or args.single_state is not None)
    ):
        cli.error("Use --clients to update this client deployment")
    if client_mode or saved_clients:
        if args.retarget or paired or args.single_state is not None:
            cli.error("Use a single JSONL trace and a dedicated --state for client tuning")
        if (root / "active.json").is_file() or any(
            (root / role / "active.json").is_file() for role in ("single", "burst")
        ):
            cli.error("Choose a separate --state for client tuning")
        if client_mode and (not 1 <= args.clients <= 32 or folder is None):
            cli.error("Choose 1 to 32 clients and supply --model and --workload on this search")
        args.state = root / "traffic"
        if client_mode and args.batch_window_ms is None:
            args.batch_window_ms = 5.0
    if (
        folder is None
        and not (client_mode or saved_clients or use_pair)
        and not args.retarget
        and not tune
        and args.single_state is None
        and not (root / "active.json").is_file()
    ):
        if all((root / role / "active.json").is_file() for role in ("single", "burst")):
            args.state, args.single_state = root / "burst", root / "single"
    if args.single_state is not None:
        if args.single_state.expanduser().resolve() == args.state.expanduser().resolve():
            cli.error("Choose two different deployment directories")
        if not (args.single_state.expanduser() / "active.json").is_file():
            cli.error("The single-request deployment has no active release")
    if "--json" in tune:
        cli.error("For machine-readable output, use kernellab optimize --json")
    opened = False
    announced = False

    def log(message):
        nonlocal opened, announced
        print(message, flush=True)
        url = re.match(r"^Serving (http://127\.0\.0\.1:[0-9]+) ", message)
        if url and not announced and args.batch_window_ms is not None:
            from kernellab.registry import Registry

            announced = True
            saved = Registry(args.state)
            if saved.pointer.is_file():
                note = _queue_note(saved.active()["plan"])
                if note:
                    print(note, flush=True)
        if url and not opened and not args.no_open:
            opened = True
            try:
                if webbrowser.open(url[1] + "/#try"):
                    return
            except (webbrowser.Error, OSError):
                pass
            print("Open the printed address in your browser.", flush=True)

    try:
        if args.retarget:
            jobs = [(root, _retarget(root, folder, tune, log))]
        elif paired:
            jobs = _folder_jobs(args.state.expanduser(), folder, tune)
            args.single_state, args.state = (state for state, _ in jobs)
        else:
            if folder is not None:
                tune.extend(["--workload", str(folder)])
            if varying:
                jobs = [(target, tune) for target in roots]
            else:
                jobs = [(args.state, tune)] if tune else []
        for target, options in jobs:
            if paired:
                log(f"Preparing {target.name} requests · {target}")
            # Exit the tuning process before loading the selected plan. This releases
            # any memory held by the compiler or discarded runner configurations.
            entry = ["kernellab", "optimize"]
            if client_mode or varying:
                count = args.clients
                if varying:
                    count = 1 if target == roots[0] else args.varying_clients
                    log(
                        "Preparing for one caller"
                        if count == 1
                        else f"Preparing for {count} concurrent callers"
                    )
                entry = [
                    "kernellab_traffic",
                    "--clients",
                    str(count),
                    "--batch-window-ms",
                    str(args.batch_window_ms),
                ]
            command = [
                sys.executable,
                "-m",
                *entry,
                *options,
                "--state",
                str(target),
            ]
            result = subprocess.run(command, check=False)
            if result.returncode:
                return result.returncode if result.returncode > 0 else 1
        opts = dict(
            port=args.port,
            shadow=args.shadow,
            batch_window_ms=args.batch_window_ms,
            log=log,
        )
        if use_pair:
            from kernellab_varying import serve_varying

            serve_varying(root, **opts)
        elif client_mode or saved_clients:
            from kernellab_traffic import serve_clients

            serve_clients(args.state, **opts)
        elif args.single_state is not None:
            from kernellab_profiles import serve_profiles

            serve_profiles(args.state, args.single_state, **opts)
        else:
            serve(args.state, **opts)
    except KeyboardInterrupt:
        return 0
    except (LabError, OSError, ImportError, RuntimeError, ValueError) as err:
        print(f"KernelLab · {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
