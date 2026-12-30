"""Optimize a model or reuse an existing release, then serve it on a local port."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import webbrowser

from kernellab import LabError
from kernellab.server import serve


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
    cli.add_argument("--state", type=Path, default=Path(".kernellab"))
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
    if args.single_state is not None:
        if args.single_state.expanduser().resolve() == args.state.expanduser().resolve():
            cli.error("Choose two different deployment directories")
        if not (args.single_state.expanduser() / "active.json").is_file():
            cli.error("The single-request deployment has no active release")
    if "--json" in tune:
        cli.error("For machine-readable output, use kernellab optimize --json")
    opened = False

    def log(message):
        nonlocal opened
        print(message, flush=True)
        url = re.match(r"^Serving (http://127\.0\.0\.1:[0-9]+) ", message)
        if url and not opened and not args.no_open:
            opened = True
            try:
                if webbrowser.open(url[1] + "/#try"):
                    return
            except (webbrowser.Error, OSError):
                pass
            print("Open the printed address in your browser.", flush=True)

    try:
        if tune:
            # Exit the tuning process before loading the selected plan. This releases
            # any memory held by the compiler or discarded runner configurations.
            command = [
                sys.executable,
                "-m",
                "kernellab",
                "optimize",
                *tune,
                "--state",
                str(args.state),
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
        if args.single_state is not None:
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
