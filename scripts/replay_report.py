"""Make a private, self-contained report for a local release and fresh replay logs.

Provide a passing, score-checked serial comparison and optional controls,
independent framework checks or HTTP measurements from the same input file.
Only reads the release and supplied logs. No GPU access or model load.
"""

import argparse
from pathlib import Path

from kernellab import LabError
from kernellab.registry import Registry
from kernellab.report import public_summary
from scripts.inference_results import collect_replays, render_library


def build_report(state, paths):
    registry = Registry(state)
    release = registry.active()
    summary = public_summary(registry)
    if release["id"] != summary["id"]:
        raise LabError("Release changed during export")
    if release["control"] is None:
        raise LabError("The reference was retained. Use kernellab report for its checks.")
    study = collect_replays(summary, paths, release["identity"]["workload"])
    if not study["replays"]:
        reasons = ", ".join(study["excluded"])
        raise LabError("No eligible serial comparison. " + reasons)
    study.update(key="local", label=summary["model"])
    summary["study"] = study
    html = render_library([summary])
    if registry.active()["id"] != release["id"]:
        raise LabError("Release changed during export")
    return html


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", nargs="+", type=Path, help="Trusted replay JSON files")
    cli.add_argument("--state", type=Path, default=Path(".kernellab"))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        page = build_report(args.state, args.records)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(page)
    except FileExistsError:
        cli.error("Choose a new output file")
    except (LabError, ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        cli.error(f"Cannot export these replays · {exc}")
    print(args.output)


if __name__ == "__main__":
    main()
