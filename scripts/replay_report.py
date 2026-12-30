"""Make a private, self-contained report for a local release and fresh replay logs.

Provide a passing, score-checked serial comparison and optional controls,
independent framework checks or HTTP measurements from the same input file.
Pass --control-state for logs from compare_releases. Only reads the releases and supplied logs. No GPU access or model load.
"""

import argparse
from pathlib import Path

from kernellab import LabError
from kernellab.registry import Registry
from kernellab.report import public_summary
from scripts.inference_results import collect_replays, load, render_library


def build_report(state, paths, control_state=None, *, workload=None, by_label=False):
    if by_label and workload is None:
        raise LabError("--by-label needs --workload and exact checks")
    paths = tuple(paths)
    registry = Registry(state)
    release = registry.active()
    summary = public_summary(registry)
    if release["id"] != summary["id"]:
        raise LabError("Release changed during export")
    if release["control"] is None:
        raise LabError("The reference was retained. Use kernellab report for its checks.")
    other = None
    if control_state:
        reference = Registry(control_state)
        other = reference.active()
        a, b = release["identity"], other["identity"]
        if (
            any(a[k] != b[k] for k in ("device", "model", "runtime"))
            or a["policy"]["precision"] != b["policy"]["precision"]
            or a["policy"]["equivalence"] != "scores"
            or b["policy"]["equivalence"] != "scores"
            or release["plan"] == other["plan"]
        ):
            raise LabError("Expected different plans on the same model, precision and GPU")
    study = collect_replays(summary, paths, release["identity"]["workload"], other)
    if not study["replays"]:
        reasons = ", ".join(study["excluded"])
        raise LabError("No eligible serial comparison. " + reasons)
    if workload is not None:
        from scripts.deadline import samples

        logs = [load(path) for path in paths]
        serial = [d for d in logs if d.get("against") == "serial" and d.get("accepted")]
        source = [d for d in logs if "different" in d]
        if len(source) != 1:
            raise LabError("Add the matching independent generation record for task deadlines")
        task = samples(workload.read_bytes(), serial, source[0], by_label=by_label)
        if (
            source[0]["release"] != release["id"]
            or source[0]["workload"] != study["replays"][0]["workload"]
        ):
            raise LabError("The labeled replay changed during report export")
        study["deadline"] = dict(task, title="Supplied answer checks")
    study.update(key="local", label=summary["model"])
    summary["study"] = study
    html = render_library([summary])
    if other and reference.active()["id"] != other["id"]:
        raise LabError("Control release changed during export")
    if registry.active()["id"] != release["id"]:
        raise LabError("Release changed during export")
    return html


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", nargs="+", type=Path, help="Trusted replay JSON files")
    cli.add_argument("--state", type=Path, default=Path(".kernellab"))
    cli.add_argument(
        "--control-state", type=Path, help="Second deployment for compare_releases logs"
    )
    cli.add_argument(
        "--workload",
        type=Path,
        help="Add a deadline calculator using a fully labeled replay and its independent check",
    )
    cli.add_argument(
        "--by-label",
        action="store_true",
        help="Include expected exact label names and counts in the report",
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        page = build_report(
            args.state,
            args.records,
            args.control_state,
            workload=args.workload,
            by_label=args.by_label,
        )
        with args.output.open("x", encoding="utf-8") as f:
            f.write(page)
    except FileExistsError:
        cli.error("Choose a new output file")
    except (LabError, ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        cli.error(f"Cannot export these replays · {exc}")
    print(args.output)


if __name__ == "__main__":
    main()
