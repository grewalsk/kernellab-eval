"""Recover derived data from the two public AI2 archives and rerun the original analyses."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "kernellab_eval" / "data"
PAPERS = ROOT / "results"


def aggregate(root: Path) -> dict:
    """Turn per-question answers into counts for the exact published batches."""
    data = {}
    for seed, subdir in (("14", ""), ("15", "suite"), ("2", "replication")):
        panel = json.loads((root / subdir / "panels.json").read_bytes())
        tasks = {}
        for task, by_step in panel.items():
            size = by_step["1250"]["n"]
            order = sorted(
                range(size),
                key=lambda i: hashlib.sha256(f"kl-gate-v1/{i}".encode()).digest(),
            )
            batches = {}
            for step in sorted(by_step, key=int):
                if int(step) <= 0:
                    continue
                bits = by_step[step]["bits"]
                if len(bits) != size or set(bits) - {"0", "1"}:
                    raise ValueError(f"Unexpected outcomes for {seed}/{task}/{step}")
                batches[step] = [
                    sum(bits[i] == "1" for i in order[start : start + 16])
                    for start in range(0, size, 16)
                ]
            tasks[task] = {"size": size, "steps": batches}
        data[seed] = tasks
    return data


def materialize(root: Path, out: Path) -> None:
    """Write data used by the installed, dependency-free package."""
    out.mkdir(exist_ok=True)
    counts = json.loads((root / "scale/counts.json").read_bytes())
    rows = ["  " + json.dumps(row, separators=(",", ":")) for row in counts.pop("cohort")]
    header = json.dumps(counts, sort_keys=True, separators=(",", ":"))
    (out / "counts.json").write_text(
        header[:-1] + ',"cohort":[\n' + ",\n".join(rows) + "\n]}\n", encoding="utf-8"
    )
    (out / "batches.json").write_text(
        json.dumps(aggregate(root), separators=(",", ":")) + "\n", encoding="utf-8"
    )


def compare(source: Path, expected: Path) -> None:
    if json.loads(source.read_bytes()) != json.loads(expected.read_bytes()):
        raise ValueError(f"Results differ from {expected.relative_to(ROOT)}")
    print(f"Matched {expected.relative_to(ROOT)}", flush=True)


def rebuild(folder: Path, cache: Path) -> None:
    study = folder / "checkpoints"
    for name in ("checkpoints", "gate"):
        shutil.copytree(ROOT / "studies" / name, folder / name)

    def run(script: str, *args: Path, save: str | None = None) -> None:
        cmd = [sys.executable, "-B", script, *map(str, args)]
        if save is None:
            subprocess.run(cmd, cwd=study, check=True)
        else:
            with (study / save).open("xb") as output:
                subprocess.run(cmd, cwd=study, check=True, stdout=output)

    for script in ("prepare.py", "suite/load_seed.py", "replication/load_seed.py"):
        run(script, cache / "datadecide")
    run("suite/report.py", save="suite/numbers.json")
    run("replication/controls.py", study / "decisions.json", save="replication/numbers.json")
    compare(study / "replication/numbers.json", PAPERS / "batches.json")
    compare(study / "decisions.json", PAPERS / "batch-decisions.json")

    run("scale/fetch.py", cache / "scale")
    run("scale/prepare.py", cache / "scale")
    dest = folder / "data"
    materialize(study, dest)
    for path in sorted(dest.glob("*.json")):
        compare(path, PACKAGE / path.name)

    run("scale/report.py", study / "receipts.json", save="scale/numbers.json")
    compare(study / "scale/numbers.json", PAPERS / "checkpoints.json")
    compare(study / "receipts.json", PAPERS / "trajectories.json")
    run("scale/metric.py", cache / "scale")
    run("scale/sensitivity.py", save="scale/windows.json")
    compare(study / "scale/windows.json", PAPERS / "windows.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, required=True, help="Download missing inputs here (~1.5 GB)."
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        rebuild(Path(tmp), args.cache.resolve())
