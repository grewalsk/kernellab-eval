"""Generate an offline viewer from the batch decisions exposed by the CLI."""

import json
from pathlib import Path

from kernellab_eval.benchmark import batch_benchmark

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEST = ROOT / "docs" / "explorer.html"


def payload() -> dict:
    batches = json.loads((ROOT / "kernellab_eval/data/batches.json").read_bytes())
    del batches["14"]
    plans: dict[int, dict] = {}
    for drop in (0, 1, 2):
        run = batch_benchmark(drop, detail=True)
        plans[drop] = {}
        for order in ("history", "smallest", "boolq_first"):
            names = run["starting_orders"][order]
            plan: dict = {"order": names, "15": [], "2": []}
            for row in run["receipts"]:
                seed = row["seed"]
                result = row["routes"][order]
                reason = result["reason"]
                last = reason["task"] if reason else names[-1]
                subject = batches[seed][last]
                size = subject["size"]
                previous = sum(subject["steps"][row["baseline"]])
                seen = reason["seen"] if reason else size
                required = max(0, previous - size * drop // 100)
                plan[seed].append(
                    {
                        "from": row["baseline"],
                        "step": row["candidate"],
                        "approved": result["approved"],
                        "ran": result["ran"],
                        "last": last,
                        "seen": seen,
                        "previous": previous,
                        "required": required,
                    }
                )
            plans[drop][order] = plan
    return {"batches": batches, "plans": plans}


def render() -> str:
    template = (HERE / "template.html").read_text(encoding="utf-8")
    data = json.dumps(payload(), separators=(",", ":"), ensure_ascii=True).replace(
        "<", r"\u003c"
    )
    return template.replace("<!-- RESULTS -->", data)
