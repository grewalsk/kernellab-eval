"""Replay the packaged AI2 DataDecide results without network access or model calls."""

import json
from importlib.resources import files

from .core import Decision, Table, by_size, evaluate_release, historical_order, validate_drop
from .replay import Report, _compare, _failures, _plans, _summary, _verify

SOURCE = (
    "AI2 DataDecide, ODC-By, https://huggingface.co/datasets/allenai/DataDecide-eval-results"
)


def _load(filename: str) -> dict:
    return json.loads(files("kernellab_eval").joinpath("data", filename).read_bytes())


def _reports(panel: dict) -> list[Report]:
    """Reassemble the complete benchmark solely for the profile and reference checks."""
    steps = sorted(next(iter(panel.values()))["steps"], key=int)
    return [
        (step, {t: (sum(row["steps"][step]), row["size"]) for t, row in panel.items()})
        for step in steps
    ]


def _batch_decision(
    panel: dict, step: str, base: Table, order: list[str], drop: int, within: bool
) -> Decision:
    def callback(task: str, start: int, stop: int) -> int:
        if start % 16 or stop != min(start + 16, panel[task]["size"]):
            raise RuntimeError("Replay batch does not match the archive")
        return panel[task]["steps"][step][start // 16]

    return evaluate_release(
        base, callback, order=order, drop_points=drop, width=16, within_task=within
    )


def demo() -> dict:
    data = _load("batches.json")
    order = historical_order([table for _, table in _reports(data["14"])])
    panel = data["15"]
    (source, base), (step, candidate) = _reports(panel)[:2]
    verdict = _batch_decision(panel, step, base, order, 2, True)
    _verify(verdict, _failures(base, candidate, 2), candidate)
    return {
        "measure": "Replay of saved 16-question batches in DCLM-Baseline 150M, seed 15",
        "baseline": source,
        "candidate": step,
        "drop_points": 2,
        "order": order,
        **verdict,
    }


def batch_benchmark(drop: int = 2, detail: bool = False) -> dict:
    data = _load("batches.json")
    training = _reports(data["14"])
    rank = historical_order([table for _, table in training], drop)
    smallest = by_size(training[0][1])
    plans = {
        "alphabetical": sorted(smallest),
        "smallest": smallest,
        "boolq_first": ["boolq"] + [t for t in smallest if t != "boolq"],
        "history": rank,
        "history_end": rank,
    }
    per_suite = sum(n for _, n in training[0][1].values())
    used = dict.fromkeys(plans, 0)
    decisions = approvals = full = 0
    receipts = []
    for seed in ("15", "2"):
        panel = data[seed]
        (source, base), *others = _reports(panel)
        for key in plans:
            used[key] += per_suite
        full += per_suite * (len(others) + 1)
        for step, candidate in others:
            routes = {}
            for key, order in plans.items():
                within = key not in {"alphabetical", "history_end"}
                verdict = _batch_decision(panel, step, base, order, drop, within)
                used[key] += verdict["ran"]
                routes[key] = verdict
            failures = _failures(base, candidate, drop)
            for verdict in routes.values():
                _verify(verdict, failures, candidate)
            decisions += 1
            if detail:
                receipts.append(
                    {
                        "seed": seed,
                        "baseline": source,
                        "candidate": step,
                        "routes": routes,
                        "failures": failures,
                    }
                )
            if not failures:
                source, base = step, candidate
                approvals += 1

    out = dict(
        runs=2,
        decisions=decisions,
        approved=approvals,
        used=used,
        full=full,
        source="AI2 DataDecide, ODC-By, https://huggingface.co/datasets/allenai/DataDecide-eval-instances",
    )
    if detail:
        out["receipts"] = receipts
    return _summary(out, plans, drop, len(training) * per_suite)


def _window(rows: list, selection: str) -> list:
    if selection == "full":
        return rows
    if selection == "late":
        return rows[-max(2, (len(rows) + 3) // 4) :]
    if selection == "pair":
        return rows[-2:]
    raise ValueError(f"Unknown checkpoint window {selection!r}")


def checkpoint_benchmark(
    drop: int = 2, window: str = "full", *, include_boolq: bool = True, detail: bool = False
) -> dict:
    validate_drop(drop)
    data = _load("counts.json")
    profile = _reports(_load("batches.json")["14"])
    rank = historical_order([row for _, row in profile], drop)
    names, sizes = data["tasks"], data["sizes"]
    active = {name for name in names if include_boolq or name != "boolq"}
    base = {t: score for t, score in profile[0][1].items() if t in active}
    plans = _plans(base, "boolq" if include_boolq else None, [t for t in rank if t in active])
    if include_boolq:
        plans["boolq_first"] = plans.pop("first")
    cohort = data["cohort"]
    totals: dict = dict(
        window=window,
        decisions=0,
        approved=0,
        full=0,
        used=dict.fromkeys(plans, 0),
        runs=len(cohort),
        mixtures=len({row[0] for row in cohort}),
        model_sizes=len({row[1] for row in cohort}),
        source=SOURCE,
    )
    if detail:
        totals["trajectories"] = []
    for mix, size, seed, rows in cohort:
        if mix == "DCLM-Baseline" or len(rows) < 2:
            raise ValueError("Unexpected trajectory in evaluation data")
        reports = [
            (
                str(step),
                {t: (hit, sizes[t]) for t, hit in zip(names, hits, strict=True) if t in active},
            )
            for step, *hits in _window(rows, window)
        ]
        result = _compare(reports, plans, drop, detail)
        for key in ("decisions", "approved", "full"):
            totals[key] += result[key]
        for key, questions in result["used"].items():
            totals["used"][key] += questions
        if detail:
            totals["trajectories"].append({"data": mix, "params": size, "seed": seed, **result})
    return _summary(totals, plans, drop, len(profile) * sum(sizes.values()))
