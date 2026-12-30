"""Read local score histories and compare evaluation orders on the same decisions."""

import json
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from .core import (
    Decision,
    Table,
    by_failures,
    by_size,
    evaluate_release,
    historical_order,
    same_suite,
    snapshot,
    validate_drop,
)

Report = tuple[str, Table]


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate field {key!r}")
        obj[key] = value
    return obj


def read_reports(path: str | Path) -> list[Report]:
    """Read chronological JSON Lines. A line is one complete evaluation."""
    reports: list[Report] = []
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line, object_pairs_hook=_unique_fields)
                if not isinstance(row, dict) or row.keys() != {"id", "tasks"}:
                    raise ValueError("Expected exactly the fields 'id' and 'tasks'")
                name = row["id"]
                if not isinstance(name, str) or not name.strip() or name in seen:
                    raise ValueError("Expected a unique nonempty string ID")
                table = snapshot(row["tasks"])
                if reports:
                    same_suite(table, reports[0][1])
                reports.append((name, table))
                seen.add(name)
            except ValueError as error:
                raise ValueError(f"{path}, line {number}: {error}") from error
    if len(reports) < 2:
        raise ValueError(f"{path} needs at least two complete reports")
    return reports


def _plans(base: Table, first: str | None, history: list[str] | None) -> dict[str, list[str]]:
    small = by_size(base)
    plans = {"alphabetical": sorted(base), "smallest": small, "adaptive": small}
    if first is not None:
        if first not in base:
            raise ValueError(f"Unknown first task {first!r}")
        plans["first"] = [first] + [t for t in small if t != first]
    if history is not None:
        plans["history"] = history
    return plans


def _complete_task(
    base: Table, scores: Table, drop: int, order: Sequence[str] | None
) -> Decision:
    def run(name: str, start: int, stop: int) -> int:
        if (start, stop) != (0, scores[name][1]):
            raise RuntimeError("Replay requested a partial task from a complete score")
        return scores[name][0]

    return evaluate_release(
        base,
        run,
        order=order,
        drop_points=drop,
        width=max(n for _, n in base.values()),
        within_task=False,
    )


def _failures(base: Table, scores: Table, drop: int) -> list[str]:
    """An independent full scan using rational accuracies instead of integer bounds."""
    return [
        name
        for name in sorted(base)
        if Fraction(*scores[name]) + Fraction(drop, 100) < Fraction(*base[name])
    ]


def _verify(result: Decision, failures: list[str], scores: Table) -> None:
    if result["approved"]:
        if failures or result["skipped"] or result["next_baseline"] != scores:
            raise RuntimeError("Approval disagrees with a complete evaluation")
    else:
        reason = result["reason"]
        if (
            reason is None
            or reason["task"] not in failures
            or reason["best_possible"] >= reason["required"]
            or result["next_baseline"] is not None
        ):
            raise RuntimeError("Rejection disagrees with a complete evaluation")


def check_file(path: str | Path, drop_points: int = 2) -> dict:
    """Check exactly two saved reports, using the first as the baseline."""
    reports = read_reports(path)
    if len(reports) != 2:
        raise ValueError("check requires exactly two reports. Use replay for a sequence.")
    (source, base), (target, candidate) = reports
    result = _complete_task(base, candidate, drop_points, None)
    _verify(result, _failures(base, candidate, drop_points), candidate)
    return {
        "baseline": source,
        "candidate": target,
        "drop_points": drop_points,
        "measure": "Replay of two previously scored reports. Counts describe an early exit.",
        **result,
    }


def _compare(
    reports: list[Report], plans: dict[str, list[str]], drop: int, detail: bool = False
) -> dict:
    """Each policy observes only its own first failure. Every approval is complete."""
    source, base = reports[0]
    questions = sum(size for _, size in base.values())
    used = dict.fromkeys(plans, questions)
    counts = dict.fromkeys(base, 0)
    orders = plans.copy()
    approved = 0
    receipts = []
    for name, scores in reports[1:]:
        same_suite(scores, base)
        routes = {}
        for key, order in orders.items():
            result = _complete_task(base, scores, drop, order)
            used[key] += result["ran"]
            reason = result["reason"]
            routes[key] = result
            if key == "adaptive" and reason is not None:
                counts[reason["task"]] += 1
                orders[key] = by_failures(base, counts)
        # The full scan runs after all candidate callbacks, solely to test equivalence.
        failures = _failures(base, scores, drop)
        for result in routes.values():
            _verify(result, failures, scores)
        if detail:
            receipts.append(
                {
                    "baseline": source,
                    "candidate": name,
                    "approved": not failures,
                    "failures": failures,
                    "routes": {
                        k: {f: v[f] for f in ("ran", "skipped", "reason")}
                        for k, v in routes.items()
                    },
                }
            )
        if not failures:
            source, base = name, scores
            approved += 1
    out = dict(
        approved=approved, decisions=len(reports) - 1, full=questions * len(reports), used=used
    )
    if detail:
        out["receipts"] = receipts
    return out


def _summary(result: dict, plans: dict, drop: int, prior_cost: int) -> dict:
    full = result["full"]
    used = result.pop("used")
    result.update(
        measure="Replayed questions including each full starting baseline. No inference was run.",
        rejected=result["decisions"] - result["approved"],
        drop_points=drop,
        starting_orders=plans,
        excluded_profile_questions=prior_cost,
        policies={
            name: {
                "used": count,
                "skipped": full - count,
                "skipped_pct": round(100 * (full - count) / full, 4),
            }
            for name, count in used.items()
        },
    )
    return result


def audit_files(
    path: str | Path,
    *,
    profile: str | Path | None = None,
    first: str | None = None,
    drop_points: int = 2,
    detail: bool = False,
) -> dict:
    """Compare orders on stored scores. Always count a full initial baseline."""
    validate_drop(drop_points)
    reports = read_reports(path)
    base = reports[0][1]
    order = None
    cost = 0
    if profile is not None:
        prior = read_reports(profile)
        if not {name for name, _ in prior}.isdisjoint(name for name, _ in reports):
            raise ValueError("Profile and evaluation IDs overlap")
        same_suite(prior[0][1], base)
        order = historical_order([scores for _, scores in prior], drop_points)
        cost = len(prior) * sum(size for _, size in base.values())
    plans = _plans(base, first, order)
    return _summary(_compare(reports, plans, drop_points, detail), plans, drop_points, cost)
