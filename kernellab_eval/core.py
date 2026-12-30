"""Exact early rejection for a fixed set of binary accuracy checks."""

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import TypedDict

Scores = Mapping[str, tuple[int, int] | list[int]]
Table = dict[str, tuple[int, int]]
Batch = Callable[[str, int, int], int]


class Failure(TypedDict):
    task: str
    previous: int
    total: int
    seen: int
    correct: int
    required: int
    best_possible: int


class Decision(TypedDict):
    approved: bool
    ran: int
    skipped: int
    reason: Failure | None
    next_baseline: Table | None


def validate_drop(drop_points: int) -> None:
    if type(drop_points) is not int or not 0 <= drop_points <= 100:
        raise ValueError("drop_points must be a whole number between 0 and 100")


def snapshot(scores: Scores) -> Table:
    """Freeze counts before executing any callbacks. Python booleans are not counts."""
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("Expected a nonempty mapping from each task to [correct, total]")
    table = {}
    for name, pair in scores.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each task needs a nonempty string name")
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{name!r} requires a pair [correct, total]")
        correct, total = pair
        if (
            type(correct) is not int
            or type(total) is not int
            or not 0 <= correct <= total
            or total == 0
        ):
            raise ValueError(
                f"Invalid integer counts for {name!r}, expected 0 <= correct <= total and total > 0"
            )
        table[name] = (correct, total)
    return table


def same_suite(scores: Table, base: Table) -> None:
    if scores.keys() != base.keys() or any(scores[t][1] != base[t][1] for t in base):
        raise ValueError("The tasks or question counts changed between reports")


def by_size(table: Table) -> list[str]:
    return sorted(table, key=lambda name: (table[name][1], name))


def by_failures(table: Table, failures: Mapping[str, int]) -> list[str]:
    return sorted(table, key=lambda name: (-Fraction(failures[name] + 1, table[name][1]), name))


def historical_order(history: Sequence[Scores], drop_points: int = 2) -> list[str]:
    """Rank tasks using adjacent declines in a separate history of complete scores.

    One added failure per task favors short tests when observations are sparse.
    The ordering only changes how soon a rejection can be detected.
    """
    validate_drop(drop_points)
    if len(history) < 2:
        raise ValueError("Provide at least two earlier, complete reports")
    previous = snapshot(history[0])
    failures = dict.fromkeys(previous, 0)
    for row in history[1:]:
        current = snapshot(row)
        same_suite(current, previous)
        for name, (right, size) in current.items():
            if 100 * (previous[name][0] - right) > drop_points * size:
                failures[name] += 1
        previous = current
    return by_failures(previous, failures)


def evaluate_release(
    incumbent: Scores,
    run_batch: Batch,
    *,
    order: Sequence[str] | None = None,
    drop_points: int = 2,
    width: int = 16,
    within_task: bool = True,
) -> Decision:
    """Check a candidate against the last complete, approved accuracy report.

    Call run_batch(name, start, stop) for the half-open interval [start, stop).
    It must return the integer count correct on exactly those fixed examples.
    Callbacks run sequentially. Exceptions propagate to the caller.

    A task may lose at most drop_points percentage points. Rejection requires
    a strict shortfall even if every remaining answer on that task is correct.
    Set within_task=False to finish the failing task before stopping. Every
    approval includes every task. No baseline or external state is updated here.
    """
    base = snapshot(incumbent)
    validate_drop(drop_points)
    if type(width) is not int or width <= 0:
        raise ValueError("width must be a positive integer")
    if type(within_task) is not bool:
        raise ValueError("within_task must be a boolean")
    if order is None:
        tasks = by_size(base)
    elif isinstance(order, (str, bytes)) or not isinstance(order, Sequence):
        raise ValueError("order must be a sequence of task names")
    else:
        tasks = list(order)
    if (
        len(tasks) != len(base)
        or not all(isinstance(t, str) for t in tasks)
        or set(tasks) != base.keys()
    ):
        raise ValueError("order must contain each task exactly once")
    if not callable(run_batch):
        raise ValueError("run_batch must be callable")

    total = sum(size for _, size in base.values())
    ran = 0
    complete = {}
    for name in tasks:
        previous, size = base[name]
        # Integer losses up to floor(size * drop_points / 100) are permitted.
        required = max(0, previous - size * drop_points // 100)
        correct = 0
        for start in range(0, size, width):
            stop = min(start + width, size)
            hits = run_batch(name, start, stop)
            if type(hits) is not int or not 0 <= hits <= stop - start:
                raise ValueError(
                    f"Expected an integer from 0 to {stop - start} for {name!r} [{start}, {stop})"
                )
            ran += stop - start
            correct += hits
            best = correct + (size - stop)
            if (within_task or stop == size) and best < required:
                reason = Failure(
                    task=name,
                    previous=previous,
                    total=size,
                    seen=stop,
                    correct=correct,
                    required=required,
                    best_possible=best,
                )
                return Decision(
                    approved=False,
                    ran=ran,
                    skipped=total - ran,
                    reason=reason,
                    next_baseline=None,
                )
        complete[name] = (correct, size)
    return Decision(approved=True, ran=ran, skipped=0, reason=None, next_baseline=complete)
