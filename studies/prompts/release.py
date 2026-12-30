"""KernelLab release check for a fixed set of required binary accuracy tests.

Run without arguments to replay two recorded DataDecide checkpoint sequences.
Import evaluate_release to use a private deterministic batch callback.
A rejected candidate need not produce a complete report. An approved one must.
No model calls, network access or deployment occur in the example.

Public replay data: AI2 DataDecide, Magnusson et al., ODC-By.
https://huggingface.co/datasets/allenai/DataDecide-eval-instances
The release rule is hypothetical. Skipped items are not time or dollar savings.
"""

from __future__ import annotations
import argparse
from fractions import Fraction
import json


def require(ok, why):
    if not ok:
        raise ValueError(why)


def valid_table(table):
    require(type(table) is dict and table, "Empty score table")
    for task, values in table.items():
        require(
            type(task) is str
            and task
            and type(values) in (tuple, list)
            and len(values) == 2,
            "Invalid task",
        )
        right, n = values
        require(
            type(n) is type(right) is int and 0 <= right <= n and n > 0, "Invalid score"
        )


def historical_order(history, drop_points=2):
    """Learn a fixed test order from a SEPARATE chronological list of full reports.
    Each report maps a task name to a pair of integers (correct, total).
    """
    require(
        type(drop_points) is int and 0 <= drop_points <= 100, "Whole points required"
    )
    require(len(history) >= 2, "At least two earlier full reports are needed")
    for row in history:
        valid_table(row)
        require(
            row.keys() == history[0].keys()
            and all(row[t][1] == history[0][t][1] for t in row),
            "The test suite changed",
        )

    def priority(t):
        n = history[0][t][1]
        bad = sum(
            100 * (a[t][0] - b[t][0]) > drop_points * n
            for a, b in zip(history[:-1], history[1:], strict=True)
        )
        return Fraction(1 + bad, n)

    return sorted(sorted(history[0]), key=priority, reverse=True)


def evaluate_release(
    incumbent, run_batch, *, order=None, drop_points=2, width=16, within_task=True
):
    """Apply the declared release condition to one candidate.

    incumbent[task] is (correct, total). run_batch(task, start, stop) must execute
    exactly those indices of a frozen evaluation and return their integer number
    correct. Both models use identical tests. Callback failures propagate.
    Baseline order defaults to the smallest task first. Never call this for a job
    requiring unseen responses, a full rejection report, or order-dependent state.
    """
    valid_table(incumbent)
    require(
        type(width) is int and width > 0 and type(within_task) is bool,
        "Batch configuration",
    )
    require(
        type(drop_points) is int and 0 <= drop_points <= 100, "Whole points required"
    )
    if order is None:
        order = sorted(sorted(incumbent), key=lambda t: incumbent[t][1])
    require(
        len(order) == len(incumbent) and set(order) == set(incumbent),
        "Incomplete or repeated tasks",
    )
    total = sum(size for _, size in incumbent.values())
    executed = 0
    done = {}
    reason = None
    for name in order:
        before, size = incumbent[name]
        floor = before - (size * drop_points) // 100
        right = 0
        for start in range(0, size, width):
            stop = min(start + width, size)
            hit = run_batch(name, start, stop)
            require(
                type(hit) is int and 0 <= hit <= stop - start,
                "The callback must return an integer number correct for this batch",
            )
            executed += stop - start
            right += hit
            upper = right + size - stop
            if (within_task or stop == size) and upper < floor:
                reason = dict(
                    task=name,
                    previous=before,
                    total=size,
                    seen=stop,
                    correct=right,
                    required=floor,
                    best_possible=upper,
                )
                break
        if reason is not None:
            break
        done[name] = (right, size)
    return dict(
        approved=reason is None,
        ran=executed,
        skipped=total - executed,
        reason=reason,
        next_baseline=done if reason is None else None,
    )


def inputs():
    """Summarize the three published training runs as 16-question batch hit counts."""
    import hashlib
    from pathlib import Path

    root = Path(__file__).resolve().parent / "progression"
    data = {}
    for name, sub in [("14", ""), ("15", "suite"), ("2", "replication")]:
        grid = json.loads((root / sub / "panels.json").read_bytes())
        data[name] = {}
        for key, table in grid.items():
            n = table["1250"]["n"]
            order = sorted(
                range(n),
                key=lambda i: hashlib.sha256(
                    ("kl-gate-v1/" + str(i)).encode()
                ).digest(),
            )
            tasks = {}
            for step, row in table.items():
                if step == "0":
                    continue
                bits = row["bits"]
                tasks[step] = "".join(
                    chr(65 + sum(bits[i] == "1" for i in order[a : a + 16]))
                    for a in range(0, n, 16)
                )
            data[name][key] = [n, tasks]
    return data


def full_reports(grid):
    steps = sorted(grid[next(iter(grid))][1], key=int)
    scores = {
        step: {
            task: (sum(ord(letter) - 65 for letter in seq[step]), size)
            for task, (size, seq) in grid.items()
        }
        for step in steps
    }
    return steps, scores


def replay(grid, order, tolerance, within_task=True, detail=False):
    steps, table = full_reports(grid)
    ref_step = steps[0]
    prior = table[ref_step]
    n = sum(size for _, size in prior.values())
    bill = n
    out = []
    for step in steps[1:]:

        def callback(task, start, stop):
            return ord(grid[task][1][step][start // 16]) - 65

        result = evaluate_release(
            prior, callback, order=order, drop_points=tolerance, within_task=within_task
        )
        # Independent full-data check, outside the online decision.
        expected = all(
            Fraction(table[step][t][0], size) + Fraction(tolerance, 100)
            >= Fraction(right, size)
            for t, (right, size) in table[ref_step].items()
        )
        require(result["approved"] == expected, "Changed release decision")
        out.append(
            dict(
                from_step=ref_step,
                candidate=step,
                approved=result["approved"],
                ran=result["ran"],
                reason=result["reason"],
            )
        )
        bill += result["ran"]
        if result["approved"]:
            require(
                result["next_baseline"] == table[step] and result["ran"] == n,
                "Incomplete promoted scores",
            )
            prior = result["next_baseline"]
            ref_step = step
        else:
            evidence = result["reason"]
            require(
                evidence["best_possible"] < evidence["required"]
                and result["next_baseline"] is None,
                "Invalid failure certificate",
            )
    total = n * len(steps)
    stats = dict(
        decisions=len(out),
        approved=sum(x["approved"] for x in out),
        mismatches=0,
        full=total,
        used=bill,
        skipped=total - bill,
        percent=round(100 * (1 - bill / total), 4),
    )
    if detail:
        stats["decisions_detail"] = out
    return stats


def demo(drop=2, detail=False):
    archive = inputs()
    steps, history = full_reports(archive["14"])
    order = historical_order([history[k] for k in steps], drop)
    out = dict(
        measure="Public outcome replay, question counts only",
        tolerance_percentage_points=drop,
        training_seed="14",
        task_order=order,
        runs={},
    )
    for seed in ["15", "2"]:
        grid = archive[seed]
        small = sorted(sorted(grid), key=lambda t: grid[t][0])
        simple = ["boolq"] + [t for t in small if t != "boolq"]
        out["runs"][seed] = dict(
            history=replay(grid, order, drop, detail=detail),
            history_end=replay(grid, order, drop, False),
            alphabetical=replay(grid, sorted(grid), drop, False),
            smallest=replay(grid, small, drop),
            boolq_first=replay(grid, simple, drop),
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drop",
        type=int,
        default=2,
        choices=(0, 1, 2),
        help="Largest tolerated accuracy loss per task in percentage points",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Print every candidate decision with a refusal bound when applicable",
    )
    opt = parser.parse_args()
    print(json.dumps(demo(opt.drop, opt.detail), indent=2, allow_nan=False))
