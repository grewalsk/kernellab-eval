"""Run from the repository root with python3 -m examples.callback."""

from kernellab_eval import evaluate_release

# The baseline answered 9 of 10 routing questions correctly.
baseline = {"routing": (9, 10), "extraction": (90, 100)}
candidate = {"routing": [0, 0, 1, 1, 1, 1, 1, 1, 1, 1], "extraction": [1] * 95 + [0] * 5}


def score(task: str, start: int, stop: int) -> int:
    """Replace this slice with inference on exactly these frozen examples."""
    print(f"Scoring {task}[{start}:{stop}]")
    return sum(candidate[task][start:stop])


if __name__ == "__main__":
    decision = evaluate_release(baseline, score, width=2, drop_points=2)
    print(decision)
