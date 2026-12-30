"""Time a full report or a conclusive refusal with real native-stop lm-eval calls."""

from pathlib import Path
import sys
import copy
import os
from time import perf_counter_ns as clock
from design import TEXT, N, check, need, prior, sequence
from panel import pack
from release import evaluate_release
from benchmark import init, job, torch, utc, version


def decision(ctx, old, price, variant, route):
    visits = []

    def call(k, a, b):
        need(a == 0 and b == 16, "Task split")
        item = job(active, k, "native")
        visits.append([k, item])
        return int(item["metric"] * 16)

    start = clock()
    lm, model, cfg, data, batches, policies = ctx
    custom = copy.deepcopy(cfg)
    for t in custom:
        custom[t]["description"] = TEXT[variant] + custom[t]["description"]
    active = lm, model, custom, data, batches, policies
    order = sorted(old)
    if route == "all":
        complete = {k: (call(k, 0, 16), 16) for k in order}
        passed = all(100 * (old[k][0] - complete[k][0]) <= 2 * 16 for k in old)
        result = dict(
            approved=passed,
            ran=96,
            skipped=0,
            next_baseline=complete if passed else None,
            reason=None,
        )
    else:
        if route == "cheapest":
            order.sort(key=price.__getitem__)
        result = evaluate_release(
            old, call, order=order, within_task=False, drop_points=2, width=16
        )
    elapsed = clock() - start
    return dict(
        kind="decision",
        variant=variant,
        route=route,
        at=utc(),
        wall_ns=elapsed,
        result=result,
        visits=visits,
    )


def run(base, index, dest):
    frozen = check()
    need(0 <= index < N, "Index")
    old, prices, _ = prior()
    start = clock()
    ctx, setup, table, count = init(base, False)
    ready = clock() - start
    with torch.inference_mode(), (dest / f"p{index}.jsonl").open("xb") as f:

        def emit(record):
            f.write(pack(record) + b"\n")
            f.flush()

        emit(
            dict(
                kind="meta",
                at=utc(),
                i=index,
                pid=os.getpid(),
                lock=frozen,
                version=version("lm-eval"),
                torch=version("torch"),
                threads=torch.get_num_threads(),
                ready=ready,
                native_setup=setup["native"],
                library_files=count,
                table=table,
            )
        )
        job(ctx, "warm", "native")
        for key, routes in sequence(index):
            for route in routes:
                event = decision(ctx, old, prices, key, route)
                emit(event)
                print(
                    event["at"],
                    index,
                    key,
                    route,
                    event["result"]["approved"],
                    event["result"]["ran"],
                    round(event["wall_ns"] / 1e9, 3),
                    flush=True,
                )
        emit(dict(kind="end", at=utc()))


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
