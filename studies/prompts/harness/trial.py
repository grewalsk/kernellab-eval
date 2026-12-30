"""One fresh process, including the public pipeline and two strong controls."""

import time

started = time.perf_counter_ns()
import os
import sys
import platform
from pathlib import Path
from importlib.metadata import version
from prepare_data import pack, sha, load, need
from variant import inputs
from design import configuration, order
from runner import utc, initialize, measure, run, torch


def main(base, raw, index):
    cfg = configuration()
    need(0 <= index < cfg["processes"], "Index")
    items = inputs()
    ctx, costs = initialize(base, cfg["threads"])
    width = cfg["width"]
    with torch.inference_mode(), (raw / f"p{index}.jsonl").open("xb") as dest:

        def emit(row):
            dest.write(pack(row) + b"\n")
            dest.flush()

        emit(
            dict(
                kind="meta",
                started=utc(),
                index=index,
                pid=os.getpid(),
                platform=platform.platform(),
                frozen=sha(pack(load("lock.json"))),
                versions={
                    k: version(k)
                    for k in [
                        "torch",
                        "transformers",
                        "tokenizers",
                        "safetensors",
                        "PyYAML",
                        "Jinja2",
                    ]
                },
                python=platform.python_version(),
                setup=costs,
                through_setup=time.perf_counter_ns() - started,
                **cfg,
            )
        )
        dev = items["development"]
        warm = [r["id"] for r in dev[:width]]
        for a in cfg["arms"][index:] + cfg["arms"][:index]:
            t = time.perf_counter_ns()
            run(ctx, warm, a, 5)
            emit(dict(kind="warm", arm=a, time=time.perf_counter_ns() - t))
        for ix, (bi, arms) in enumerate(order(cfg, index)):
            panel = items["test"][bi * width : (bi + 1) * width]
            rec = measure(ctx, panel, arms, cfg["limit"])
            emit(dict(kind="pair", ix=ix, job=bi, at=utc(), **rec))
            print(
                utc(),
                index,
                ix + 1,
                "/",
                cfg["jobs"],
                "errors",
                rec["errors"],
                {
                    a: (round(rec["times"][a] / 1e9, 4), len(rec["tokens"][a][0]))
                    for a in arms
                },
                flush=True,
            )
        emit(dict(kind="complete", at=utc()))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
