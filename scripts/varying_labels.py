"""Reproduce the held-out Yelp label and length vectors with an MLX forward loop.

Uses only the model, the pinned review file and the independent reference.
Does not import KernelLab, request scheduling or the benchmark harness.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from scripts.independent_reviews import compare, forward, read, verify_model

TRACE = "0c1a362dd84ef4ff136c66b035bc942d8e82e0cde8fd32fcc50280c503635bc4"


def run(model, workload):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm

    verify_model(model)
    rows = read(workload, TRACE)
    net, tok = mlx_lm.load(
        str(model),
        tokenizer_config={"local_files_only": True, "trust_remote_code": False},
        trust_remote_code=False,
    )
    nn.quantize(net, group_size=64, bits=4)
    net.eval()
    mx.eval(net.parameters())
    outputs = [forward(net, tok, prompt) for prompt, _ in rows]
    proof = compare(rows, outputs, [])
    proof.update(
        workload=TRACE,
        token_counts_sha256=sha256(bytes(n for _, n in outputs)).hexdigest(),
        sources={
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__), Path(__file__).with_name("independent_reviews.py")]
        },
    )
    verify_model(model)
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "workload", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output path")
    import mlx.core as mx

    previous = mx.set_cache_limit(96 * 2**20)
    try:
        mx.set_cache_limit(min(previous, 96 * 2**20))
        result = run(args.model, args.workload)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
        print(json.dumps(result))
    finally:
        mx.set_cache_limit(previous)


if __name__ == "__main__":
    main()
