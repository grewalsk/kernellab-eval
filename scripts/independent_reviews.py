"""Independently regenerate the two public Yelp label vectors on Apple silicon.

Uses the model forward pass, a fresh cache and greedy argmax. This script does
not import KernelLab, the replay harness or the MLX-LM generation helpers.
"""

import argparse
from hashlib import sha256, file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "inference"
ORIGINAL = "14664936574dc01ee4d9f1a8e4b76f27fa37dea4aef7deeda1465a753ef5d54d"
ADDITIONAL = "cb6e2925c595f504cb11c5c42491ba9833f5778d67efaf6db717de8cebc1b3d1"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def verify_model(folder):
    spec = json.loads((ROOT / "examples/inference/qwen.json").read_text())
    for name, entry in spec.items():
        with (folder / Path(name).name).open("rb") as f:
            require(
                file_digest(f, "sha256").hexdigest() == entry["sha256"], "Wrong Qwen checkpoint"
            )


def read(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "Use the pinned review splits")
    rows = []
    for line in raw.splitlines():
        item = json.loads(line)
        require(item["max_tokens"] == 6, "Unexpected output limit")
        rows.extend(
            (p, c["exact"]) for p, c in zip(item["prompts"], item["checks"], strict=True)
        )
    return rows


def forward(model, tokenizer, question):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )
    prompt = tokenizer.encode(chat, add_special_tokens=False)
    cache = make_prompt_cache(model)
    model(mx.array([prompt[:-1]], mx.uint32), cache=cache)
    mx.eval([item.state for item in cache])
    tokens = []
    last = prompt[-1]
    for count in range(1, 7):
        logits = model(mx.array([[last]], mx.uint32), cache=cache)[0, -1]
        scores = logits - mx.logsumexp(logits)
        last = int(mx.argmax(scores).item())
        if last in tokenizer.eos_token_ids:
            break
        tokens.append(last)
    return tokenizer.decode(tokens).strip(), count


def compare(rows, outputs, records):
    stats = {label: dict(negative=0, positive=0, other=0) for label in ("negative", "positive")}
    hits = []
    positive = []
    counts = []
    for (_, label), (text, n) in zip(rows, outputs, strict=True):
        stats[label][text if text in stats else "other"] += 1
        positive.append(label == "positive")
        hits.append(label == text)
        counts.append(n)
    for record in records:
        require(record["passed"] == hits, "Per-request correctness changed")
        require(record["tokens"] == counts, "Per-request token counts changed")
        if "positive" in record:
            require(record["positive"] == positive, "Class order changed")
    return dict(
        prompts=len(rows),
        tokens=sum(counts),
        correct=sum(hits),
        confusion=stats,
        correct_sha256=sha256(bytes(hits)).hexdigest(),
        positive_sha256=sha256(bytes(positive)).hexdigest(),
    )


def run(model_dir, original, additional):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm

    verify_model(model_dir)
    cases = [read(original, ORIGINAL), read(additional, ADDITIONAL)]
    require(list(map(len, cases)) == [128, 256], "Incomplete review files")
    require(
        len({" ".join(p.casefold().split()) for rows in cases for p, _ in rows}) == 384,
        "Overlapping reviews",
    )
    first = [
        RESULTS / name / "clients/requests.json" for name in ("metal-reviews", "metal-cache")
    ]
    second = [RESULTS / "metal-queue/requests.json"]
    model, tokenizer = mlx_lm.load(
        str(model_dir),
        tokenizer_config={"trust_remote_code": False, "local_files_only": True},
        trust_remote_code=False,
    )
    nn.quantize(model, group_size=64, bits=4)
    model.eval()
    mx.eval(model.parameters())
    report = dict(source=sha256(Path(__file__).read_bytes()).hexdigest(), checks=[])
    for rows, expected, files in zip(
        cases, (ORIGINAL, ADDITIONAL), (first, second), strict=True
    ):
        documents = [json.loads(f.read_bytes()) for f in files]
        require(all(d["workload"] == expected for d in documents), "Wrong client trace")
        outputs = [forward(model, tokenizer, q) for q, _ in rows]
        result = compare(rows, outputs, documents)
        result["workload"] = expected
        report["checks"].append(result)
        print(json.dumps(result), flush=True)
    verify_model(model_dir)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "original", "additional", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    options = p.parse_args()
    if options.output.exists():
        p.error("Choose a fresh output path")
    import mlx.core as mx

    old = mx.set_cache_limit(96 * 2**20)
    try:
        mx.set_cache_limit(min(old, 96 * 2**20))
        proof = run(options.model, options.original, options.additional)
        with options.output.open("x", encoding="utf-8") as output:
            json.dump(proof, output, indent=2, sort_keys=True)
            output.write("\n")
    finally:
        mx.clear_cache()
        mx.set_cache_limit(old)


if __name__ == "__main__":
    main()
