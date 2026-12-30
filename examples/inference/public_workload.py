"""Create tuning and independent replay bursts from the pinned public Dolly corpus."""

import argparse
import hashlib
import json
from pathlib import Path

from fetch import fetch


DOLLY = {
    "url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
    "sha256": "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
}


def prompts(path):
    questions = set()
    for line in path.read_bytes().splitlines():
        doc = json.loads(line)
        p = doc["instruction"].strip()
        if (
            not doc["context"].strip()
            and doc["category"] in ("open_qa", "general_qa")
            and 32 <= len(p) <= 150
            and p.isascii()
            and p.endswith("?")
            and "<|" not in p
            and "\n" not in p
        ):
            questions.add(p)
    return sorted(
        questions, key=lambda q: hashlib.sha256(("kernellab-replay-1/" + q).encode()).digest()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("assets"))
    p.add_argument("--out", type=Path, default=Path("local/public"))
    p.add_argument("--batch", type=int, choices=(1, 2, 4, 8), default=4)
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument(
        "--offset", type=int, default=0, help="Skip this many questions in the fixed hash order"
    )
    p.add_argument(
        "--seal", action="store_true", help="Also write a single file with a final audit split"
    )
    p.add_argument(
        "--individual",
        action="store_true",
        help="Also emit each audit prompt as a separate request in the original order",
    )
    p.add_argument(
        "--mixed",
        action="store_true",
        help="Also write a trace with equal numbers of grouped and individual prompts",
    )
    args = p.parse_args()
    if args.offset < 0 or not 1 <= args.tokens <= 4096:
        p.error("Offset must be nonnegative and the token limit must be in [1, 4096]")
    fetch(args.data, "dolly.jsonl", DOLLY)
    questions = prompts(args.data / "dolly.jsonl")[args.offset :]
    k = args.batch
    train = max(2, 8 // k)
    count = 2 * train + 12
    if args.mixed and k == 1:
        p.error("Choose a group size larger than one for a mixed workload")
    if len(questions) < k * (count + (12 if args.mixed else 0)):
        raise ValueError("Insufficient unique questions")
    calls = [
        {"prompts": questions[i * k : (i + 1) * k], "max_tokens": args.tokens}
        for i in range(count)
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(calls[: 2 * train]):
        c["split"] = "tune" if i < train else "verify"
    parts = [("search", calls[: 2 * train]), ("audit", calls[2 * train :])]
    if args.mixed:
        # Distinct prompts in the two classes. Rotate the location of the burst.
        mixed = []
        for i, group in enumerate(calls[2 * train :]):
            start = (count + i) * k
            block = [
                {"prompt": q, "max_tokens": args.tokens} for q in questions[start : start + k]
            ]
            block.insert(i % (k + 1), group)
            mixed.extend(block)
        parts.append(("mixed", mixed))
    if args.individual:
        single = [
            {"prompt": prompt, "max_tokens": call["max_tokens"]}
            for call in calls[2 * train :]
            for prompt in call["prompts"]
        ]
        parts.append(("individual", single))
    if args.seal:
        parts.append(
            (
                "sealed",
                calls[: 2 * train] + [dict(c, split="audit") for c in calls[2 * train :]],
            )
        )
    for name, part in parts:
        raw = "".join(json.dumps(c) + "\n" for c in part)
        dest = args.out / (name + ".jsonl")
        if dest.exists() and dest.read_text() != raw:
            raise FileExistsError(f"Choose another output directory. Keeping {dest}")
        dest.write_text(raw)
        print(dest, len(part), "calls", hashlib.sha256(raw.encode()).hexdigest())


if __name__ == "__main__":
    main()
