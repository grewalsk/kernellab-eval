"""Build 96 short-answer checks from context-bearing Dolly questions.

This is a filtered extractive task. The dataset's response must literally
occur in the passage. No annotations or model outputs influence the ordering.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from public_workload import DOLLY, fetch

PROMPT = """Read the passage and answer the question. Copy just the answer from the passage, with its original spelling and capitalization. Return no explanation or extra punctuation.

Passage: The city of Alder opened its first library in 1928.
Question: When did Alder open its first library?
Answer: 1928

Passage: The museum's oldest collection was donated by Julia Chen.
Question: Who donated the museum's oldest collection?
Answer: Julia Chen

Passage: {}
Question: {}
Answer:"""


def examples(path):
    records = []
    for raw in path.read_bytes().splitlines():
        item = json.loads(raw)
        q, passage, label = (item[k].strip() for k in ("instruction", "context", "response"))
        if (
            item["category"] == "closed_qa"
            and q.endswith("?")
            and len(q) < 180
            and 0 < len(passage) < 1250
            and 2 <= len(label) <= 36
            and label in passage
            and label not in q
            and "<|" not in q + passage
        ):
            rank = sha256(("extractive-v1/" + q + "\n" + passage).encode()).digest()
            records.append((rank, q, passage, label))
    questions = set()
    passages = set()
    for _, question, context, answer in sorted(records):
        if context in passages or question in questions:
            continue
        passages.add(context)
        questions.add(question)
        yield PROMPT.format(context, question), answer
        if len(questions) == 96:
            return
    raise ValueError("Too few distinct question and passage pairs")


def build(path, batch):
    rows = list(examples(path))
    for i in range(0, len(rows), batch):
        group = rows[i : i + batch]
        yield {
            "prompts": [p for p, _ in group],
            "checks": [{"exact": a} for _, a in group],
            "max_tokens": 24,
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("assets"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--batch", type=int, default=4, choices=(1, 4))
    args = cli.parse_args()
    fetch(args.data, "dolly.jsonl", DOLLY)
    data = "".join(
        json.dumps(c) + "\n" for c in build(args.data / "dolly.jsonl", args.batch)
    ).encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.read_bytes() != data:
        cli.error("Use a fresh output path")
    args.out.write_bytes(data)
    print(args.out, sha256(data).hexdigest())


if __name__ == "__main__":
    main()
