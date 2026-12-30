"""Prepare a fixed four-way support routing task from the BANKING77 test set.

All 40 test examples in each selected class are used, in hash order. This is a
restricted task, not the original 77-way benchmark. No training split is read.
The source dataset is by PolyAI, distributed under CC BY 4.0.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from fetch import fetch


BANKING = {
    "url": "https://huggingface.co/datasets/PolyAI/banking77/resolve/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/data/test-00000-of-00001.parquet",
    "sha256": "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341",
}
KEY = {
    "cancel_transfer": "A",
    "change_pin": "B",
    "lost_or_stolen_card": "C",
    "terminate_account": "D",
}
QUESTION = """Classify the customer message. Reply with exactly one letter, A, B, C or D.
A. Cancel a transfer
B. Change a PIN
C. Report a lost or stolen card
D. Close an account

Customer message
{}"""


def calls(table, batch):
    names = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"][
        "names"
    ]
    rows = []
    for item in table.to_pylist():
        label = names[item["label"]]
        if label in KEY:
            rows.append((item["text"].strip(), KEY[label]))
    if (
        Counter(y for _, y in rows) != {c: 40 for c in KEY.values()}
        or len(set(p for p, _ in rows)) != 160
    ):
        raise ValueError("Unexpected label counts or duplicate questions")
    rows.sort(key=lambda row: hashlib.sha256(("routing-1/" + row[0]).encode()).digest())
    for i in range(0, len(rows), batch):
        group = rows[i : i + batch]
        yield {
            "prompts": [QUESTION.format(p) for p, _ in group],
            "checks": [{"exact": y} for _, y in group],
            "max_tokens": 4,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("assets"))
    p.add_argument("--batch", type=int, required=True, choices=[1, 4])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    import pyarrow.parquet as pq

    fetch(args.data, "banking.parquet", BANKING)
    table = pq.read_table(args.data / "banking.parquet")
    raw = "".join(json.dumps(r) + "\n" for r in calls(table, args.batch)).encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.read_bytes() != raw:
        raise FileExistsError("Use another output path")
    args.out.write_bytes(raw)
    print(args.out, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
