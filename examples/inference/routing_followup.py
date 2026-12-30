"""An exploratory second input format for the same four support queues.

Use only fresh messages from the training partition. This sample is a diagnostic
after seeing the original test results. It is not a second official test set.
Dataset by PolyAI (BANKING77, CC BY 4.0). No model is trained here.
"""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path

from fetch import fetch
from routing import BANKING

TRAIN = {
    "url": BANKING["url"].replace("/test-", "/train-"),
    "sha256": "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a",
}
QUEUES = {
    "cancel_transfer": "transfer",
    "change_pin": "pin",
    "lost_or_stolen_card": "card",
    "terminate_account": "account",
}
FORMAT = """Choose the right support team for a customer message. Reply with only one lowercase word.

transfer = stop or cancel a money transfer
pin = change the PIN code
card = report a lost or stolen card
account = close an account

Message: I sent a payment to the wrong person and need to stop the transfer.
Team: transfer
Message: I can't find my debit card anywhere.
Team: card
Message: Please close my account for good.
Team: account
Message: How can I set a new PIN number?
Team: pin

Message: {}
Team:"""


def key(text):
    return hashlib.sha256(("support-followup-1/" + text).encode()).digest()


def normal(text):
    return " ".join(text.casefold().split())


def cases(train, test):
    excluded = {normal(t) for t in test.column("text").to_pylist()}
    labels = json.loads(train.schema.metadata[b"huggingface"])["info"]["features"]["label"][
        "names"
    ]
    counts = Counter(normal(t) for t in train.column("text").to_pylist())
    examples = []
    for label, answer in QUEUES.items():
        candidates = [
            row["text"].strip()
            for row in train.to_pylist()
            if labels[row["label"]] == label
            and normal(row["text"]) not in excluded
            and counts[normal(row["text"])] == 1
        ]
        sample = sorted(candidates, key=key)[:16]
        if len(sample) != 16:
            raise ValueError("Missing examples")
        examples.extend((FORMAT.format(t), answer) for t in sample)
    return sorted(examples, key=lambda r: key(r[0]))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("assets"))
    p.add_argument("--batch", type=int, choices=[1, 4], required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    import pyarrow.parquet as pq

    fetch(args.data, "banking.parquet", BANKING)
    fetch(args.data, "banking-train.parquet", TRAIN)
    data = cases(
        pq.read_table(args.data / "banking-train.parquet"),
        pq.read_table(args.data / "banking.parquet"),
    )
    rows = []
    for i in range(0, len(data), args.batch):
        group = data[i : i + args.batch]
        rows.append(
            {
                "prompts": [t for t, _ in group],
                "checks": [{"exact": y} for _, y in group],
                "max_tokens": 4,
            }
        )
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.read_bytes() != raw:
        raise FileExistsError("Use another output path")
    args.out.write_bytes(raw)
    print(args.out, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
