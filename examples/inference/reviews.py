"""Build one reproducible, labeled workload from UCI's Yelp review sentences.

Kotzias (2015), Sentiment Labelled Sentences, doi:10.24432/C57604, CC BY 4.0.
No package imports, model calls or external labeler are needed.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from .fetch import fetch
else:
    from fetch import fetch

SOURCE = {
    "url": "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip",
    "sha256": "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343",
}
LABELS = {"0": "negative", "1": "positive"}
SPLITS = (("tune", 32), ("verify", 32), ("audit", 32), ("replay", 128))
PROMPT = """Classify the sentiment of this restaurant review. Reply with one word in lowercase, either positive or negative.

Review: We loved our meal and the staff were very kind.
Sentiment: positive

Review: They served us cold soup and forgot the drinks.
Sentiment: negative

Review: {}
Sentiment:"""


def _rank(tag, text):
    return sha256(("kernellab-reviews-v1/" + tag + "/" + text).encode()).digest()


def partition(lines, *, extra=False, varying=False):
    """Deduplicate first. Balance each split and shuffle its rows independently."""
    records = {}
    for line in lines:
        review, label = line.rsplit("\t", 1)
        review = review.strip()
        key = " ".join(review.casefold().split())
        if not key or label not in LABELS or "<|" in review:
            raise ValueError("Unexpected review or label")
        if key in records and records[key][1] != label:
            raise ValueError("Duplicate review with conflicting labels")
        records.setdefault(key, (review, label))
    pools = {label: [] for label in LABELS}
    for key in sorted(records, key=lambda text: _rank("partition", text)):
        review, label = records[key]
        pools[label].append((review, LABELS[label]))
    offset = 0
    splits = SPLITS
    if extra or varying:
        splits += (("clients", 256),)
    if varying:
        splits += (("varying", 256),)
    for name, n in splits:
        rows = [row for pool in pools.values() for row in pool[offset : offset + n // 2]]
        if len(rows) != n:
            raise ValueError("Too few unique reviews for the requested splits")
        yield name, sorted(rows, key=lambda row: _rank(name, row[0]))
        offset += n // 2


def build(lines, batch=4, *, extra=False, varying=False):
    if batch not in (1, 4):
        raise ValueError("Choose one or four reviews per call")
    files = {"selection": [], "replay": []}
    for split, items in partition(lines, extra=extra, varying=varying):
        target = "selection" if split in ("tune", "verify", "audit") else split
        files.setdefault(target, [])
        for start in range(0, len(items), batch):
            group = items[start : start + batch]
            call = {
                "prompts": [PROMPT.format(q) for q, _ in group],
                "checks": [{"exact": label} for _, label in group],
                "max_tokens": 6,
            }
            if target == "selection":
                call["split"] = split
            files[target].append(call)
    return {
        name: "".join(json.dumps(row) + "\n" for row in rows).encode()
        for name, rows in files.items()
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("assets"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--batch", type=int, default=4, choices=(1, 4))
    cli.add_argument(
        "--extra",
        action="store_true",
        help="Also write clients.jsonl with the next 256 disjoint reviews",
    )
    cli.add_argument(
        "--varying",
        action="store_true",
        help="Include clients.jsonl and another 256 disjoint reviews in varying.jsonl",
    )
    args = cli.parse_args()
    fetch(args.data, "sentiment.zip", SOURCE)
    with ZipFile(args.data / "sentiment.zip") as archive:
        raw = archive.read("sentiment labelled sentences/yelp_labelled.txt")
    files = build(
        raw.decode("utf-8").splitlines(), args.batch, extra=args.extra, varying=args.varying
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = args.out / f"{name}.jsonl"
        if path.exists() and path.read_bytes() != data:
            cli.error("Choose a new output directory")
    for name, data in files.items():
        path = args.out / f"{name}.jsonl"
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        print(path, sha256(data).hexdigest())


if __name__ == "__main__":
    main()
