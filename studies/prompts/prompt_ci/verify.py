"""Replay all observed generated token IDs through the published filter methods."""

import os
from pathlib import Path
from collections import Counter
import sys
import json
from design import check, need, write, read, sha, N, INTEGRATION

sys.path.insert(0, str(INTEGRATION.parent / "harness"))
os.environ["KL_MODEL"] = "qwen"
from reference import original


def verify(base, raw):
    reader, tok, source = original(base)
    key = check()
    panel = read(INTEGRATION / "panel.json")["test"]
    observed = {}
    counts = Counter()
    for i in range(N):
        path = raw / f"p{i}.jsonl"
        data = [json.loads(s) for s in path.read_text().splitlines()]
        need(
            data[0]["lock"] == key and data[-1]["kind"] == "end" and len(data) == 11,
            "Incomplete run",
        )
        observed[path.name] = sha(path.read_bytes())
        for row in data[1:-1]:
            for name, r in row["visits"]:
                full = panel[name]
                truth = {x["id"]: x["target"] for x in full}
                need(
                    r["ids"] == list(truth)
                    and sorted(r["model_order"]) == sorted(truth),
                    "Question membership",
                )
                labels = reader(r["tokens"])
                lookup = dict(zip(r["model_order"], labels, strict=True))
                texts = {
                    uid: tok.decode(seq, skip_special_tokens=True).split("</s>", 1)[0]
                    for uid, seq in zip(r["model_order"], r["tokens"], strict=True)
                }
                hits = [lookup[uid] == target for uid, target in truth.items()]
                need(
                    r["labels"] == [lookup[uid] for uid in truth]
                    and hits == r["correct"]
                    and r["metric"] == sum(hits) / len(hits)
                    and r["texts"] == [texts[uid] for uid in truth],
                    "Scorer disagreement",
                )
                counts[row["route"]] += len(hits)
    return dict(
        verified=True,
        mismatches=0,
        lock=key,
        source=source,
        counts=counts,
        files=observed,
        script=sha(Path(__file__).read_bytes()),
    )


if __name__ == "__main__":
    result = verify(Path(sys.argv[1]), Path(sys.argv[2]))
    write(Path(sys.argv[3]), result)
    print("Rechecked", result["counts"])
