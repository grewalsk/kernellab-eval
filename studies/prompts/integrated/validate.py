"""Independent replay of recorded, sorted model output with the published filter classes."""

import sys
import os
import json
from pathlib import Path
from collections import Counter
from panel import R, H, read, write, sha, pack, need, choose
from schedule import check, order, ARMS, REPEATS

sys.path.insert(0, str(H))
os.environ["KL_MODEL"] = "qwen"
from reference import original, lexical_table
from variant import EOS


def validate(base, raw, out):
    spec = check()
    reader, tok, source = original(base)
    grid = lexical_table(reader, tok)
    panel = choose(base)
    need(read(R / "panel.json") == panel, "Questions")
    hashes = {}
    counts = Counter()
    full_seen = {}
    cap_diff = {}
    for p in range(REPEATS):
        path = raw / f"p{p}.jsonl"
        hashes[path.name] = sha(path.read_bytes())
        lines = [json.loads(s) for s in path.read_text().splitlines()]
        need(
            lines[0]["lock"] == spec and lines[0]["table"] == grid["sha256"], "Metadata"
        )
        need(lines[-1]["kind"] == "end", "Missing footer")
        for row, (key, scheduled) in zip(lines[1:-1], order(p), strict=True):
            need(row["key"] == key and row["order"] == scheduled, "Order")
            items = panel["test"][key]
            truth = {r["id"]: r["target"] for r in items}
            runs = row["data"]
            full = runs["full"]
            need(
                full["ids"] == list(truth)
                and sorted(full["model_order"]) == sorted(truth),
                "IDs",
            )
            for a in ARMS:
                r = runs[a]
                need(
                    all(
                        r[k] == full[k]
                        for k in ["ids", "prompt_sha256", "input_sha256", "model_order"]
                    ),
                    "Prompt changed",
                )
                outputs = reader(r["tokens"])
                trans = dict(zip(r["model_order"], outputs, strict=True))
                labels = [trans[uid] for uid in truth]
                texts = dict(
                    zip(
                        r["model_order"],
                        [
                            tok.decode(x, skip_special_tokens=True).split("</s>", 1)[0]
                            for x in r["tokens"]
                        ],
                        strict=True,
                    )
                )
                need([texts[uid] for uid in truth] == r["texts"], "Decoded strings")
                bits = [trans[uid] == t for uid, t in truth.items()]
                need(
                    labels == r["labels"]
                    and bits == r["correct"]
                    and r["metric"] == sum(bits) / len(bits),
                    "Official filter or metric differs",
                )
                if a != "cap":
                    need(
                        labels == full["labels"]
                        and bits == full["correct"]
                        and r["metric"] == full["metric"],
                        "Label or metric divergence",
                    )
                for uid, y, x in zip(
                    full["model_order"], r["tokens"], full["tokens"], strict=True
                ):
                    need(
                        full_seen.setdefault(uid, x) == x, "Repeated full output drift"
                    )
                    upto = len(x)
                    for j in range(1, len(x) + 1):
                        if (
                            x[j - 1] == EOS
                            or "</s>" in tok.decode(x[:j], skip_special_tokens=True)
                            or reader([x[:j]]) != ["[invalid]"]
                        ):
                            upto = j
                            break
                    if a == "cap":
                        need(y == x[:1], "One-token mismatch")
                        ch = reader([x])[0] != trans[uid]
                        need(cap_diff.setdefault(uid, ch) == ch, "Cap inconsistency")
                    else:
                        need(y[:upto] == x[:upto], "Decisive prefix")
                    counts[a] += 1
    need(
        len(full_seen) == len(cap_diff) == 96
        and set(counts.values()) == {96 * REPEATS},
        "Coverage",
    )
    receipt = dict(
        verified=True,
        files=hashes,
        script=sha(Path(__file__).read_bytes()),
        lock=spec,
        filter_files=source,
        totals=counts,
        table=grid,
        unique=len(full_seen),
        cap_changed=sum(cap_diff.values()),
        mismatches=0,
        full_hashes={uid: sha(pack(t)) for uid, t in full_seen.items()},
    )
    write(out, receipt)
    print("Reference", counts, "Different first-token answers", receipt["cap_changed"])


if __name__ == "__main__":
    validate(*map(Path, sys.argv[1:]))
