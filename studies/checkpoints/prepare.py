"""Read cloze accuracy from the pinned checkpoint archive without extracting paths."""

import io
import tarfile
from pathlib import Path
import sys
import math
import json
from source import checkpoints, need, load, save, R, sha

TASKS = ["arc_challenge", "arc_easy", "boolq", "hellaswag", "winogrande"]


def digest(x):
    return sha(json.dumps(x, sort_keys=True, separators=(",", ":")).encode())


def build(folder):
    panels = {task: {} for task in TASKS}
    anchors = {}
    for step, blob in checkpoints(folder):
        stat = {}
        outputs = {}
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r|gz") as t:
            for member in t:
                if not member.isfile():
                    continue
                key = member.name.removeprefix(f"step-{step}/")
                task, sep, tail = key.partition("-")
                if task not in TASKS:
                    continue
                need(member.size < 100000000 and sep, "Archive size")
                if tail == "metrics.json":
                    doc = json.loads(t.extractfile(member).read())
                    need(doc["task_name"] == task and task not in stat, "Metadata")
                    stat[task] = doc
                if tail == "predictions.jsonl":
                    rows = {}
                    for line in t.extractfile(member):
                        x = json.loads(line)
                        m = x["metrics"]
                        label = m["correct_choice"]
                        choice = m["predicted_index_per_char"]
                        hit = m["acc_per_char"]
                        need(
                            hit in (0, 1) and hit == int(choice == label),
                            "Prediction mismatch",
                        )
                        did = x["doc_id"]
                        need(did not in rows, "Duplicate item")
                        rows[did] = [x["native_id"], label, int(hit)]
                    need(task not in outputs, "Duplicate outputs")
                    outputs[task] = rows
        need(set(stat) == set(outputs) == set(TASKS), "Task missing")
        for task in TASKS:
            meta = stat[task]
            rows = outputs[task]
            indexed = sorted(rows)
            n = meta["num_instances"]
            need(len(rows) == n, "Wrong sample count")
            tag = digest([[i, rows[i][0], rows[i][1]] for i in indexed])
            need(
                anchors.setdefault(task, tag) == tag,
                "Changed IDs, answer key, or order",
            )
            bits = "".join(str(rows[i][-1]) for i in indexed)
            official = meta["metrics"]["acc_per_char"]
            need(
                math.isclose(official, bits.count("1") / n, abs_tol=1e-12),
                "Published accuracy differs",
            )
            panels[task][str(step)] = dict(
                n=n,
                bits=bits,
                score=official,
                question_key_digest=tag,
                model_hash=meta["model_hash"],
                task_hash=meta["task_hash"],
            )
        print("Verified step", step, flush=True)
    for task in TASKS:
        need(
            set(panels[task]) == set(load(R / "prefix.json")["members"]),
            "Step coverage",
        )
    save(R / "panels.json", panels)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
