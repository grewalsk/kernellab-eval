"""Choose a fresh test on the public questions before executing the library."""

import hashlib
import json
import sys
from pathlib import Path
from itertools import chain

R = Path(__file__).resolve().parent
H = R.parent / "harness"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def pack(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode()


def read(p):
    return json.loads(Path(p).read_bytes())


def write(p, obj):
    with p.open("xb") as f:
        f.write(pack(obj))


def choose(base):
    from tokenizers import Tokenizer

    sys.path.insert(0, str(H))
    from scorer import make_prompts, scan, records, prompt

    cfg, scan_info = scan(base)
    docs = records(base)
    templates = make_prompts(cfg)
    earlier = read(H / "inputs.json")
    used = {v["id"] for v in chain(*earlier.values())}
    need(len(used) == 216, "Wrong earlier panel")
    pin = read(H.parent / "arc/assets.json")
    file = "SmolLM2-135M-Instruct/tokenizer.json"
    need(sha((base / file).read_bytes()) == pin[file]["sha256"], "Tokenizer")
    tok = Tokenizer.from_file(str(base / file))
    test = {}
    for key in sorted(cfg):
        eligible = []
        for uid, row in docs.items():
            if row["subject"] != key or uid in used:
                continue
            text = prompt(templates, row)
            if len(tok.encode(text, add_special_tokens=False).ids) > 384:
                continue
            eligible.append(dict(id=uid, target="ABCD"[row["answer"]]))
        eligible.sort(key=lambda v: sha(("kl.harness.2/" + v["id"]).encode()))
        need(len(eligible) >= 16, key)
        test[key] = eligible[:16]
    holdout = {r["id"] for batch in test.values() for r in batch}
    need(len(holdout) == 96 and not (holdout & used), "Overlap or sample size")
    warm = [
        dict(id=v["id"], target=v["target"])
        for v in earlier["test"]
        if v["id"].startswith("sociology/")
    ][:16]
    return dict(test=test, warm=warm)


if __name__ == "__main__":
    target = R / "panel.json"
    p = choose(Path(sys.argv[1]))
    if target.exists():
        need(p == read(target), "Sample changed")
    else:
        write(target, p)
    print("New questions", sum(map(len, p["test"].values())), sha(pack(p)))
