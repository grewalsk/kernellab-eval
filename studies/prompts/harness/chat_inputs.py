"""Freeze IDs for both official single-user chat templates on the same questions."""

import json
import sys
from pathlib import Path
from jinja2.sandbox import SandboxedEnvironment
from tokenizers import Tokenizer
from prepare_data import ROOT, sha, pack, load, need
from scorer import scan, records, make_prompts, prompt


def build(base):
    cfg, _ = scan(base)
    templates = make_prompts(cfg)
    db = records(base)
    static = load("inputs.json")
    out = {}
    for k, model in [
        ("smol", "SmolLM2-135M-Instruct"),
        ("qwen", "Qwen2.5-0.5B-Instruct"),
    ]:
        folder = base / model
        meta = load("qwen.json" if k == "qwen" else "../arc/assets.json")
        for f in ["tokenizer_config.json", "tokenizer.json"]:
            need(
                sha((folder / f).read_bytes()) == meta[model + "/" + f]["sha256"],
                "Tokenizer",
            )
        spec = json.loads((folder / "tokenizer_config.json").read_bytes())
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        j = SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        t = j.from_string(spec["chat_template"])
        out[k] = {}
        for name, panel in static.items():
            items = []
            for row in panel:
                text = prompt(templates, db[row["id"]])
                need(sha(text.encode()) == row["prompt_hash"], "Question changed")
                chat = t.render(
                    messages=[dict(role="user", content=text)],
                    add_generation_prompt=True,
                )
                ids = tok.encode(chat, add_special_tokens=False).ids
                items.append(
                    dict(
                        id=row["id"],
                        target=row["target"],
                        n=len(ids),
                        prompt_hash=sha(chat.encode()),
                        ids_hash=sha(pack(ids)),
                    )
                )
            out[k][name] = items
    return out


if __name__ == "__main__":
    obj = build(Path(sys.argv[1]))
    dest = ROOT / "chat.json"
    if dest.exists():
        need(obj == load("chat.json"), "Changed chat inputs")
    else:
        dest.write_bytes(pack(obj))
    for k, d in obj.items():
        print(k, len(d["test"]), max(r["n"] for r in d["test"]), sha(pack(d)))
