"""Independent scoring replay with original methods from the SHA-256 pinned PyPI wheel.

We use the wheel's method bodies, with a plain base class and no registry decorators.
The exact_hash check precedes parsing the release. No task-provided code is executed.
"""

from __future__ import annotations
import ast
import json
import re
import hashlib
import sys
import zipfile
from pathlib import Path
from variant import MODEL, EOS, LOGITS, pins, TAG
from itertools import product
from collections import Counter

R = Path(__file__).resolve().parent


def check(x, msg):
    if not x:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dump(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def pinned_methods(base):
    f = base / "lm_eval.whl"
    from io import BytesIO

    data = f.read_bytes()
    check(
        sha(data) == "5daaa1973bf874005f64f28d3834b875f6886f0d6475878e6a6c821994a5286a",
        "Unexpected lm_eval wheel",
    )
    methods = []
    fingerprints = {}
    with zipfile.ZipFile(BytesIO(data)) as z:
        for mod, cls in [
            ("extraction", "RegexFilter"),
            ("selection", "TakeFirstFilter"),
        ]:
            name = f"lm_eval/filters/{mod}.py"
            s = z.read(name)
            fingerprints[name] = sha(s)
            code = ast.parse(s)
            item = next(
                n for n in code.body if isinstance(n, ast.ClassDef) and n.name == cls
            )
            item.decorator_list = []
            item.bases = []
            check(
                [n.name for n in item.body if isinstance(n, ast.FunctionDef)]
                == ["__init__", "apply"],
                "Unexpected methods",
            )
            env = {"re": re, "__name__": "pinned_reference"}
            exec(compile(ast.Module(body=[item], type_ignores=[]), name, "exec"), env)
            methods.append(env[cls])
    return methods, fingerprints


def original(base):
    from tokenizers import Tokenizer

    pin = pins()
    k = MODEL + "/tokenizer.json"
    check(sha((base / k).read_bytes()) == pin[k]["sha256"], "Tokenizer mismatch")
    tok = Tokenizer.from_file(str(base / k))
    (Regex, Take), src = pinned_methods(base)
    first = Regex(regex_pattern="([ABCD])")
    second = Take()

    def reader(batch):
        strings = [
            [tok.decode(x, skip_special_tokens=True).split("</s>", 1)[0]] for x in batch
        ]
        docs = [{} for _ in batch]
        return list(second.apply(first.apply(strings, docs), docs))

    return reader, tok, src


def audit_questions(base, tok):
    """Independent plain zero-shot template render and answer mapping."""
    import yaml
    from jinja2 import Environment, StrictUndefined

    env = Environment(undefined=StrictUndefined, keep_trailing_newline=True)
    qfile = (base / "redux.json").read_bytes()
    check(
        sha(qfile)
        == "4ef2c88f79ec17b24d29fe4bdf866939e86314dbc9ae5b14eef4b7d53e36034b",
        "Question source",
    )
    db = {row["id"]: row for row in json.loads(qfile)}
    spec = json.loads((R / "inputs.json").read_bytes())
    inventory = json.loads((R / "sources.json").read_bytes())
    wheeldata = (base / "lm_eval.whl").read_bytes()
    check(
        sha(wheeldata)
        == "5daaa1973bf874005f64f28d3834b875f6886f0d6475878e6a6c821994a5286a",
        "Wheel",
    )
    from io import BytesIO

    root = "lm_eval/tasks/mmlu-redux/generative/"
    all_inputs = {}
    from tokenizers import Tokenizer

    selector = Tokenizer.from_file(str(base / "SmolLM2-135M-Instruct/tokenizer.json"))
    questions = {}
    with zipfile.ZipFile(BytesIO(wheeldata)) as z:
        common = yaml.safe_load(z.read(root + "_default_template_yaml"))
        q = env.from_string(common["doc_to_text"])
        y = env.from_string(common["doc_to_target"])
        for sub in inventory:
            item = yaml.safe_load(z.read(root + "mmlu_" + sub + ".yaml"))
            check(
                item["dataset_name"] == sub
                and item["include"] == "_default_template_yaml",
                "Wrong subject",
            )
            desc = env.from_string(item["description"])
            rows = []
            for candidate in db.values():
                if candidate["subject"] != sub:
                    continue
                text = desc.render(**candidate) + q.render(**candidate)
                questions[candidate["id"]] = text
                ids = selector.encode(text, add_special_tokens=False).ids
                if len(ids) <= 384:
                    rows.append(
                        dict(
                            id=candidate["id"],
                            target=y.render(**candidate),
                            n=len(ids),
                            prompt_hash=sha(text.encode()),
                            ids_hash=sha(dump(ids)),
                        )
                    )
            rows.sort(key=lambda x: sha(("kl.eval.1/" + x["id"]).encode()))
            all_inputs[sub] = rows
    for split, a, b in [("development", 0, 4), ("test", 4, 36)]:
        items = [r for sub in sorted(all_inputs) for r in all_inputs[sub][a:b]]
        check(
            sorted(items, key=lambda d: d["n"]) == spec[split],
            "Native string rendering or split differs",
        )
    rendered = json.loads((R / "chat.json").read_bytes())[TAG]
    system = (
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        if TAG == "qwen"
        else "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
    )
    for key in spec:
        for item, r in zip(spec[key], rendered[key], strict=True):
            text = (
                "<|im_start|>system\n"
                + system
                + "<|im_end|>\n<|im_start|>user\n"
                + questions[item["id"]]
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
            y = tok.encode(text, add_special_tokens=False).ids
            check(
                r
                == dict(
                    id=item["id"],
                    target=item["target"],
                    n=len(y),
                    prompt_hash=sha(text.encode()),
                    ids_hash=sha(dump(y)),
                ),
                "Native chat rendering mismatch",
            )
    return {k: len(v) for k, v in spec.items()}


def lexical_table(reader, tok):
    # Original release applied to every singleton. Empty/special tokens must not
    # trigger the table. The stop marker contains none of the target ASCII letters.
    n = LOGITS
    bits = []
    for start in range(0, n, 512):
        bits.extend(
            x != "[invalid]"
            for x in reader([[j] for j in range(start, min(n, start + 512))])
        )
    return dict(size=n, marked=sum(bits), sha256=sha(dump(bits)))


def challenge(base):
    reader, tok, src = original(base)
    seen = []

    def update(s):
        y = reader([s])
        for n in range(1, len(s) + 1):
            if reader([s[:n]]) != ["[invalid]"]:
                check(reader([s[:n]]) == y, "Early result was not final")
                break

    continuation = tok.encode(" The answer is D", add_special_tokens=False).ids
    check(
        reader([continuation[:1], continuation]) == ["[invalid]", "D"],
        "Expected an actual late decision",
    )
    ids = tok.encode("Answer: D", add_special_tokens=False).ids
    check(reader([ids]) == ["A"], "The first capital is A")
    chunks = [
        "",
        "A",
        "C",
        "D",
        "B",
        "Apple",
        "Because",
        "É",
        "ò",
        "Z",
        "🌱",
        " ",
        "</s>",
        "</",
        "s>",
        "\n",
    ]
    for a, b, c in product(chunks, repeat=3):
        s = tok.encode(a + b + c, add_special_tokens=False).ids
        update(s)
        seen.append(s)
    return dict(
        source_sha256=src,
        parsed_sequences=len(seen),
        rendered=audit_questions(base, tok),
        tokens=lexical_table(reader, tok),
        nonempty_sequences=sum(bool(x) for x in seen),
        late_example_ids=continuation,
    )


def verify(base, raw, dest):
    reader, tok, src = original(base)
    manifest = json.loads((R / "inputs.json").read_bytes())
    expected = {r["id"]: r["target"] for r in manifest["test"]}
    table = lexical_table(reader, tok)
    freq = Counter()
    seen = {}
    digests = {}
    c = json.loads((R / "config.json").read_bytes())
    for p in range(c["processes"]):
        f = raw / f"p{p}.jsonl"
        digests[f.name] = sha(f.read_bytes())
        rows = [json.loads(s) for s in f.read_text().splitlines()]
        check(
            rows[0]["setup"]["table"] == table["sha256"],
            "Compiled table differs from released scorer",
        )
        covered = []
        check(rows[-1]["kind"] == "complete", "Missing footer")
        for r in rows:
            if r["kind"] != "pair":
                continue
            ids = r["ids"]
            covered += ids
            truth = [expected[i] for i in ids]
            base_scores = reader(r["tokens"]["full"])
            check(base_scores == r["pred"]["full"], "Full scorer")
            check(
                r["cap1"] == reader([q[:1] for q in r["tokens"]["full"]]),
                "One-token scorer",
            )
            for arm in c["arms"]:
                outs = r["tokens"][arm]
                y = reader(outs)
                check(
                    [tok.decode(v, skip_special_tokens=True) for v in outs]
                    == r["texts"][arm],
                    "Decoded texts",
                )
                check(y == r["pred"][arm] == base_scores, "Prediction mismatch")
                check(
                    [a == b for a, b in zip(y, truth, strict=True)] == r["scores"][arm],
                    "Metric mismatch",
                )
                for uid, s, full in zip(ids, outs, r["tokens"]["full"], strict=True):
                    if arm == "full":
                        check(
                            seen.setdefault(uid, full) == full,
                            "Repeated full token drift",
                        )
                    # HF pads an inactive lane with EOS. Compare through the first
                    # decisive generated token, including all bytes of that token.
                    m = len(full)
                    for k in range(1, len(full) + 1):
                        if (
                            full[k - 1] == EOS
                            or "</s>" in tok.decode(full[:k], skip_special_tokens=True)
                            or reader([full[:k]]) != ["[invalid]"]
                        ):
                            m = k
                            break
                    check(s[:m] == full[:m], "Decisive prefix mismatch")
                freq["scored_requests"] += len(ids)
                freq["job_results"] += 1
        check(sorted(covered) == sorted(expected), "Coverage")
    freq["distinct_questions"] = len(seen)
    result = dict(
        verified=bool(seen),
        mismatches=0,
        script_sha256=sha(Path(__file__).read_bytes()),
        source_sha256=src,
        files=digests,
        totals=freq,
        challenge=challenge(base),
    )
    with dest.open("xb") as g:
        g.write(dump(result))
    print(dict(freq), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(challenge(Path(sys.argv[1])))
    else:
        verify(*map(Path, sys.argv[1:]))
