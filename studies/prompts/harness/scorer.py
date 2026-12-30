"""Read a pinned task definition. No code is loaded from dataset or task YAML."""

import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile
from prepare_data import load, sha, need, pack

WHEEL = "5daaa1973bf874005f64f28d3834b875f6886f0d6475878e6a6c821994a5286a"
TABLE = "4ef2c88f79ec17b24d29fe4bdf866939e86314dbc9ae5b14eef4b7d53e36034b"
MODEL = "SmolLM2-135M-Instruct"
FAMILIES = ("mmlu-redux", "mmlu-redux-spanish")
SUBJECTS = tuple(load("sources.json"))
PATTERN = "([ABCD])"
MISSING = "[invalid]"


def wheel(base):
    f = base / "lm_eval.whl"
    need(sha(f.read_bytes()) == WHEEL, "Unrecognized lm_eval release")
    return ZipFile(f)


def extract_rule(cfg):
    """Refuse last-match, multiple scorers, hidden execution and modified stops."""
    if type(cfg) is not dict or cfg.get("output_type") != "generate_until":
        return None
    if cfg.get("generation_kwargs") != {"until": ["</s>"]}:
        return None
    if cfg.get("filter_list") != [
        dict(
            name="default",
            filter=[
                dict(function="regex", regex_pattern=PATTERN),
                dict(function="take_first"),
            ],
        )
    ]:
        return None
    if cfg.get("metric_list") != [
        dict(
            metric="exact_match",
            aggregation="mean",
            higher_is_better=True,
            ignore_case=True,
            ignore_punctuation=True,
        )
    ]:
        return None
    if set(cfg) - {
        "dataset_path",
        "test_split",
        "dataset_kwargs",
        "doc_to_text",
        "doc_to_target",
        "target_delimiter",
        "generation_kwargs",
        "metric_list",
        "metadata",
        "output_type",
        "filter_list",
        "dataset_name",
        "description",
        "tag",
        "include",
        "task",
        "task_alias",
    }:
        return None
    return PATTERN


def scan(base):
    import yaml

    candidates = {}
    selected = {}
    reject = []
    with wheel(base) as zipf:
        for family in FAMILIES:
            root = f"lm_eval/tasks/{family}/generative/"
            cfgs = []
            for name in sorted(zipf.namelist()):
                if not (name.startswith(root + "mmlu_") and name.endswith(".yaml")):
                    continue
                item = yaml.safe_load(zipf.read(name))
                filename = item["include"]
                if filename not in (
                    "_default_template_yaml",
                    "_default_template_spanish_yaml",
                ):
                    raise ValueError(filename)
                parent = yaml.safe_load(zipf.read(root + filename))
                cfg = {**parent, **item}
                if not extract_rule(cfg):
                    reject.append(name)
                    continue
                name = cfg["task"]
                cfgs.append(name)
                if family == "mmlu-redux" and cfg["dataset_name"] in SUBJECTS:
                    selected[cfg["dataset_name"]] = cfg
            candidates[family] = cfgs
    need(set(selected) == set(SUBJECTS), "Missing eligible subject")
    return selected, dict(
        wheel_sha256=WHEEL,
        rule=PATTERN,
        scanned_families=list(FAMILIES),
        recognized_tasks=candidates,
        unsupported=reject,
    )


def records(base):
    data = (base / "redux.json").read_bytes()
    need(sha(data) == TABLE, "Unexpected rows")
    return {r["id"]: r for r in json.loads(data)}


def make_prompts(config):
    from jinja2.sandbox import SandboxedEnvironment

    j = SandboxedEnvironment(autoescape=False)
    return {
        k: j.from_string(v["description"] + v["doc_to_text"]) for k, v in config.items()
    }


def prompt(templates, row):
    return templates[row["subject"]].render(
        question=row["question"], choices=row["choices"]
    )


def local_score(text):
    hit = re.search(PATTERN, text.split("</s>", 1)[0])
    return hit[1] if hit else MISSING


def prepare(base):
    from tokenizers import Tokenizer

    pins = load("../arc/assets.json")
    file = MODEL + "/tokenizer.json"
    need(
        sha((base / file).read_bytes()) == pins[file]["sha256"], "Unexpected tokenizer"
    )
    tok = Tokenizer.from_file(str(base / file))
    configs, info = scan(base)
    db = records(base)
    temp = make_prompts(configs)
    by_subject = {}
    for row in db.values():
        text = prompt(temp, row)
        ids = tok.encode(text, add_special_tokens=False).ids
        by_subject.setdefault(row["subject"], []).append(
            dict(
                id=row["id"],
                prompt_hash=sha(text.encode()),
                ids_hash=sha(pack(ids)),
                n=len(ids),
                target="ABCD"[row["answer"]],
            )
        )
    info["subjects"] = {}
    sets = {"development": [], "test": []}
    for subject in SUBJECTS:
        ordered = sorted(
            by_subject[subject], key=lambda r: sha(("kl.eval.1/" + r["id"]).encode())
        )
        eligible = [r for r in ordered if r["n"] <= 384]
        info["subjects"][subject] = dict(
            total=len(ordered),
            eligible=len(eligible),
            minimum=min(r["n"] for r in ordered),
            maximum=max(r["n"] for r in ordered),
        )
        need(len(eligible) >= 36, subject + " has too few")
        sets["development"] += eligible[:4]
        sets["test"] += eligible[4:36]
    for key, items in sets.items():
        sets[key] = sorted(items, key=lambda r: r["n"])
    need(
        len({r["ids_hash"] for a in sets.values() for r in a})
        == sum(len(a) for a in sets.values()),
        "Duplicate prompts",
    )
    return info, sets


if __name__ == "__main__":
    base = Path(sys.argv[1])
    info, data = prepare(base)
    print({k: len(v) for k, v in info["recognized_tasks"].items()})
    print(info["subjects"])
    for name, obj in [("scan", info), ("inputs", data)]:
        dest = Path(__file__).with_name(name + ".json")
        if dest.exists():
            need(load(name + ".json") == obj, "Source drift")
        else:
            dest.write_bytes(pack(obj))
