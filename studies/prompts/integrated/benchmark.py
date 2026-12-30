"""Test an opt-in score-only stop in lm_eval.evaluator.evaluate.
The adapter changes only the generate stopping hook for this local, dedicated model.
"""

import os
import sys
import time
import copy
import logging
import hashlib
import platform
from pathlib import Path
from importlib.metadata import version
from datetime import datetime, timezone
from contextlib import contextmanager
from panel import R, H, need, read, pack, sha
from schedule import check, order, ARMS, REPEATS

sys.path.insert(0, str(H))
os.environ["KL_MODEL"] = "qwen"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_EVALUATE_OFFLINE"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
import torch
import datasets
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
from lm_eval.api.task import ConfigurableTask
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StopStringCriteria,
    StoppingCriteriaList,
)
from scorer import scan, records, extract_rule, PATTERN
from variant import MODEL, LOGITS, EOS, pins
from adapter import compile_filter, OPT_IN

now = time.perf_counter_ns


def utc():
    return datetime.now(timezone.utc).isoformat()


def installed(base):
    import zipfile
    import lm_eval

    need(version("lm-eval") == "0.4.13", "Expected pinned release")
    folder = Path(lm_eval.__file__).parent
    wheel = base / "lm_eval.whl"
    need(sha(wheel.read_bytes()) == read(H / "pin.json")["sha256"], "Wrong release")
    count = 0
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            if name.startswith("lm_eval/") and name.endswith(".py"):
                need(
                    (folder.parent / name).read_bytes() == z.read(name),
                    "Installed source drift",
                )
                count += 1
    return count


class LocalTask(ConfigurableTask):
    """Only the dataset loader is replaced, no remote dataset code or changes to the scorer."""

    def __init__(self, cfg, table):
        self.local = table
        super().__init__(config=cfg)

    def download(self, *args, **kw):
        self.dataset = self.local


@contextmanager
def observe(model, mode, policies):
    need(mode in ARMS, "Unknown route")
    need("generate" not in vars(model), "Model instance already instrumented")
    orig = model.generate
    seen = []

    def generate(*args, **kw):
        need(not args and not seen, "One model batch required")
        inp = kw["input_ids"]
        need(
            len(inp) == 16
            and kw["max_length"] == inp.shape[1] + 256
            and kw.get("do_sample") is False,
            "Unexpected library configuration",
        )
        need(
            not kw.get("streamer")
            and kw.get("num_beams", 1) == 1
            and kw.get("use_cache"),
            "Unsupported options",
        )
        if mode in ("native", "auto"):
            # Keep the spelling of the answer in the downstream string. The
            # evaluator strips its own marker list, which must stay unchanged.
            kw["stopping_criteria"] = StoppingCriteriaList(
                [*kw["stopping_criteria"], policies[mode]]
            )
        if mode == "cap":
            kw["max_length"] = inp.shape[1] + 1
        output = orig(**kw)
        seen.append((inp, kw["attention_mask"], output))
        return output

    model.generate = generate
    try:
        yield seen
    finally:
        del model.generate


def init(base, dev):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    logging.disable(logging.WARNING)
    files = installed(base)
    cfg, _ = scan(base)
    need(all(extract_rule(v) == PATTERN for v in cfg.values()), "Unrecognized task")
    docs = records(base)
    current = read(R / "panel.json")
    batches = {"warm": current["warm"]}
    if not dev:
        batches.update(current["test"])
    data = {}
    for k, rows in batches.items():
        data[k] = datasets.DatasetDict(
            test=datasets.Dataset.from_list([docs[v["id"]] for v in rows])
        )
    for name, pin in pins().items():
        if name.startswith(MODEL + "/"):
            with (base / name).open("rb") as f:
                need(
                    hashlib.file_digest(f, "sha256").hexdigest() == pin["sha256"],
                    "Model drift",
                )
    tok = AutoTokenizer.from_pretrained(
        base / MODEL, local_files_only=True, trust_remote_code=False
    )
    tok.padding_side = "left"
    tok.pad_token_id = EOS
    model = AutoModelForCausalLM.from_pretrained(
        base / MODEL,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).eval()
    need(
        model.config.vocab_size == LOGITS and model.config.eos_token_id == EOS, "Model"
    )
    lm = HFLM(
        pretrained=model, tokenizer=tok, device="cpu", batch_size=16, logits_cache=False
    )
    need(
        lm.world_size == 1 and lm.max_gen_toks == 256 and lm.cache_hook.dbdict is None,
        "Runner",
    )
    t = now()
    native = StopStringCriteria(tok, ["A", "B", "C", "D"])
    native_time = now() - t
    t = now()
    auto = compile_filter(list(cfg.values()), tok, base, OPT_IN)
    auto_time = now() - t
    need(auto is not None, "No automatic stop")
    rates = dict(full=0, cap=0, native=native_time, auto=auto_time)
    return (
        (lm, model, cfg, data, batches, dict(native=native, auto=auto)),
        rates,
        sha(pack(auto.hits.tolist())),
        files,
    )


def job(ctx, key, mode):
    lm, model, cfg, data, batches, policies = ctx
    sub = "sociology" if key == "warm" else key
    label = cfg[sub]["task"]
    t = now()
    taskcfg = copy.deepcopy(cfg[sub])
    taskcfg.pop("include")
    taskcfg["num_fewshot"] = 0
    taskcfg["dataset_kwargs"] = {}
    task = LocalTask(taskcfg, data[key])
    task.set_fewshot_seed(0)
    with observe(model, mode, policies) as saved:
        answer = evaluator.evaluate(
            lm=lm,
            task_dict={"tasks": {label: task}, "groups": {}, "group_map": {}},
            log_samples=False,
            cache_requests=False,
            rewrite_requests_cache=False,
            bootstrap_iters=0,
            apply_chat_template=True,
            write_out=False,
        )
    dt = now() - t
    need(answer is not None and not answer.get("samples"), "No result or sample leak")
    need(len(saved) == 1, "Wrong batch count")
    x, mask, seq = saved[0]
    need(torch.equal(x, seq[:, : x.shape[1]]), "Changed input prefix")
    ids = [r["id"] for r in batches[key]]
    prompts = []
    pred = []
    texts = []
    for uid, req in zip(ids, task.instances, strict=True):
        need(
            req.doc["id"] == uid
            and len(req.resps) == 1
            and set(req.filtered_resps) == {"default"},
            "Unexpected response",
        )
        prompts.append(sha(req.args[0].encode()))
        pred.append(req.filtered_resps["default"])
        texts.append(req.resps[0])
    truth = [r["target"] for r in batches[key]]
    bits = [a == b for a, b in zip(pred, truth, strict=True)]
    metric = float(answer["results"][label]["exact_match,default"])
    need(metric == sum(bits) / len(bits), "Official metric")
    token_hashes = []
    for row, valid in zip(x.tolist(), mask.tolist(), strict=True):
        token_hashes.append(
            sha(pack([i for i, u in zip(row, valid, strict=True) if u]))
        )
    unsorted, unsorted_mask = lm.tok_batch_encode(
        [req.args[0] for req in task.instances],
        left_truncate_len=lm.max_length - lm.max_gen_toks,
        truncation=lm.truncation,
    )
    by_prompt = {
        sha(pack([i for i, m in zip(row, mask, strict=True) if m])): uid
        for uid, row, mask in zip(
            ids, unsorted.tolist(), unsorted_mask.tolist(), strict=True
        )
    }
    need(
        len(by_prompt) == len(ids) and set(by_prompt) == set(token_hashes),
        "Input mismatch",
    )
    return dict(
        model_order=[by_prompt[k] for k in token_hashes],
        elapsed_ns=dt,
        metric=metric,
        ids=ids,
        texts=texts,
        labels=pred,
        correct=bits,
        input_sha256=token_hashes,
        prompt_sha256=prompts,
        tokens=seq[:, x.shape[1] :].tolist(),
    )


def main(base, index, dest):
    dev = index < 0
    lock = None if dev else check()
    t = now()
    ctx, rates, table, files = init(base, dev)
    setup = now() - t
    print(utc(), "Loaded", files, table, rates, flush=True)
    with torch.inference_mode():
        warm = {}
        for k in range(len(ARMS)):
            arm = ARMS[(k + max(index, 0)) % len(ARMS)]
            r = job(ctx, "warm", arm)
            warm[arm] = r["elapsed_ns"]
            print(
                "Warm",
                arm,
                round(r["elapsed_ns"] / 1e9, 4),
                len(r["tokens"][0]),
                r["metric"],
                flush=True,
            )
        if dev:
            return
        need(0 <= index < REPEATS, "Invalid process")
        with (dest / f"p{index}.jsonl").open("xb") as out:

            def save(obj):
                out.write(pack(obj) + b"\n")
                out.flush()

            save(
                dict(
                    kind="meta",
                    i=index,
                    pid=os.getpid(),
                    lock=lock,
                    at=utc(),
                    setup_ns=rates,
                    through_setup_ns=setup,
                    table=table,
                    library_files=files,
                    warm=warm,
                    platform=platform.platform(),
                    model=MODEL,
                    threads=2,
                    versions={
                        k: version(k)
                        for k in [
                            "lm-eval",
                            "transformers",
                            "torch",
                            "accelerate",
                            "datasets",
                            "tokenizers",
                        ]
                    },
                )
            )
            for sub, arms in order(index):
                results = {a: job(ctx, sub, a) for a in arms}
                save(dict(kind="pair", key=sub, at=utc(), order=arms, data=results))
                print(
                    utc(),
                    index,
                    sub,
                    {
                        k: (
                            round(r["elapsed_ns"] / 1e9, 3),
                            len(r["tokens"][0]),
                            r["metric"],
                        )
                        for k, r in results.items()
                    },
                    flush=True,
                )
            save(dict(kind="end", at=utc()))


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        int(sys.argv[2]) if len(sys.argv) > 2 else -1,
        Path(sys.argv[3]) if len(sys.argv) > 3 else None,
    )
