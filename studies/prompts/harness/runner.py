"""One score-only execution per arm, through stock Transformers generate."""

import sys
import time
import datetime
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from variant import MODEL, EOS, LOGITS, pins, inputs, chat
from scorer import scan, records, make_prompts, prompt, local_score
from prepare_data import pack, sha, load, need
from adapter import OPT_IN, compile_filter, criteria, original_stop, standard_stop

clock = time.perf_counter_ns


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def restore_pretokenizer(tok, base):
    # GPT2Tokenizer rebuilt the Digit + ByteLevel pipeline as ByteLevel only.
    # Honor the original model file and the frozen input IDs, including whitespace.
    from tokenizers import Tokenizer

    if MODEL == "SmolLM2-135M-Instruct":
        saved = Tokenizer.from_file(str(base / MODEL / "tokenizer.json"))
        tok.backend_tokenizer.pre_tokenizer = saved.pre_tokenizer


def initialize(base, threads):
    before = clock()
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    assets = pins()
    for path, meta in assets.items():
        if path.startswith(MODEL + "/"):
            with (base / path).open("rb") as f:
                import hashlib

                need(
                    hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"],
                    "Model drift",
                )
    cfg, info = scan(base)
    need(
        info == {k: v for k, v in load("scan.json").items() if k != "subjects"},
        "Task definitions changed",
    )
    templates = make_prompts(cfg)
    data = records(base)
    tok = AutoTokenizer.from_pretrained(
        base / MODEL, local_files_only=True, trust_remote_code=False
    )
    restore_pretokenizer(tok, base)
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
        model.config.vocab_size == LOGITS and model.config.eos_token_id == EOS,
        "Model shape",
    )
    common = clock() - before
    t = clock()
    a = original_stop(tok)
    alone = clock() - t
    t = clock()
    b = standard_stop(tok)
    manual = clock() - t
    t = clock()
    e = compile_filter(list(cfg.values()), tok, base, OPT_IN)
    compile_time = clock() - t
    need(e is not None, "No usable automatic rule")
    return (model, tok, templates, data, (a, b, e)), dict(
        common=common,
        full=alone,
        manual=manual,
        auto=alone + compile_time,
        extra=compile_time,
        table=sha(pack(e.hits.tolist())),
    )


def run(ctx, ids, kind, cap, plain=False):
    model, tok, templates, data, policies = ctx
    observations = [data[name] for name in ids]
    text = [prompt(templates, r) for r in observations]
    if not plain:
        text = [chat(tok, s) for s in text]
    inp = tok(
        text,
        add_special_tokens=False,
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    seq = model.generate(
        input_ids=inp.input_ids,
        attention_mask=inp.attention_mask,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        max_new_tokens=cap,
        pad_token_id=EOS,
        eos_token_id=EOS,
        stopping_criteria=criteria(*policies, kind),
    )
    cont = seq[:, inp.input_ids.shape[1] :].tolist()
    answers = tok.batch_decode(
        cont, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    prediction = [local_score(t) for t in answers]
    exact = [
        v == "ABCD"[r["answer"]] for r, v in zip(observations, prediction, strict=True)
    ]
    return cont, prediction, exact, inp


def measure(ctx, rows, seq, cap):
    ids = [r["id"] for r in rows]
    out = {}
    times = {}
    for arm in seq:
        t = clock()
        out[arm] = run(ctx, ids, arm, cap)
        times[arm] = clock() - t
    first = out["full"]
    mismatch = {}
    for arm, (x, p, s, tokens) in out.items():
        for row, v, m in zip(
            rows, tokens.input_ids.tolist(), tokens.attention_mask.tolist(), strict=True
        ):
            need(
                row["ids_hash"]
                == sha(pack([i for i, k in zip(v, m, strict=True) if k])),
                "Changed rendered input",
            )
        diff = [uid for uid, y, z in zip(ids, p, first[1], strict=True) if y != z]
        if diff or s != first[2]:
            mismatch[arm] = diff
    one = [
        local_score(
            ctx[1].decode(
                x[:1], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        )
        for x in first[0]
    ]
    return dict(
        ids=ids,
        order=seq,
        times=times,
        pred={a: v[1] for a, v in out.items()},
        scores={a: v[2] for a, v in out.items()},
        tokens={a: v[0] for a, v in out.items()},
        cap1=one,
        texts={
            a: ctx[1].batch_decode(
                v[0], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            for a, v in out.items()
        },
        errors=mismatch,
    )


def dev(base):
    ctx, cost = initialize(base, 2)
    print("ready", utc(), cost, flush=True)
    devrows = inputs()["development"]
    with torch.inference_mode():
        for j in range(0, 24, 8):
            record = measure(ctx, devrows[j : j + 8], ["full", "auto", "manual"], 32)
            print(
                "dev",
                j,
                record["pred"]["full"],
                record["cap1"],
                record["errors"],
                {
                    a: (round(record["times"][a] / 1e9, 3), len(record["tokens"][a][0]))
                    for a in record["order"]
                },
                flush=True,
            )


if __name__ == "__main__":
    dev(Path(sys.argv[1]))
