"""Pinned variants share question order, generation settings and score consumer."""

import os
from prepare_data import ROOT, load

TAG = os.environ.get("KL_MODEL", "smol")
if TAG not in ("smol", "qwen"):
    raise ValueError(TAG)
IS_QWEN = TAG == "qwen"
MODEL = "Qwen2.5-0.5B-Instruct" if IS_QWEN else "SmolLM2-135M-Instruct"
EOS = 151645 if IS_QWEN else 2
VOCAB = 151665 if IS_QWEN else 49152
LOGITS = 151936 if IS_QWEN else 49152
RESULT = ROOT / "transfer" if IS_QWEN else ROOT


def pins():
    return load("qwen.json") if IS_QWEN else load("../arc/assets.json")


def inputs():
    return load("chat.json")[TAG]


def chat(tok, question):
    return tok.apply_chat_template(
        [dict(role="user", content=question)],
        tokenize=False,
        add_generation_prompt=True,
    )
