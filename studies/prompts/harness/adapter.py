"""Score-only adapter for the two pinned tokenizers and an exact supported task.
All other routes keep the original caller. This code never executes YAML-specified code.
"""

from dataclasses import dataclass, asdict
from transformers import StoppingCriteria, StoppingCriteriaList, StopStringCriteria
import torch
import json
import hashlib
from scorer import extract_rule, PATTERN
from variant import MODEL, EOS, VOCAB, LOGITS, pins


@dataclass(frozen=True)
class Gate:
    scores_only: bool = False
    logs_disabled: bool = False
    response_cache_disabled: bool = False
    greedy_single_beam: bool = False
    no_stream_usage_session_state: bool = False
    clean_independent_inputs: bool = False

    def active(self):
        return all(x is True for x in asdict(self).values())


OPT_IN = Gate(True, True, True, True, True, True)


class AnswerFound(StoppingCriteria):
    """Check whether the new token contains any matching ASCII letter.
    This byte-level decoder cannot retract or fabricate an earlier ASCII byte.
    """

    def __init__(self, hits):
        self.hits = torch.tensor(hits, dtype=torch.bool)

    def __call__(self, input_ids, scores, **kwargs):
        return self.hits[input_ids[:, -1]]


def compile_filter(configs, tokenizer, base, scope=Gate()):
    if type(scope) is not Gate or not scope.active():
        return None
    if not configs or any(extract_rule(c) != PATTERN for c in configs):
        return None
    rel = MODEL + "/tokenizer.json"
    meta = pins()
    actual = (base / rel).read_bytes()
    if hashlib.sha256(actual).hexdigest() != meta[rel]["sha256"]:
        return None
    tok = tokenizer.backend_tokenizer
    config = json.loads(tok.to_str())
    if config["decoder"]["type"] != "ByteLevel" or config["normalizer"] not in (
        None,
        {"type": "NFC"},
    ):
        return None
    if len(tokenizer) != VOCAB or tokenizer.eos_token_id != EOS:
        return None
    # The runner loads this local tokenizer with no additions. Check against its saved vocab.
    ref = json.loads(actual)
    if (
        config["model"]["vocab"] != ref["model"]["vocab"]
        or config["added_tokens"] != ref["added_tokens"]
    ):
        return None
    hits = []
    for k in range(LOGITS):
        text = tok.decode([k], skip_special_tokens=True)
        hits.append(any(c in text for c in "ABCD"))
    return AnswerFound(hits)


def criteria(full, manual, early, arm):
    if arm == "full":
        return StoppingCriteriaList([full])
    if arm == "manual":
        return StoppingCriteriaList([manual])
    if arm == "auto":
        return StoppingCriteriaList([full, early] if early is not None else [full])
    raise ValueError(arm)


def original_stop(tokenizer):
    return StopStringCriteria(tokenizer, ["</s>"])


def standard_stop(tokenizer):
    return StopStringCriteria(tokenizer, ["</s>", "A", "B", "C", "D"])
