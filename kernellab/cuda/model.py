"""Shared tokenizer and reference generation for full-attention Qwen2 and Llama models."""

import inspect
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from ..spec import Answer, LabError


class _FirstToken:
    """Observe the first emitted token only when the policy requests this measurement."""

    def __init__(self, notify):
        self.notify = notify
        self.prompt = True

    def put(self, tokens):
        if self.prompt:
            # Transformers sends the complete input before the first generated IDs.
            self.prompt = False
        elif self.notify is not None:
            self.notify()
            self.notify = None

    def end(self):
        pass


def cache_of(result):
    state = getattr(result, "cache", None)
    return state if state is not None else result.past_key_values


class Checkpoint:
    def __init__(self, settings, device):
        folder = Path(settings.model)
        cfg = json.loads((folder / "config.json").read_text())
        if cfg.get("model_type") not in ("qwen2", "llama") or cfg.get("model_file"):
            raise LabError("The CUDA decoder supports Qwen2 and Llama without custom code")
        if cfg.get("use_sliding_window") or any(
            kind != "full_attention" for kind in cfg.get("layer_types") or []
        ):
            raise LabError("Choose a full causal attention checkpoint")
        if (
            cfg.get("quantization_config")
            or cfg.get("quantization")
            or settings.precision == "q4"
        ):
            raise LabError("Choose unquantized CUDA weights and checkpoint or fp16 precision")
        self.device = torch.device(device)
        self.settings = settings
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(folder), local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                str(folder),
                trust_remote_code=False,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float16 if settings.precision == "fp16" else "auto",
                attn_implementation="sdpa",
            )
            .eval()
            .to(self.device)
        )
        self.params = self.model.config
        p = self.params
        if p.hidden_act != "silu" or p.num_attention_heads % p.num_key_value_heads:
            raise LabError(
                "Expected grouped or multi-head attention and a SiLU feed-forward block"
            )
        self.context = p.max_position_embeddings
        self.heads = p.num_attention_heads
        self.kv = p.num_key_value_heads
        self.dim = getattr(p, "head_dim", None) or p.hidden_size // self.heads
        if self.dim % 2 or self.dim > 256:
            raise LabError("Unsupported rotary head size")
        self.dtype = self.model.dtype
        self.precision = str(self.dtype).removeprefix("torch.")
        if (
            self.device.type == "cuda"
            and self.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(self.device)[0] < 8
        ):
            raise LabError("Use --precision fp16 for this BF16 checkpoint on a pre-Ampere GPU")
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        if eos is None:
            raise LabError("The model needs at least one EOS token")
        self.eos = set(eos if isinstance(eos, (tuple, list)) else [eos])
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = min(self.eos)
        self.cache_arg = (
            "cache"
            if "cache" in inspect.signature(self.model.forward).parameters
            else "past_key_values"
        )

    def encode(self, prompt):
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def inputs(self, call):
        seqs = [self.encode(p) for p in call.prompts]
        if any(len(row) < 2 or len(row) + call.max_tokens > self.context for row in seqs):
            raise LabError(f"Prompt and output limit exceed the {self.context}-token context")
        return seqs

    def tensors(self, seqs):
        width = max(map(len, seqs))
        tokens = [[self.pad] * (width - len(row)) + row for row in seqs]
        masks = [[0] * (width - len(row)) + [1] * len(row) for row in seqs]
        return (
            torch.tensor(tokens, dtype=torch.long, device=self.device),
            torch.tensor(masks, dtype=torch.long, device=self.device),
        )

    def answer(self, ids, tokens):
        tokens = tuple(tokens)
        found = next((i + 1 for i, v in enumerate(tokens) if v in self.eos), None)
        stop = found is not None
        if stop:
            tokens = tokens[:found]
        text = self.tokenizer.decode(tokens[:-1] if stop else tokens, skip_special_tokens=False)
        return Answer(text, tokens, "stop" if stop else "length", len(ids))

    def stock(self, seqs, limit, inspect=None, *, compiled=False, on_first=None):
        input_ids, mask = self.tensors(seqs)
        config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens=limit,
            use_cache=True,
            eos_token_id=sorted(self.eos),
            pad_token_id=self.pad,
            return_dict_in_generate=bool(inspect),
            output_logits=bool(inspect),
        )
        if compiled:
            from transformers import CompileConfig

            config.cache_implementation = "static"
            config.compile_config = CompileConfig(
                mode="reduce-overhead", fullgraph=True, dynamic=False
            )
        result = self.model.generate(
            input_ids=input_ids,
            attention_mask=mask,
            generation_config=config,
            streamer=_FirstToken(on_first) if on_first is not None else None,
        )
        if compiled and not hasattr(self.model, "_compiled_call"):
            raise LabError("Transformers did not compile the static-cache decoder")
        if inspect is not None:
            for scores in result.logits:
                inspect(scores)
            result = result.sequences
        generated = result[:, input_ids.shape[1] :].tolist()
        return [self.answer(ids, out) for ids, out in zip(seqs, generated, strict=True)]

    def prefill(self, seqs):
        ids, mask = self.tensors(seqs)
        pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
        output = self.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=pos,
            use_cache=True,
            logits_to_keep=1,
        )
        return output.logits[:, -1, :], cache_of(output), mask

    def advance(self, token, cache, mask):
        kwargs = {self.cache_arg: cache}
        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=-1)
        position = mask.sum(-1, keepdim=True) - 1
        output = self.model(
            input_ids=token,
            attention_mask=mask,
            position_ids=position,
            use_cache=True,
            logits_to_keep=1,
            **kwargs,
        )
        return output.logits[:, -1, :], cache_of(output), mask
