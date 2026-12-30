"""MLX-LM reference, native batch scheduler and generated decode paths."""

import gc
import json
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.generate import BatchGenerator, generation_stream, wired_limit

from ..spec import Answer, LabError, Plan, Result
from .allocator import CACHE_LIMIT_BYTES, bounded_cache
from .decode import Graph
from .prefill import Prefill, shared
from .probe import screen
from .projections import geometry, groups, head


def sync():
    mx.synchronize(generation_stream)
    mx.synchronize()


def encode(tokenizer, text):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    add = tokenizer.bos_token is None or not prompt.startswith(tokenizer.bos_token)
    return tokenizer.encode(prompt, add_special_tokens=add)


def reply(tok, tokens, count):
    stop = tokens[-1] in tok.eos_token_ids
    detok = tok.detokenizer
    pieces = []
    for i, token in enumerate(tokens):
        if token in tok.eos_token_ids:
            break
        detok.add_token(token)
        if i + 1 < len(tokens):
            pieces.append(detok.last_segment)
    detok.finalize()
    pieces.append(detok.last_segment)
    return Answer("".join(pieces), tuple(tokens), "stop" if stop else "length", count)


def stock(model, tok, ids, limit, prefill, on_first, trace=None):
    use_model, cache, start = prefill.restore(ids)
    tokens, pieces = [], []
    for response in mlx_lm.stream_generate(
        use_model,
        tok,
        ids[start:],
        prompt_cache=cache,
        prefill_step_size=prefill.plan.prefill,
        max_tokens=limit,
    ):
        if not tokens:
            on_first()
        tokens.append(int(response.token))
        pieces.append(response.text)
        if trace is not None:
            trace(response.logprobs)
    prefill.remember(ids, cache)
    return Answer("".join(pieces), tuple(tokens), response.finish_reason, len(ids))


def native_batch(model, tok, inputs, limit, step, on_first, trace=None):
    gen = BatchGenerator(
        model,
        stop_tokens=[[t] for t in tok.eos_token_ids],
        completion_batch_size=len(inputs),
        prefill_batch_size=len(inputs),
        prefill_step_size=step,
    )
    try:
        sizes = list(map(len, inputs))
        uids = gen.insert(inputs, [limit] * len(inputs))
        values = {uid: [] for uid in uids}
        while events := gen.next_generated():
            on_first()
            for r in events:
                values[r.uid].append(int(r.token))
                if trace is not None:
                    trace(uids.index(r.uid), r.logprobs)
        return [reply(tok, values[uid], n) for uid, n in zip(uids, sizes, strict=True)]
    finally:
        gen.close()


class Runner:
    def __init__(self, backend, plan):
        self.backend = backend
        self.plan = plan
        self.graph = Graph(backend.model, plan) if plan.engine == "compiled" else None
        if plan.engine not in ("stock", "compiled"):
            raise LabError("Unknown MLX generation engine")

    def run(self, call, inspect=None):
        with bounded_cache(mx) as limit:
            result = self._generate(call, inspect)
        result.stats.update(
            active_bytes=mx.get_active_memory(),
            cache_bytes=mx.get_cache_memory(),
            cache_limit_bytes=limit,
        )
        return result

    def _generate(self, call, inspect):
        model, tok, plan = self.backend.model, self.backend.tok, self.plan
        prefill = Prefill(model, plan)
        stats = {"steps": 0, "first_token_ns": 0, "batches": 0, "batched_prompts": 0}
        started = perf_counter_ns()

        def on_first():
            if not stats["first_token_ns"]:
                stats["first_token_ns"] = perf_counter_ns() - started

        prompts = self.backend.inputs(call)
        answers = []
        for i in range(0, len(prompts), plan.batch):
            ids = prompts[i : i + plan.batch]
            stats["batches"] += 1
            if len(ids) > 1:
                stats["batched_prompts"] += len(ids)
            if self.graph is not None:
                with wired_limit(model, [generation_stream]), mx.stream(generation_stream):
                    tokens = self.graph.decode(
                        ids,
                        call.max_tokens,
                        tok.eos_token_ids,
                        prefill,
                        stats,
                        on_first,
                        (lambda scores, base=i: inspect(base, scores)) if inspect else None,
                    )
                answers.extend(reply(tok, t, len(x)) for t, x in zip(tokens, ids, strict=True))
            elif len(ids) > 1:
                answers.extend(
                    native_batch(
                        model,
                        tok,
                        ids,
                        call.max_tokens,
                        plan.prefill,
                        on_first,
                        (lambda j, scores, base=i: inspect(base + j, scores))
                        if inspect
                        else None,
                    )
                )
            else:
                answers.append(
                    stock(
                        model,
                        tok,
                        ids[0],
                        call.max_tokens,
                        prefill,
                        on_first,
                        (lambda scores, base=i: inspect(base, scores)) if inspect else None,
                    )
                )
        stats["reused_tokens"] = prefill.reused
        stats["retargeted"] = prefill.retargeted
        stats["kernel_dispatches"] = stats["steps"] * sum(
            1 if k.op in ("head", "choose") else len(model.layers) for k in plan.kernels
        )
        return Result(tuple(answers), stats)

    def close(self):
        if self.graph is not None:
            self.graph.close()
            self.graph = None
        sync()


class Metal:
    @bounded_cache(mx)
    def __init__(self, settings):
        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            raise LabError("Metal GPU is unavailable")
        folder = Path(settings.model)
        cfg = json.loads((folder / "config.json").read_text())
        if cfg.get("model_type") not in ("qwen2", "llama") or cfg.get("model_file"):
            raise LabError("Choose an MLX-LM Qwen2 or Llama checkpoint without custom code")
        if cfg.get("use_sliding_window") or any(
            t != "full_attention" for t in (cfg.get("layer_types") or [])
        ):
            raise LabError("The decoder requires full causal attention")
        self.settings = settings
        self.model, self.tok = mlx_lm.load(
            str(folder),
            tokenizer_config={"trust_remote_code": False, "local_files_only": True},
            trust_remote_code=False,
        )
        a = self.model.args
        if settings.precision == "q4" and not hasattr(
            self.model.layers[0].self_attn.q_proj, "scales"
        ):
            nn.quantize(self.model, group_size=64, bits=4)
        if settings.precision == "fp16":
            if hasattr(self.model.layers[0].self_attn.q_proj, "scales"):
                raise LabError("Cannot cast a prequantized model to fp16")
            self.model.set_dtype(mx.float16)
        self.model.eval()
        mx.eval(self.model.parameters())
        sync()
        mx.clear_cache()
        self.context = a.max_position_embeddings or 2048
        self.family = a.model_type
        self.precision = geometry(groups(self.model.layers[0])["qkv"])[0]
        if settings.precision == "q4" and self.precision != "q4":
            raise LabError("The explicit Q4 reference could not be constructed")
        self.can_align = (
            self.family == "qwen2"
            and self.precision == "q4"
            and mx.device_info()["architecture"] == "applegpu_g13s"
            and (
                a.hidden_size,
                a.num_attention_heads,
                a.num_key_value_heads,
                a.num_hidden_layers,
                a.intermediate_size,
                a.vocab_size,
                a.tie_word_embeddings,
            )
            == (896, 14, 2, 24, 4864, 151936, True)
        )
        self.info = {
            "backend": "metal",
            "architecture": self.family,
            "precision": self.precision,
            "context": self.context,
            "layers": len(self.model.layers),
            "active_bytes": mx.get_active_memory(),
            "default_cache_limit_bytes": CACHE_LIMIT_BYTES,
            "projections": {
                name: list(geometry(layers))
                for name, layers in {
                    **groups(self.model.layers[0]),
                    "head": head(self.model),
                }.items()
            },
        }

    def inputs(self, call):
        ids = [encode(self.tok, p) for p in call.prompts]
        if any(len(row) < 2 or len(row) + call.max_tokens > self.context for row in ids):
            raise LabError(
                f"Prompt and output budget must fit the {self.context}-token context"
            )
        return ids

    @bounded_cache(mx)
    def build(self, plan=Plan()):
        return Runner(self, plan)

    @bounded_cache(mx)
    def audit(self, runner, call, reference):
        from .audit import audit

        return audit(self, runner, call, reference)

    @bounded_cache(mx)
    def probe(self, call, emit, tile=1):
        return screen(self.model, self.inputs(call)[0], emit, self.settings.seed, tile)

    @staticmethod
    def reset_peak():
        mx.reset_peak_memory()

    @staticmethod
    def peak():
        return mx.get_peak_memory()

    @staticmethod
    def sync():
        sync()

    @staticmethod
    def collect():
        sync()
        gc.collect()
        mx.clear_cache()

    @bounded_cache(mx)
    def profile(self, calls):
        """Diagnostic synchronized stage times. Never mixed with candidate wall times."""
        encoded = [self.inputs(c) for c in calls]
        rows = [
            (p, ids, c.max_tokens)
            for c, group in zip(calls, encoded, strict=True)
            for p, ids in zip(c.prompts, group, strict=True)
        ]
        lengths = [len(ids) for _, ids, _ in rows]
        common = [shared(group[0], ids) for group in encoded for ids in group[1:]]
        ordered = sorted(rows, key=lambda r: len(r[1]))
        samples = []
        for index in sorted({0, len(rows) // 2, len(rows) - 1}):
            question, _, limit = ordered[index]
            sync()
            with mx.stream(generation_stream):
                start = perf_counter_ns()
                ids = encode(self.tok, question)
                tokenized = perf_counter_ns()
                cache = Prefill(self.model, Plan()).fill(ids)
                mx.synchronize(generation_stream)
                prefilled = perf_counter_ns()
                tokens = []
                x = mx.array([[ids[-1]]], mx.uint32)
                for _ in range(limit):
                    logits = self.model(x, cache=cache)[:, -1, :]
                    x = mx.argmax(
                        logits - mx.logsumexp(logits, axis=-1, keepdims=True),
                        axis=-1,
                        keepdims=True,
                    )
                    token = x.item()
                    tokens.append(token)
                    if token in self.tok.eos_token_ids:
                        break
                mx.synchronize(generation_stream)
                decoded = perf_counter_ns()
                reply(self.tok, tokens, len(ids))
                done = perf_counter_ns()
            samples.append(
                dict(
                    prompt_tokens=len(ids),
                    generated_tokens=len(tokens),
                    tokenize_ns=tokenized - start,
                    prefill_ns=prefilled - tokenized,
                    decode_ns=decoded - prefilled,
                    detokenize_ns=done - decoded,
                )
            )
        return dict(
            model=self.info,
            prompt_tokens=lengths,
            shared_prefix_tokens=common,
            batch_sizes=[len(c.prompts) for c in calls],
            samples=samples,
        )
