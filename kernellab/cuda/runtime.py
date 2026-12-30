"""Native Transformers and CUDA graph runners sharing one unmodified checkpoint."""

import gc
import hashlib
from collections import OrderedDict
from time import perf_counter_ns
from weakref import WeakValueDictionary

import torch

from ..spec import LabError, Plan, Result
from .decode import Decode
from .hardware import properties
from .model import Checkpoint
from .projections import Packed


class Runner:
    def __init__(self, b, plan):
        self.backend = b
        self.plan = plan
        self.buffers = OrderedDict()
        self.ops = {}
        if plan.engine not in ("stock", "graph", "torch-compile"):
            raise LabError("Unknown CUDA generation engine")
        self.packed = None
        if plan.pack != "none":
            if plan.engine != "graph" or plan.batch != 1:
                raise LabError("Packing requires one-sequence graph decoding")
            # A paired ablation can use exactly the same packed weights without
            # double charging the allocation or holding packs between trials.
            self.packed = b.packs.get(plan.pack)
            if self.packed is None:
                self.packed = b.packs[plan.pack] = Packed(b, plan.pack)
        if plan.kernels:
            from .kernels import Operation

            self.ops = {
                ("rms" if k.op == "rms_scale" else k.op): Operation(b, k) for k in plan.kernels
            }
            if len(self.ops) != len(plan.kernels):
                raise LabError("Duplicate GPU operation in inference plan")

    def _buffer(self, width, batch):
        page = self.plan.page
        capacity = (width + page - 1) // page * page
        key = (capacity, batch)
        if key not in self.buffers:
            if len(self.buffers) >= 2:
                self.buffers.popitem(last=False)
            self.buffers[key] = Decode(
                self.backend, self.plan, batch, capacity, self.ops, packed=self.packed
            )
        self.buffers.move_to_end(key)
        return self.buffers[key]

    @torch.inference_mode()
    def run(self, call, inspect=None):
        b = self.backend
        torch.cuda.set_device(b.device)
        started = perf_counter_ns()
        stats = {
            "steps": 0,
            "batched_prompts": 0,
            "batches": 0,
            "graph_replays": 0,
            "kernel_dispatches": 0,
            "first_token_ns": None,
        }

        def first():
            if stats["first_token_ns"] is None:
                stats["first_token_ns"] = perf_counter_ns() - started

        prompts = b.inputs(call)
        answers = []
        for i in range(0, len(prompts), self.plan.batch):
            seqs = prompts[i : i + self.plan.batch]
            stats["batches"] += 1
            if len(seqs) > 1:
                stats["batched_prompts"] += len(seqs)
            observer = (
                (lambda scores, base=i: inspect(base, scores)) if inspect is not None else None
            )
            if self.plan.engine in ("stock", "torch-compile"):
                chunk = b.stock(
                    seqs,
                    call.max_tokens,
                    observer,
                    compiled=self.plan.engine == "torch-compile",
                    on_first=first if b.settings.max_first_token_ms is not None else None,
                )
            else:
                step = self._buffer(max(map(len, seqs)) + call.max_tokens, len(seqs))
                try:
                    chunk = step.run(seqs, call.max_tokens, stats, first, observer)
                finally:
                    step.clear()
            answers.extend(chunk)
        layers = len(b.model.model.layers)
        stats["kernel_dispatches"] = stats["graph_replays"] * sum(
            2 * layers + 1 if k == "rms" else layers for k in self.ops
        )
        return Result(tuple(answers), stats)

    def close(self):
        self.backend.sync()
        self.buffers.clear()
        self.packed = None


def _digest(values):
    if not torch.isfinite(values).all().item():
        raise LabError("Non-finite vocabulary score")
    # Transformers.generate can upcast to FP32 before returning logits.
    raw = values.float().contiguous().cpu().numpy().tobytes()
    return hashlib.sha256(raw).digest()


class Nvidia(Checkpoint):
    def __init__(self, settings):
        index = properties(settings.gpu)[0]
        torch.cuda.set_device(index)
        super().__init__(settings, torch.device("cuda", index))
        self.sync()
        self.can_align = False
        self.packs = WeakValueDictionary()
        self.info = {
            "backend": "cuda",
            "architecture": self.params.model_type,
            "precision": self.precision,
            "layers": len(self.model.model.layers),
            "context": self.context,
            "active_bytes": torch.cuda.memory_allocated(self.device),
            "attention_heads": self.heads,
            "kv_heads": self.kv,
            "head_dim": self.dim,
        }

    def sync(self):
        torch.cuda.synchronize(self.device)

    def reset_peak(self):
        torch.cuda.reset_peak_memory_stats(self.device)

    def peak(self):
        return torch.cuda.max_memory_allocated(self.device)

    def collect(self):
        self.sync()
        gc.collect()
        torch.cuda.empty_cache()

    def build(self, plan=Plan()):
        return Runner(self, plan)

    def probe(self, call, emit, tile=1):
        from .probe import screen

        return screen(self, call, emit)

    @torch.inference_mode()
    def profile(self, calls):
        batches = [self.inputs(c) for c in calls]
        rows = [
            (p, ids, c.max_tokens)
            for c, batch in zip(calls, batches, strict=True)
            for p, ids in zip(c.prompts, batch, strict=True)
        ]
        rows.sort(key=lambda r: len(r[1]))
        samples = []
        for i in sorted({0, len(rows) // 2, len(rows) - 1}):
            p, _, limit = rows[i]
            self.sync()
            start = perf_counter_ns()
            ids = self.encode(p)
            encoded = perf_counter_ns()
            scores, cache, mask = self.prefill([ids])
            self.sync()
            prefilled = perf_counter_ns()
            tokens = []
            token = None
            for step in range(limit):
                if step:
                    scores, cache, mask = self.advance(token, cache, mask)
                token = scores.argmax(-1, keepdim=True)
                tokens.append(token.item())
                if tokens[-1] in self.eos:
                    break
            self.sync()
            decoded = perf_counter_ns()
            self.answer(ids, tokens)
            done = perf_counter_ns()
            samples.append(
                dict(
                    prompt_tokens=len(ids),
                    generated_tokens=len(tokens),
                    tokenize_ns=encoded - start,
                    prefill_ns=prefilled - encoded,
                    decode_ns=decoded - prefilled,
                    detokenize_ns=done - decoded,
                )
            )
        return dict(
            model=self.info,
            prompt_tokens=[len(r[1]) for r in rows],
            batch_sizes=[len(batch) for batch in batches],
            shared_prefix_tokens=[],
            samples=samples,
        )

    @torch.inference_mode()
    def audit(self, runner, call, reference):
        expected = []
        for seq, answer in zip(self.inputs(call), reference, strict=True):
            scores, cache, mask = self.prefill([seq])
            frames = []
            token = None
            for i, y in enumerate(answer.token_ids):
                if i:
                    scores, cache, mask = self.advance(token, cache, mask)
                token = scores.argmax(-1, keepdim=True)
                if token.item() != y:
                    raise LabError("Independent eager replay disagrees with stock")
                frames.append(_digest(scores[0]))
            expected.append(frames)
        offsets = [0] * len(expected)
        different = checked = 0

        def inspect(start, scores):
            nonlocal different, checked
            for j, x in enumerate(scores):
                idx = start + j
                if offsets[idx] < len(expected[idx]):
                    different += int(_digest(x) != expected[idx][offsets[idx]])
                    checked += x.numel()
                    offsets[idx] += 1

        got = runner.run(call, inspect=inspect)
        if got.answers != reference or offsets != list(map(len, expected)):
            raise LabError("Score verification did not reproduce every token")
        return dict(
            metric="raw_logits_fp32",
            values=checked,
            frames=sum(offsets),
            different_frames=different,
        )
