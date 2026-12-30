"""The user-facing inference contract. No accelerator dependencies here."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

MAX_BATCH = 32
MAX_OUTPUT = 4096
MAX_CHARS = 1_000_000


class LabError(Exception):
    """A failed safety gate, invalid configuration or unsupported resource."""


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj) -> str:
    return sha256(canonical(obj)).hexdigest()


def _integer(value, lower, upper, name):
    if type(value) is not int or not lower <= value <= upper:
        raise LabError(f"{name} must be an integer in [{lower}, {upper}]")


def _number(value, lower, upper, name):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not lower <= value <= upper
    ):
        raise LabError(f"{name} must be a finite number in [{lower}, {upper}]")


def parse_json(data):
    def reject_constant(value):
        raise ValueError("Non-finite JSON number")

    def require_unique(items):
        obj = dict(items)
        if len(items) != len(obj):
            raise ValueError("Duplicate JSON key")
        return obj

    return json.loads(data, parse_constant=reject_constant, object_pairs_hook=require_unique)


@dataclass(frozen=True)
class Settings:
    model: str
    workload: str
    gpu: str = "auto"
    precision: str = "checkpoint"
    equivalence: str = "scores"
    rounds: int = 2
    min_gain: float = 0.03
    max_p95_ratio: float = 1.05
    max_p95_ms: float | None = None
    max_peak_mib: float | None = None
    min_quality: float | None = None
    max_batch: int = 8
    seed: int = 41
    max_first_token_ms: float | None = None
    include_compile: bool = False
    verify_all: bool = False

    def __post_init__(self):
        for field in ("model", "workload"):
            path = getattr(self, field)
            if not isinstance(path, (str, Path)) or not str(path):
                raise LabError(f"Provide a local {field} path")
            # Keep symlinks in the path. Replacing a checkpoint symlink is a model update.
            object.__setattr__(self, field, str(Path(path).expanduser().absolute()))
        if not isinstance(self.gpu, str) or not self.gpu.strip():
            raise LabError("Specify a GPU or use auto")
        if self.precision not in ("checkpoint", "q4", "fp16"):
            raise LabError("Choose checkpoint, q4 or fp16 precision")
        if self.equivalence not in ("tokens", "scores"):
            raise LabError("Choose tokens or scores equivalence")
        _integer(self.rounds, 1, 20, "rounds")
        _integer(self.max_batch, 1, MAX_BATCH, "max_batch")
        _integer(self.seed, 0, 2**32 - 1, "seed")
        _number(self.min_gain, 0, 1, "min_gain")
        _number(self.max_p95_ratio, 1, 100, "max_p95_ratio")
        if type(self.verify_all) is not bool:
            raise LabError("verify_all must be boolean")
        if type(self.include_compile) is not bool:
            raise LabError("include_compile must be boolean")
        for key in ("max_p95_ms", "max_peak_mib", "max_first_token_ms"):
            if getattr(self, key) is not None:
                _number(getattr(self, key), 0.001, 10**12, key)
        if self.min_quality is not None:
            _number(self.min_quality, 0, 1, "min_quality")

    def policy(self):
        policy = {k: v for k, v in asdict(self).items() if k not in ("model", "workload")}
        # Default optional controls are absent in older schema-1 release records.
        if not self.verify_all:
            policy.pop("verify_all")
        if not self.include_compile:
            policy.pop("include_compile")
        if self.max_first_token_ms is None:
            policy.pop("max_first_token_ms")
        return policy


@dataclass(frozen=True)
class Check:
    kind: str
    value: str | tuple[str, ...]

    @classmethod
    def parse(cls, raw):
        if raw is None:
            return None
        if not isinstance(raw, dict) or len(raw) != 1:
            raise LabError("Each check needs one of exact, contains or json_keys")
        kind, item = next(iter(raw.items()))
        if kind in ("exact", "contains") and isinstance(item, str) and item.strip():
            return cls(kind, item)
        if (
            kind == "json_keys"
            and isinstance(item, list)
            and item
            and all(isinstance(k, str) and k for k in item)
        ):
            return cls(kind, tuple(item))
        raise LabError("Use a nonempty exact or contains string, or an array of json_keys")

    def accepts(self, text: str) -> bool:
        if self.kind == "exact":
            return text.strip() == self.value.strip()
        if self.kind == "contains":
            return self.value.casefold() in text.casefold()
        try:
            obj = parse_json(text)
        except (ValueError, RecursionError):
            return False
        return isinstance(obj, dict) and set(self.value) <= obj.keys()


@dataclass(frozen=True)
class Call:
    """One timed API call. Every prompt in a burst arrives together."""

    prompts: tuple[str, ...]
    max_tokens: int
    checks: tuple[Check | None, ...] = ()
    index: int = 0

    def __post_init__(self):
        _integer(self.max_tokens, 1, MAX_OUTPUT, "max_tokens")
        if not isinstance(self.prompts, tuple) or not 1 <= len(self.prompts) <= MAX_BATCH:
            raise LabError(f"Provide 1 to {MAX_BATCH} prompts per call")
        if not all(isinstance(p, str) and p.strip() for p in self.prompts):
            raise LabError("Prompts must be nonempty strings")
        if sum(map(len, self.prompts)) > MAX_CHARS:
            raise LabError("Call exceeds the character limit")
        if self.checks and len(self.checks) != len(self.prompts):
            raise LabError("Supply one check per prompt, using null for an unchecked prompt")

    @classmethod
    def parse(cls, obj, *, index=0, live=False):
        keys = {"prompt", "prompts", "max_tokens"}
        if not live:
            keys |= {"id", "split", "check", "checks"}
        if not isinstance(obj, dict) or set(obj) - keys:
            raise LabError("Unsupported request fields")
        if ("prompt" in obj) == ("prompts" in obj):
            raise LabError("Supply either prompt or prompts")
        if "check" in obj and "checks" in obj:
            raise LabError("Supply either check or checks")
        p = [obj["prompt"]] if "prompt" in obj else obj["prompts"]
        c = [obj["check"]] if "check" in obj else obj.get("checks")
        if (
            not isinstance(p, list)
            or c is not None
            and (not isinstance(c, list) or len(c) != len(p))
        ):
            raise LabError("prompts and checks must be arrays of equal length")
        return cls(
            tuple(p),
            obj.get("max_tokens", 32),
            tuple(Check.parse(k) for k in c) if c is not None else (),
            index,
        )


@dataclass(frozen=True)
class Workload:
    tune: tuple[Call, ...]
    verify: tuple[Call, ...]
    audit: tuple[Call, ...] = ()

    @property
    def calls(self):
        return self.tune + self.verify + self.audit

    @classmethod
    def parse(cls, data: bytes, *, require_checks=False):
        rows = []
        for index, line in enumerate(data.splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = parse_json(line)
                call = Call.parse(obj, index=index)
                split = obj.get("split")
                if split not in ("tune", "verify", "audit", None):
                    raise LabError("split must be tune, verify or audit")
                rows.append((call, split))
            except (ValueError, RecursionError):
                raise LabError(f"Invalid JSON on workload line {index}") from None
            except LabError as exc:
                raise LabError(f"Workload line {index} - {exc}") from None
        if any(s is None for _, s in rows):
            if any(s is not None for _, s in rows):
                raise LabError("Set split on every line or omit it everywhere")
            cut = max(1, len(rows) * 2 // 3)
            rows = [(call, "tune" if i < cut else "verify") for i, (call, _) in enumerate(rows)]
        tune = tuple(r for r, s in rows if s == "tune")
        verify = tuple(r for r, s in rows if s == "verify")
        audit = tuple(r for r, s in rows if s == "audit")
        if not tune or not verify:
            raise LabError(
                "Provide separate tuning and verification calls (at least two lines)"
            )
        if {p.strip() for r in tune for p in r.prompts} & {
            p.strip() for r in verify for p in r.prompts
        }:
            raise LabError("Tuning and verification prompts must be disjoint")
        if {p.strip() for r in tune + verify for p in r.prompts} & {
            p.strip() for r in audit for p in r.prompts
        }:
            raise LabError("Audit prompts must be disjoint from both selection splits")
        if require_checks and any(not r.checks or not all(r.checks) for r, _ in rows):
            raise LabError("An explicit quality threshold requires checks for every prompt")
        return cls(tune, verify, audit)


@dataclass(frozen=True)
class Answer:
    text: str
    token_ids: tuple[int, ...]
    finish: str
    prompt_tokens: int


@dataclass(frozen=True)
class Result:
    answers: tuple[Answer, ...]
    stats: dict[str, int]


@dataclass(frozen=True)
class Kernel:
    op: str
    family: str
    width: int
    rows: int
    group: int
    mode: str
    unroll: bool
    source_hash: str
    vectors: int = 1


@dataclass(frozen=True)
class Plan:
    engine: str = "stock"
    batch: int = 1
    prefill: int = 2048
    attention: str = "native"
    cache: str = "fresh"
    page: int = 256
    kernels: tuple[Kernel, ...] = ()
    pack: str = "none"

    @property
    def name(self):
        parts = [self.engine, f"b{self.batch}"]
        if self.attention != "native":
            parts.append(self.attention)
        if self.prefill != 2048:
            parts.append(f"p{self.prefill}")
        if self.cache != "fresh":
            parts.append(self.cache)
        if self.engine in ("compiled", "graph"):
            parts.append(f"kv{self.page}")
        if self.pack != "none":
            parts.append(f"pack-{self.pack}")
        if self.kernels:
            parts.append(f"gpu{len(self.kernels)}-{digest(asdict(self)['kernels'])[:6]}")
        return "-".join(parts)

    @classmethod
    def read(cls, obj):
        args = dict(obj)
        args["kernels"] = tuple(Kernel(**k) for k in args["kernels"])
        return cls(**args)
