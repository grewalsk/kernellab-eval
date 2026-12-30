"""Inference always enters through the active, validated local release."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

from . import identity
from .benchmark import time_call
from .registry import Registry
from .search import _quiet, optimize, tune_locked
from .spec import Answer, Call, LabError, Plan, Settings


def ensure(state=".kernellab", *, force=False, log=_quiet):
    reg = Registry(state)
    with reg.lock():
        previous = reg.active()
        inputs = identity.identify(Settings(**previous["settings"]))
        return tune_locked(reg, inputs, force=force, log=log)


def _verify_loaded(backend, runner, settings, call):
    """Require the reloaded runner to reproduce a canary before it becomes ready."""
    got, _ = time_call(backend, runner, call)
    if runner.plan == Plan():
        return
    stock = backend.build()
    try:
        expected, _ = time_call(backend, stock, call)
        if got != expected:
            raise LabError("Live replay produced different answers")
        if settings.equivalence == "scores":
            result = backend.audit(runner, call, expected)
            if result["different_frames"] or not result["values"]:
                raise LabError("Live replay produced different vocabulary scores")
    finally:
        stock.close()


def rollback(state=".kernellab"):
    def check(doc):
        inputs = identity.identify(Settings(**doc["settings"]))
        if inputs.fingerprint != doc["fingerprint"]:
            raise LabError("Previous inputs changed. A rollback would activate a stale plan.")
        backend = identity.make_backend(inputs.settings)
        runner = backend.build(Plan.read(doc["plan"]))
        try:
            _verify_loaded(backend, runner, inputs.settings, inputs.workload.verify[0])
            identity.assert_current(inputs)
        finally:
            runner.close()

    return Registry(state).undo(check)


@dataclass(frozen=True)
class Completion:
    release: str
    plan: str
    answers: tuple[Answer, ...]
    metrics: dict


class Runtime:
    """One single-flight, warm inference process. No prompts survive a completed call."""

    def __init__(self, state=".kernellab", *, log=_quiet, shadow=False, prepare=False):
        self.reg = Registry(state)
        self.log = log
        self.shadow = shadow
        self.prepare = prepare
        self._quarantine_id = None
        self._lock = RLock()
        self._code = identity.code_digest()
        self.release = None
        self._runner = None
        self._signal = None
        self._failed = None

    def _marker(self, settings):
        pointer = self.reg.pointer.stat()
        return (
            pointer.st_ino,
            pointer.st_mtime_ns,
            pointer.st_ctime_ns,
            identity.stamp(settings),
            identity.live_device(settings.gpu),
        )

    def _drop(self):
        if self._runner is not None:
            self._runner.close()
            backend = self._runner.backend
            self._runner = None
            backend.collect()
        self.release = None
        self._signal = None

    def refresh(self, *, full=False):
        """Reoptimize before the next dispatch, also called on idle server polls."""
        with self._lock:
            if self.reg.pointer.exists() and not full and self._runner is not None:
                if self._signal == self._marker(self.settings):
                    return False
            if identity.code_digest() != self._code:
                raise LabError(
                    "Installed source changed. Restart this process to load the new runtime."
                )
            doc = self.reg.active()
            settings = Settings(**doc["settings"])
            marker = self._marker(settings)
            if not full and marker == self._failed:
                raise LabError("Retuning failed. Repair the inputs or run ensure to retry.")
            self._drop()
            try:
                with self.reg.lock():
                    doc = self.reg.active()
                    settings = Settings(**doc["settings"])
                    inputs = identity.identify(settings)
                    if inputs.fingerprint != doc["fingerprint"]:
                        self.log("Inputs changed · reoptimizing before serving")
                        doc = tune_locked(self.reg, inputs, log=self.log)
                    backend = identity.make_backend(settings)
                    self._runner = backend.build(Plan.read(doc["plan"]))
                    if self.prepare and self._quarantine_id != doc["id"]:
                        _verify_loaded(
                            backend, self._runner, settings, inputs.workload.verify[0]
                        )
                    identity.assert_current(inputs)
                    self.settings = settings
                    self.release = doc
                    self._signal = self._marker(settings)
                    self._failed = None
                    if self._quarantine_id != doc["id"]:
                        self._quarantine_id = None
            except Exception:
                self._drop()
                self._failed = marker
                raise
            return True

    @property
    def quarantined(self):
        return self.release is not None and self.release["id"] == self._quarantine_id

    @property
    def active_plan(self):
        return Plan() if self.quarantined else self._runner.plan

    def _reference(self, call):
        backend = self._runner.backend
        ref = backend.build()
        try:
            return time_call(backend, ref, call)
        finally:
            ref.close()

    def infer(self, call: Call, *, independent=False):
        with self._lock:
            self.refresh()
            if independent and (
                self.active_plan.cache != "fresh" or len(call.prompts) > self.active_plan.batch
            ):
                raise LabError("Active plan changed. Retry independent requests individually.")
            if self.quarantined:
                answers, metrics = self._reference(call)
                metrics["fallback"] = "previous_mismatch"
            else:
                answers, metrics = time_call(self._runner.backend, self._runner, call)
                if self.shadow and self._runner.plan != Plan():
                    reference, control = self._reference(call)
                    metrics["candidate_ns"] = metrics["ns"]
                    metrics["shadow_ns"] = control["ns"]
                    metrics["ns"] += control["ns"]
                    metrics["peak_bytes"] = max(metrics["peak_bytes"], control["peak_bytes"])
                    metrics["matched"] = answers == reference
                    if answers != reference:
                        self._quarantine_id = self.release["id"]
                        metrics["fallback"] = "output_mismatch"
                        answers = reference
                        self.log(
                            "Shadow mismatch · using serial generation for this release in this process"
                        )
            if self._signal != self._marker(self.settings):
                raise LabError(
                    "Deployment inputs changed during generation. Retry the request."
                )
            return Completion(self.release["id"], self.active_plan.name, answers, metrics)

    def generate(self, prompts, *, max_tokens=32):
        if isinstance(prompts, str):
            prompts = (prompts,)
        return self.infer(Call(tuple(prompts), max_tokens))

    def close(self):
        with self._lock:
            self._drop()

    def __enter__(self):
        self.refresh()
        return self

    def __exit__(self, *_):
        self.close()


def deploy(
    model, workload, *, gpu="auto", state=".kernellab", force=False, log=_quiet, **kwargs
):
    return optimize(
        Settings(model, workload, gpu=gpu, **kwargs), state=state, force=force, log=log
    )
