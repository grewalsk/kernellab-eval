"""A bounded FIFO in front of one warm runner.

HTTP threads do transport only. The serving thread owns every model operation.
A burst supplied by the caller remains indivisible.
"""

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, replace
from threading import Condition
from time import monotonic_ns

from .spec import Call, LabError, MAX_CHARS


@dataclass(frozen=True)
class _Request:
    item: Call | str
    entered: int
    response: Future


class Dispatch:
    def __init__(self, runtime, resource, window_ms, *, capacity=64):
        self.runtime = runtime
        self.resource = resource
        self.window_ns = int(window_ms * 1e6)
        self.capacity = capacity
        self.pending = deque()
        self.ready = Condition()
        self.closed = False

    def submit(self, item):
        req = _Request(item, monotonic_ns(), Future())
        with self.ready:
            if self.closed or len(self.pending) >= self.capacity:
                raise LabError("Inference queue unavailable")
            self.pending.append(req)
            self.ready.notify()
        return req.response

    def close(self):
        with self.ready:
            self.closed = True
            while self.pending:
                self.pending.popleft().response.set_exception(LabError("Server closed"))
            self.ready.notify_all()

    def _group(self, first):
        call = first.item
        group = [first]
        plan = self.runtime.active_plan
        if plan.cache != "fresh" or len(call.prompts) != 1:
            return group
        chars = len(call.prompts[0])
        deadline = first.entered + self.window_ns
        with self.ready:
            while len(group) < plan.batch and not self.closed:
                if not self.pending:
                    left = deadline - monotonic_ns()
                    if left <= 0:
                        break
                    self.ready.wait(left / 1e9)
                    continue
                other = self.pending[0].item
                if (
                    not isinstance(other, Call)
                    or len(other.prompts) != 1
                    or other.max_tokens != call.max_tokens
                    or chars + len(other.prompts[0]) > MAX_CHARS
                ):
                    break
                chars += len(other.prompts[0])
                group.append(self.pending.popleft())
        return group

    def _generate(self, group):
        joined = len(group) > 1
        try:
            call = group[0].item
            if joined:
                call = Call(tuple(r.item.prompts[0] for r in group), call.max_tokens)
            start = monotonic_ns()
            completion = self.runtime.infer(call, independent=joined)
            if len(completion.answers) != len(call.prompts):
                raise LabError("Incomplete response")
        except Exception as exc:
            if joined:
                # A too-long context or a model swap in one group must never
                # give a different client the wrong answer or a partial batch.
                for request in group:
                    self._generate([request])
            else:
                group[0].response.set_exception(exc)
            return
        end = monotonic_ns()
        for i, request in enumerate(group):
            metrics = dict(
                completion.metrics,
                requests=len(group),
                queued_ns=start - request.entered,
                elapsed_ns=end - request.entered,
            )
            answers = (completion.answers[i],) if joined else completion.answers
            request.response.set_result(replace(completion, answers=answers, metrics=metrics))

    def step(self, timeout):
        with self.ready:
            self.ready.wait_for(lambda: self.closed or self.pending, timeout)
            if not self.pending:
                return False
            request = self.pending.popleft()
        try:
            if isinstance(request.item, str):
                request.response.set_result(self.resource(self.runtime, request.item))
            else:
                self.runtime.refresh()
                self._generate(self._group(request))
        except Exception as exc:
            if not request.response.done():
                request.response.set_exception(exc)
        return True
