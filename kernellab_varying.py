"""Use two validated Metal client deployments on one local endpoint.

One file of individual arrivals is searched twice, with one and N clients.
A quiet request never waits for a batch. Both runners share the same backend.
"""

from contextvars import ContextVar
from dataclasses import replace
from itertools import islice
import json
from pathlib import Path
from time import monotonic_ns

from kernellab import LabError, Settings, benchmark, identity, report
from kernellab.deployment import _verify_loaded
from kernellab.dispatch import Dispatch
from kernellab.registry import Registry
from kernellab.server import CoalescingServer, _resource
from kernellab.spec import Call, MAX_CHARS, Plan
import kernellab_profiles as profiles
import kernellab_traffic as traffic


# None outside inference. A serving call captures queue pressure once so
# the runner, shadow check and response all refer to the same configuration.
_busy = ContextVar("kernellab_busy", default=None)


class _SerialPlans(profiles._Runners):
    """The two searches can choose different implementations at batch one."""

    def __init__(self, burst, single):
        self.burst, self.single = burst, single
        self.backend = burst.backend

    @property
    def selected(self):
        return self.single if _busy.get() is False else self.burst

    @property
    def plan(self):
        return self.selected.plan

    def run(self, call):
        runner = self.selected
        result = runner.run(call)
        route = "single" if runner is self.single else "burst"
        return replace(result, stats={**result.stats, "route_width": 1, "client_route": route})


class VaryingDispatch(Dispatch):
    """Join a complete, compatible FIFO group or run the oldest request alone."""

    def _generate(self, group):
        if self.runtime.active_plan.batch != 1:
            return super()._generate(group)
        with self.ready:
            waiting = any(isinstance(r.item, Call) for r in self.pending)
        token = _busy.set(waiting or len(group[0].item.prompts) > 1)
        try:
            return super()._generate(group)
        finally:
            _busy.reset(token)

    def _group(self, first):
        item = first.item
        plan = self.runtime.active_plan
        if len(item.prompts) != 1 or plan.batch == 1 or plan.cache != "fresh":
            return [first]
        with self.ready:
            if not self.pending:
                return [first]
            deadline = first.entered + self.window_ns
            while not self.closed:
                # Look ahead without removing requests. An incompatible call or
                # resource request is a barrier. Partial groups retain FIFO order.
                chars = len(item.prompts[0])
                for req in islice(self.pending, plan.batch - 1):
                    other = req.item
                    if (
                        not isinstance(other, Call)
                        or other.max_tokens != item.max_tokens
                        or len(other.prompts) != 1
                    ):
                        return [first]
                    chars += len(other.prompts[0])
                    if chars > MAX_CHARS:
                        return [first]
                if len(self.pending) >= plan.batch - 1:
                    return [first] + [self.pending.popleft() for _ in range(plan.batch - 1)]
                left = deadline - monotonic_ns()
                if left <= 0:
                    break
                self.ready.wait(left / 1e9)
        return [first]


def _compatible(solo, busy):
    if solo["settings"] != busy["settings"] or solo["fingerprint"] != busy["fingerprint"]:
        raise LabError("The two client releases need identical inputs and settings")
    first, second = (Plan.read(doc["plan"]) for doc in (solo, busy))
    if (
        solo["service"] != traffic.policy(1, busy["service"]["window_ms"])
        or busy["service"]["clients"] < 2
        or first.batch != 1
        or any(
            p.cache != "fresh" or p.engine not in ("stock", "compiled") for p in (first, second)
        )
    ):
        raise LabError("Use a one-client plan and a multi-client plan with fresh caches")


def _probe(inputs, size):
    calls = traffic._grouped(inputs, size).workload.verify
    candidate = next((call for call in calls if len(call.prompts) == size), None)
    if not candidate:
        raise LabError("No compatible verification group for the selected batch width")
    return candidate


def _sources():
    return (identity.digest_file(Path(__file__)), identity.digest_file(Path(profiles.__file__)))


class VaryingRuntime(traffic.ClientRuntime):
    """One serving thread. Validate both releases on every joint reload."""

    def __init__(self, root, *, shadow=False, log=print):
        root = Path(root).expanduser()
        super().__init__(root / "burst/traffic", shadow=shadow, log=log)
        self.single_reg = Registry(root / "single/traffic")
        if self.single_reg.pointer.resolve() == self.reg.pointer.resolve():
            raise LabError("Use separate state paths for the two client loads")
        self.single_release = None
        self._router = _sources()
        self._limit = None
        self.canary_peak = 0

    def _marker(self, settings):
        info = self.single_reg.pointer.stat()
        # Both releases must have exactly the same model and request paths.
        # The parent monitors those files, the device and the busy pointer.
        return (
            _sources(),
            info.st_ino,
            info.st_mtime_ns,
            info.st_ctime_ns,
            *super()._marker(settings),
        )

    def _budget(self, row):
        if self._limit is not None and row["peak_bytes"] > self._limit:
            raise LabError("The two resident client plans exceeded the allocation limit")

    def _attach(self, solo, inputs):
        _compatible(solo, self.release)
        busy = self._runner
        backend = busy.backend
        single = backend.build(Plan.read(solo["plan"]))
        pair = _SerialPlans if busy.plan.batch == 1 else profiles._Runners
        self._runner = pair(busy, single)
        limit = inputs.settings.max_peak_mib
        self._limit = limit * 2**20 if limit else None
        self.canary_peak = 0
        for runner in (single, busy):
            call = _probe(inputs, runner.plan.batch)
            _verify_loaded(backend, runner, inputs.settings, call)
            _, row = benchmark.time_call(backend, runner, call)
            self._budget(row)
            self.canary_peak = max(self.canary_peak, row["peak_bytes"])
        identity.assert_current(inputs)
        if (
            self._signal != self._marker(self.settings)
            or self.reg.active()["id"] != self.release["id"]
            or self.single_reg.active()["id"] != solo["id"]
        ):
            raise LabError("A client deployment changed during startup")
        self.single_release = solo

    def refresh(self, *, full=False):
        with self._lock:
            if not full and self._runner and self._signal == self._marker(self.settings):
                return False
            self._drop()
            self.single_release = None
            busy, policy = traffic._saved(self.reg)
            settings = Settings(**busy["settings"])
            marker = self._marker(settings)
            if (
                marker[0] != self._router
                or marker[-1] != self._source
                or identity.code_digest() != self._code
            ):
                raise LabError("Restart the server after updating the inference runtime")
            if not full and self._failed == marker:
                raise LabError("Paired tuning failed. Restore the inputs or restart.")
            try:
                with self.single_reg.lock():
                    prior, quiet = traffic._saved(self.single_reg)
                    if (
                        prior["settings"] != busy["settings"]
                        or quiet["clients"] != 1
                        or policy["clients"] < 2
                        or quiet["window_ms"] != self.window
                        or policy["window_ms"] != self.window
                    ):
                        raise LabError("Reopen with matching client policies and settings")
                    inputs = identity.identify(settings)
                    solo = traffic._search(
                        self.single_reg, inputs, traffic.policy(1, self.window), self.log
                    )
                # Reuse the ordinary client lifecycle for the second search.
                # It releases the tuning backend before loading the serving model.
                super().refresh(full=True)
                self._attach(solo, inputs)
                self._failed = None
            except Exception:
                self._drop()
                self._failed = marker
                raise
            return True

    def infer(self, call, *, independent=False):
        with self._lock:
            token = _busy.set(bool(_busy.get()) or len(call.prompts) > 1)
            try:
                reply = super().infer(call, independent=independent)
            finally:
                _busy.reset(token)
            self._budget(reply.metrics)
            solo = reply.metrics.get("client_route") == "single" or (
                reply.metrics.get("route_width") == 1 and self._runner.plan.batch > 1
            )
            if solo and not reply.metrics.get("fallback"):
                return replace(
                    reply, release=self.single_release["id"], plan=self._runner.single.plan.name
                )
            return reply


def _page(runtime, path):
    runtime.refresh()
    if path != "/":
        data = _resource(runtime, path)
        if path == "/health":
            data["profiles"] = {
                "single": runtime.single_release["id"],
                "burst": runtime.release["id"],
                "batch": runtime._runner.plan.batch,
                "clients": [1, runtime.release["service"]["clients"]],
                "canary_peak_bytes": runtime.canary_peak,
                "window_ms": runtime.window,
                "wait_when_alone": False,
            }
        return data
    views = {}
    for role, reg, release in (
        ("single", runtime.single_reg, runtime.single_release),
        ("burst", runtime.reg, runtime.release),
    ):
        view = report.public_summary(reg)
        client = traffic.service_summary(reg)
        if view["id"] != release["id"] or client["release"] != view["id"]:
            raise LabError("Deployment changed during dashboard export")
        view.update(
            service=client, live=True, shadow=runtime.shadow, quarantined=runtime.quarantined
        )
        views[role] = view
    data = json.dumps({"profiles": views}, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return Path(report.__file__).with_name("report.html").read_text().replace("/*DATA*/", data)


class VaryingServer(CoalescingServer):
    def __init__(self, port, runtime, *, log=print):
        super().__init__(port, runtime, window_ms=runtime.window, log=log)
        self.dispatch = VaryingDispatch(runtime, _page, runtime.window)


def serve_varying(root, *, batch_window_ms, shadow, log, port=0):
    with VaryingRuntime(root, shadow=shadow, log=log) as runtime:
        if batch_window_ms is not None and batch_window_ms != runtime.window:
            raise LabError("Repeat both searches to change the queue window")
        with VaryingServer(port, runtime, log=log) as server:
            log(f"Serving http://127.0.0.1:{server.server_port} · Ctrl-C to stop")
            size = runtime.active_plan.batch
            if size > 1:
                log(f"Lone requests start immediately · full groups use batch {size}")
            else:
                log("One request at a time · use the busy plan when another caller is waiting")
            server.run()
