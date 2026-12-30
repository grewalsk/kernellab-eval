"""Optional local Metal service for a single-request plan and a burst plan.

Both runners use the same weights, on the same serving thread. A second state
directory identifies the single-request plan. No change to either saved plan
is needed for dispatch.
"""

from dataclasses import replace
import json
from pathlib import Path

from kernellab import LabError, Runtime, Settings, benchmark, ensure, identity, report
from kernellab.deployment import _verify_loaded
from kernellab.registry import Registry
from kernellab.server import CoalescingServer, _resource
from kernellab.spec import Plan


class _Runners:
    def __init__(self, burst, single):
        self.backend = burst.backend
        self.plan = burst.plan
        self.burst = burst
        self.single = single

    def run(self, call):
        # The batch plan was selected on complete groups. For partial groups
        # the single-request plan processes the prompts in caller order.
        runner = self.burst if len(call.prompts) >= self.plan.batch else self.single
        result = runner.run(call)
        return replace(result, stats={**result.stats, "route_width": runner.plan.batch})

    def close(self):
        try:
            self.single.close()
        finally:
            self.burst.close()


def _compatible(primary, secondary):
    a, b = primary["identity"], secondary["identity"]
    if a["device"].get("backend") != "metal":
        raise LabError("The two-profile server currently supports Apple silicon")
    if any(a[k] != b[k] for k in ("model", "device", "runtime")):
        raise LabError("Both plans need the same model, device and runtime")
    if a["policy"]["precision"] != b["policy"]["precision"]:
        raise LabError("Both plans need the same precision")
    if any(item["policy"]["equivalence"] != "scores" for item in (a, b)):
        raise LabError("Both plans require score validation")
    burst, single = (Plan.read(r["plan"]) for r in (primary, secondary))
    if burst.batch <= 1 or single.batch != 1:
        raise LabError(
            "Select a burst plan with --state and a batch-one plan with --single-state"
        )
    if any(p.cache != "fresh" or p.engine != "compiled" for p in (burst, single)):
        raise LabError("Choose two compiled Metal plans with a fresh cache")


class ProfileRuntime(Runtime):
    """A single-flight runtime with two validated configurations on one backend."""

    def __init__(self, state, single_state, *, shadow=False, log=print):
        super().__init__(state, log=log, shadow=shadow, prepare=True)
        self.single_reg = Registry(single_state)
        if self.reg.pointer.resolve() == self.single_reg.pointer.resolve():
            raise LabError("Select two separate deployment directories")
        self.single_release = None
        self._side_pointer = None
        self._side_settings = None
        self._source = identity.digest_file(Path(__file__))
        self._peak_limit = None
        self.canary_peak = 0

    def _marker(self, settings):
        # Reuse the fast file and device checks from Runtime for the burst plan.
        # On a secondary pointer change, use the new paths before checking stamps.
        info = self.single_reg.pointer.stat()
        key = (info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
        if key != self._side_pointer:
            self._side_settings = Settings(**self.single_reg.active()["settings"])
            self._side_pointer = key
        return (
            super()._marker(settings),
            key,
            identity.stamp(self._side_settings),
            identity.live_device(self._side_settings.gpu),
            identity.digest_file(Path(__file__)),
        )

    def _budget(self, row):
        if self._peak_limit is not None and row["peak_bytes"] > self._peak_limit:
            raise LabError("The two resident plans exceeded the measured memory budget")

    def _attach(self, secondary, inputs):
        _compatible(self.release, secondary)
        main = self._runner
        backend = main.backend
        solo = backend.build(Plan.read(secondary["plan"]))
        self._runner = _Runners(main, solo)
        limits = [s.max_peak_mib for s in (inputs.settings, self.settings) if s.max_peak_mib]
        self._peak_limit = min(limits) * 2**20 if limits else None
        # Verify the two paths with both layouts resident. A published plan
        # can be individually valid but exceed the cap when combined.
        primary = identity.identify(self.settings)
        if primary.fingerprint != self.release["fingerprint"]:
            raise LabError("The burst deployment changed during startup")
        self.canary_peak = 0
        for plan, data, size in ((solo, inputs, 1), (main, primary, main.plan.batch)):
            call = next((c for c in data.workload.verify if len(c.prompts) == size), None)
            if call is None:
                raise LabError("A plan has no corresponding verification call")
            _verify_loaded(backend, plan, data.settings, call)
            _, row = benchmark.time_call(backend, plan, call)
            self._budget(row)
            self.canary_peak = max(self.canary_peak, row["peak_bytes"])
        identity.assert_current(inputs)
        identity.assert_current(primary)
        if (
            self._signal != self._marker(self.settings)
            or self.single_reg.active()["id"] != secondary["id"]
            or self.reg.active()["id"] != self.release["id"]
        ):
            raise LabError("Deployment changed while preparing two profiles")
        self.single_release = secondary

    def refresh(self, *, full=False):
        with self._lock:
            if not full and self._runner and self._signal == self._marker(self.settings):
                return False
            primary = self.reg.active()
            marker = self._marker(Settings(**primary["settings"]))
            if marker[-1] != self._source or identity.code_digest() != self._code:
                raise LabError("Restart after updating the inference runtime")
            if not full and self._failed == marker:
                raise LabError("Pairing failed. Restore the inputs or retune the plans.")
            self._drop()
            self.single_release = None
            try:
                # Release both old layouts before either search can start.
                if identity.is_cuda(self._side_settings.gpu) or identity.is_cuda(
                    primary["settings"]["gpu"]
                ):
                    raise LabError("The two-profile server currently supports Apple silicon")
                secondary = ensure(self.single_reg.root, log=self.log)
                settings = Settings(**secondary["settings"])
                inputs = identity.identify(settings)
                if inputs.fingerprint != secondary["fingerprint"]:
                    raise LabError("The single-request deployment changed during startup")
                super().refresh(full=True)
                self._attach(secondary, inputs)
                self._failed = None
            except Exception:
                self._drop()
                self._failed = marker
                raise
            return True

    def infer(self, call, *, independent=False):
        with self._lock:
            # Use the ordinary inference path for stale-input checks, shadow
            # validation, queue isolation and process-local quarantine.
            response = super().infer(call, independent=independent)
            self._budget(response.metrics)
            if response.metrics.get("route_width") == 1 and not response.metrics.get(
                "fallback"
            ):
                return replace(
                    response,
                    release=self.single_release["id"],
                    plan=self._runner.single.plan.name,
                )
            return response


def _page(runtime, path):
    if path == "/v1/models":
        return _resource(runtime, path)
    runtime.refresh()
    if path == "/health":
        status = _resource(runtime, path)
        status["profiles"] = {
            "single": runtime.single_release["id"],
            "burst": runtime.release["id"],
            "batch": runtime._runner.plan.batch,
            "canary_peak_bytes": runtime.canary_peak,
        }
        return status
    pair = {
        "single": report.public_summary(runtime.single_reg),
        "burst": report.public_summary(runtime.reg),
    }
    if (
        pair["single"]["id"] != runtime.single_release["id"]
        or pair["burst"]["id"] != runtime.release["id"]
    ):
        raise LabError("Release changed during dashboard export")
    for summary in pair.values():
        summary.update(live=True, shadow=runtime.shadow, quarantined=runtime.quarantined)
    data = json.dumps({"profiles": pair}, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return Path(report.__file__).with_name("report.html").read_text().replace("/*DATA*/", data)


def serve_profiles(state, single_state, *, batch_window_ms, shadow, log, port=0):
    window = 0 if batch_window_ms is None else batch_window_ms
    if not 0 <= window <= 1000 or not 0 <= port <= 65535:
        raise LabError("Check the listening port and batch window")
    with ProfileRuntime(state, single_state, shadow=shadow, log=log) as runtime:
        with CoalescingServer(port, runtime, window_ms=window, log=log) as server:
            server.dispatch.resource = _page
            log(f"Serving http://127.0.0.1:{server.server_port} · Ctrl-C to stop")
            log(
                f"Using single requests and batches of {runtime.active_plan.batch}, window {window} ms"
            )
            server.run()
