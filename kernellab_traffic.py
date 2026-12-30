"""Choose a Metal deployment for concurrent individual requests.

Use one queue, FIFO ordering and the ordinary Dispatch implementation. A tuning
client submits its next request as soon as the previous answer is ready. Time is
measured at the queue boundary. Network and JSON overhead are excluded.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import sys
from threading import Barrier
from time import perf_counter_ns

from kernellab import LabError, Runtime, Settings, benchmark, identity, report, search
from kernellab.deployment import Completion, _verify_loaded
from kernellab.dispatch import Dispatch
from kernellab.registry import Registry, utc
from kernellab.server import CoalescingServer, _resource
from kernellab.spec import Call, Plan, Workload, MAX_CHARS, digest, parse_json


def policy(clients, window_ms):
    if type(clients) is not int or not 1 <= clients <= 32:
        raise LabError("Choose between 1 and 32 simultaneous clients")
    if type(window_ms) not in (int, float) or not 0 <= window_ms <= 1000:
        raise LabError("Use a batch window between 0 and 1000 ms")
    return dict(
        clients=clients, window_ms=float(window_ms), source=identity.digest_file(Path(__file__))
    )


def _individual(calls):
    singles = []
    for group in calls:
        checks = group.checks or (None,) * len(group.prompts)
        for p, c in zip(group.prompts, checks, strict=True):
            singles.append(Call((p,), group.max_tokens, (c,), len(singles)))
    return singles


def _grouped(inputs, clients):
    """Derive only in-memory search groups. Keep the original file in the identity."""
    batch = min(inputs.settings.max_batch, clients)
    next_id = 0

    def split(rows):
        nonlocal next_id
        out = []
        cases = _individual(rows)
        if cases and len(cases) < clients:
            raise LabError("Supply at least one prompt per client in each workload split")
        start = 0
        while start < len(cases):
            cap = cases[start].max_tokens
            end = start + 1
            chars = len(cases[start].prompts[0])
            while end < min(start + batch, len(cases)) and cases[end].max_tokens == cap:
                chars += len(cases[end].prompts[0])
                if chars > MAX_CHARS:
                    break
                end += 1
            next_id += 1
            chunk = cases[start:end]
            out.append(
                Call(
                    tuple(item.prompts[0] for item in chunk),
                    cap,
                    tuple(item.checks[0] for item in chunk),
                    next_id,
                )
            )
            start = end
        return tuple(out)

    original = inputs.workload
    return replace(
        inputs,
        workload=Workload(split(original.tune), split(original.verify), split(original.audit)),
    )


class _Trial:
    """Expose one runner to Dispatch without activating it."""

    def __init__(self, runner, limit):
        self.runner = runner
        self.active_plan = runner.plan
        self.groups = {}
        self.limit = limit
        self.failed = False

    def refresh(self):
        pass

    def infer(self, call, *, independent):
        try:
            answers, metrics = benchmark.time_call(self.runner.backend, self.runner, call)
            if self.limit is not None and metrics["peak_bytes"] > self.limit:
                raise LabError("Client replay exceeded the memory budget")
            if len(answers) != len(call.prompts):
                raise LabError("Incomplete inference group")
            # The actual arrival order may differ from the input order.
            self.groups[(call.prompts, call.max_tokens)] = answers
            return Completion("trial", self.active_plan.name, answers, metrics)
        except Exception:
            # Dispatch retries failed groups separately. Never qualify such a plan.
            self.failed = True
            raise


def _pass(trial, cases, expected, order, config):
    workers = config["clients"]
    queue = Dispatch(trial, None, config["window_ms"])
    ready = Barrier(workers)

    def worker(items):
        rows = []
        ready.wait(timeout=30)
        for i in items:
            started = perf_counter_ns()
            result = queue.submit(cases[i]).result()
            done = perf_counter_ns()
            if result.answers != expected[i]:
                raise LabError("Client reply differed from serial generation")
            m = result.metrics
            first = m.get("first_token_ns")
            rows.append(
                dict(
                    case=i,
                    start=started,
                    ns=done - started,
                    queued_ns=m["queued_ns"],
                    first_token_ns=m["queued_ns"] + first if first else None,
                    peak_bytes=m["peak_bytes"],
                    width=m["requests"],
                )
            )
        return rows

    with ThreadPoolExecutor(workers) as pool:
        try:
            pending = [pool.submit(worker, order[i::workers]) for i in range(workers)]
            while not all(f.done() for f in pending):
                queue.step(0.01)
            rows = [row for f in pending for row in f.result()]
        finally:
            queue.close()
    if trial.failed or sorted(r["case"] for r in rows) != sorted(order):
        raise LabError("Incomplete queue measurement")
    start = min(r["start"] for r in rows)
    for r in rows:
        r["start"] -= start
    return rows


def _totals(passes):
    rows = [row for run in passes for row in run]
    wall = sum(max(r["start"] + r["ns"] for r in run) for run in passes)

    def p95(key):
        series = [r[key] for r in rows]
        if None in series:
            return None
        return sorted(series)[math.ceil(0.95 * len(rows)) - 1] / 1e6

    return dict(
        requests=len(rows),
        total_ns=wall,
        requests_per_s=len(rows) * 1e9 / wall,
        p95_ms=p95("ns"),
        queue_p95_ms=p95("queued_ns"),
        first_token_p95_ms=p95("first_token_ns"),
        peak_mib=max(r["peak_bytes"] for r in rows) / 2**20,
        requests_by_width={
            str(k): v for k, v in sorted(Counter(r["width"] for r in rows).items())
        },
    )


def _audit_groups(backend, trial):
    """Rebuild the plan. Check the vocabulary on every distinct dispatch order."""
    runner = backend.build(Plan.read(asdict(trial.active_plan)))
    frames = values = 0
    try:
        for (prompts, cap), answers in trial.groups.items():
            call = Call(prompts, cap)
            got, _ = benchmark.time_call(backend, runner, call)
            if got != answers:
                raise LabError("Client group changed after rebuild")
            audit = backend.audit(runner, call, answers)
            if trial.limit is not None and backend.peak() > trial.limit:
                raise LabError("Group confirmation exceeded the memory budget")
            if (
                audit["different_frames"]
                or not audit["values"]
                or audit["frames"] != sum(len(a.token_ids) for a in answers)
            ):
                raise LabError("Client group changed vocabulary scores")
            frames += audit["frames"]
            values += audit["values"]
        return dict(groups=len(trial.groups), frames=frames, values=values)
    finally:
        runner.close()
        backend.collect()


def _queue(backend, calls, refs, plan, settings, config):
    """Include the same reference passes, with the same per-client inputs."""
    cases = _individual(calls)
    expected = [(a,) for call in calls for a in refs[call.index]]
    limit = settings.max_peak_mib * 2**20 if settings.max_peak_mib is not None else None
    rng = random.Random(settings.seed)
    by_role = {}
    raw = {}
    try:
        for role, item in (("serial", Plan()), ("candidate", plan)):
            if role == "candidate" and item == Plan():
                break
            by_role[role] = _Trial(backend.build(item), limit)
            raw[role] = []
        order = list(range(len(cases)))
        for trial in by_role.values():
            _pass(trial, cases, expected, order[: config["clients"]], config)
        for rep in range(settings.rounds):
            rng.shuffle(order)
            for name in list(by_role)[:: (-1 if rep % 2 else 1)]:
                raw[name].append(_pass(by_role[name], cases, expected, order, config))
        serial = _totals(raw["serial"])
        candidate = _totals(raw.get("candidate", raw["serial"]))
        rejected = benchmark.policy_reasons(candidate, settings)
        if plan != Plan():
            if candidate["p95_ms"] > serial["p95_ms"] * settings.max_p95_ratio:
                rejected.append("p95_regression")
            if candidate["total_ns"] > serial["total_ns"] * (1 - settings.min_gain):
                rejected.append("gain_below_floor")
            if plan.batch > 1 and set(candidate["requests_by_width"]) == {"1"}:
                rejected.append("no_batch")
    finally:
        for trial in by_role.values():
            trial.runner.close()
        backend.collect()
    doc = dict(
        name=plan.name, passes=raw, serial=serial, candidate=candidate, rejected=rejected
    )
    if not rejected and plan != Plan():
        doc["confirmation"] = _audit_groups(backend, by_role["candidate"])
    return doc


def _shortlist(report, clients):
    # Hold the initial screening and validation gates fixed. Additional client
    # trials can disqualify a survivor. They never revive a rejected plan.
    by_width = {}
    for trial in sorted(
        (r for r in report["verification"] if not r["rejected"]),
        key=lambda r: r["candidate"]["total_ns"],
    ):
        plan = Plan.read(trial["plan"])
        if plan.cache == "fresh" and plan.batch <= clients:
            by_width.setdefault(plan.batch, trial)
    return list(by_width.values())


def _choose(backend, inputs, report, config, log):
    settings = inputs.settings
    data = inputs.workload
    # Regenerate reference outputs outside every timed queue trial. The standard
    # search has not opened the audit split yet.
    refs, checks = benchmark.reference(backend, data.tune + data.verify, settings)
    if not checks["quality"]["accepted"]:
        raise LabError("Serial generation missed the quality requirement")
    clients = report["service"] = {"policy": config, "verification": []}
    eligible = []
    for trial in _shortlist(report, config["clients"]):
        plan = Plan.read(trial["plan"])
        log(f"Queue · {config['clients']} clients · {plan.name}")
        try:
            trial["confirmation"] = benchmark.confirm(
                backend, plan, data.tune + data.verify, refs, settings
            )
            row = _queue(backend, data.verify, refs, plan, settings, config)
        except (LabError, RuntimeError, ValueError, TypeError, MemoryError) as e:
            row = dict(
                name=plan.name,
                rejected=["queue_check"],
                reason=str(e) if type(e) is LabError else type(e).__name__,
            )
        clients["verification"].append(row)
        if not row["rejected"]:
            candidate = row["candidate"]
            log(
                f"Queue passed · {plan.name} · {candidate['requests_per_s']:.2f} replies/s · p95 {candidate['p95_ms']:.1f} ms"
            )
            eligible.append((candidate["total_ns"], plan, trial))
        else:
            log(f"Queue excluded · {plan.name} · {', '.join(row['rejected'])}")
    if eligible:
        _, plan, trial = min(eligible, key=lambda item: item[0])
    else:
        plan = Plan()
        for split in ("tune_reference", "verify_reference"):
            if benchmark.policy_reasons(report[split]["metrics"], settings):
                raise LabError("No client plan met the requirements")
        row = _queue(backend, data.verify, refs, plan, settings, config)
        clients["verification"].append(row)
        if row["rejected"]:
            raise LabError("Serial execution failed the queue limits")
        trial = dict(
            candidate=report["verify_reference"]["metrics"],
            relative_time=1.0,
            confirmation=benchmark.confirm(
                backend, plan, data.tune + data.verify, refs, settings
            ),
        )
    clients["selected"] = plan.name
    log(f"Queue choice · {plan.name}")
    search.audit_final(backend, inputs, plan, report, log)
    if data.audit:
        audit_refs, checks = benchmark.reference(backend, data.audit, settings)
        if not checks["quality"]["accepted"]:
            raise LabError("Final reference missed the quality requirement")
        row = clients["audit"] = _queue(backend, data.audit, audit_refs, plan, settings, config)
        if row["rejected"]:
            raise LabError(
                "Final queue audit blocked activation (" + ", ".join(row["rejected"]) + ")"
            )
    return plan, trial


def _search(reg, inputs, config, log, force=False):
    settings = inputs.settings
    if (
        settings.include_compile
        or settings.equivalence != "scores"
        or inputs.identity["device"]["backend"] != "metal"
    ):
        raise LabError("Client tuning requires a score-checked Apple silicon model")
    if reg.pointer.exists():
        last = reg.active()
        if "service" not in last:
            raise LabError("Use a separate directory for client tuning")
        if (
            not force
            and last["fingerprint"] == inputs.fingerprint
            and last["service"] == config
            and last["settings"] == asdict(settings)
        ):
            log("Unchanged · using the saved client plan")
            return last
    batches = _grouped(inputs, config["clients"])
    start = perf_counter_ns()
    run = reg.begin()
    doc = dict(
        id=run.id,
        status="searching",
        started=utc(),
        fingerprint=inputs.fingerprint,
        identity=inputs.identity,
    )
    run.report(doc)
    try:
        backend = identity.make_backend(settings)
        doc["load_ns"] = perf_counter_ns() - start
        grouped, _ = search.experiment(backend, batches, run, doc, log)
        doc["grouped_choice"] = grouped.name
        plan, trial = _choose(backend, batches, doc, config, log)
        identity.assert_current(inputs)
        if config != policy(config["clients"], config["window_ms"]):
            raise LabError("The client tuner changed during this search")
        doc.update(
            status="validated",
            finished=utc(),
            selected=asdict(plan),
            tuning_ns=perf_counter_ns() - start,
        )
        run.report(doc)
        release = dict(
            schema=1,
            id=run.id,
            created=utc(),
            fingerprint=inputs.fingerprint,
            identity=inputs.identity,
            settings=asdict(settings),
            plan=asdict(plan),
            report_digest=digest(doc),
            metrics=trial["candidate"],
            control=trial.get("stock"),
            relative_time=trial["relative_time"],
            confirmation=trial["confirmation"],
            service=config,
        )
        if doc.get("audit"):
            release["audit"] = {
                key: doc["audit"][key] for key in ("candidate", "relative_time", "confirmation")
            }
        current = reg.activate(run, release)
    except BaseException as error:
        doc.update(
            status="failed",
            finished=utc(),
            reason=str(error) if type(error) is LabError else type(error).__name__,
        )
        run.report(doc)
        raise
    log(f"Active · {plan.name} · {run.id[:10]}")
    return current


def _saved(reg):
    release = reg.active()
    config = release.get("service")
    if not isinstance(config, dict) or not {"clients", "window_ms", "source"} <= config.keys():
        raise LabError("No saved client deployment")
    return release, config


class ClientRuntime(Runtime):
    """Retune with the original queue policy if the standard identity changes."""

    def __init__(self, state, *, shadow=False, log=print):
        super().__init__(state, shadow=shadow, prepare=True, log=log)
        _, config = _saved(self.reg)
        self.window = config["window_ms"]
        self._source = identity.digest_file(Path(__file__))

    def _marker(self, settings):
        return super()._marker(settings), identity.digest_file(Path(__file__))

    def refresh(self, *, full=False):
        with self._lock:
            if not full and self._runner and self._signal == self._marker(self.settings):
                return False
            self._drop()
            with self.reg.lock():
                prior, config = _saved(self.reg)
                settings = Settings(**prior["settings"])
                signal = self._marker(settings)
                if signal[-1] != self._source or identity.code_digest() != self._code:
                    raise LabError("Restart after updating the client tuner")
                if config["window_ms"] != self.window:
                    raise LabError("Reopen the server to use the new queue window")
                if not full and self._failed == signal:
                    raise LabError("Client tuning failed. Restore the inputs or restart.")
                try:
                    inputs = identity.identify(settings)
                    current = policy(config["clients"], self.window)
                    doc = _search(self.reg, inputs, current, self.log)
                    backend = identity.make_backend(settings)
                    self._runner = backend.build(Plan.read(doc["plan"]))
                    _verify_loaded(backend, self._runner, settings, inputs.workload.verify[0])
                    identity.assert_current(inputs)
                    self.settings = settings
                    self.release = doc
                    self._signal = self._marker(settings)
                    if (
                        self._signal[-1] != self._source
                        or identity.stamp(settings) != inputs.signal
                        or self.reg.active()["id"] != doc["id"]
                    ):
                        raise LabError("Client deployment changed during startup")
                    self._failed = None
                    if self._quarantine_id != doc["id"]:
                        self._quarantine_id = None
                except Exception:
                    self._drop()
                    self._failed = signal
                    raise
            return True


def service_summary(reg):
    doc, config = _saved(reg)
    detail = parse_json((reg.runs / doc["id"] / "report.json").read_bytes())
    if digest(detail) != doc["report_digest"] or detail["service"]["policy"] != config:
        raise LabError("Queue validation record changed")
    proof = detail["service"]
    if proof["selected"] != Plan.read(doc["plan"]).name:
        raise LabError("Queue choice differs from activated plan")

    def compact(r):
        return {
            k: r[k]
            for k in ("name", "rejected", "candidate", "serial", "confirmation")
            if k in r
        }

    return dict(
        release=doc["id"],
        grouped=detail["grouped_choice"],
        policy=config,
        selected=proof["selected"],
        verification=[compact(r) for r in proof["verification"]],
        audit=compact(proof["audit"]) if "audit" in proof else None,
    )


def _page(runtime, path):
    if path != "/":
        response = _resource(runtime, path)
        if path == "/health":
            response["clients"] = runtime.release["service"]["clients"]
            response["window_ms"] = runtime.window
        return response
    runtime.refresh()
    view = report.public_summary(runtime.reg)
    client = service_summary(runtime.reg)
    if view["id"] != runtime.release["id"] or client["release"] != view["id"]:
        raise LabError("Queue deployment changed during export")
    view.update(
        service=client, live=True, shadow=runtime.shadow, quarantined=runtime.quarantined
    )
    data = json.dumps(view, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return Path(report.__file__).with_name("report.html").read_text().replace("/*DATA*/", data)


def serve_clients(state, *, batch_window_ms, shadow, log, port=0):
    _, config = _saved(Registry(state))
    if batch_window_ms is not None and batch_window_ms != config["window_ms"]:
        raise LabError("Repeat the client search to change the queue window")
    with ClientRuntime(state, shadow=shadow, log=log) as runtime:
        with CoalescingServer(port, runtime, window_ms=runtime.window, log=log) as server:
            server.dispatch.resource = _page
            log(f"Serving http://127.0.0.1:{server.server_port} · Ctrl-C to stop")
            log(
                f"Selected for {runtime.release['service']['clients']} clients · {runtime.window:g} ms queue window"
            )
            server.run()


def main(argv=None):
    from kernellab.cli import parser

    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--clients", type=int, required=True)
    cli.add_argument("--batch-window-ms", type=float, default=5.0)
    opts, rest = cli.parse_known_args(argv)
    fields = vars(parser().parse_args(["optimize", *rest]))
    state = fields.pop("state")
    force = fields.pop("force")
    fields.pop("command")
    if fields.pop("json"):
        cli.error("Use the regular optimizer for JSON output")

    def log(message):
        print(message, file=sys.stderr, flush=True)

    try:
        settings = Settings(**fields)
        if identity.is_cuda(settings.gpu):
            raise LabError("Client tuning requires Apple silicon")
        config = policy(opts.clients, opts.batch_window_ms)
        with Registry(state).lock() as reg:
            _search(reg, identity.identify(settings), config, log, force)
    except KeyboardInterrupt:
        return 130
    except (LabError, ValueError, ImportError, OSError, RuntimeError) as e:
        log(f"KernelLab · {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
