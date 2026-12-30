"""Measure correct, on-time answers from concurrent loopback clients on Metal.

Each client waits for its last answer before sending one more prompt. A closed
loop measures capacity at fixed concurrency, not behavior at a fixed arrival rate.
An untimed replay checks the actual ordered groups formed by the HTTP queue.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import threading
from time import perf_counter_ns

from kernellab import Call, LabError, Runtime, Settings, benchmark, identity
from kernellab.registry import Registry
from kernellab.server import CoalescingServer
from kernellab.spec import Plan, Workload, parse_json
from scripts.client_results import jobs, summarize, validate_labels


class _Capture(Runtime):
    """Use the actual dispatch path. Observe the exact input order for a later audit."""

    frozen = False

    def refresh(self, *, full=False):
        if self.frozen and self._marker(self.settings) != self._signal:
            raise LabError("Deployment changed during replay")
        return super().refresh(full=full)

    def infer(self, call, **kwargs):
        try:
            result = super().infer(call, **kwargs)
            group = [self.indices[q] for q in call.prompts]
            m = result.metrics
            if m.get("fallback") or self._runner is not self.expected:
                raise LabError("Unexpected fallback or runner")
            if self.limit and m["peak_bytes"] > self.limit:
                raise LabError("Allocation limit exceeded")
            self.groups.append(
                dict(
                    ids=group,
                    ns=m["ns"],
                    peak=m["peak_bytes"],
                    kernels=m.get("kernel_dispatches", 0),
                )
            )
            return result
        except Exception:
            # Dispatch can retry a failed batch as individual calls. Reject even a
            # successful retry, so a run cannot silently switch to another policy.
            self.failed = True
            raise


def _send(port, barrier, tasks, inputs, expected, release, name):
    rows = []
    barrier.wait(timeout=20)
    for i in tasks:
        client = HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            start = perf_counter_ns()
            client.request("POST", "/generate", inputs[i], {"Content-Type": "application/json"})
            response = client.getresponse()
            data = json.loads(response.read())
            end = perf_counter_ns()
        finally:
            client.close()
        if response.status != 200 or data["release"] != release or data["plan"] != name:
            raise LabError(f"Unexpected server result at request {i+1}")
        if data["answers"] != [expected[i]]:
            raise LabError(f"Answer changed at request {i+1}")
        m = data["metrics"]
        rows.append(
            dict(id=i, start=start, ns=end - start, width=m["requests"], queued=m["queued_ns"])
        )
    return rows


def _trial(runtime, runner, job, inputs, expected, window_ms):
    """One server, one fixed runner and one connection per request in this trial."""
    runtime._runner = runtime.expected = runner
    runtime.groups = []
    runtime.failed = False
    n = job["clients"]
    barrier = threading.Barrier(n)
    release = runtime.release["id"]
    server = CoalescingServer(0, runtime, window_ms=window_ms)
    rows, errors = [], []

    def clients():
        try:
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=30)
            try:
                conn.request("GET", "/health")
                health = json.loads(conn.getresponse().read())
                if health.get("release") != release or health.get("plan") != runner.plan.name:
                    raise LabError("Server did not start with the requested plan")
            finally:
                conn.close()
            with ThreadPoolExecutor(n) as pool:
                pending = [
                    pool.submit(
                        _send,
                        server.server_port,
                        barrier,
                        ids,
                        inputs,
                        expected,
                        release,
                        runner.plan.name,
                    )
                    for ids in job["slices"]
                ]
                for worker in pending:
                    rows.extend(worker.result())
        except Exception as exc:
            errors.append(exc)
        finally:
            server.shutdown()

    with server:
        thread = threading.Thread(target=clients, daemon=True)
        thread.start()
        server.run()
        thread.join()
    if errors:
        raise errors[0]
    if runtime.failed or runtime.release["id"] != release:
        raise LabError("Runner failed or changed during a batch")
    zero = min(row["start"] for row in rows)
    for row in rows:
        row["start"] -= zero
    return {
        "role": job["role"],
        "clients": n,
        "pass": job["pass"],
        "rows": rows,
        "groups": runtime.groups,
    }


def _audit(backend, runners, trials, cases, answers, limit):
    seen = set()
    reports = []
    for trial in trials:
        role = trial["role"]
        if role == "serial":
            continue
        for group in trial["groups"]:
            ids = tuple(group["ids"])
            if (role, ids) in seen:
                continue
            seen.add((role, ids))
            call = Call(tuple(cases[i].prompts[0] for i in ids), cases[ids[0]].max_tokens)
            expected = tuple(answers[i] for i in ids)
            backend.reset_peak()
            result = backend.audit(runners[role], call, expected)
            if limit and backend.peak() > limit:
                raise LabError("Allocation limit exceeded during score replay")
            if result["different_frames"] or result["values"] <= 0:
                raise LabError(f"Vocabulary scores changed for {role} on group {ids}")
            reports.append(dict(role=role, ids=list(ids), **result))
    return reports


def indexed_calls(sample, known):
    cases = []
    for call in sample.calls:
        for prompt, check in zip(call.prompts, call.checks, strict=True):
            if prompt.strip() in known:
                raise LabError("Use distinct prompts held out from every selection split")
            known.add(prompt.strip())
            cases.append(Call((prompt,), call.max_tokens, (check,), len(cases) + 1))
    return cases


def run(state, workload, direct, clients, seed, window_ms, deadline_ms, min_quality=None):
    reg = Registry(state)
    release = reg.active()
    selected = Plan.read(release["plan"])
    settings = Settings(**release["settings"])
    inputs = identity.identify(settings)
    if inputs.fingerprint != release["fingerprint"]:
        raise LabError("Deployment is stale. Run ensure first.")
    if (
        identity.is_cuda(settings.gpu)
        or selected.engine != "compiled"
        or selected.batch < 2
        or not selected.kernels
        or settings.equivalence != "scores"
    ):
        raise LabError("Use a score-verified compiled Metal batch plan with kernels")
    if selected.cache != "fresh":
        print(
            "The plan reuses prompt prefixes. Independent HTTP requests stay separate.",
            flush=True,
        )
    if min_quality is not None:
        if settings.min_quality is not None and min_quality < settings.min_quality:
            raise LabError("Keep the saved minimum quality or choose a higher floor")
        # This applies only to the extra workload. The identity and live service are frozen.
        settings = replace(settings, min_quality=min_quality)
    raw = workload.read_bytes()
    sample = Workload.parse(raw, require_checks=True)
    known = {p.strip() for call in inputs.workload.calls for p in call.prompts}
    cases = indexed_calls(sample, known)
    schedule = jobs(len(cases), clients, seed)
    if not 0 <= window_ms <= 1000 or not 0 < deadline_ms <= 86_400_000:
        raise LabError("Invalid window or deadline")
    payloads = [
        json.dumps({"prompt": c.prompts[0], "max_tokens": c.max_tokens}).encode() for c in cases
    ]
    limit = int(settings.max_peak_mib * 2**20) if settings.max_peak_mib is not None else None
    doc = dict(
        release=release["id"],
        fingerprint=inputs.fingerprint,
        workload=sha256(raw).hexdigest(),
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
        clients=clients,
        seed=seed,
        window_ms=window_ms,
        deadline_ms=deadline_ms,
        sizes=[len(c.prompts) for c in sample.calls],
        caps=[c.max_tokens for c in cases],
        min_quality=1.0 if settings.min_quality is None else settings.min_quality,
        peak_limit=limit,
        plan=release["plan"],
        trials=[],
    )
    with _Capture(state, prepare=True) as runtime:
        if runtime.release["id"] != release["id"]:
            raise LabError("Deployment changed before timing")
        runtime.frozen = True
        runtime.indices = {c.prompts[0]: i for i, c in enumerate(cases)}
        runtime.limit = limit
        primary = runtime._runner
        backend = primary.backend
        refs, info = benchmark.reference(backend, cases, settings)
        answers = [refs[c.index][0] for c in cases]
        expected = json.loads(json.dumps([asdict(a) for a in answers]))
        doc["tokens"] = [len(a.token_ids) for a in answers]
        doc["passed"] = [
            c.checks[0].accepts(a.text) for c, a in zip(cases, answers, strict=True)
        ]
        validate_labels(doc, direct)
        if not info["quality"]["accepted"]:
            raise LabError("The reference missed the answer quality requirement")
        runners = {"selected": primary, "serial": backend.build()}
        try:
            runners["no-kernels"] = backend.build(replace(selected, kernels=()))
            for i, job in enumerate(schedule):
                peers = "1 client" if job["clients"] == 1 else f"{job['clients']} clients"
                print(
                    f"Trial {i+1}/{len(schedule)} · {peers} · {job['role']}",
                    flush=True,
                )
                trial = _trial(
                    runtime, runners[job["role"]], job, payloads, expected, window_ms
                )
                doc["trials"].append(trial)
            print("Checking all distinct dispatch groups", flush=True)
            doc["audits"] = _audit(backend, runners, doc["trials"], cases, answers, limit)
        finally:
            runtime._runner = primary
            for key, runner in runners.items():
                if key != "selected":
                    runner.close()
    identity.assert_current(inputs)
    if reg.active()["id"] != release["id"] or raw != workload.read_bytes():
        raise LabError("Deployment or input changed during replay")
    doc["matched"] = True
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path(".kernellab"))
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--independent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--window-ms", type=float, default=5)
    parser.add_argument("--deadline-ms", type=float, default=500)
    parser.add_argument(
        "--min-quality", type=float, help="Quality floor for this independent trace"
    )
    parser.add_argument("--seed", type=int, default=443)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise LabError("Choose a new output file")
        direct = parse_json(args.independent.read_bytes())
        doc = run(
            args.state,
            args.workload,
            direct,
            args.clients,
            args.seed,
            args.window_ms,
            args.deadline_ms,
            args.min_quality,
        )
        result = summarize(doc, direct)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(doc, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
            f.write("\n")
        print(json.dumps(result, indent=2, allow_nan=False))
    except (
        LabError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        RuntimeError,
        OSError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
