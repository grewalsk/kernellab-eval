"""Replay a predetermined one/eight caller schedule over real loopback HTTP on Metal.

The test uses a public, disjoint binary Yelp review workload. The JSON includes
reference class labels in request order. It excludes text and generated tokens.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import threading
from time import perf_counter_ns

from kernellab import LabError, benchmark, identity
from kernellab.server import CoalescingServer
from kernellab.spec import Plan, Workload, parse_json
import kernellab_traffic as traffic
from kernellab_varying import VaryingRuntime, VaryingServer
from scripts import client_replay as client
from scripts.client_results import check, validate_labels
from scripts.varying_results import ROLES, TRACE, schedule, sources, summarize


class _Observed(client._Capture):
    """Record the release returned by the runtime for each group."""

    def infer(self, call, **kwargs):
        try:
            result = super().infer(call, **kwargs)
            self.groups[-1]["route"] = self.routes[(result.release, result.plan)]
            return result
        except Exception:
            self.failed = True
            raise


class _Both(_Observed, VaryingRuntime):
    pass


class _Fixed(_Observed, traffic.ClientRuntime):
    """Borrow one verified runner. The owner keeps both layouts resident."""

    def __init__(self, reg, release, runner, owner):
        super().__init__(reg.root, log=lambda _: None)
        check(
            reg.active()["id"] == release["id"] and runner.plan == Plan.read(release["plan"]),
            "Wrong fixed deployment",
        )
        self.settings = owner.settings
        self.release = release
        self._runner = runner
        self._signal = self._marker(self.settings)
        self.frozen = True


def _send(port, barrier, tasks, inputs, expected, routes):
    rows = []
    barrier.wait(timeout=30)
    for i in tasks:
        conn = HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            start = perf_counter_ns()
            conn.request("POST", "/generate", inputs[i], {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = json.loads(response.read())
            end = perf_counter_ns()
        finally:
            conn.close()
        check(response.status == 200 and data["answers"] == [expected[i]], "Unexpected reply")
        meta = data["metrics"]
        route = routes[(data["release"], data["plan"])]
        check(not meta.get("fallback"), "Unexpected reference fallback")
        rows.append(
            dict(
                id=i,
                start=start,
                ns=end - start,
                width=meta["requests"],
                queued=meta["queued_ns"],
                route=route,
            )
        )
    return rows


def _session(runtime, jobs, inputs, expected):
    """All phases run on a single live endpoint. No phase label enters the runtime."""
    if jobs[0]["role"] == "varying":
        server = VaryingServer(0, runtime)
    else:
        server = CoalescingServer(0, runtime, window_ms=runtime.window)
    trials = []
    errors = []

    def clients():
        port = server.server_port
        try:
            conn = HTTPConnection("127.0.0.1", port, timeout=60)
            try:
                conn.request("GET", "/health")
                health = json.loads(conn.getresponse().read())
                check(
                    health["status"] == "ready"
                    and health["release"] == runtime.release["id"]
                    and not health["quarantined"]
                    and not health["shadow"],
                    "Unexpected endpoint",
                )
            finally:
                conn.close()
            for job in jobs:
                count = job["clients"]
                barrier = threading.Barrier(count)
                runtime.groups = []
                rows = []
                with ThreadPoolExecutor(count) as pool:
                    work = [
                        pool.submit(_send, port, barrier, s, inputs, expected, runtime.routes)
                        for s in job["slices"]
                    ]
                    for f in work:
                        rows.extend(f.result())
                check(not runtime.failed, "Inference group failed, including possible retries")
                zero = min(r["start"] for r in rows)
                for row in rows:
                    row["start"] -= zero
                trial = {k: v for k, v in job.items() if k != "slices"}
                trials.append(dict(trial, rows=rows, groups=runtime.groups))
        except Exception as e:
            errors.append(e)
        finally:
            server.shutdown()

    with server:
        worker = threading.Thread(target=clients, daemon=True)
        worker.start()
        server.run()
        worker.join()
    if errors:
        raise errors[0]
    return trials


def _setup(both, cases, limit):
    releases = {"single": both.single_release, "burst": both.release}
    runners = {k: getattr(both._runner, k) for k in ROLES[:2]}
    runtimes = {"varying": both}
    for role, reg in (("single", both.single_reg), ("burst", both.reg)):
        runtimes[role] = _Fixed(reg, releases[role], runners[role], both)
    routes = {(v["id"], runners[k].plan.name): k for k, v in releases.items()}
    for rt in runtimes.values():
        rt.indices = {c.prompts[0]: i for i, c in enumerate(cases)}
        rt.routes = routes
        rt.expected = rt._runner
        rt.frozen = True
        rt.limit = limit
        rt.failed = False
    return runners, runtimes, releases


def run(state, workload, single, burst):
    raw = workload.read_bytes()
    check(sha256(raw).hexdigest() == TRACE, "Use the pinned varying.jsonl")
    check(
        single == {**burst, "release": single["release"]} and single["matched"],
        "Independent answers do not agree",
    )
    with _Both(state, log=lambda _: None) as both:
        opts = both.settings
        ident = identity.identify(opts)
        check(
            ident.fingerprint == both.release["fingerprint"]
            and both.release["service"] == traffic.policy(8, 5)
            and opts.precision == "q4"
            and opts.max_peak_mib == 1024
            and opts.min_quality == 0.75
            and opts.equivalence == "scores",
            "Use the original Q4 eight-client and one-client searches",
        )
        check(
            both.single_release["id"] == single["release"]
            and both.release["id"] == burst["release"],
            "Use the same two releases as the independent loads",
        )
        seen = {p.strip() for c in ident.workload.calls for p in c.prompts}
        cases = client.indexed_calls(Workload.parse(raw, require_checks=True), seen)
        payloads = [
            json.dumps(dict(prompt=c.prompts[0], max_tokens=c.max_tokens)).encode()
            for c in cases
        ]
        limit = 1024 * 2**20
        runners, runtimes, releases = _setup(both, cases, limit)
        check(
            runners["single"].plan == Plan()
            and runners["burst"].plan.batch == 4
            and runners["burst"].plan.kernels,
            "Use the retained reference and batch-four plans",
        )
        backend = both._runner.backend
        refs, quality = benchmark.reference(backend, cases, opts)
        check(quality["quality"]["accepted"], "The model failed the accuracy floor")
        answers = [refs[c.index][0] for c in cases]
        expected = json.loads(json.dumps([asdict(a) for a in answers]))
        doc = dict(
            sources=sources(),
            fingerprint=ident.fingerprint,
            workload=TRACE,
            plans={k: v["plan"] for k, v in releases.items()},
            releases={k: v["id"] for k, v in releases.items()},
            seed=739,
            window_ms=5,
            deadline_ms=500,
            peak_limit=limit,
            min_quality=0.75,
            sizes=[1] * len(cases),
            caps=[c.max_tokens for c in cases],
            tokens=[len(a.token_ids) for a in answers],
            positive=[c.checks[0].value == "positive" for c in cases],
            passed=[c.checks[0].accepts(a.text) for c, a in zip(cases, answers, strict=True)],
            trials=[],
        )
        validate_labels({**doc, "release": single["release"]}, single)
        for i, jobs in enumerate(schedule()):
            role = jobs[0]["role"]
            print(f"Endpoint {i+1}/9 · {role} · four phases", flush=True)
            doc["trials"].extend(_session(runtimes[role], jobs, payloads, expected))
        print("Checking each observed group on the runner that served it", flush=True)
        observed = [
            dict(role=g["route"], groups=[g]) for t in doc["trials"] for g in t["groups"]
        ]
        doc["audits"] = client._audit(backend, runners, observed, cases, answers, limit)
        identity.assert_current(ident)
        check(
            both._signal == both._marker(opts) and workload.read_bytes() == raw,
            "Changed deployment or request file",
        )
        doc["matched"] = True
        return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("state", "workload", "single", "burst", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    opts = p.parse_args()
    if opts.output.exists():
        p.error("Choose a fresh result path")
    try:
        single, burst = (parse_json(p.read_bytes()) for p in (opts.single, opts.burst))
        doc = run(opts.state, opts.workload, single, burst)
        with opts.output.open("x", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"), sort_keys=True, allow_nan=False)
            f.write("\n")
        print(json.dumps(summarize(doc, single, burst), indent=2, allow_nan=False))
    except (LabError, OSError, ValueError, TypeError, RuntimeError, KeyError, IndexError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
