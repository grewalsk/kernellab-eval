"""Measure independent simultaneous loopback clients with and without batching.

Both routes load the same active plan in the same process. Each route runs
one burst at a time. The clock covers HTTP connection, queuing, generation,
reply transfer and JSON parsing. A fresh serial stock replay supplies truth.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from http.client import HTTPConnection
import json
from math import ceil
from pathlib import Path
import threading
from time import perf_counter_ns

from kernellab import LabError, Runtime, Settings, benchmark, identity
from kernellab.registry import Registry
from kernellab.server import CoalescingServer, LocalServer
from kernellab.spec import Workload


def request(port, prompt, limit, barrier):
    client = HTTPConnection("127.0.0.1", port, timeout=180)
    data = json.dumps({"prompt": prompt, "max_tokens": limit}).encode()
    try:
        barrier.wait(timeout=15)
        start = perf_counter_ns()
        client.request("POST", "/generate", data, headers={"Content-Type": "application/json"})
        response = client.getresponse()
        doc = json.loads(response.read())
        end = perf_counter_ns()
        if response.status != 200:
            raise LabError("The local server rejected an inference request")
        return doc, start, end
    finally:
        client.close()


def burst(runtime, call, expected, window, executor):
    if window is None:
        server = LocalServer(0, runtime)
    else:
        server = CoalescingServer(0, runtime, window_ms=window)
    results = []
    failures = []
    barrier = threading.Barrier(len(call.prompts))

    def client():
        try:
            pending = [
                executor.submit(request, server.server_port, p, call.max_tokens, barrier)
                for p in call.prompts
            ]
            results.extend(f.result() for f in pending)
        except Exception as exc:
            failures.append(exc)
        finally:
            server.shutdown()

    with server:
        worker = threading.Thread(target=client, daemon=True)
        worker.start()
        if window is None:
            server.serve_forever(poll_interval=0.015)
        else:
            server.run()
        worker.join()
    if failures:
        raise failures[0]
    for truth, (doc, _, _) in zip(expected, results, strict=True):
        actual = doc["answers"]
        if doc["release"] != runtime.release["id"] or actual != [
            json.loads(json.dumps(asdict(truth)))
        ]:
            raise LabError(f"HTTP result diverged on line {call.index}")
    begin = min(start for _, start, _ in results)
    end = max(stop for _, _, stop in results)
    return {
        "ns": end - begin,
        "arrival_spread_ns": max(start for _, start, _ in results) - begin,
        "request_ns": [stop - start for _, start, stop in results],
        "requests_per_dispatch": [d["metrics"].get("requests", 1) for d, _, _ in results],
    }


def summary(rows):
    wall = sum(r["ns"] for r in rows)
    ns = sorted(t for r in rows for t in r["request_ns"])
    sizes = [k for r in rows for k in r["requests_per_dispatch"]]
    return {
        "bursts": len(rows),
        "requests": len(ns),
        "total_ns": wall,
        "ms_per_burst": wall / len(rows) / 1e6,
        "ms_per_request": sum(ns) / len(ns) / 1e6,
        "requests_per_second": len(ns) * 1e9 / wall,
        "p95_request_ms": ns[ceil(0.95 * len(ns)) - 1] / 1e6,
        "merged_requests": sum(k > 1 for k in sizes),
    }


def run(state, workload, window_ms, rounds, seed):
    if rounds <= 0 or rounds % 2 or not 0 <= window_ms <= 1000:
        raise LabError("Use an even positive round count and a 0–1000 ms window")
    reg = Registry(state)
    release = reg.active()
    settings = Settings(**release["settings"])
    inputs = identity.identify(settings)
    if inputs.fingerprint != release["fingerprint"]:
        raise LabError("Deployment is stale. Run ensure first.")
    raw = workload.read_bytes()
    sample = Workload.parse(raw)
    calls = sample.calls
    known = {p.strip() for c in inputs.workload.calls for p in c.prompts}
    if any(p.strip() in known for c in calls for p in c.prompts):
        raise LabError("Use prompts excluded from optimization")
    if any(len(c.prompts) < 2 for c in calls):
        raise LabError("Each replay line should include two or more simultaneous requests")
    if release["plan"]["batch"] < 2 or release["plan"]["cache"] != "fresh":
        raise LabError("The active plan is ineligible for independent request batching")
    backend = identity.make_backend(settings)
    references, ref = benchmark.reference(backend, calls, settings)
    if not ref["quality"]["accepted"]:
        raise LabError("Reference failed the answer checks")
    backend.collect()
    del backend
    pairs = []
    with (
        Runtime(state, prepare=True) as runtime,
        ThreadPoolExecutor(max(len(c.prompts) for c in calls)) as pool,
    ):
        if runtime.release["id"] != release["id"]:
            raise LabError("Active plan changed")

        def process(call, role):
            if runtime.release["id"] != release["id"]:
                raise LabError("Active plan changed")
            record = burst(
                runtime,
                call,
                references[call.index],
                window_ms if role == "queued" else None,
                pool,
            )
            if runtime.release["id"] != release["id"]:
                raise LabError("Server reloaded during replay")
            return record

        warmup = {role: process(calls[0], role) for role in ["single", "queued"]}
        for rep, call, first in benchmark.schedule(calls, rounds, seed):
            roles = ("queued", "single") if first else ("single", "queued")
            row = {"case": call.index, "round": rep, "first": roles[0]}
            for role in roles:
                row[role] = process(call, role)
            pairs.append(row)
            print(f"Paired burst {len(pairs)}/{rounds*len(calls)}", flush=True)
    identity.assert_current(inputs)
    if reg.active()["id"] != release["id"]:
        raise LabError("Release changed")
    reports = {name: summary([p[name] for p in pairs]) for name in ("single", "queued")}
    return {
        "release": release["id"],
        "workload": sha256(raw).hexdigest(),
        "seed": seed,
        "rounds": rounds,
        "window_ms": window_ms,
        "matched": True,
        "reference": ref["quality"],
        "warmup": warmup,
        "pairs": pairs,
        **reports,
        "relative_time": reports["queued"]["total_ns"] / reports["single"]["total_ns"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--state", type=Path, default=Path(".kernellab"))
    cli.add_argument("--workload", type=Path, required=True)
    cli.add_argument("--window-ms", type=float, default=5)
    cli.add_argument("--rounds", type=int, default=2)
    cli.add_argument("--seed", type=int, default=443)
    cli.add_argument("--output", type=Path, required=True)
    args = vars(cli.parse_args())
    out = args.pop("output")
    if out.exists():
        cli.error("Choose a new output path")
    result = run(**args)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(out)
    print(json.dumps({k: result[k] for k in ["single", "queued", "relative_time"]}, indent=2))


if __name__ == "__main__":
    main()
