"""Compare real automatic dispatch with each fixed route on the same loopback server.

The client submits one call at a time. A call can be one prompt or an explicit
array. All three arms retain the two GPU layouts and share one copy of the model.
Each call visits each policy in each timing position exactly once. The benchmark
chooses policies internally. No HTTP parameter can set a policy.
"""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import random
import threading
from time import perf_counter_ns

import kernellab_profiles as profiles
from kernellab import LabError, Settings, benchmark, identity
from kernellab.server import CoalescingServer
from kernellab.spec import Workload

POLICIES = ("auto", "single", "burst")


def schedule(cases, seed):
    rng = random.Random(seed)
    rotations = {i: rng.sample(POLICIES, len(POLICIES)) for i in sorted(cases)}
    for pos in range(3):
        order = sorted(cases)
        rng.shuffle(order)
        for key in order:
            row = rotations[key]
            yield pos, key, row[pos:] + row[:pos]


class _TrialRoutes(profiles._Runners):
    """Fix one arm in the harness without giving clients a routing override."""

    policy = "auto"

    def run(self, call):
        if self.policy == "auto":
            return super().run(call)
        runner = self.single if self.policy == "single" else self.burst
        result = runner.run(call)
        return replace(result, stats={**result.stats, "route_width": runner.plan.batch})


def request(port, call, expected, route):
    payload = json.dumps({"prompts": call.prompts, "max_tokens": call.max_tokens})
    client = HTTPConnection("127.0.0.1", port=port, timeout=180)
    try:
        start = perf_counter_ns()
        client.request("POST", "/generate", payload, {"Content-Type": "application/json"})
        response = client.getresponse()
        data = json.loads(response.read())
        elapsed = perf_counter_ns() - start
    finally:
        client.close()
    if response.status != 200 or data["release"] != route["id"]:
        raise LabError(f"Wrong release or unsuccessful request on line {call.index}")
    if data["answers"] != expected:
        raise LabError(f"HTTP answers changed on line {call.index}")
    m = data["metrics"]
    if m.get("fallback") or m["route_width"] != route["plan"]["batch"]:
        raise LabError("Route was not used")
    return {
        "client_ns": elapsed,
        "generation_ns": m["ns"],
        "first_token_ns": m["first_token_ns"],
        "width": m["route_width"],
        "kernel_dispatches": m.get("kernel_dispatches", 0),
        "peak_bytes": m["peak_bytes"],
    }


def measure(runtime, calls, references, window_ms, seed):
    pair = runtime._runner
    routes = _TrialRoutes(pair.burst, pair.single)
    runtime._runner = routes
    releases = {"burst": runtime.release, "single": runtime.single_release}
    lookup = {call.index: call for call in calls}
    expected = {
        k: json.loads(json.dumps([asdict(a) for a in row])) for k, row in references.items()
    }
    rows, warmups, errors = [], [], []
    server = CoalescingServer(0, runtime, window_ms=window_ms)

    def send(k, policy):
        if runtime._runner is not routes:
            raise LabError("Deployment changed before timing")
        call = lookup[k]
        chosen = policy
        if policy == "auto":
            chosen = "single" if len(call.prompts) < routes.plan.batch else "burst"
        routes.policy = policy
        result = request(server.server_port, call, expected[k], releases[chosen])
        if runtime._runner is not routes:
            raise LabError("Deployment changed during timing")
        return result

    def client():
        try:
            seen = set()
            for call in calls:
                width = len(call.prompts)
                if width not in seen:
                    seen.add(width)
                    warmups.append(
                        {"case": call.index, **{p: send(call.index, p) for p in POLICIES}}
                    )
            for pos, key, order in schedule(lookup, seed):
                rows.append(
                    {
                        "pass": pos,
                        "case": key,
                        "order": order,
                        **{policy: send(key, policy) for policy in order},
                    }
                )
                if len(rows) % 10 == 0:
                    print(f"Measured {len(rows)} of {3*len(calls)} matched triples", flush=True)
        except Exception as exc:
            errors.append(exc)
        finally:
            server.shutdown()

    with server:
        worker = threading.Thread(target=client, daemon=True)
        worker.start()
        server.run()
        worker.join()
    if errors:
        raise errors[0]
    if runtime._runner is not routes:
        raise LabError("Deployment changed while measuring")
    runtime._runner = pair
    return warmups, rows


def run(state, single_state, workload, *, seed=731, window_ms=5, min_quality=None):
    if not 0 <= window_ms <= 1000:
        raise LabError("Use a batch window between 0 and 1000 ms")
    harness = identity.digest_file(Path(__file__))
    raw = Path(workload).read_bytes()
    calls = Workload.parse(raw, require_checks=min_quality is not None).calls
    with profiles.ProfileRuntime(state, single_state) as runtime:
        releases = {"single": runtime.single_release, "burst": runtime.release}
        inputs = {}
        for role, doc in releases.items():
            data = identity.identify(Settings(**doc["settings"]))
            if data.fingerprint != doc["fingerprint"]:
                raise LabError("Release inputs changed")
            inputs[role] = data
            previous = {p.strip() for c in data.workload.calls for p in c.prompts}
            if previous.intersection(p.strip() for c in calls for p in c.prompts):
                raise LabError("Use prompts outside both selection workloads")
        widths = {c.index: len(c.prompts) for c in calls}
        if set(widths.values()) != {1, runtime.active_plan.batch}:
            raise LabError("Supply single requests and full bursts")
        backend = runtime._runner.backend
        settings = replace(runtime.settings, min_quality=min_quality)
        answers, baseline = benchmark.reference(backend, calls, settings)
        if not baseline["quality"]["accepted"]:
            raise LabError("Reference failed the answer checks")
        warmups, trials = measure(runtime, calls, answers, window_ms, seed)
        proof = {}
        for key in ("single", "burst"):
            runner = getattr(runtime._runner, key)
            proof[key] = []
            for i, call in enumerate(calls, 1):
                check = backend.audit(runner, call, answers[call.index])
                if check["different_frames"] or check["frames"] <= 0 or check["values"] <= 0:
                    raise LabError(f"Score mismatch for {key} on line {call.index}")
                proof[key].append({"case": call.index, **check})
                if i % 10 == 0:
                    print(f"Checked {key} scores for {i} of {len(calls)} calls", flush=True)
        for data in inputs.values():
            identity.assert_current(data)
        if (
            runtime.refresh()
            or Path(workload).read_bytes() != raw
            or identity.digest_file(Path(__file__)) != harness
        ):
            raise LabError("Deployment or replay inputs changed")
        return {
            "releases": {k: d["id"] for k, d in releases.items()},
            "fingerprints": {k: d["fingerprint"] for k, d in releases.items()},
            "router": identity.digest_file(Path(profiles.__file__)),
            "harness": harness,
            "canary_peak_bytes": runtime.canary_peak,
            "seed": seed,
            "window_ms": window_ms,
            "workload": sha256(raw).hexdigest(),
            "calls": [
                {"case": k, "width": w, "tokens": sum(len(a.token_ids) for a in answers[k])}
                for k, w in widths.items()
            ],
            "reference": baseline["quality"],
            "warmups": warmups,
            "trials": trials,
            "score_replays": proof,
            "matched": True,
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--state", type=Path, default=Path(".kernellab"))
    cli.add_argument("--single-state", type=Path, required=True)
    cli.add_argument("--workload", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=731)
    cli.add_argument("--window-ms", type=float, default=5)
    cli.add_argument("--min-quality", type=float)
    cli.add_argument("--output", type=Path, required=True)
    args = vars(cli.parse_args())
    path = args.pop("output")
    if path.exists():
        cli.error("Use a new output path")
    try:
        data = run(**args)
        with path.open("x", encoding="utf-8") as file:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")
    except (LabError, ValueError, OSError, RuntimeError, ImportError) as exc:
        cli.error(str(exc))
    print(path)


if __name__ == "__main__":
    main()
