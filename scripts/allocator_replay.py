"""Replay a varied-length trace on one Metal deployment and check retained buffers.

Each call is shadowed. Alternate passes reverse the call order. These are memory
observations and answer comparisons, not speed measurements. The label totals do
not authorize a workload. Use kernellab check to enforce a quality floor.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from kernellab import LabError, Runtime, Settings, identity
from kernellab.metal.allocator import CACHE_LIMIT_BYTES
from kernellab.registry import Registry
from kernellab.spec import Workload


def run(state, workload, *, passes=2):
    if not 1 <= passes <= 100:
        raise LabError("Choose 1 to 100 passes")
    reg = Registry(state)
    release = reg.active()
    settings = Settings(**release["settings"])
    if identity.is_cuda(settings.gpu):
        raise LabError("This check requires a Metal deployment")
    inputs = identity.identify(settings)
    if release["fingerprint"] != inputs.fingerprint:
        raise LabError("The deployment is stale. Run ensure first.")
    raw = workload.read_bytes()
    calls = Workload.parse(raw).calls
    seen = {p.strip() for c in inputs.workload.calls for p in c.prompts}
    if any(p.strip() in seen for c in calls for p in c.prompts):
        raise LabError("Use prompts outside the selection trace")
    import mlx.core as mx

    records = []
    with Runtime(state, prepare=True, shadow=True) as runtime:
        if runtime.release["id"] != release["id"]:
            raise LabError("Startup changed the deployment")
        for repeat in range(passes):
            order = calls if repeat % 2 == 0 else reversed(calls)
            for c in order:
                response = runtime.infer(c)
                m = response.metrics
                if (
                    not m.get("matched")
                    or m.get("fallback")
                    or response.release != release["id"]
                ):
                    raise LabError(f"Shadow mismatch or changed deployment on line {c.index}")
                cached = mx.get_cache_memory()
                limit = m["cache_limit_bytes"]
                if not 0 <= max(cached, m["cache_bytes"]) <= limit <= CACHE_LIMIT_BYTES:
                    raise LabError(f"Retained buffers exceeded the limit on line {c.index}")
                if settings.max_peak_mib and m["peak_bytes"] > settings.max_peak_mib * 2**20:
                    raise LabError(f"Measured active peak exceeded the limit on line {c.index}")
                labels = [
                    check.accepts(a.text)
                    for check, a in zip(c.checks, response.answers)
                    if check
                ]
                records.append(
                    {
                        "case": c.index,
                        "pass": repeat,
                        "prompts": len(c.prompts),
                        "tokens": sum(len(a.token_ids) for a in response.answers),
                        "checks": len(labels),
                        "passed": sum(labels),
                        "matched": m["matched"],
                        "active_bytes": mx.get_active_memory(),
                        "cache_bytes": cached,
                        "candidate_cache_bytes": m["cache_bytes"],
                        "cache_limit_bytes": limit,
                        "peak_bytes": m["peak_bytes"],
                    }
                )
    identity.assert_current(inputs)
    if reg.active()["id"] != release["id"] or workload.read_bytes() != raw:
        raise LabError("Replay inputs changed")
    return dict(
        release=release["id"],
        fingerprint=release["fingerprint"],
        workload=sha256(raw).hexdigest(),
        passes=passes,
        records=records,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=Path(".kernellab"))
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh output path")
    try:
        doc = run(args.state, args.workload, passes=args.passes)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(doc, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (LabError, ValueError, RuntimeError, ImportError, OSError) as exc:
        p.error(str(exc))
    rows = doc["records"]
    active = max(r["peak_bytes"] for r in rows) / 2**20
    cached = max(max(r["cache_bytes"], r["candidate_cache_bytes"]) for r in rows) / 2**20
    print(
        f"{len(rows)} shadow matches · active peak {active:.1f} MiB · cached at return {cached:.1f} MiB"
    )


if __name__ == "__main__":
    main()
