"""Replay two fixed inference deployments on the same unseen requests.

Neither release is modified. Both plans are tested against the same serial
answers, then compared in counterbalanced pairs. The stock role in the pair
records is the other deployment. Serial generation supplies the reference only.
"""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

from kernellab import identity, benchmark
from kernellab.registry import Registry, utc
from kernellab.spec import LabError, Plan, Settings, Workload, digest


def _load(state):
    reg = Registry(state)
    release = reg.active()
    inputs = identity.identify(Settings(**release["settings"]))
    if release["fingerprint"] != inputs.fingerprint:
        raise LabError("Both deployments must be current. Run ensure on the stale one.")
    if inputs.settings.equivalence != "scores":
        raise LabError("Both deployments must have been validated in scores mode")
    return reg, release, inputs


def _test(backend, calls, settings, result):
    answers, reference = benchmark.reference(backend, calls, settings)
    result["reference"] = reference
    if not reference["quality"]["accepted"]:
        result["failure"] = "reference_quality"
        return
    plan = Plan.read(result["selected_plan"])
    control = Plan.read(result["control_plan"])
    trial = benchmark.compare(backend, plan, calls, answers, settings, control_plan=control)
    result["comparison"] = trial
    if trial["rejected"]:
        result["failure"] = "paired_replay"
        return
    # The control is a previously selected plan. Report how it would fit
    # the candidate's absolute limits on this trace, even if those limits differ.
    result["control_budget_violations"] = benchmark.policy_reasons(trial["stock"], settings)
    drift = result["changed_score_frames"] = {}
    for role, runner in (("candidate", plan), ("control", control)):
        try:
            proof = benchmark.confirm(
                backend, runner, calls, answers, settings, collect_drift=True
            )
        except LabError:
            result["failure"] = role + "_confirmation"
            return
        result[role + "_confirmation"] = proof
        drift[role] = sum(t["different_frames"] for t in proof["score_replays"])
    if any(drift.values()):
        result["failure"] = "score_mismatch"
        return
    result["accepted"] = True


def run(state, control_state, workload, *, seed=73, rounds=2, min_quality=None):
    if rounds % 2 or rounds <= 0:
        raise LabError("Choose a positive even number of passes")
    a = _load(state)
    b = _load(control_state)
    _, selected, target = a
    _, control, other = b
    for key in ("model", "device", "runtime"):
        if target.identity[key] != other.identity[key]:
            raise LabError(f"Different {key} across releases")
    if target.settings.precision != other.settings.precision:
        raise LabError("Both releases must use the same precision")
    if selected["id"] == control["id"] or selected["plan"] == control["plan"]:
        raise LabError("Choose two different inference plans")
    settings = replace(target.settings, seed=seed, rounds=rounds, min_quality=min_quality)
    path = Path(workload)
    raw = path.read_bytes()
    calls = Workload.parse(raw, require_checks=min_quality is not None).calls
    previous = {
        p.strip() for inp in (target, other) for c in inp.workload.calls for p in c.prompts
    }
    if any(p.strip() in previous for c in calls for p in c.prompts):
        raise LabError("Use prompts outside both selection workloads")
    result = dict(
        created=utc(),
        against="release",
        release=selected["id"],
        fingerprint=selected["fingerprint"],
        selected_plan=asdict(Plan.read(selected["plan"])),
        control_release=control["id"],
        control_fingerprint=control["fingerprint"],
        control_plan=asdict(Plan.read(control["plan"])),
        workload=sha256(raw).hexdigest(),
        ordered_requests=digest([(p, c.max_tokens) for c in calls for p in c.prompts]),
        widths=[len(c.prompts) for c in calls],
        equivalence="scores",
        rounds=rounds,
        seed=seed,
        min_quality=min_quality,
        accepted=False,
    )
    backend = identity.make_backend(settings)
    _test(backend, calls, settings, result)
    for reg, release, inputs in (a, b):
        identity.assert_current(inputs)
        if reg.active()["id"] != release["id"]:
            raise LabError("A deployment changed during comparison")
    if path.read_bytes() != raw:
        raise LabError("Replay inputs changed during comparison")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--state", type=Path, required=True, help="Candidate deployment")
    cli.add_argument("--control-state", type=Path, required=True, help="Other deployment")
    cli.add_argument("--workload", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=73)
    cli.add_argument("--rounds", type=int, default=2)
    cli.add_argument("--min-quality", type=float)
    cli.add_argument("--output", type=Path, required=True)
    args = vars(cli.parse_args())
    output = args.pop("output")
    if output.exists():
        cli.error("Choose a new file for these results")
    try:
        doc = run(**args)
        with output.open("x", encoding="utf-8") as f:
            json.dump(doc, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    except (LabError, OSError, RuntimeError, ImportError, ValueError) as exc:
        cli.error(str(exc))
    print(output)
    if not doc["accepted"]:
        print("Excluded ·", doc["failure"], doc.get("comparison", {}).get("rejected", []))
        raise SystemExit(2)
    print(f"Matched both plans · {doc['comparison']['relative_time']:.3f}× other release time")
    if doc["control_budget_violations"]:
        print("Other release missed", doc["control_budget_violations"])


if __name__ == "__main__":
    main()
