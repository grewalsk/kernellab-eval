"""A fixed-plan replay on new calls. No candidate search or activation is allowed."""

from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from . import benchmark, identity
from .registry import Registry, utc
from .spec import LabError, Plan, Settings, Workload


def check(
    workload,
    *,
    state=".kernellab",
    rounds=2,
    seed=73,
    against="serial",
    scores=False,
    min_quality=None,
):
    reg = Registry(state)
    doc = reg.active()
    base = Settings(**doc["settings"])
    inputs = identity.identify(base)
    if doc["fingerprint"] != inputs.fingerprint:
        raise LabError("Deployment is stale. Run ensure before an independent replay.")
    settings = replace(
        base,
        rounds=rounds,
        seed=seed,
        min_quality=min_quality,
        equivalence="scores" if scores else base.equivalence,
    )
    raw = Path(workload).read_bytes()
    sample = Workload.parse(raw, require_checks=min_quality is not None)
    calls = sample.calls
    used = {p.strip() for c in inputs.workload.calls for p in c.prompts}
    if any(p.strip() in used for c in calls for p in c.prompts):
        raise LabError("The replay includes tuning or validation prompts. Provide fresh calls.")
    plan = Plan.read(doc["plan"])
    if against == "serial":
        control = Plan()
    elif against == "batch":
        control = Plan(batch=min(settings.max_batch, max(len(c.prompts) for c in calls)))
    elif against == "no-kernels":
        if not plan.kernels:
            raise LabError("The active deployment has no generated kernels to remove")
        control = replace(plan, kernels=())
    elif against == "no-packing":
        if plan.pack == "none":
            raise LabError("The active deployment does not pack CUDA weights")
        control = replace(plan, pack="none")
    elif against == "compile" and inputs.identity["device"]["backend"] == "cuda":
        control = Plan(
            "torch-compile", batch=min(settings.max_batch, max(len(c.prompts) for c in calls))
        )
    else:
        raise LabError("Unknown or unsupported control")
    backend = identity.make_backend(base)
    references, reference_info = benchmark.reference(backend, calls, settings)
    result = {
        "release": doc["id"],
        "fingerprint": doc["fingerprint"],
        "created": utc(),
        "workload": sha256(raw).hexdigest(),
        "against": against,
        "control_plan": asdict(control),
        "equivalence": settings.equivalence,
        "seed": seed,
        "rounds": rounds,
        "reference": reference_info,
        "accepted": False,
    }
    if not reference_info["quality"]["accepted"]:
        result["failure"] = "reference_quality"
        return result
    trial = benchmark.compare(
        backend, plan, calls, references, settings, control_plan=control, rounds=rounds
    )
    result["comparison"] = trial
    result["paired_outputs_matched"] = "stock" in trial and "candidate" in trial
    if not trial["rejected"]:
        drift = {}
        for p, role in [(plan, "candidate"), (control, "control")]:
            if p == Plan() and role == "control":
                continue
            try:
                result[role + "_confirmation"] = benchmark.confirm(
                    backend, p, calls, references, settings, collect_drift=True
                )
                traces = result[role + "_confirmation"]["score_replays"]
                if traces:
                    drift[role] = sum(t["different_frames"] for t in traces)
            except LabError as exc:
                result["failure"] = role + " confirmation failed"
                result["reason"] = str(exc)
                return result
        if drift:
            result["changed_score_frames"] = drift
        if any(drift.values()):
            result.update(failure="score_mismatch", reason="Vocabulary scores changed")
        else:
            result["accepted"] = True
    identity.assert_current(inputs)
    if reg.active()["id"] != doc["id"]:
        raise LabError("The active release changed during the replay")
    return result
