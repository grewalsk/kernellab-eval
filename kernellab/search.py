"""Profile, generate, screen and confirm a complete local inference plan."""

from dataclasses import asdict
from time import perf_counter_ns

from . import benchmark, identity
from .registry import Registry, utc
from .spec import LabError, Plan, Settings, digest


def _quiet(message):
    pass


def candidates(profile, kernel_sets, settings, can_align):
    """Bound the search using observed burst sizes, prefill lengths and prefix overlap."""
    biggest = min(settings.max_batch, max(profile["batch_sizes"]))
    length = max(profile["prompt_tokens"])
    shared = max(profile["shared_prefix_tokens"], default=0)
    generated, hybrid = kernel_sets.get(1, ((), ()))
    selector = tuple(k for k in generated if k.op == "choose")
    tiled, tiled_hybrid = kernel_sets.get(2, ((), ()))
    plans = []

    def add(*args, **kwargs):
        item = Plan(*args, **kwargs)
        if item != Plan() and item not in plans:
            plans.append(item)

    for b in sorted({2, 4, 8, 16, biggest}):
        if 1 < b <= biggest:
            add("stock", batch=b)
    if profile["model"]["backend"] == "cuda":
        if settings.include_compile:
            add("torch-compile", batch=biggest)
        # One variant fuses the whole normalization. Another keeps native reductions.
        scale = tuple(k for k in generated if k.op == "rms_scale")
        generated = tuple(k for k in generated if k.op != "rms_scale")
        hybrid = tuple(k for k in hybrid if k.op != "rms_scale")
        rotary = tuple(k for k in generated if k.op == "rotary")
        for b in sorted({1, biggest}):
            for mode, page in (("sdpa", 256), ("grouped", 64)):
                add("graph", batch=b, attention=mode, page=page)
                if generated:
                    add("graph", batch=b, attention=mode, page=page, kernels=generated)
        for subset in (hybrid, rotary):
            if subset:
                add("graph", batch=biggest, attention="grouped", page=64, kernels=subset)
        add("graph", batch=1, attention="sliced", page=128)
        if rotary:
            add("graph", batch=1, attention="sliced", page=128, kernels=rotary)
        for pack in ("qkv", "all"):
            add("graph", batch=1, attention="grouped", page=64, pack=pack)
            add("graph", batch=1, attention="grouped", page=64, kernels=rotary, pack=pack)
        if scale:
            add("graph", batch=1, attention="grouped", page=64, kernels=rotary + scale)
            add(
                "graph",
                batch=1,
                attention="grouped",
                page=64,
                kernels=rotary + scale,
                pack="qkv",
            )
            add(
                "graph",
                batch=1,
                attention="grouped",
                page=64,
                kernels=rotary + scale,
                pack="all",
            )
        if biggest > 2:
            add("graph", batch=2, attention="grouped", page=64, kernels=hybrid or generated)
        return plans
    if length > 128:
        add("stock", prefill=128)
    if length > 512:
        add("stock", prefill=512)
    for mode, page in (("masked", 256), ("grouped", 64)):
        add("compiled", attention=mode, page=page)
    if generated:
        add("compiled", attention="masked", kernels=generated)
        add("compiled", attention="masked", page=64, kernels=hybrid or generated)
    if selector and selector != generated:
        add("compiled", attention="masked", kernels=selector)
    if biggest > 1:
        for b in sorted({2, biggest}):
            add("compiled", batch=b, attention="indexed", page=128)
        add("compiled", batch=biggest, attention="masked", page=256)
        if tiled:
            add("compiled", batch=biggest, attention="indexed", page=128, kernels=tiled)
            if tiled_hybrid and tiled_hybrid != tiled:
                add(
                    "compiled",
                    batch=biggest,
                    attention="indexed",
                    page=128,
                    kernels=tiled_hybrid,
                )
            add("compiled", batch=min(2, biggest), attention="indexed", page=64, kernels=tiled)
        elif selector:
            add("compiled", batch=biggest, attention="indexed", page=128, kernels=selector)
    if shared >= 32:
        caches = ["prefix"]
        if shared >= 2048:
            caches.append("block")
        if can_align and 32 <= shared <= 2048:
            caches.append("aligned")
        for cache in caches:
            add("stock", cache=cache)
            add(
                "compiled",
                batch=biggest,
                cache=cache,
                attention="indexed" if biggest > 1 else "masked",
                page=128,
                kernels=tiled if biggest > 1 else generated,
            )
    return plans


def _reference(backend, calls, settings, report, key, log):
    answers, section = benchmark.reference(backend, calls, settings)
    report[key] = section
    q = section["quality"]
    if q["checked"]:
        log(f"{key} · {q['passed']} of {q['checked']} answer checks passed")
    if not q["accepted"]:
        raise LabError("The reference failed the requested quality floor")
    return answers


def _describe(row):
    if row["rejected"]:
        return f"{row['name']} · excluded ({', '.join(row['rejected'])})"
    return f"{row['name']} · {row['relative_time']:.3f}× stock time"


def _check(backend, plan, settings, calls, refs, entry):
    try:
        entry["confirmation"] = benchmark.confirm(backend, plan, calls, refs, settings)
        return True
    except (ValueError, TypeError, RuntimeError, MemoryError, LabError) as exc:
        entry["rejected"].append("confirmation_failed")
        entry["reason"] = str(exc) if type(exc) is LabError else type(exc).__name__
        return False


def experiment(backend, inputs, run, report, log):
    settings = inputs.settings
    tune, verify = inputs.workload.tune, inputs.workload.verify
    first = backend.build()
    try:
        _, warm = benchmark.time_call(backend, first, tune[0])
        report["first_call"] = warm
    finally:
        first.close()
    profile = report["profile"] = backend.profile(tune)
    samples = profile["samples"]
    pre = sum(r["prefill_ns"] for r in samples)
    dec = sum(r["decode_ns"] for r in samples)
    log(f"Profile · decode {dec/max(1,pre+dec):.0%} of synchronized model time")
    tune_refs = _reference(backend, tune, settings, report, "tune_reference", log)
    kernel_sets = {}
    variants = report["probes"] = []
    tiles = [1]
    if min(max(profile["batch_sizes"]), settings.max_batch) > 1 and backend.precision == "q4":
        tiles.append(2)
    for tile in tiles:
        try:
            rows, fast, hybrid = backend.probe(tune[0], run.emit, tile)
            kernel_sets[tile] = (fast, hybrid)
            variants.extend(rows)
        except (ValueError, RuntimeError, TypeError, MemoryError, LabError) as exc:
            report.setdefault("probe_errors", []).append(
                {"tile": tile, "error": type(exc).__name__}
            )
        backend.collect()
    tests = [v for g in variants for v in g["variants"]]
    log(
        f"Kernels · {sum('rejected' not in v for v in tests)} of {len(tests)} passed the operator checks"
    )
    plans = candidates(profile, kernel_sets, settings, backend.can_align)
    screening = report["screen"] = []
    for i, p in enumerate(plans, 1):
        trial = benchmark.compare(backend, p, tune, tune_refs, settings, rounds=1)
        screening.append(trial)
        log(f"Screen {i}/{len(plans)} · {_describe(trial)}")
        run.report(report)

    ranked = sorted(
        [r for r in screening if not r["rejected"]], key=lambda r: r["relative_time"]
    )
    # Always include the best surviving stock alternative and generated path in
    # addition to the three quickest screen results. The holdout is still unopened.
    shortlist = list(ranked) if settings.verify_all else ranked[:3]
    for predicate in (lambda p: p["engine"] == "stock", lambda p: bool(p["kernels"])):
        candidate = next((r for r in ranked if predicate(r["plan"])), None)
        if candidate and candidate not in shortlist:
            shortlist.append(candidate)
    report["shortlist"] = [r["name"] for r in shortlist]
    run.report(report)
    verify_refs = _reference(backend, verify, settings, report, "verify_reference", log)
    finals = report["verification"] = []
    for i, r in enumerate(shortlist, 1):
        p = Plan.read(r["plan"])
        trial = benchmark.compare(backend, p, verify, verify_refs, settings, verify=True)
        finals.append(trial)
        log(f"Verify {i}/{len(shortlist)} · {_describe(trial)}")
        run.report(report)
    # Compare elapsed time over identical verification calls. A plan should
    # not win solely because its paired stock run experienced a scheduling stall.
    valid = sorted(
        [r for r in finals if not r["rejected"]],
        key=lambda r: (r["candidate"]["total_ns"], r["candidate"]["peak_mib"]),
    )
    refs = {**tune_refs, **verify_refs}
    for trial in valid:
        plan = Plan.read(trial["plan"])
        log(f"Rebuild · {plan.name} · {settings.equivalence} check")
        if _check(backend, plan, settings, tune + verify, refs, trial):
            return plan, trial
        log(f"{plan.name} · {trial['reason']}")
    # An unsuccessful search can only activate stock if stock itself qualifies.
    fallback = report["fallback"] = {
        "name": Plan().name,
        "plan": asdict(Plan()),
        "rejected": [],
        "candidate": report["verify_reference"]["metrics"],
        "relative_time": 1.0,
    }
    for key in ("tune_reference", "verify_reference"):
        fallback["rejected"].extend(benchmark.policy_reasons(report[key]["metrics"], settings))
    if not fallback["rejected"] and _check(
        backend, Plan(), settings, tune + verify, refs, fallback
    ):
        return Plan(), fallback
    raise LabError("No inference plan passed validation and the configured budgets")


def audit_final(backend, inputs, plan, report, log):
    """A single, sealed deployment test. Its results cannot rerank the shortlist."""
    audit = inputs.workload.audit
    if not audit:
        return
    settings = inputs.settings
    log(f"Audit · {len(audit)} fresh calls · fixed {plan.name}")
    refs = _reference(backend, audit, settings, report, "audit_reference", log)
    if plan != Plan():
        trial = benchmark.compare(backend, plan, audit, refs, settings, verify=True)
    else:
        metrics = report["audit_reference"]["metrics"]
        trial = {
            "name": plan.name,
            "plan": asdict(plan),
            "candidate": metrics,
            "relative_time": 1.0,
            "rejected": benchmark.policy_reasons(metrics, settings),
        }
    report["audit"] = trial
    if trial["rejected"] or not _check(backend, plan, settings, audit, refs, trial):
        raise LabError("Final audit blocked activation (" + ", ".join(trial["rejected"]) + ")")
    log("Audit · " + _describe(trial))


def tune_locked(reg, inputs, *, force=False, log=_quiet):
    """Called only while holding the deployment writer lock."""
    settings = inputs.settings
    if reg.pointer.exists() and not force:
        active = reg.active()
        if active["fingerprint"] == inputs.fingerprint and active["settings"] == asdict(
            settings
        ):
            log(f"Unchanged · using {Plan.read(active['plan']).name}")
            return active
    if settings.include_compile and inputs.identity["device"].get("backend") != "cuda":
        raise LabError("The torch.compile candidate requires the CUDA backend")
    run = reg.begin()
    start = perf_counter_ns()
    report = {
        "id": run.id,
        "status": "searching",
        "started": utc(),
        "fingerprint": inputs.fingerprint,
        "identity": inputs.identity,
    }
    run.report(report)
    try:
        log(f"Load · {inputs.identity['device']['name']} · {settings.precision}")
        backend = identity.make_backend(settings)
        report["load_ns"] = perf_counter_ns() - start
        plan, trial = experiment(backend, inputs, run, report, log)
        audit_final(backend, inputs, plan, report, log)
        identity.assert_current(inputs)
        report.update(
            status="validated",
            finished=utc(),
            selected=asdict(plan),
            tuning_ns=perf_counter_ns() - start,
        )
        run.report(report)
        release = {
            "schema": 1,
            "id": run.id,
            "created": utc(),
            "fingerprint": inputs.fingerprint,
            "identity": inputs.identity,
            "settings": asdict(settings),
            "plan": asdict(plan),
            "report_digest": digest(report),
            "metrics": trial["candidate"],
            "control": trial.get("stock"),
            "relative_time": trial["relative_time"],
            "confirmation": trial["confirmation"],
        }
        if report.get("audit"):
            release["audit"] = {
                key: report["audit"][key]
                for key in ("candidate", "relative_time", "confirmation")
            }
        active = reg.activate(run, release)
    except BaseException as exc:
        report.update(
            status="failed",
            finished=utc(),
            reason=str(exc) if isinstance(exc, LabError) else type(exc).__name__,
        )
        run.report(report)
        raise
    log(f"Active · {plan.name} · {run.id[:10]}")
    return active


def optimize(settings: Settings, *, state=".kernellab", force=False, log=_quiet):
    """Tune as needed and atomically publish a local, validated deployment."""
    with Registry(state).lock() as reg:
        return tune_locked(reg, identity.identify(settings), force=force, log=log)
