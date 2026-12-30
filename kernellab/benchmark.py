"""Measure complete bursts, preserve their request order, and validate outside timing."""

from __future__ import annotations

import math
import random
from dataclasses import asdict
from statistics import median
from time import perf_counter_ns

from .spec import LabError, Plan


class ReferenceFailure(LabError):
    pass


def quality(calls, references, threshold):
    passed = checked = prompts = emitted = 0
    failures = []
    for call in calls:
        answers = references[call.index]
        if len(answers) != len(call.prompts):
            raise ReferenceFailure("Incomplete reference batch")
        for i, answer in enumerate(answers):
            prompts += 1
            emitted += len(answer.token_ids)
            if (
                not answer.token_ids
                or len(answer.token_ids) > call.max_tokens
                or answer.finish not in ("length", "stop")
                or answer.prompt_tokens < 2
                or (answer.finish == "length" and len(answer.token_ids) != call.max_tokens)
            ):
                raise ReferenceFailure("Invalid reference completion")
            check = call.checks[i] if call.checks else None
            if check is not None:
                checked += 1
                if check.accepts(answer.text):
                    passed += 1
                else:
                    failures.append([call.index, i])
    fraction = passed / checked if checked else None
    ok = (threshold is None and not checked) or (
        bool(checked) and fraction >= (threshold if threshold is not None else 1.0)
    )
    return {
        "prompts": prompts,
        "emitted_tokens": emitted,
        "checked": checked,
        "passed": passed,
        "score": fraction,
        "failed_items": failures,
        "accepted": ok,
    }


def schedule(calls, rounds, seed):
    """Shuffle whole calls. Reverse the order within each pair on the next pass."""
    rand = random.Random(seed)
    order = list(calls)
    rand.shuffle(order)
    initial = {r.index: (i + seed) % 2 for i, r in enumerate(order)}
    for rep in range(rounds):
        rand.shuffle(order)
        for call in order:
            yield rep, call, (initial[call.index] + rep) % 2 == 1


def time_call(backend, runner, call):
    backend.sync()
    backend.reset_peak()
    start = perf_counter_ns()
    result = runner.run(call)
    backend.sync()
    elapsed = perf_counter_ns() - start
    return result.answers, {"ns": elapsed, "peak_bytes": backend.peak(), **result.stats}


def summary(rows, answers):
    if not rows:
        raise LabError("Cannot rank an empty run")
    times = [r["ns"] for r in rows]
    n = sum(len(answers[r["case"]]) for r in rows)
    tokens = sum(len(a.token_ids) for r in rows for a in answers[r["case"]])

    def p95(items):
        return sorted(items)[math.ceil(0.95 * len(items)) - 1]

    return dict(
        calls=len(times),
        prompts=n,
        emitted_tokens=tokens,
        total_ns=sum(times),
        median_ms=median(times) / 1e6,
        p95_ms=p95(times) / 1e6,
        first_token_p95_ms=(
            p95([r["first_token_ns"] for r in rows]) / 1e6
            if all(r.get("first_token_ns") is not None for r in rows)
            else None
        ),
        prompts_per_second=1e9 * n / sum(times),
        tokens_per_second=1e9 * tokens / sum(times),
        peak_mib=max(r["peak_bytes"] for r in rows) / 2**20,
        **{
            k: sum(r.get(k, 0) for r in rows)
            for k in (
                "steps",
                "batched_prompts",
                "reused_tokens",
                "retargeted",
                "kernel_dispatches",
                "graph_replays",
            )
        },
    )


def policy_reasons(metrics, settings):
    reasons = []
    if settings.max_peak_mib is not None and metrics["peak_mib"] > settings.max_peak_mib:
        reasons.append("peak_memory")
    if settings.max_p95_ms is not None and metrics["p95_ms"] > settings.max_p95_ms:
        reasons.append("p95_budget")
    if settings.max_first_token_ms is not None:
        first = metrics.get("first_token_p95_ms")
        if first is None:
            reasons.append("first_token_unavailable")
        elif first > settings.max_first_token_ms:
            reasons.append("first_token_budget")
    return reasons


def gates(candidate, control, plan, settings, *, verify):
    reasons = policy_reasons(candidate, settings)
    if plan.kernels and not candidate["kernel_dispatches"]:
        reasons.append("no_kernel_dispatch")
    if plan.engine == "compiled" and not candidate["steps"]:
        reasons.append("no_compiled_steps")
    if plan.engine == "graph" and not candidate["graph_replays"]:
        reasons.append("no_graph_replay")
    if plan.batch > 1 and not candidate["batched_prompts"]:
        reasons.append("no_batch")
    if plan.cache != "fresh" and not candidate["reused_tokens"]:
        reasons.append("no_cache_hits")
    if verify:
        if candidate["p95_ms"] > settings.max_p95_ratio * control["p95_ms"]:
            reasons.append("p95_regression")
        if candidate["total_ns"] > (1 - settings.min_gain) * control["total_ns"]:
            reasons.append("gain_below_floor")
    return reasons


def reference(backend, calls, settings):
    runner = backend.build()
    answers = {}
    rows = []
    try:
        for call in calls:
            got, row = time_call(backend, runner, call)
            answers[call.index] = got
            rows.append({"case": call.index, **row})
    finally:
        runner.close()
    return answers, {
        "quality": quality(calls, answers, settings.min_quality),
        "metrics": summary(rows, answers),
        "rows": rows,
    }


def _mismatch(got, expected):
    if len(got) != len(expected):
        return ["cardinality"]
    return [
        key
        for key in ("token_ids", "text", "finish", "prompt_tokens")
        if any(getattr(a, key) != getattr(b, key) for a, b in zip(got, expected, strict=True))
    ]


def compare(
    backend, plan, calls, answers, settings, *, verify=False, rounds=None, control_plan=Plan()
):
    """Each candidate and the unmodified generator process exactly the same bursts."""
    out = {"name": plan.name, "plan": asdict(plan), "rejected": [], "pairs": []}
    backend.collect()
    start = perf_counter_ns()
    runner = control = None
    try:
        runner = backend.build(plan)
        backend.sync()
        out["build_ns"] = perf_counter_ns() - start
        control = backend.build(control_plan)
        # Charge the same input to both paths for warmup. Warmup results count
        # toward correctness and their elapsed times remain visible in the report.
        warm = calls[0]
        if "torch-compile" in (plan.engine, control_plan.engine):
            # Size the Transformers static cache before timing. This avoids
            # charging a subsequent cache growth or compilation to a small request.
            warm = max(calls, key=lambda c: max(map(len, backend.inputs(c))) + c.max_tokens)
        out["warmup_case"] = warm.index
        out["warmup"] = {}
        for role, r in (("stock", control), ("candidate", runner)):
            got, row = time_call(backend, r, warm)
            out["warmup"][role] = row
            mismatch = _mismatch(got, answers[warm.index])
            if mismatch:
                if role == "stock" and control_plan == Plan():
                    raise ReferenceFailure("Unstable reference during warmup")
                out.update(
                    rejected=["control_mismatch" if role == "stock" else "output_mismatch"],
                    failure={"case": warm.index, "fields": mismatch},
                )
                return out
        rounds = rounds or settings.rounds
        seed = settings.seed + (219 if verify else 0)
        for rep, call, first in schedule(calls, rounds, seed):
            pair = {
                "round": rep,
                "case": call.index,
                "first": "candidate" if first else "stock",
            }
            roles = [("stock", control), ("candidate", runner)]
            if first:
                roles.reverse()
            for role, r in roles:
                got, row = time_call(backend, r, call)
                pair[role] = row
                mismatch = _mismatch(got, answers[call.index])
                if mismatch:
                    if role == "stock" and control_plan == Plan():
                        raise ReferenceFailure("Unstable stock output in paired replay")
                    out["pairs"].append(pair)
                    out.update(
                        rejected=["control_mismatch" if role == "stock" else "output_mismatch"],
                        failure={"case": call.index, "fields": mismatch},
                    )
                    return out
            out["pairs"].append(pair)
        for role in ("stock", "candidate"):
            out[role] = summary([{"case": p["case"], **p[role]} for p in out["pairs"]], answers)
        out["relative_time"] = out["candidate"]["total_ns"] / out["stock"]["total_ns"]
        out["rejected"] = gates(out["candidate"], out["stock"], plan, settings, verify=verify)
        if not verify and not out["rejected"] and settings.equivalence == "scores":
            sample = backend.audit(runner, warm, answers[warm.index])
            out["score_screen"] = sample
            if sample["different_frames"] or not sample["values"]:
                out["rejected"].append("score_mismatch")
        return out
    except ReferenceFailure:
        raise
    except (ValueError, TypeError, RuntimeError, MemoryError, LabError) as exc:
        # Exception strings from user-supplied models may contain unredacted prompts.
        out.update(rejected=["execution_error"], error_type=type(exc).__name__)
        return out
    finally:
        if runner is not None:
            runner.close()
        if control is not None:
            control.close()
        backend.collect()


def confirm(backend, plan, calls, references, settings, *, collect_drift=False):
    """Rebuild the serialized plan, then repeat exact answers and the optional score audit."""
    runner = backend.build(Plan.read(asdict(plan)))
    verified = {
        "calls": 0,
        "prompts": 0,
        "tokens": 0,
        "checks_passed": 0,
        "checks_run": 0,
        "score_replays": [],
    }
    try:
        for call in calls:
            expected = references[call.index]
            got, row = time_call(backend, runner, call)
            if got != expected:
                raise LabError("Rebuilt inference plan produced different answers")
            if (
                settings.max_peak_mib is not None
                and row["peak_bytes"] > settings.max_peak_mib * 2**20
            ):
                raise LabError("Rebuilt inference plan exceeded the memory budget")
            if settings.equivalence == "scores":
                audit = backend.audit(runner, call, expected)
                verified["score_replays"].append(audit)
                if not audit["values"] or (audit["different_frames"] and not collect_drift):
                    raise LabError("Vocabulary scores changed")
            verified["calls"] += 1
            verified["prompts"] += len(got)
            verified["tokens"] += sum(len(a.token_ids) for a in got)
            for a, c in zip(got, call.checks):
                if c:
                    verified["checks_run"] += 1
                    verified["checks_passed"] += int(c.accepts(a.text))
        return verified
    finally:
        runner.close()
        backend.collect()
