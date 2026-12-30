"""Rebuild and check the offline evidence explorer from the committed replay records."""

import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from kernellab.spec import Plan, Workload, digest, parse_json
from scripts.http_replay import summary as http_summary
from scripts.summarize_inference import summarize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "inference"
OUTPUT = ROOT / "docs" / "inference" / "explorer.html"
CONTROLS = {
    "serial": "Serial generation",
    "no-kernels": "Same engine without generated kernels",
    "no-packing": "Same engine without weight packing",
    "compile": "torch.compile · Inductor",
    "cudagraphs": "torch.compile · CUDA Graphs",
    "batch": "Native batch generation",
}
LABELS = {
    "metal": "Qwen · M1 Pro · 4 prompts",
    "cuda": "Qwen · T4 · 1 prompt",
    "metal-single": "Qwen · M1 Pro · 1 prompt",
    "cuda-long": "Qwen · T4 · 96 token limit",
    "cuda-smol": "SmolLM2 · T4 · 1 prompt",
    "metal-replay": "Qwen · M1 Pro · earlier build",
    "cuda-replay": "Qwen · T4 · initial graph",
    "cuda-tokens": "T4 · token-only pilot",
}


def load(path):
    return parse_json(path.read_bytes())


def require(ok, item):
    if not ok:
        raise ValueError(f"Inconsistent evidence in {item}")


def rejected(doc):
    comp = doc["comparison"]
    why = comp["rejected"]
    if doc.get("failure") == "unverified_graph_capture":
        return "CUDA Graph capture could not be verified."
    if "output_mismatch" in why:
        return (
            "The selected plan changed an answer on line " + str(comp["failure"]["case"]) + "."
        )
    if "control_mismatch" in why:
        return "The control changed an answer on line " + str(comp["failure"]["case"]) + "."
    if (
        doc.get("failure") == "control confirmation failed"
        and doc.get("reason") == "Vocabulary scores changed"
    ):
        return "The timed outputs matched. The control changed vocabulary scores."
    if doc.get("changed_score_frames"):
        roles = [k for k, v in doc["changed_score_frames"].items() if v]
        if len(roles) == 1:
            role = roles[0]
            frames = doc["changed_score_frames"][role]
            tokens = doc["reference"]["quality"]["emitted_tokens"]
            return f"The {role} changed scores on {frames:,} of {tokens:,} generated steps."
        return "Vocabulary scores changed for the " + " and ".join(roles) + "."
    return ", ".join(why) or doc.get("failure", "Validation failed")


def summarize_group(group):
    stats = summarize(group)
    pairs = [p for d in group for p in d["comparison"]["pairs"]]
    cases = sorted({p["case"] for p in pairs})
    stats["means"] = []
    for k in cases:
        sample = [p for p in pairs if p["case"] == k]
        stats["means"].append(
            [
                k,
                *[
                    sum(r[role]["ns"] for r in sample) / len(sample) / 1e6
                    for role in ("stock", "candidate")
                ],
            ]
        )
    for role in ("stock", "candidate"):
        stats[role].update(
            peak_mib=max(p[role]["peak_bytes"] for p in pairs) / 2**20,
            total_ns=sum(p[role]["ns"] for p in pairs),
            calls=len(pairs),
            prompts=stats["prompts"] * sum(d["rounds"] for d in group),
            emitted_tokens=stats["tokens"] * sum(d["rounds"] for d in group),
        )
    stats["title"] = CONTROLS[stats["control"]]
    stats["confirmation"] = group[0]["candidate_confirmation"]
    if stats["control"] == "cudagraphs":
        stats["compiler"] = [d["compiler"] for d in group]
    return stats


def verify_control(doc, plan, path):
    """The configuration must agree with the control named by the comparison."""
    against = doc["against"]
    control = Plan.read(doc["control_plan"])
    expected = {
        "serial": Plan(),
        "no-kernels": replace(plan, kernels=()),
        "no-packing": replace(plan, pack="none"),
        "compile": Plan("torch-compile", batch=control.batch),
        "cudagraphs": Plan("torch-compile"),
        "batch": Plan(batch=control.batch),
    }[against]
    require(control == expected and control != plan, path)
    if not doc["accepted"]:
        return
    trial = doc["comparison"]
    if plan.kernels:
        require(trial["candidate"]["kernel_dispatches"] > 0, path)
    if against == "no-kernels":
        require(trial["stock"]["kernel_dispatches"] == 0, path)
    if against == "cudagraphs":
        proof = doc["compiler"]
        require(
            proof["backend"] == "cudagraphs" and proof["fullgraph"] and not proof["dynamic"],
            path,
        )
        require(
            proof["unique_graphs"] > 0 and proof["captured_roots"] > 0 and proof["skips"] == 0,
            path,
        )
        if "probe_replays" in proof:
            require(proof["probe_replays"] > 0 and proof["probe_generated_tokens"] > 1, path)


def verify_direct(doc, data, path):
    reference = {
        "metal": "mlx_lm.stream_generate",
        "cuda": "transformers.generate",
    }[data["device"]["backend"]]
    require(doc["reference"] == reference and doc["release"] == data["id"], path)
    require(doc["matched"] == (not doc["different"]), path)
    require(0 < doc["calls"] <= doc["prompts"] <= doc["tokens"], path)
    require(0 <= doc["checks"] <= doc["prompts"], path)
    for key in ("reference_passed", "candidate_passed"):
        require(0 <= doc[key] <= doc["checks"], path)
    if doc["matched"]:
        require(doc["reference_passed"] == doc["candidate_passed"], path)


def verify_http(doc, plan, path):
    rounds = doc["rounds"]
    require(doc["matched"] and rounds > 0 and rounds % 2 == 0, path)
    require(doc["reference"]["accepted"] and 0 <= doc["window_ms"] <= 1000, path)
    first = defaultdict(list)
    seen = set()
    for pair in doc["pairs"]:
        key = (pair["case"], pair["round"])
        require(key not in seen and 0 <= pair["round"] < rounds, path)
        seen.add(key)
        first[pair["case"]].append(pair["first"])
        for role in ("queued", "single"):
            row = pair[role]
            sizes = row["requests_per_dispatch"]
            limit = plan.batch if role == "queued" else 1
            require(2 <= len(sizes) == len(row["request_ns"]), path)
            require(all(1 <= n <= min(limit, len(sizes)) for n in sizes), path)
            require(all(0 < t <= row["ns"] for t in row["request_ns"]), path)
        require(len(pair["single"]["request_ns"]) == len(pair["queued"]["request_ns"]), path)
    require(
        first
        and all(s.count("queued") == s.count("single") == rounds // 2 for s in first.values()),
        path,
    )
    for k in ("queued", "single"):
        require(http_summary([r[k] for r in doc["pairs"]]) == doc[k], path)
    require(doc["relative_time"] == doc["queued"]["total_ns"] / doc["single"]["total_ns"], path)


def collect_replays(data, paths, selection_digest):
    """Combine checks for one frozen release and one independent workload."""
    groups = defaultdict(list)
    failures = []
    study = {}
    plan = Plan.read(data["plan"])
    directory = "replays for release " + data["id"]
    workload = None
    for path in sorted(paths):
        doc = load(path)
        require(doc["release"] == data["id"], path)
        require(doc["workload"] != selection_digest, path)
        if workload is None:
            workload = doc["workload"]
        require(doc["workload"] == workload, path)
        if "different" in doc and "matched" in doc:
            require("independent" not in study, path)
            verify_direct(doc, data, path)
            study["independent"] = {
                k: doc[k]
                for k in (
                    "reference",
                    "workload",
                    "calls",
                    "prompts",
                    "tokens",
                    "matched",
                    "checks",
                    "candidate_passed",
                    "reference_passed",
                )
            }
            continue
        if "single" in doc and "queued" in doc:
            require("http" not in study, path)
            verify_http(doc, plan, path)
            http_record = doc
            study["http"] = {
                k: doc[k]
                for k in (
                    "workload",
                    "rounds",
                    "window_ms",
                    "single",
                    "queued",
                    "relative_time",
                )
            }
            continue
        require(doc["fingerprint"] == data["fingerprint"], path)
        if doc.get("failure") == "reference_quality":
            raise ValueError(f"Reference failed the answer requirements in {path}")
        require(doc["comparison"]["plan"] == data["plan"], path)
        verify_control(doc, plan, path)
        if doc["accepted"]:
            require(doc["equivalence"] == "scores", path)
            groups[doc["against"], doc["workload"]].append(doc)
        else:
            failures.append(CONTROLS[doc["against"]] + " · " + rejected(doc))
    study["replays"] = [
        summarize_group(g)
        for _, g in sorted(groups.items(), key=lambda row: row[0][0] != "serial")
    ]
    if study["replays"]:
        ref = study["replays"][0]
        if ref["control"] != "serial":
            raise ValueError("Include a successful serial replay as the primary control")
        for group in study["replays"]:
            for k in (
                "workload",
                "tokens",
                "prompts",
                "distinct_calls",
                "score_values",
                "task_checks",
                "task_passes",
            ):
                require(ref[k] == group[k], directory)
        if "independent" in study:
            direct = study["independent"]
            require(direct["matched"] and direct["calls"] == ref["distinct_calls"], directory)
            require(
                direct["checks"] == ref["task_checks"]
                and direct["reference_passed"] == ref["task_passes"],
                directory,
            )
            for k in ("workload", "prompts", "tokens"):
                require(direct[k] == ref[k], directory)
        if "http" in study:
            http = study["http"]
            require(http["workload"] == ref["workload"], directory)
            require(
                http_record["reference"]
                == groups["serial", workload][0]["reference"]["quality"],
                directory,
            )
            require(
                {p["case"] for p in http_record["pairs"]} == {row[0] for row in ref["means"]},
                directory,
            )
            for mode in ("single", "queued"):
                require(http[mode]["requests"] == ref["prompts"] * http["rounds"], directory)
    study["excluded"] = list(dict.fromkeys(failures))
    return study


def checked_report(directory):
    data = load(directory / "selection.json")
    plan = Plan.read(data["plan"])
    require(plan.name == data["name"], directory)
    require(digest(data["identity"]) == data["fingerprint"], directory)
    require(data["engine"] == data["identity"]["runtime"], directory)
    manifest = {
        "Qwen2.5-0.5B-Instruct": "qwen.json",
        "SmolLM2-135M-Instruct": "smol.json",
    }[data["model"]]
    inputs = load(ROOT / "examples" / "inference" / manifest)
    model = {str(Path(k).relative_to(data["model"])): v["sha256"] for k, v in inputs.items()}
    require(digest(model) == data["identity"]["model"], directory)
    trace_name = {
        "cuda": "checked",
        "cuda-long": "checked",
        "cuda-tokens": "questions",
        "cuda-replay": "single",
        "cuda-smol": "single",
        "metal-single": "checked",
    }.get(directory.name)
    if trace_name:
        trace = ROOT / "examples" / "inference" / (trace_name + ".jsonl")
        require(sha256(trace.read_bytes()).hexdigest() == data["identity"]["workload"], trace)
    require(
        data["policy"] == data["identity"]["policy"]
        and data["device"] == data["identity"]["device"],
        directory,
    )
    for k in plan.kernels:
        suffix = ".triton" if k.family == "triton" else ".metal"
        source = directory / "kernels" / (k.op + suffix)
        require(sha256(source.read_bytes()).hexdigest() == k.source_hash, source)
        require(
            any(
                v.get("kernel", {}).get("source_hash") == k.source_hash
                and not v.get("rejected")
                for op in data["probes"]
                for v in op["variants"]
            ),
            source,
        )
    winner = next(
        (r for r in data["verification"] if r["name"] == plan.name), data.get("fallback")
    )
    require(
        winner and not winner["rejected"] and winner["confirmation"] == data["evidence"],
        directory,
    )
    require(
        winner["candidate"] == data["metrics"] and winner.get("stock") == data["control"],
        directory,
    )
    if data.get("audit"):
        require(
            not data["audit"]["rejected"] and data["audit"]["plan"] == data["plan"], directory
        )
        require(data["audit"]["confirmation"] == data["audit_check"], directory)
    for conf in (data["evidence"], data.get("audit_check")):
        if conf and data["policy"]["equivalence"] == "scores":
            require(
                sum(r["frames"] for r in conf["score_replays"]) == conf["tokens"], directory
            )
            require(
                all(
                    not r["different_frames"] and r["values"] > 0 for r in conf["score_replays"]
                ),
                directory,
            )
    if plan.kernels:
        require(data["metrics"]["kernel_dispatches"] > 0, directory)
    for stage in ("screen", "verification"):
        for row in data[stage]:
            if "relative_time" in row:
                for role in ("stock", "candidate"):
                    require(
                        sum(p[role]["ns"] for p in row["pairs"]) == row[role]["total_ns"],
                        directory,
                    )
            for key in ("pairs", "confirmation", "warmup", "plan"):
                row.pop(key, None)
    if data.get("audit"):
        data["audit"].pop("pairs", None)
    for key in ("tuning_control", "verification_control", "audit_control"):
        data.pop(key, None)
    logs = (path for path in directory.glob("*.json") if path.name != "selection.json")
    study = collect_replays(data, logs, data["identity"]["workload"])
    study.update(key=directory.name, label=LABELS[directory.name])
    runtime = directory / "runtime"
    if (runtime / "facts.json").exists():
        facts = load(runtime / "facts.json")
        trace = (ROOT / "examples/inference/facts.jsonl").read_bytes()
        calls = Workload.parse(trace).calls
        verify_direct(facts, data, runtime)
        require(facts["workload"] == sha256(trace).hexdigest(), runtime)
        require(facts["matched"] and facts["calls"] == len(calls), runtime)
        require(
            facts["checks"] == facts["prompts"] == sum(len(c.prompts) for c in calls), runtime
        )
        study["facts"] = facts
    if (runtime / "shadow.json").exists():
        probe = load(runtime / "shadow.json")
        require(probe["release"] == data["id"] and probe["plan"] == data["name"], runtime)
        m = probe["shadow"]
        require(m["matched"] and m["candidate_ns"] + m["shadow_ns"] == m["ns"], runtime)
        for item in ("first_stock", "first_candidate"):
            require(0 < probe[item]["first_token_ns"] <= probe[item]["ns"], runtime)
        study["one_shadow"] = m
    if (runtime / "reload.txt").exists():
        test = (runtime / "reload.txt").read_text()
        require(
            test.rstrip().endswith("OK") and "test_live_checkpoint_swap_and_rollback" in test,
            runtime,
        )
        require(test.count("Active · ") == 3 and "0 of 1 answer checks passed" in test, runtime)
    for kind, expected in (("routing", 160), ("followup", 64)):
        routing = directory / kind
        if not routing.is_dir():
            continue
        independent = load(routing / "independent.json")
        result = load(routing / "serial.json")
        require(independent["release"] == result["release"] == data["id"], routing)
        require(result["fingerprint"] == data["fingerprint"], routing)
        require(
            result["workload"] == independent["workload"] != data["identity"]["workload"],
            routing,
        )
        verify_direct(independent, data, routing)
        quality = result["reference"]["quality"]
        require(
            quality["checked"] == independent["checks"] == independent["prompts"] == expected,
            routing,
        )
        require(quality["passed"] == independent["reference_passed"], routing)
        require(quality["emitted_tokens"] == independent["tokens"], routing)
        if result["accepted"]:
            require(
                independent["matched"]
                and independent["reference_passed"] == independent["candidate_passed"],
                routing,
            )
            require(
                result["equivalence"] == "scores" and result["against"] == "serial", routing
            )
            require(result["comparison"]["plan"] == data["plan"], routing)
            verify_control(result, plan, routing)
            stats = summarize([result])
        else:
            stats = None
        require(quality["accepted"] == (quality["passed"] >= 0.75 * expected), routing)
        if not quality["accepted"]:
            require(
                not result["accepted"] and result["failure"] == "reference_quality", routing
            )
        study[kind] = dict(direct=independent, stats=stats, quality=quality)
    data["study"] = study
    return data


def render():
    reports = []
    for folder in LABELS:
        directory = RESULTS / folder
        if not directory.is_dir():
            continue
        data = checked_report(directory)
        # The token-only failure is preserved on disk, outside the validated examples.
        if folder == "cuda-tokens":
            require(data["study"]["excluded"] and not data["study"]["replays"], directory)
            continue
        require(data["study"]["replays"], directory)
        reports.append(data)
    require(reports, RESULTS)
    return render_library(reports)


def render_library(reports):
    value = json.dumps(
        {"reports": reports}, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    return (ROOT / "kernellab/report.html").read_text().replace("/*DATA*/", value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Refresh the generated explorer")
    args = p.parse_args()
    doc = render()
    if args.write:
        OUTPUT.write_text(doc)
    require(OUTPUT.read_text() == doc, OUTPUT)
    print(f"Verified replay evidence and {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
