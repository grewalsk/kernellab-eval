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
    "release": "Other deployment",
    "no-kernels": "Same engine without generated kernels",
    "no-packing": "Same engine without weight packing",
    "compile": "torch.compile · Inductor",
    "cudagraphs": "torch.compile · CUDA Graphs",
    "batch": "Native batch generation",
}
LABELS = {
    "metal-cache": "Qwen · M1 Pro · 4 prompts",
    "cuda": "Qwen · T4 · 1 prompt",
    "metal-cache-single": "Qwen · M1 Pro · 1 prompt",
    "metal-reviews": "Qwen · M1 Pro · review labels",
    "metal-queue": "Qwen · M1 Pro · eight clients",
    "metal": "Qwen · M1 Pro · previous batch plan",
    "metal-single": "Qwen · M1 Pro · previous single plan",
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
    if stats["control"] == "release":
        stats["title"] += " · " + stats["control_release"][:10]
        stats["other_plan"] = Plan.read(group[0]["control_plan"]).name
    stats["confirmation"] = group[0]["candidate_confirmation"]
    if stats["control"] == "cudagraphs":
        stats["compiler"] = [d["compiler"] for d in group]
    return stats


def verify_control(doc, plan, path, other=None):
    """The configuration must agree with the control named by the comparison."""
    against = doc["against"]
    control = Plan.read(doc["control_plan"])
    if against == "release":
        if not other:
            raise ValueError(
                "Supply --control-state for a comparison against another deployment"
            )
        require(doc["control_release"] == other["id"], path)
        require(doc["control_fingerprint"] == other["fingerprint"], path)
        require(doc["workload"] != other["identity"]["workload"], path)
    expected = {
        "release": Plan.read(other["plan"]) if other else None,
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
    if against == "release" and control.kernels:
        require(trial["stock"]["kernel_dispatches"] > 0, path)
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


def collect_replays(data, paths, selection_digest, other=None):
    """Combine checks for one frozen release and one independent workload."""
    groups = defaultdict(list)
    failures = []
    study = {}
    plan = Plan.read(data["plan"])
    directory = "replays for release " + data["id"]
    workload = None
    compared_release = False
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
        verify_control(doc, plan, path, other)
        cache_limit = data.get("profile", {}).get("model", {}).get("default_cache_limit_bytes")
        if doc["accepted"] and cache_limit:
            for role in ("candidate", "stock"):
                verify_buffers(
                    [pair[role] for pair in doc["comparison"]["pairs"]], cache_limit, path
                )
        if doc["against"] == "release":
            compared_release = True
        if doc["accepted"]:
            require(doc["equivalence"] == "scores", path)
            groups[doc["against"], doc["workload"]].append(doc)
        else:
            failures.append(CONTROLS[doc["against"]] + " · " + rejected(doc))
    if other and not compared_release:
        raise ValueError("No paired replay was supplied for the control deployment")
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


def verify_buffers(rows, limit, path):
    """Every recorded allocator observation must fit the MLX recycle policy."""
    require(rows and limit == 96 * 2**20, path)
    for row in rows:
        require(0 < row["active_bytes"] <= row["peak_bytes"], path)
        require(0 <= row["cache_bytes"] <= row["cache_limit_bytes"] <= limit, path)


def verify_memory_replay(doc, selected, independent, path):
    """Check the long-passage replay in both orders, including the task labels."""
    require(doc["release"] == selected["id"] == independent["release"], path)
    require(doc["fingerprint"] == selected["fingerprint"], path)
    require(doc["workload"] == independent["workload"] and independent["matched"], path)
    require(doc["passes"] == 2 and independent["calls"] == 24, path)
    require(independent["reference_passed"] == independent["candidate_passed"], path)
    require(independent["checks"] == independent["prompts"] == 96, path)
    calls = list(range(1, independent["calls"] + 1))
    limit = selected["profile"]["model"]["default_cache_limit_bytes"]
    peak = selected["policy"]["max_peak_mib"] * 2**20
    rows = doc["records"]
    verify_buffers(rows, limit, path)
    require(len(rows) == 2 * len(calls), path)
    first = {}
    for repeat, order in enumerate((calls, calls[::-1])):
        part = [r for r in rows if r["pass"] == repeat]
        require([r["case"] for r in part] == order, path)
        for key in ("prompts", "tokens", "checks", "passed"):
            name = "reference_passed" if key == "passed" else key
            require(sum(r[key] for r in part) == independent[name], path)
        for row in part:
            require(row["matched"] is True and row["prompts"] == row["checks"] == 4, path)
            require(
                0 <= row["candidate_cache_bytes"] <= row["cache_limit_bytes"] == limit
                and row["peak_bytes"] <= peak,
                path,
            )
            require(0 <= row["passed"] <= 4 and 4 <= row["tokens"] <= 4 * 24, path)
            key = row["case"]
            obs = (row["tokens"], row["passed"])
            require(first.setdefault(key, obs) == obs, path)
    cached = [max(r["cache_bytes"], r["candidate_cache_bytes"]) for r in rows]
    return dict(
        calls=len(rows),
        prompts=independent["prompts"],
        active_peak_mib=max(r["peak_bytes"] for r in rows) / 2**20,
        first_active_mib=rows[0]["active_bytes"] / 2**20,
        last_active_mib=rows[-1]["active_bytes"] / 2**20,
        cache_limit_mib=limit / 2**20,
        max_cached_mib=max(cached) / 2**20,
    )


def verify_footprint(doc, evidence):
    """Check successful exit and agreement with the allocator trace from this run."""
    require(doc["record"] == sha256(evidence.read_bytes()).hexdigest(), evidence)
    require(doc["stop"] == "exit" and doc["code"] == 0, evidence)
    require(0 < doc["peak_observed"] <= doc["threshold"] == 2400 * 2**20, evidence)
    pairs = doc["samples"]
    require(len(pairs) >= 2, evidence)
    prior = -1
    for time, size in pairs:
        require(prior < time <= doc["elapsed_s"], evidence)
        require(0 <= size <= doc["peak_observed"], evidence)
        prior = time
    return doc["peak_observed"] / 2**20


def check_labeled_calls(directory, selected):
    """Apply the frozen batch plan to a different task with a label on every prompt."""
    from scripts.deadline import samples

    folder = directory / "labeled"
    direct_path = directory / "runtime" / "facts.json"
    direct = load(direct_path)
    serial = [folder / f"serial-{seed}.json" for seed in (73, 110, 147)]
    controls = [folder / f"no-kernels-{seed}.json" for seed in (73, 110, 147)]
    batch = folder / "batch-73.json"
    paths = [*serial, *controls, batch]
    require(set(folder.glob("*.json")) == set(paths), folder)
    for record in paths:
        obj = load(record)
        require(obj["rounds"] == 2, record)
        require(record.name == f"{obj['against']}-{obj['seed']}.json", record)
        require(obj["equivalence"] == "scores", record)
        require(obj["reference"]["quality"]["checked"] == 48, record)
    require(direct["checks"] == 48 and direct["reference_passed"] >= 36, direct_path)
    extra = collect_replays(selected, [*paths, direct_path], selected["identity"]["workload"])
    for group in extra["replays"]:
        required = 1 if group["control"] == "batch" else 3
        require(group["processes"] == required, folder)
        require(
            group["score_values"]
            == direct["tokens"] * selected["profile"]["model"]["projections"]["head"][-1],
            folder,
        )
    raw = (ROOT / "examples" / "inference" / "facts.jsonl").read_bytes()
    timing = samples(raw, [load(p) for p in serial], direct)
    return dict(timing, title="Additional replay · keyword checks")


def published_clients(directory, data):
    """Bind the closed-loop measurements to the independent answer and label records."""
    from scripts.client_results import summarize as summarize_clients

    path = directory / "clients" / "requests.json"
    doc = load(path)
    independent = (
        path.with_name("independent.json")
        if directory.name == "metal-cache"
        else directory / "independent.json"
    )
    direct = load(independent)
    verify_direct(direct, data, independent)
    control = load(RESULTS / "metal-reviews" / "serial-73.json")
    require(doc["workload"] == control["workload"] != data["identity"]["workload"], path)
    require(
        doc["workload"] == "14664936574dc01ee4d9f1a8e4b76f27fa37dea4aef7deeda1465a753ef5d54d",
        path,
    )
    require(direct["tokens"] == control["reference"]["quality"]["emitted_tokens"], path)
    require(doc["tokens"] == [2] * 128, path)
    require(
        doc["plan"]["cache"]
        == {"metal-cache": "fresh", "metal-reviews": "aligned"}[directory.name],
        path,
    )
    require(doc["seed"] == 443 and doc["clients"] == [1, 8], path)
    require(doc["deadline_ms"] == 500 and doc["window_ms"] == 5, path)
    require(doc["fingerprint"] == data["fingerprint"] and doc["plan"] == data["plan"], path)
    require(doc["min_quality"] == 0.75 and data["policy"]["min_quality"] in (None, 0.75), path)
    require(doc["peak_limit"] == data["policy"]["max_peak_mib"] * 2**20, path)
    require(doc["caps"] == [6] * 128 and doc["sizes"] == [4] * 32, path)
    misses = control["reference"]["quality"]["failed_items"]
    failed = {(key - 1) * 4 + i for key, i in misses}
    require(doc["passed"] == [i not in failed for i in range(128)], path)
    vocab = data["profile"]["model"]["projections"]["head"][-1]
    verified = summarize_clients(doc, direct, vocab=vocab)
    peak = verify_footprint(load(path.with_name("process.json")), path)
    for workers, arms in verified["results"].items():
        for role, arm in arms.items():
            correct = [
                r["ns"]
                for trial in doc["trials"]
                if trial["clients"] == int(workers)
                and trial["role"] == role
                and trial["pass"] >= 0
                for r in trial["rows"]
                if doc["passed"][r["id"]]
            ]
            require(len(correct) == arm["correct"] == direct["candidate_passed"] * 3, path)
            require(arm["requests"] == direct["prompts"] * 3, path)
            arm["correct_ns"] = sorted(correct)
    return dict(
        verified, process_peak_mib=peak, window_ms=doc["window_ms"], cache=doc["plan"]["cache"]
    )


def review_deadline(directory, data):
    """Check the locked review split, all three acceptance stages and fresh labels."""
    from scripts.deadline import from_sizes

    selection = "0c25ca1b7432e16d548cf8b302e15e1db4a57e745a01443c78324fd02715d836"
    replay = "14664936574dc01ee4d9f1a8e4b76f27fa37dea4aef7deeda1465a753ef5d54d"
    require(data["identity"]["workload"] == selection, directory)
    expected = {
        "seed": 41,
        "precision": "q4",
        "min_quality": 0.75,
        "max_p95_ratio": 1,
        "max_peak_mib": 1024,
        "rounds": 2,
        "verify_all": True,
        "min_gain": 0.03,
        "equivalence": "scores",
    }
    require(all(data["policy"][k] == v for k, v in expected.items()), directory)
    for splits, confirmation in [
        ([data["tune"], data["verify"]], data["evidence"]),
        ([data["audit_control"]["quality"]], data["audit_check"]),
    ]:
        for result in splits:
            require(
                result["accepted"] and result["checked"] == result["prompts"] == 32, directory
            )
            require(
                24 <= result["passed"] <= 32 and result["score"] == result["passed"] / 32,
                directory,
            )
            require(len(result["failed_items"]) == 32 - result["passed"], directory)
        require(
            confirmation["checks_passed"] == sum(row["passed"] for row in splits), directory
        )
        require(
            confirmation["checks_run"] == confirmation["prompts"] == 32 * len(splits), directory
        )
        require(confirmation["calls"] == 8 * len(splits), directory)
    winner = next(row for row in data["verification"] if row["name"] == data["name"])
    for check in (winner, data["audit"]):
        plan, control = check["candidate"], check["stock"]
        require(not check["rejected"] and check["plan"] == data["plan"], directory)
        require(
            plan["total_ns"] / control["total_ns"] == check["relative_time"] <= 0.97, directory
        )
        require(plan["p95_ms"] <= control["p95_ms"] and plan["peak_mib"] <= 1024, directory)
    direct = load(directory / "independent.json")
    controls = {"serial": (73, 110, 147)}
    if data["plan"]["kernels"]:
        controls["no-kernels"] = controls["serial"]
    if Plan.read(data["plan"]) != Plan(batch=4):
        controls["batch"] = (73,)
    files = {"selection.json", "independent.json"}
    serial = []
    for key, seeds in controls.items():
        for seed in seeds:
            path = directory / f"{key}-{seed}.json"
            files.add(path.name)
            doc = load(path)
            require(doc["seed"] == seed and doc["rounds"] == 2, path)
            require(doc["against"] == key and doc["equivalence"] == "scores", path)
            require(doc["workload"] == replay and doc["release"] == data["id"], path)
            if key == "serial":
                serial.append(doc)
    require({p.name for p in directory.glob("*.json")} == files, directory)
    counts = from_sizes({i: 4 for i in range(1, 33)}, replay, serial, direct)
    require(counts["passed"] >= 96 and counts["repeats"] == 6, directory)
    require(
        counts["scores"]
        == counts["tokens"] * data["profile"]["model"]["projections"]["head"][-1],
        directory,
    )
    from scripts.deadline import label_counts

    bits = load(directory / "labels" / "yelp.json")
    require(len(bits) == 128 and all(type(i) is int and i in (0, 1) for i in bits), directory)
    require(
        sha256(bytes(bits)).hexdigest()
        == "42679d5f8929914a141ae3809974fc6960baa3233eaafe299ba211a61a5e8c71",
        directory,
    )
    failed = serial[0]["reference"]["quality"]["failed_items"]
    expected = {
        j + 1: [("negative", "positive")[v] for v in bits[4 * j : 4 * j + 4]] for j in range(32)
    }
    labels = label_counts(expected, failed)
    require(sum(row["correct"] for row in labels) == counts["passed"], directory)
    return dict(counts, title="Yelp · review sentiment", labels=labels)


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
        "metal-cache-single": "checked",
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
    if directory.name == "metal-queue":
        from scripts.queue_evidence import verify_choice

        verify_choice(directory, data)
    if directory.name == "metal-reviews":
        deadline = review_deadline(directory, data)
    if directory.name in ("metal-cache", "metal-cache-single", "metal-reviews", "metal-queue"):
        limit = data["profile"]["model"]["default_cache_limit_bytes"]
        for key in ("tuning_control", "verification_control"):
            verify_buffers(data[key], limit, directory)
        verify_buffers(data["audit_control"]["rows"], limit, directory)
        for row in [*data["verification"], data["audit"]]:
            if not row["rejected"]:
                for arm in ("candidate", "stock"):
                    verify_buffers([pair[arm] for pair in row["pairs"]], limit, directory)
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
    if directory.name == "metal-queue":
        from scripts.queue_evidence import client_study

        prior = load(RESULTS / "metal-reviews" / "selection.json")
        clients = client_study(directory, data, prior)
        clients["process_peak_mib"] = verify_footprint(
            load(directory / "process.json"), directory / "requests.json"
        )
        data["study"] = dict(
            key=directory.name, label=LABELS[directory.name], clients=clients, replays=[]
        )
        return data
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
    for kind, expected in (("routing", 160), ("followup", 64), ("extractive", 96)):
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
        if kind == "extractive":
            require(
                independent["calls"] == 24 and result["seed"] == 73 and result["rounds"] == 2,
                routing,
            )
            require(
                result["workload"]
                == "1c9908e5bebef69667aeadd184a8147b229e2d30abdd7c3821715f9c95da8a88",
                routing,
            )
        quality = result["reference"]["quality"]
        require(
            quality["prompts"] == expected and quality["score"] == quality["passed"] / expected,
            routing,
        )
        require(len(quality["failed_items"]) == expected - quality["passed"], routing)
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
    if directory.name == "metal-cache":
        for key, folder in (("memory", "extractive"), ("repeat_memory", "extractive/repeat")):
            evidence = directory / folder / "allocator.json"
            study[key] = verify_memory_replay(
                load(evidence), data, study["extractive"]["direct"], evidence
            )
            study[key]["process_peak_mib"] = verify_footprint(
                load(evidence.with_name("process-samples.json")), evidence
            )
    if directory.name == "metal-cache" and (directory / "labeled").exists():
        study["deadline"] = check_labeled_calls(directory, data)
    if directory.name == "metal-reviews":
        study["deadline"] = deadline
    if (directory / "clients" / "requests.json").is_file():
        study["clients"] = published_clients(directory, data)
    data["study"] = study
    return data


def compare_workloads(folder, single, group):
    """Bind each direct check and raw pair to one of two named, frozen releases."""
    records = {1: single, 4: group}
    for key in ("model", "device", "runtime"):
        require(single["identity"][key] == group["identity"][key], folder)
    require(single["policy"]["precision"] == group["policy"]["precision"], folder)
    results = {}
    for width, name in ((1, "individual"), (4, "audit")):
        candidate, control = records[width], records[5 - width]
        docs = []
        for seed in (73, 110, 147):
            path = folder / f"{name}-{seed}.json"
            doc = load(path)
            require(doc["against"] == "release" and doc["seed"] == seed, path)
            require(doc["widths"] == [width] * (48 // width) and doc["rounds"] == 2, path)
            require(doc["comparison"]["plan"] == candidate["plan"], path)
            for prefix, record in (("", candidate), ("control_", control)):
                require(doc[prefix + "release"] == record["id"], path)
                require(doc[prefix + "fingerprint"] == record["fingerprint"], path)
                require(doc["workload"] != record["identity"]["workload"], path)
                require(record["policy"]["equivalence"] == "scores", path)
                require(record["plan"]["batch"] == (width if not prefix else 5 - width), path)
            require(doc["control_plan"] == control["plan"], path)
            if doc["accepted"]:
                for role, record in (("candidate", candidate), ("stock", control)):
                    trial = doc["comparison"]
                    metrics = trial[role]
                    require(metrics["kernel_dispatches"] > 0 and metrics["steps"] > 0, path)
                    total_in_batches = 96 if width == 4 and record["plan"]["batch"] == 4 else 0
                    require(metrics["batched_prompts"] == total_in_batches, path)
                    require(metrics["peak_mib"] <= candidate["policy"]["max_peak_mib"], path)
                    times = [p[role]["first_token_ns"] for p in trial["pairs"]]
                    require(
                        all(
                            0 < t <= p[role]["ns"]
                            for t, p in zip(times, trial["pairs"], strict=True)
                        ),
                        path,
                    )
                    require(
                        sum(p[role]["kernel_dispatches"] for p in trial["pairs"])
                        == metrics["kernel_dispatches"],
                        path,
                    )
                    require(
                        sum(p[role]["batched_prompts"] for p in trial["pairs"])
                        == metrics["batched_prompts"],
                        path,
                    )
            docs.append(doc)
        for size, record in records.items():
            check_path = folder / f"{name}-direct-b{size}.json"
            direct = load(check_path)
            verify_direct(direct, record, check_path)
            require(direct["matched"] and direct["calls"] == 48 // width, check_path)
            require(direct["prompts"] == 48 and direct["checks"] == 0, check_path)
            for doc in docs:
                quality = doc["reference"]["quality"]
                require(doc["workload"] == direct["workload"], check_path)
                require(quality["emitted_tokens"] == direct["tokens"], check_path)
                require(quality["prompts"] == direct["prompts"], check_path)
        if not all(doc["accepted"] for doc in docs):
            raise ValueError(
                f"One or more {name} release comparisons failed. No pooled timing."
            )
        results[width] = summarize(docs)
    require(results[1]["workload"] != results[4]["workload"], folder)
    for k in ("ordered_requests", "tokens", "prompts", "score_values"):
        require(results[1][k] == results[4][k], folder)
    return {"individual": results[1], "grouped": results[4]}


def mixed_http(folder, single, group):
    """Cross-check the loopback experiment with the two frozen Apple releases."""
    from scripts.summarize_mixed import verified

    path = folder / "http.json"
    doc = load(path)
    require(doc["seed"] == 731 and doc["window_ms"] == 5, path)
    require(
        doc["workload"] == "e07fb3801aa85b6b166f8564e05b09509e215a8c480b977b570cb89c410346b3",
        path,
    )
    expected_widths = [4 if j == i % 5 else 1 for i in range(12) for j in range(5)]
    require([c["width"] for c in doc["calls"]] == expected_widths, path)
    require([c["case"] for c in doc["calls"]] == list(range(1, 61)), path)
    require(all(c["tokens"] <= 48 * c["width"] for c in doc["calls"]), path)
    require(doc["reference"]["checked"] == 0, path)
    direct = {}
    limits = []
    for role, size, row in (("single", 1, single), ("burst", 4, group)):
        require(doc["releases"][role] == row["id"], path)
        require(doc["fingerprints"][role] == row["fingerprint"], path)
        require(doc["workload"] != row["identity"]["workload"], path)
        require(row["policy"]["equivalence"] == "scores" and row["plan"]["batch"] == size, path)
        require(row["plan"]["kernels"] and row["plan"]["cache"] == "fresh", path)
        limits.append(row["policy"]["max_peak_mib"] * 2**20)
        check_path = folder / f"direct-b{size}.json"
        direct[role] = load(check_path)
        verify_direct(direct[role], row, check_path)
    limit = min(limits)
    stats = verified(doc, direct, require_kernels=(1, 4), limit=limit)
    vocab = single["profile"]["model"]["projections"]["head"][-1]
    require(stats["tokens"] * vocab == stats["score_values"], path)
    require(group["profile"]["model"]["projections"]["head"][-1] == vocab, path)
    live = load(folder / "profiles-live.json")
    health = live["health"]
    plans = health["profiles"]
    require(
        health["status"] == "ready" and health["shadow"] and not health["quarantined"], folder
    )
    require(health["release"] == group["id"] and health["plan"] == group["name"], folder)
    require(plans["batch"] == 4 and 0 < plans["canary_peak_bytes"] <= limit, folder)
    require(all(plans[k] == v for k, v in doc["releases"].items()), folder)
    require(live["chat_matched"] and live["concurrent_match"], folder)
    require(live["concurrent_widths"] == [4] * 4, folder)
    if "start_to_health_ns" in live:
        require(0 < live["start_to_health_ns"], folder)
        stats["start_to_health_ns"] = live["start_to_health_ns"]
    for probe, n in zip(live["checked_requests"], (1, 2, 3, 4, 5, 1), strict=True):
        require(probe["count"] == n and probe["route"] == (1 if n < 4 else 4), folder)
        require(probe["matched"] and 0 < probe["peak_bytes"] <= limit, folder)
    return stats


def varying_http(directory, busy):
    """Bind raw changing-load timings and live shadow checks to both client releases."""
    from scripts.varying_results import verify

    folder = directory / "varying"
    doc = load(folder / "requests.json")
    result = verify(folder)
    solo = load(directory / "one/selection.json")
    for role, selected in (("single", solo), ("burst", busy)):
        require(doc["fingerprint"] == selected["fingerprint"], folder)
        require(doc["releases"][role] == selected["id"], folder)
        require(doc["plans"][role] == selected["plan"], folder)
    replay = load(folder / "paired.json")
    health = replay["health"]
    pair = health["profiles"]
    require(
        health["status"] == "ready" and health["shadow"] and not health["quarantined"], folder
    )
    require(health["release"] == busy["id"] and health["plan"] == busy["name"], folder)
    require(
        pair["clients"] == [1, 8] and pair["window_ms"] == 5 and not pair["wait_when_alone"],
        folder,
    )
    require(
        pair["single"] == solo["id"] and pair["burst"] == busy["id"] and pair["batch"] == 4,
        folder,
    )
    require(0 < pair["canary_peak_bytes"] <= doc["peak_limit"], folder)
    require(replay["chat_matched"] and replay["concurrent_match"], folder)
    require(
        len(replay["concurrent_widths"]) == 8 and set(replay["concurrent_widths"]) <= {1, 4},
        folder,
    )
    for sample, n in zip(replay["checked_requests"], (1, 2, 3, 4, 5, 1), strict=True):
        require(sample["count"] == n and sample["route"] == (1 if n < 4 else 4), folder)
        require(sample["matched"] and 0 < sample["peak_bytes"] <= doc["peak_limit"], folder)
    result["setup_ns"] = busy["tune_ns"] + solo["tune_ns"]
    require(result["setup_ns"] > 0, folder)
    return result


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
        if folder == "metal-queue":
            from scripts.queue_evidence import verify_labels, verify_load_change

            verify_labels(directory)
            verify_load_change(directory, data)
            data["study"]["varying"] = varying_http(directory, data)
            require(data["study"]["clients"] and data["service"]["audit"], directory)
        else:
            require(data["study"]["replays"], directory)
        reports.append(data)
    require(reports, RESULTS)
    lookup = {row["study"]["key"]: row for row in reports}
    paired = RESULTS / "metal-cross"
    if paired.is_dir():
        single, group = lookup["metal-single"], lookup["metal"]
        comparison = compare_workloads(paired, single, group)
        for row in (single, group):
            row["study"]["comparison"] = comparison
    for label in ("metal", "metal-cache"):
        mixed = RESULTS / (label + "-mixed")
        if mixed.is_dir():
            single, group = lookup[label + "-single"], lookup[label]
            for key in ("model", "device", "runtime"):
                require(single["identity"][key] == group["identity"][key], mixed)
            require(single["policy"]["precision"] == group["policy"]["precision"], mixed)
            stats = mixed_http(mixed, single, group)
            for row in (single, group):
                row["study"]["mixed"] = stats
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
