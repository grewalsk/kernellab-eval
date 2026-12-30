"""Self-contained release explorer. Export no input paths or prompt text."""

import json
from pathlib import Path

from .spec import LabError, Plan, digest, parse_json


def _trial(row):
    keys = (
        "name",
        "plan",
        "relative_time",
        "rejected",
        "failure",
        "candidate",
        "stock",
        "build_ns",
        "warmup",
        "warmup_case",
        "error_type",
        "score_screen",
    )
    return {k: row[k] for k in keys if k in row}


def public_summary(registry):
    release = registry.active()
    report = parse_json((registry.runs / release["id"] / "report.json").read_bytes())
    if digest(report) != release["report_digest"]:
        raise LabError("Release report changed")
    probes = []
    for op in report["probes"]:
        probes.append(
            {
                "op": op.get("op", "unknown"),
                "shape": op.get("shape"),
                "vectors": op.get("vectors", 1),
                "native_ns": op.get("native_ns", []),
                "variants": [
                    {
                        k: v
                        for k, v in variant.items()
                        if k
                        in (
                            "kernel",
                            "samples_ns",
                            "different",
                            "checked",
                            "rejected",
                            "ptx_sha256",
                        )
                    }
                    for variant in op["variants"]
                ],
            }
        )
    return {
        "id": release["id"],
        "time": release["created"],
        "fingerprint": release["fingerprint"],
        "model": Path(release["settings"]["model"]).name,
        "device": report["identity"]["device"],
        "policy": report["identity"]["policy"],
        "tune_ns": report["tuning_ns"],
        "first_call": report.get("first_call"),
        "probe_errors": report.get("probe_errors", []),
        "load_ns": report["load_ns"],
        "name": Plan.read(release["plan"]).name,
        "plan": release["plan"],
        "metrics": release["metrics"],
        "control": release["control"],
        "evidence": release["confirmation"],
        "profile": report["profile"],
        "tune": report["tune_reference"]["quality"],
        "verify": report["verify_reference"]["quality"],
        "isolated": report["verify_reference"]["metrics"],
        "audit": _trial(report["audit"]) if "audit" in report else None,
        "audit_check": report.get("audit", {}).get("confirmation"),
        "probes": probes,
        "screen": [_trial(r) for r in report["screen"]],
        "verification": [_trial(r) for r in report["verification"]],
    }


def html(registry, *, live=False, shadow=False, quarantined=False):
    data = public_summary(registry)
    data.update(live=live, shadow=shadow, quarantined=quarantined)
    safe = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return Path(__file__).with_name("report.html").read_text().replace("/*DATA*/", safe)
