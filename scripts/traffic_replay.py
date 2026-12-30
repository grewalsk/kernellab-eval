"""Compare serial, array-selected and client-selected plans on fresh binary review labels.

Use only with the public Yelp experiment. Records include the source sentiment
labels in request order. The actual reviews and generations are excluded.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from kernellab import LabError, Settings, benchmark, identity
from kernellab.registry import Registry
from kernellab.spec import Plan, Workload, parse_json
from kernellab_traffic import ClientRuntime, policy, service_summary
from scripts import client_replay as client
from scripts.client_results import validate_labels
from scripts.traffic_results import schedule, sources, summarize


class Observed(client._Capture, ClientRuntime):
    """Instrument the live client runtime with the original group recorder."""


def run(state, previous, workload, selected_check, prior_check):
    regs = [Registry(p) for p in (state, previous)]
    current, prior = [reg.active() for reg in regs]
    config = service_summary(regs[0])["policy"]
    if config != policy(8, 5):
        raise LabError("Use the saved eight-client deployment with a five-millisecond window")
    settings = Settings(**current["settings"])
    groups = []
    known = set()
    for release in (current, prior):
        opts = Settings(**release["settings"])
        inputs = identity.identify(opts)
        if (
            release["fingerprint"] != inputs.fingerprint
            or inputs.identity["device"]["backend"] != "metal"
        ):
            raise LabError("Check the saved deployments and their devices")
        for key in ("model", "runtime", "device"):
            if current["identity"][key] != inputs.identity[key]:
                raise LabError("Use the same model, engine and GPU")
        if (
            opts.precision != settings.precision
            or opts.equivalence != "scores"
            or opts.max_peak_mib != 1024
            or opts.min_quality != 0.75
        ):
            raise LabError(
                "Use the original precision, score, allocator and quality requirements"
            )
        groups.append(inputs)
        known.update(p.strip() for row in inputs.workload.calls for p in row.prompts)
    raw = workload.read_bytes()
    sample = Workload.parse(raw, require_checks=True)
    if (
        sha256(raw).hexdigest()
        != "cb6e2925c595f504cb11c5c42491ba9833f5778d67efaf6db717de8cebc1b3d1"
    ):
        raise LabError("Use the public additional review split with one request per line")
    cases = client.indexed_calls(sample, known)
    payloads = [
        json.dumps({"prompt": c.prompts[0], "max_tokens": c.max_tokens}).encode() for c in cases
    ]
    doc = dict(
        sources=sources(),
        release=current["id"],
        prior=prior["id"],
        fingerprint=current["fingerprint"],
        prior_fingerprint=prior["fingerprint"],
        plan=current["plan"],
        prior_plan=prior["plan"],
        workload=sha256(raw).hexdigest(),
        sizes=[1] * len(cases),
        caps=[c.max_tokens for c in cases],
        clients=[1, 8],
        seed=443,
        deadline_ms=500,
        window_ms=config["window_ms"],
        peak_limit=1024 * 2**20,
        min_quality=0.75,
        positive=[c.checks[0].value == "positive" for c in cases],
        trials=[],
    )
    runs = schedule(len(cases), doc["clients"], doc["seed"])
    if (
        selected_check != {**prior_check, "release": current["id"]}
        or prior_check["release"] != prior["id"]
    ):
        raise LabError("Separate model checks do not agree")
    with Observed(state, log=lambda _: None) as runtime:
        if runtime.release["id"] != current["id"]:
            raise LabError("Deployment changed on startup")
        runtime.frozen = True
        runtime.limit = doc["peak_limit"]
        runtime.indices = {c.prompts[0]: i for i, c in enumerate(cases)}
        primary = runtime._runner
        backend = primary.backend
        refs, info = benchmark.reference(backend, cases, settings)
        answers = [refs[c.index][0] for c in cases]
        expected = json.loads(json.dumps([asdict(a) for a in answers]))
        doc["tokens"] = [len(a.token_ids) for a in answers]
        doc["passed"] = [
            c.checks[0].accepts(a.text) for c, a in zip(cases, answers, strict=True)
        ]
        validate_labels(doc, selected_check)
        if not info["quality"]["accepted"]:
            raise LabError("Answer quality did not pass")
        runners = {"selected": primary, "serial": backend.build()}
        try:
            runners["prior"] = backend.build(Plan.read(prior["plan"]))
            for i, job in enumerate(runs):
                print(
                    f"Trial {i+1}/{len(runs)} · {job['clients']} concurrent · {job['role']}",
                    flush=True,
                )
                doc["trials"].append(
                    client._trial(
                        runtime, runners[job["role"]], job, payloads, expected, doc["window_ms"]
                    )
                )
            print("Checking all distinct ordered dispatch groups", flush=True)
            doc["audits"] = client._audit(
                backend, runners, doc["trials"], cases, answers, runtime.limit
            )
        finally:
            runtime._runner = primary
            for name, item in runners.items():
                if name != "selected":
                    item.close()
    for reg, inp, fixed in zip(regs, groups, (current, prior), strict=True):
        identity.assert_current(inp)
        if reg.active()["id"] != fixed["id"]:
            raise LabError("Deployment changed during replay")
    if workload.read_bytes() != raw:
        raise LabError("The review file changed during replay")
    doc["matched"] = True
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("state", "previous", "workload", "selected", "prior", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    try:
        if args.output.exists():
            raise LabError("Choose a new replay output")
        selected, prior = (
            parse_json(file.read_bytes()) for file in (args.selected, args.prior)
        )
        doc = run(args.state, args.previous, args.workload, selected, prior)
        result = summarize(doc, selected, prior, vocab=151936)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(doc, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
            f.write("\n")
        print(json.dumps(result, allow_nan=False, indent=2))
    except (
        LabError,
        RuntimeError,
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        OSError,
    ) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
