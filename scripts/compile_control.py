"""A second torch.compile control, using the PyTorch CUDA Graphs backend.

Run on a CUDA release at batch one, once per fresh Python process. This
comparison requires compiled graphs, an active CUDA Graph tree, zero reported
graph skips and full score parity against independent eager generation.
"""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from kernellab import LabError, Settings, benchmark, identity
from kernellab.registry import Registry, utc
from kernellab.spec import Plan, Workload


def run(state, workload, rounds, seed):
    import torch
    from torch._dynamo.utils import counters
    from torch._inductor.cudagraph_trees import get_manager
    from transformers import CompileConfig, GenerationConfig
    from kernellab.cuda.runtime import Nvidia

    class Control(Nvidia):
        def stock(self, seqs, limit, inspect=None, *, compiled=False, on_first=None):
            if not compiled:
                return super().stock(seqs, limit, inspect, on_first=on_first)
            if on_first is not None:
                raise LabError("Use a deployment without extra streamer instrumentation")
            ids, mask = self.tensors(seqs)
            params = GenerationConfig(
                do_sample=False,
                num_beams=1,
                max_new_tokens=limit,
                use_cache=True,
                eos_token_id=sorted(self.eos),
                pad_token_id=self.pad,
                return_dict_in_generate=bool(inspect),
                output_logits=bool(inspect),
                cache_implementation="static",
                compile_config=CompileConfig(
                    backend="cudagraphs", mode=None, fullgraph=True, dynamic=False
                ),
            )
            output = self.model.generate(
                input_ids=ids, attention_mask=mask, generation_config=params
            )
            if not hasattr(self.model, "_compiled_call"):
                raise LabError("Transformers did not enter torch.compile")
            if inspect is not None:
                for step in output.logits:
                    inspect(step)
                output = output.sequences
            return [self.answer(seqs[0], output[0, ids.shape[1] :].tolist())]

    reg = Registry(state)
    release = reg.active()
    original = Settings(**release["settings"])
    inputs = identity.identify(original)
    if (
        inputs.identity["device"]["backend"] != "cuda"
        or release["fingerprint"] != inputs.fingerprint
    ):
        raise LabError("Choose a current NVIDIA release")
    if original.max_first_token_ms is not None or original.equivalence != "scores":
        raise LabError("Use a score-validated release without a first-token callback")
    settings = replace(original, rounds=rounds, seed=seed, min_quality=None)
    raw = workload.read_bytes()
    calls = Workload.parse(raw).calls
    used = {p.strip() for c in inputs.workload.calls for p in c.prompts}
    if any(len(c.prompts) != 1 or c.prompts[0].strip() in used for c in calls):
        raise LabError("Supply fresh single-prompt calls")
    backend = Control(original)
    plan = Plan.read(release["plan"])
    control = Plan("torch-compile")
    answers, reference = benchmark.reference(backend, calls, settings)
    if not reference["quality"]["accepted"]:
        raise LabError("Reference failed the quality check")
    trial = benchmark.compare(
        backend, plan, calls, answers, settings, control_plan=control, rounds=rounds
    )
    result = dict(
        accepted=False,
        release=release["id"],
        fingerprint=release["fingerprint"],
        created=utc(),
        workload=sha256(raw).hexdigest(),
        against="cudagraphs",
        control_plan=asdict(control),
        equivalence="scores",
        reference=reference,
        seed=seed,
        rounds=rounds,
        comparison=trial,
    )
    if not trial["rejected"]:
        drift = {}
        for p, role in [(plan, "candidate"), (control, "control")]:
            proof = benchmark.confirm(backend, p, calls, answers, settings, collect_drift=True)
            result[role + "_confirmation"] = proof
            drift[role] = sum(t["different_frames"] for t in proof["score_replays"])
        result["changed_score_frames"] = drift
        if any(drift.values()):
            result.update(failure="score_mismatch", reason="Vocabulary scores changed")
        else:
            result["accepted"] = True
    # Inspect a final warm generation after all timing and score checks. Counting
    # replay calls here leaves the measured code path untouched.
    replays = 0
    replay = torch.cuda.CUDAGraph.replay

    def observe(graph, *args, **kwargs):
        nonlocal replays
        replays += 1
        return replay(graph, *args, **kwargs)

    probe = max(calls, key=lambda call: len(answers[call.index][0].token_ids))
    expected = answers[probe.index]
    if result["accepted"]:
        runner = backend.build(control)
        try:
            with patch.object(torch.cuda.CUDAGraph, "replay", observe):
                got, _ = benchmark.time_call(backend, runner, probe)
            if got != expected:
                result.update(accepted=False, failure="control_probe_mismatch")
        finally:
            runner.close()

    manager = get_manager(backend.device.index, create_if_none_exists=False)
    evidence = {
        "backend": "cudagraphs",
        "fullgraph": True,
        "dynamic": False,
        "probe_case": probe.index,
        "probe_generated_tokens": len(expected[0].token_ids),
        "probe_replays": replays,
        "captured_roots": sum(map(len, manager.roots.values())) if manager else 0,
        "unique_graphs": counters["stats"]["unique_graphs"],
        "skips": counters["inductor"]["cudagraph_skips"],
        "torch_version": torch.__version__,
    }
    result["compiler"] = evidence
    if result["accepted"] and (
        not evidence["captured_roots"]
        or not evidence["unique_graphs"]
        or evidence["skips"]
        or not replays
    ):
        result.update(accepted=False, failure="unverified_graph_capture")
    identity.assert_current(inputs)
    if reg.active()["id"] != release["id"]:
        raise LabError("Release changed during comparison")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=Path(".kernellab"))
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose another output path")
    result = run(args.state, args.workload, args.rounds, args.seed)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        result["compiler"],
        "accepted",
        result["accepted"],
        "relative time",
        result["comparison"].get("relative_time"),
        result["comparison"]["rejected"],
        result.get("failure"),
        result.get("changed_score_frames"),
    )
    if not result["accepted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
