"""Compare a deployed release with a separate, unmodified framework load.

The reference functions import no KernelLab backend, generator, cache, kernel,
or token conversion code. They handle the two example checkpoint families.
All prompts and answers stay in memory. Use a fresh workload.
"""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path


def mlx_reference(model_path, precision, calls):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm

    model, tokenizer = mlx_lm.load(
        model_path,
        tokenizer_config={"trust_remote_code": False, "local_files_only": True},
        trust_remote_code=False,
    )
    if precision == "q4" and not hasattr(model.layers[0].self_attn.q_proj, "scales"):
        nn.quantize(model, group_size=64, bits=4)
    if precision == "fp16":
        model.set_dtype(mx.float16)
    model.eval()
    answers = []
    for call in calls:
        batch = []
        for p in call.prompts:
            prompt = tokenizer.apply_chat_template(
                [dict(role="user", content=p)], tokenize=False, add_generation_prompt=True
            )
            tokens = []
            text = []
            for piece in mlx_lm.stream_generate(
                model, tokenizer, prompt=prompt, max_tokens=call.max_tokens
            ):
                text.append(piece.text)
                tokens.append(int(piece.token))
            batch.append(
                (tuple(tokens), "".join(text), piece.finish_reason, piece.prompt_tokens)
            )
        answers.append(batch)
    mx.synchronize()
    return answers


def cuda_reference(model_path, precision, calls, index):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False
    )
    net = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            attn_implementation="sdpa",
            dtype=torch.float16 if precision == "fp16" else "auto",
        )
        .eval()
        .to(device)
    )
    end = net.generation_config.eos_token_id
    if end is None:
        end = tokenizer.eos_token_id
    stop = set(end if isinstance(end, list) else [end])
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(stop)
    answers = []
    with torch.inference_mode():
        for call in calls:
            batch = []
            for p in call.prompts:
                inputs = tokenizer.apply_chat_template(
                    [dict(role="user", content=p)],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_tensors="pt",
                    return_dict=True,
                ).to(device)
                ids = inputs["input_ids"]
                result = net.generate(
                    input_ids=ids,
                    attention_mask=inputs["attention_mask"],
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                    pad_token_id=pad,
                    max_new_tokens=call.max_tokens,
                )
                n = ids.shape[1]
                tokens = tuple(result[0, n:].tolist())
                ended = tokens[-1] in stop
                text = tokenizer.decode(
                    tokens[:-1] if ended else tokens, skip_special_tokens=False
                )
                batch.append((tokens, text, "stop" if ended else "length", n))
            answers.append(batch)
    torch.cuda.synchronize(device)
    return answers


def run(state, workload):
    from kernellab import identity, Settings, Runtime, LabError
    from kernellab.registry import Registry
    from kernellab.spec import Workload

    release = Registry(state).active()
    settings = Settings(**release["settings"])
    inputs = identity.identify(settings)
    if inputs.fingerprint != release["fingerprint"]:
        raise LabError("The deployment has changed. Run ensure first.")
    raw = workload.read_bytes()
    calls = Workload.parse(raw).calls
    previous = {p.strip() for c in inputs.workload.calls for p in c.prompts}
    if previous & {p.strip() for c in calls for p in c.prompts}:
        raise LabError("Verification requires disjoint prompts")
    device = inputs.identity["device"]
    args = (settings.model, settings.precision, calls)
    if device["backend"] == "cuda":
        reference = cuda_reference(*args, device["index"])
        import torch

        gc.collect()
        torch.cuda.empty_cache()
        name = "transformers.generate"
    else:
        import mlx.core as mx

        # Use the framework's own limit during the independent load as well.
        # Long passages at many lengths can otherwise retain gigabytes of free
        # buffers before the comparison even reaches the deployed model.
        budget = 96 * 2**20
        previous = mx.set_cache_limit(budget)
        try:
            if previous < budget:
                mx.set_cache_limit(previous)
            reference = mlx_reference(*args)
        finally:
            try:
                gc.collect()
                mx.clear_cache()
            finally:
                mx.set_cache_limit(previous)
        name = "mlx_lm.stream_generate"
    result = dict(
        release=release["id"],
        workload=sha256(raw).hexdigest(),
        reference=name,
        prompts=0,
        tokens=0,
        calls=0,
        different=[],
        checks=0,
        reference_passed=0,
        candidate_passed=0,
    )
    with Runtime(state) as runtime:
        for call, expected in zip(calls, reference, strict=True):
            completion = runtime.infer(call)
            if completion.release != release["id"]:
                raise LabError("Release changed during verification")
            result["calls"] += 1
            for i, (answer, truth) in enumerate(zip(completion.answers, expected, strict=True)):
                result["prompts"] += 1
                result["tokens"] += len(truth[0])
                actual = (answer.token_ids, answer.text, answer.finish, answer.prompt_tokens)
                if actual != truth:
                    fields = [
                        k
                        for k, a, b in zip(
                            ("ids", "text", "finish", "prompt_tokens"),
                            actual,
                            truth,
                            strict=True,
                        )
                        if a != b
                    ]
                    result["different"].append(
                        {"line": call.index, "index": i, "fields": fields}
                    )
                if call.checks and call.checks[i]:
                    result["checks"] += 1
                    result["candidate_passed"] += int(call.checks[i].accepts(answer.text))
                    result["reference_passed"] += int(call.checks[i].accepts(truth[1]))
    identity.assert_current(inputs)
    if Registry(state).active()["id"] != release["id"]:
        raise LabError("Release changed during verification")
    result["matched"] = not result["different"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=Path(".kernellab"))
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output path")
    result = run(args.state, args.workload)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result))
    if not result["matched"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
