# Direct library check

The question here is how much the gain survives inside the real Python evaluator. The earlier direct Transformers runner used the public scorer and a 32-token cap. This follow-up uses the installed, pinned lm-eval 0.4.13 evaluator, ConfigurableTask and Hugging Face backend. The language model is Qwen2.5-0.5B-Instruct in FP32, greedy on CPU using two threads. We chose Qwen after the small model's weak development results and before seeing its timed transfer results. This experiment is specific to a caller that only reads the aggregate exact-match score. Raw sample logging, answer cache, stream and external state are disabled. There is no official full-suite result.

## Input and routes

Use a new, non-overlapping panel of 96 questions from the same six English subjects. Remove all 216 questions in the earlier pilot and test, keep the same public input length criterion and select 16 per subject by the fixed hash ordering in panel.py. Each job is a whole subject panel. Let lm-eval render, tokenize, sort, batch, call generate, recover replies, apply its native filters and compute metrics. Apply the model's usual chat template. Only the dataset loader is replaced to read the pinned local rows. The reference keeps the backend's default generation limit of 256. Load weights and local templates once. Create a fresh task for every arm. Do not use bootstrapping of the *task metric* or display samples. Keep independent instrumentation for the audit.

- Full uses the unmodified stopping criteria supplied by the library.
- Native adds Hugging Face StopStringCriteria on A, B, C and D at the generation call, preserving the letter. Adding these strings to the task's own end markers would strip the matching letter.
- Auto adds the lookup derived from the pinned task rule, retaining all original stopping criteria.
- Cap sets the maximum to one new token. It can be fast but does not preserve the scorer in general. Report all discrepancies, even if the aggregate score happens to agree. A matching sample does not imply a safe cap.

## Measurement

Use four fresh processes and six subject jobs per process. Each subject sees each permutation position exactly once per arm over the four runs. Randomize the initial permutations and subject order with stored seeds. Warm the model and each arm on an earlier batch, outside the fresh panel. Time complete task construction, request preparation, evaluation and metric computation. Common model load, source verification, data loading and downstream audit are excluded. Charge one policy construction per process. Save raw paired times, actual generation IDs, reported scores and per-example labels. Require identical accepted labels, match bits, official metrics and exact token prefixes through the first match or terminal event for auto and native. Report cap even on discrepancies. Compare every generation by replaying the release filter separately on the token IDs. No new inference engine is claimed.

For local deployment, require exact results, visibly hidden suffixes, at least 10% total time saved, positive savings in each process, a positive lower endpoint of a 95% paired interval and at most 5% higher warm job p95. Resample all repetitions of a whole subject together 20,000 times. Hold setup fixed. The six clusters limit inference. Apply the test relative to full generation and built-in stops. The one-token cap is an empirical baseline only. If it matches all answers, say so. Wall time here does not measure GPU savings.
