[KernelLab](../../README.md) / Inference / Selecting for independent clients

# Selecting a plan for concurrent requests

## Test design

The [prior experiment](clients.md) showed that one caller sending an array and eight independent requests can favor different configurations. This exploratory follow-up uses that observation to change how KernelLab selects a plan. It uses fresh test data. Earlier results remain separate.

- Use the same M1 Pro, Qwen2.5-0.5B-Instruct Q4, original Yelp prompt, the same 32 tuning, 32 verification and 32 final audit reviews and the same labels. Write one request per line. Use a separate deployment directory. Set eight clients, a 5 ms window, a maximum batch of four, two passes, seed 41, all screening survivors, score equivalence, 75% overall accuracy per split, a 1,024 MiB active allocation limit, at least 3% time savings and at most the serial p95.
- Exclude plans that require a shared prefix between independent requests. Use the fastest surviving configuration per batch width on the grouped verification split. Test each of those through the same server queue used for live requests. Choose the least total wall time across the surviving queue trials. Include total wall time, p95, correctness and memory gates. Rebuild and compare vocabulary scores on the actual observed dispatch groups before activation. Preserve the serial fallback and any deployment failure. Do not rerank based on the final audit.
- Apply the [original partition rule](reviews.md#inputs) to the next 128 examples of each class after the first 224 reviews. Use the salt `clients` to sort these additional 256 reviews. The new workload contains exactly one prompt per line. It is disjoint from all four previous splits. Keep its text out of the repository.
- Check the new deployment and the previous array-selected release separately against MLX-LM on the new 256 reviews. Continue with timing only if every field matches and the 75% overall label floor is met. Report each class as well. Count incorrect answers in all timing totals. The class results do not alter the overall requirement.
- In one process use the selected configuration, the previously selected four-review plan with aligned prefixes and serial MLX-LM. Use the [same closed-loop protocol](clients.md#test-design), with three rotated passes and seed 443. Test eight clients as the main load, with one client as a separate diagnostic. Compare total warm wall time and per-request p95 against both controls. Require all timed outputs to match. After timing, verify exact scores against serial on each distinct ordered group for each optimized configuration. Use the 1,024 MiB allocation limit during inference and a 2,400 MiB external process stop.
- The primary comparison is total time for the 256 replies at eight clients against stock. Call it a speedup at the same quality and latency only if the new configuration reduces aggregate wall time by at least 3%, has no higher p95 and passes the answer and vocabulary checks. Show the rates of correct replies finishing within 500 ms as a separate outcome. Count all timed requests, including late and incorrect ones. Do not extend the claim to a different traffic pattern or model.
- Allow one completed automated selection. Keep failures. If there is an implementation error, record the error and fix it before rerunning. No threshold, sample or prompt changes are allowed in response to results.

| File | SHA-256 |
|---|---|
| Selection | `473c7ddf28e50a1731a3def20f3b09c4f507d01bc1a9981a317f716de7a5f877` |
| Additional requests | `cb6e2925c595f504cb11c5c42491ba9833f5778d67efaf6db717de8cebc1b3d1` |
