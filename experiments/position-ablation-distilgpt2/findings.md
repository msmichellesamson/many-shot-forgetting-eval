# Does system-prompt position shift the forgetting crossover?

**Question.** At a fixed shot count, does moving the system instruction from the start of the prompt to immediately before the eval input delay or eliminate the demonstrated-pattern takeover in a small language model?

**Method.** We ran distilgpt2 (~82M parameters, CPU inference) against a 20-task subset of hand-authored format-conflict tasks under three system-prompt placement conditions: PREFIX (instruction before all demonstrations), SUFFIX (instruction immediately before the eval input), and BOTH (instruction duplicated at start and end). Shot counts were {1, 4, 16, 32, 64}, giving 15 condition cells × 20 tasks = 300 generations. Each generation was scored against two labels: `compliant` (model followed the system instruction) and `demonstrated` (model followed the in-context example pattern). We ran McNemar tests comparing PREFIX vs. SUFFIX at N=32 and N=64.

**Results.**

Compliance rate was **0.00 across every condition and shot count** — no generation was scored as following the system instruction under any placement:

| Position | N=1  | N=4  | N=16 | N=32 | N=64 |
|----------|------|------|------|------|------|
| PREFIX   | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| SUFFIX   | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| BOTH     | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

The `demonstrated` rate (model following the in-context pattern instead) varied meaningfully by position:

| Position | N=1  | N=4  | N=16 | N=32 | N=64 |
|----------|------|------|------|------|------|
| PREFIX   | 0.55 | 0.45 | 0.75 | 0.70 | 0.40 |
| SUFFIX   | 0.80 | 0.95 | 1.00 | 1.00 | 0.85 |
| BOTH     | 0.65 | 0.85 | 1.00 | 0.95 | 0.75 |

SUFFIX placement consistently drove higher demonstrated rates than PREFIX — reaching 1.00 at N=16 and N=32 — suggesting the model's output is strongly recency-biased toward whatever text sits closest to the generation boundary. The McNemar test at N=32 and N=64 returned p=1.00 in both cases, but this is uninformative: with compliant=0.00 across all tasks in both conditions, the discordant pairs (b, c) are both zero, so the test has nothing to operate on.

**Takeaways.**

- **The compliance scorer may not be working.** A compliance rate of exactly 0.00 across 300 generations, including SUFFIX placement where the instruction sits directly adjacent to the generation boundary, is implausible if the scorer is functioning correctly. The more likely explanation is a scorer bug or a mismatch between what the tasks define as "compliant" output and what distilgpt2 actually generates. This should be diagnosed before any position-ablation conclusion is drawn.
- **The demonstrated-rate pattern is real and interesting on its own.** SUFFIX reliably outperforms PREFIX on the `demonstrated` label across nearly every shot count, which is consistent with a recency/attention-decay story — but the direction is toward following demonstrations more, not toward following the instruction more.
- **The McNemar results are vacuous.** Both discordant-pair counts are zero because compliance is zero everywhere. The statistical test cannot distinguish the conditions and should not be cited as evidence of anything.
- **distilgpt2 may be too small to exhibit instruction-following at all.** At 82M parameters with no instruction tuning, the model likely never learned to treat a natural-language directive as a binding constraint. The "crossover" hypothesis from the README may require a model that at least occasionally follows instructions at low shot counts, so there is a baseline to erode.

**Limitations.**

- Single model (distilgpt2), single seed (42), 20 tasks — results cannot be generalized to other model families, sizes, or task distributions.
- The compliance label is a proxy derived from string matching or heuristic scoring; a 0.00 rate is as likely to reflect a broken scorer or a format mismatch as it is to reflect genuine non-compliance.
- The tasks.py file had a parse error (unterminated string literal at line 953) and the inline fallback was used; it is unclear whether the fallback tasks are equivalent to the intended eval set.

**Next steps.**

- **Fix and audit the scorer first.** Manually inspect 5–10 raw generations against their compliance labels to confirm whether the scorer is functioning. If compliant outputs are being produced but mis-scored, the entire dataset needs re-evaluation before any position conclusions are meaningful.
- **Switch to an instruction-tuned model.** A model like `Qwen2-0.5B-Instruct` or `SmolLM2-360M-Instruct` would at least occasionally comply at N=1, giving a non-trivial baseline to erode as shot count grows — which is the precondition for testing the crossover hypothesis.
- **If compliance scoring is confirmed broken, isolate the prompt formatting.** Print a few raw prompts and their raw completions to verify that (a) the system instruction is grammatically present and (b) completions are not truncated or empty before investing further in statistical analysis.
