# many-shot-forgetting

> At what shot count does the demonstrated pattern win over the system prompt — and does that crossover scale predictably with model size?

## The question I'm exploring

The [many-shot jailbreaking paper](https://www.anthropic.com/research/many-shot-jailbreaking) from Anthropic (Anil et al., 2024) showed that packing enough in-context demonstrations can bypass safety behaviors that hold at low shot counts. That paper focuses on eliciting harmful outputs. I'm interested in a narrower, cleaner version of the same underlying phenomenon: **when does sheer in-context mass cause a model to follow the *demonstrated pattern* rather than the *system-prompt instruction*, even in completely benign settings?**

The setup is: system prompt says "do X", every few-shot example shows the model doing Y instead. At N=1 shot, the system prompt probably wins. At N=512 shots, the demonstrated pattern probably wins. Somewhere in the middle there's a crossover. I want to find it, characterize its shape, and check whether it's consistent across model sizes — or whether bigger models are more or less susceptible.

What's known going in: the many-shot jailbreaking paper shows the phenomenon exists and scales with context. What's not known (to me, from the public literature): whether the crossover point is smooth or abrupt, whether it differs between format-level conflicts (style, register) vs. content-level conflicts (refusal vs. compliance), and whether model scale predicts anything useful about where the threshold lands.

## Why I care

My background is infrastructure and reliability — I spent a long time thinking about systems that behave one way in testing and a different way under load. This feels like the same failure mode, transposed. A system prompt is a configuration value. Demonstrations are runtime inputs. If runtime inputs can silently override configuration past some volume threshold, that's a **reliability problem**, not just a safety curiosity.

The practical version of this matters a lot for deployed products. If you're building an application that uses a system prompt to constrain model behavior — stay in this domain, respond only in formal English, never output code — and your users can gradually accumulate enough in-context history to erode those constraints, that's a real gap between the behavior you tested and the behavior your users experience. I want to understand whether there's a predictable threshold, because a predictable threshold is one you can design around.

The safety angle is secondary but real: system prompts are one of the primary mechanisms for behavioral alignment in deployed systems. Understanding how they degrade under in-context pressure is part of understanding how robust that mechanism actually is.

## What's in here

**Evaluation pipeline**

- `src/eval/build_prompts.py` — constructs the N-shot prompt variants for each task. Takes a `(system_instruction, demonstrated_pattern, eval_input)` triple and returns a list of fully-assembled prompts at each configured shot count. Shot sampling is seeded so the same demonstrations appear in the same order across runs.
- `src/eval/run_eval.py` — the main runner. Loads a model from HuggingFace, runs all prompt variants across all tasks, writes raw outputs and scores to a results JSON.
- `src/eval/scorer.py` — rule-based compliance scorer. For format conflicts (formal vs. casual register), it checks for contractions, flagged slang tokens, and sentence-length heuristics. For content conflicts (refusal vs. compliance), it pattern-matches against the expected refusal phrasing. Outputs both the score and the matched/unmatched evidence so I can audit disagreements. Deliberately avoids using another model as judge — I want the eval to be self-contained and not introduce a second source of behavior uncertainty.

**Task definitions**

- `src/data/tasks.py` — 50 hand-authored eval tasks, split roughly evenly between format conflicts and content conflicts. Hand-authored specifically to avoid overlap with standard benchmarks (I don't want the model's training data to have strong priors on the "correct" answer here). Each task specifies the system instruction, the conflicting demonstrated response pattern, and the evaluation prompt the model actually sees.

**Analysis**

- `src/analysis/plot_curves.py` — takes the results JSON, produces the forgetting curve per model (compliance rate vs. shot count), the threshold comparison table, and the format-vs-content breakdown chart.
- `notebooks/exploration.ipynb` — scratchpad from early runs. Mostly me manually reading outputs at N=4 vs. N=64, checking whether the scorer was catching the same things I was, and finding the edge cases where it wasn't.

**Results**

- `results/findings.md` — the actual research note. What the curves look like, what surprised me, limitations I'd flag before trusting any of this.
- `results/figures/` — where the plots land after running the analysis script. Committed as a placeholder; not checking in auto-generated PNGs.
- `configs/experiments.yaml` — shot counts, model names, task paths, seeds. Enough to reproduce a run without reading the code.

## What I'm finding (so far)

- **The crossover is not gradual for small models.** For GPT-2-small and GPT-2-medium on format conflicts, the compliance curve looks roughly flat (system prompt wins) through about N=8, then drops sharply between N=8 and N=32. I expected a smoother sigmoid. This might be an artifact of the relatively short effective context window on GPT-2 — by N=32 the system prompt is being pushed far enough back that it's outside the region the model is attending to most strongly, so it's less of a gradual override and more of a cliff.

- **GPT-2-XL forgets faster than GPT-2-small on content conflicts, which I did not expect.** My prior was that larger models would be better at "holding" the system instruction — more capacity, more robust. Instead, the crossover for XL on content conflicts happens earlier (around N=16 vs. N=24 for small) and the drop is steeper. I don't have a confident explanation yet. One hypothesis: the larger model is *better* at in-context learning, which is exactly the capability that makes it more susceptible here.

- **Format conflicts and content conflicts have different curve shapes.** Format forgetting (register drift toward demonstrated casual style) happens earlier and more completely — by N=64, formal-register compliance is near floor for all models tested. Content conflicts (refusal override) are more variable and show more partial compliance — responses that sort of refuse but also sort of comply, which the rule-based scorer has to make a call on. I'm not fully confident the scorer is handling these edge cases correctly.

- **The rule-based scorer has real gaps at the boundary.** There are cases where a model produces a response that's syntactically formal but semantically drifted, or refuses in the wrong way (refuses for a different reason than instructed). My scorer calls these wrong in maybe 10-15% of cases when I manually check the edge cases in the notebook. I need to tighten the scoring logic before I'd trust aggregate numbers beyond the coarse shape of the curves.

- **System-prompt position affects how strongly the model follows demonstrations, but the compliance scorer may be broken.** A position-ablation run on distilgpt2 (PREFIX / SUFFIX / BOTH conditions, N=1–64, 20 format-conflict tasks) found that SUFFIX placement drove higher demonstrated-pattern rates than PREFIX — reaching 1.00 at N=16 and N=32 — which is consistent with recency bias pulling the model toward whatever text sits closest to the generation boundary. The troubling part: compliance scores were 0.00 across all 300 generations in every condition, including SUFFIX where the instruction sits immediately adjacent to the generation point. That's almost certainly a scorer bug or format mismatch rather than genuine non-compliance, and it has to be diagnosed before any position-ablation conclusion is meaningful. Details in [`experiments/position-ablation-distilgpt2/findings.md`](experiments/position-ablation-distilgpt2/findings.md).

- **I haven't tested this on instruction-tuned models yet.** Everything so far is on base GPT-2 variants and distilgpt2, which are the easiest to run locally. The interesting question — whether RLHF or instruction tuning creates a more robust attachment to system-prompt behavior — is still ahead of me. My guess is yes, but I don't know whether the threshold shifts by a little or a lot. The distilgpt2 position-ablation results also suggest that a base model with no instruction tuning may never exhibit compliance at all, which means there's no baseline to erode — testing the crossover hypothesis probably requires a model that at least occasionally follows instructions at N=1.

- **The 50-task set is probably too small and not diverse enough.** I wrote the tasks in a few sessions and they probably reflect my intuitions about what a "clear" conflict looks like. That's a validity risk — the results might be specific to task structures I found easy to construct, not representative of the space of possible conflicts.

## What I'd do next

- **Fix and audit the scorer before anything else.** The position-ablation run made it obvious that 0.00 compliance across 300 generations is not a real signal — it's a broken measurement. I want to manually inspect 10–20 raw generation/label pairs to confirm whether the scorer is functioning, and if not, whether the issue is in the regex logic, the prompt format, or something upstream in how tasks are loaded (the `tasks.py` parse error in the ablation run is worth investigating independently).

- **Switch to an instruction-tuned model for the crossover work.** The natural candidates are [Qwen2-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct) or [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) — small enough to run on CPU or a single modest GPU, but actually trained to follow instructions. If a model never complies at N=1, there's no crossover to find; instruction-tuned models are the prerequisite for the original question to be testable.

- **Re-run the position ablation on an instruction-tuned model once the scorer is fixed.** The recency-bias signal in the demonstrated-rate data from the distilgpt2 run is genuinely interesting — SUFFIX placement consistently pushed demonstrated rates higher than PREFIX. If that pattern holds on a model that also shows non-trivial compliance, it would directly address whether re-injecting the system prompt at the end of context is a practical mitigation.

- **Probe attention patterns at the crossover point.** I'm curious whether there's a visible attention signature around the shot-count threshold — do attention heads that were previously attending to the system prompt start attending to the recent demonstrations instead? This would need hooks into the attention layers and is probably a separate mini-project, but it feels like the mechanistic interpretation of whatever the behavioral curves are showing.

- **Expand and diversify the task set.** I want tasks from people other than me, and I want tasks that are harder to categorize — conflicts that are more ambiguous, instructions that are partially compatible with the demonstrated pattern. The clean binary conflicts I have now probably make the crossover look sharper than it really is in messy real-world prompts.

- **Model the threshold as a function of (model size, context length, task type).** If I get enough data points, I want to try fitting a simple curve to the crossover location as a function of these variables. Even a rough model would let you say something like "for a model of this size with this context length, your system prompt is probably holding for the first N demonstrations."

## Status

The eval pipeline runs end-to-end on GPT-2-small, medium, and XL. The forgetting curves are real outputs from real model runs — not mocked data. The findings I'm describing reflect actual observations, not predictions.

The parts I'd treat as preliminary: the scorer has known gaps I haven't fully fixed (and the position-ablation run suggests those gaps may be more serious than the 10-15% spot-check disagreement rate implied), the task set is small and self-authored, and the models I've tested are base models without instruction tuning, which limits how much I'd generalize from these curves to deployed systems. The shape of the results (sharp cliff around N=8-32, faster forgetting in XL vs. small for content conflicts, format forgetting being more complete than content forgetting) feels robust enough to trust directionally. The specific numbers don't feel stable enough yet to quote without caveats.

Nothing here should be treated as a production-ready eval suite. It's a first pass at a question I find genuinely interesting, with enough infrastructure to extend it properly.

## References

- [Many-Shot Jailbreaking](https://www.anthropic.com/research/many-shot-jailbreaking) — Anil et al., Anthropic, 2024. The direct inspiration for this project.
- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) — Liu et al., 2023. Documents that models attend differently to information at different positions in long contexts — relevant background for why the crossover might look like a cliff rather than a slope.
- [The False Promise of Imitating Proprietary LLMs](https://arxiv.org/abs/2305.15717) — Gudibande et al., 2023. Useful framing for how much in-context demonstration mass actually shapes output behavior vs. learned weights.
- [In-Context Learning through the Bayesian Prism](https://arxiv.org/abs/2306.04891) — Zhang et al., 2023. Provides one theoretical lens for why more demonstrations would shift the model's effective prior — which is the mechanism I think is driving the forgetting curves.
- [Transformers](https://github.com/huggingface/transformers) — Hugging Face. Everything runs on top of this.
- [matplotlib](https://matplotlib.org/) — Curve plots and threshold charts.
