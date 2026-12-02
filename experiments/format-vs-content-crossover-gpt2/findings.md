# Format vs content conflict crossover gap (work in progress)

**Question.** Does the shot-count crossover where demonstrations override the system prompt occur at a different N for format conflicts vs content conflicts, on the same model?

**Status.** Script ran but did not finish cleanly: exit None (0.0s).

**What was tried.** Using the existing build_prompts + scorer pipeline, run GPT-2 (base, 124M) on a controlled set of ~20 format-conflict tasks and ~20 content-conflict tasks (hand-authored, style-matched for length), sweeping N in {0,1,2,4,8,16,32}. For each (task_type, N) compute system-prompt compliance rate with 3 seeds for demonstration sampling. Fit a logistic curve per task_type and extract the crossover N (compliance=0.5). Report the gap, bootstrap a 95% CI, and run a paired Wilcoxon across matched task pairs at each N.

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.
