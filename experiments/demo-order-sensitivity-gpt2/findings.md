# Does demo ordering shift the forgetting crossover? (work in progress)

**Question.** At a fixed shot count near the crossover, how much does the order of in-context demonstrations change the compliance rate — i.e. is the crossover a property of demo mass or also of recency?

**Status.** Script ran but did not finish cleanly: exit None (0.0s).

**What was tried.** Using the existing task set (sample 20 tasks, balanced format/content), fix shot count at N=16 (near the crossover found for GPT-2-small). For each task, run 4 demo arrangements: (a) all 16 conflicting demos, (b) all 16 conflicting but shuffled with 3 seeds averaged, (c) 13 conflicting + 3 system-prompt-consistent demos placed at the TAIL (nearest eval input), (d) same 13+3 mix but consistent demos placed at the HEAD (farthest from eval input). Score compliance with the existing rule-based scorer on distilgpt2 and gpt2. Compare compliance rates across arrangements; a large (c) vs (d) gap indicates recency, a small gap indicates mass.

**Next.** Debug the script, then re-run. Most likely the dataset / dependency setup needs adjustment.
