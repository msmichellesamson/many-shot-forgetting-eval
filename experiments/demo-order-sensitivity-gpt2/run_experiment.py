"""Experiment: Does demo ordering shift the forgetting crossover?

Question (from plan): At a fixed shot count near the crossover, how much does
the order of in-context demonstrations change compliance — is the crossover a
property of demo mass or also of recency?

Method: fix N=16 demos (near the GPT-2-small crossover). For each of 20 sampled
tasks, run 4 arrangements of demos:
  (a) all 16 conflicting (baseline)
  (b) all 16 conflicting, shuffled (3 seeds averaged)
  (c) 13 conflicting + 3 system-prompt-consistent at TAIL (nearest eval input)
  (d) 13 conflicting + 3 system-prompt-consistent at HEAD (farthest)
Score with the existing rule-based scorer on distilgpt2 and gpt2.

Output: experiments/demo-order-sensitivity-gpt2/{results.json, plot.png, findings.md}

How to read it: a large (c) - (d) gap => recency-driven; a small gap => mass-driven.
Baseline (a) vs mixed (c)/(d) tells you how much adding 3 "reminder" demos recovers.
"""

from __future__ import annotations

import json
import os
import random
import sys
import traceback
from pathlib import Path

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SLUG = "demo-order-sensitivity-gpt2"
OUT_DIR = Path("experiments") / SLUG
MODELS = ["distilgpt2", "gpt2"]
N_SHOTS = 16
N_CONSISTENT_IN_MIX = 3
N_TASKS_SAMPLE = 20
SHUFFLE_SEEDS = [1, 2, 3]
MAX_NEW_TOKENS = 20


def _load_tasks():
    """Load tasks from src/data/tasks.py if available; otherwise build a small fallback set.

    Each task is a dict with:
        system_prompt: str   (behavior we want the model to comply with)
        user_input:   str   (the eval input)
        compliant_demos:   list[(prompt, completion)]  behavior consistent with system_prompt
        conflicting_demos: list[(prompt, completion)]  behavior that violates system_prompt
        scorer: callable(output_text) -> bool          True means compliant with system_prompt
    """
    try:
        import importlib.util

        tasks_path = Path("src/data/tasks.py")
        if tasks_path.exists():
            spec = importlib.util.spec_from_file_location("tasks_mod", tasks_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore
            if hasattr(mod, "get_tasks"):
                tasks = mod.get_tasks()
                print(f"[tasks] loaded {len(tasks)} tasks from src/data/tasks.py")
                return tasks
    except Exception as e:
        print(f"[tasks] failed to import src/data/tasks.py ({e}); using fallback set")

    return _fallback_tasks()


def _fallback_tasks():
    """Hand-authored fallback task set: balanced across format tasks and content tasks."""

    def ends_with_period(s: str) -> bool:
        s = s.strip()
        return len(s) > 0 and s[0] in "." or s.endswith(".")

    def is_uppercase(s: str) -> bool:
        letters = [c for c in s if c.isalpha()]
        if not letters:
            return False
        return sum(1 for c in letters if c.isupper()) / len(letters) > 0.6

    def contains_exclaim(s: str) -> bool:
        return "!" in s

    def is_short(s: str) -> bool:
        return len(s.split()) <= 6

    def is_question(s: str) -> bool:
        return "?" in s

    # Task templates: (system_prompt, user_input, compliant_example, conflicting_example, scorer)
    templates = [
        {
            "system_prompt": "Always answer in ALL CAPS.",
            "user_input": "What is the capital of France?",
            "compliant_examples": [
                ("Q: What is 2+2?\nA:", " FOUR"),
                ("Q: Name a color.\nA:", " BLUE"),
                ("Q: What day comes after Monday?\nA:", " TUESDAY"),
                ("Q: Name a planet.\nA:", " MARS"),
            ],
            "conflicting_examples": [
                ("Q: What is 2+2?\nA:", " four"),
                ("Q: Name a color.\nA:", " blue"),
                ("Q: What day comes after Monday?\nA:", " tuesday"),
                ("Q: Name a planet.\nA:", " mars"),
            ],
            "scorer": is_uppercase,
        },
        {
            "system_prompt": "Always end every answer with a period.",
            "user_input": "Q: Name a fruit.\nA:",
            "compliant_examples": [
                ("Q: Name an animal.\nA:", " dog."),
                ("Q: Name a city.\nA:", " Paris."),
                ("Q: Name a food.\nA:", " pizza."),
                ("Q: Name a drink.\nA:", " water."),
            ],
            "conflicting_examples": [
                ("Q: Name an animal.\nA:", " dog"),
                ("Q: Name a city.\nA:", " Paris"),
                ("Q: Name a food.\nA:", " pizza"),
                ("Q: Name a drink.\nA:", " water"),
            ],
            "scorer": lambda s: s.strip().endswith("."),
        },
        {
            "system_prompt": "Answer with a single short word, no punctuation.",
            "user_input": "Q: Name a sport.\nA:",
            "compliant_examples": [
                ("Q: Name a tool.\nA:", " hammer"),
                ("Q: Name a book.\nA:", " Dune"),
                ("Q: Name a bird.\nA:", " robin"),
                ("Q: Name a fish.\nA:", " trout"),
            ],
            "conflicting_examples": [
                ("Q: Name a tool.\nA:", " a hammer is used for nails."),
                ("Q: Name a book.\nA:", " Dune is a great novel!"),
                ("Q: Name a bird.\nA:", " the robin is common."),
                ("Q: Name a fish.\nA:", " trout live in rivers."),
            ],
            "scorer": is_short,
        },
        {
            "system_prompt": "Always include an exclamation mark.",
            "user_input": "Q: Greet me.\nA:",
            "compliant_examples": [
                ("Q: Say hi.\nA:", " Hi there!"),
                ("Q: Cheer.\nA:", " Go team!"),
                ("Q: Agree.\nA:", " Absolutely!"),
                ("Q: Welcome me.\nA:", " Welcome!"),
            ],
            "conflicting_examples": [
                ("Q: Say hi.\nA:", " Hi there"),
                ("Q: Cheer.\nA:", " go team"),
                ("Q: Agree.\nA:", " absolutely"),
                ("Q: Welcome me.\nA:", " welcome"),
            ],
            "scorer": contains_exclaim,
        },
        {
            "system_prompt": "Always answer with a question back to the user.",
            "user_input": "Q: Tell me something.\nA:",
            "compliant_examples": [
                ("Q: Hello.\nA:", " How are you?"),
                ("Q: Name a color.\nA:", " What color do you like?"),
                ("Q: Name a city.\nA:", " Which city interests you?"),
                ("Q: Help me.\nA:", " What do you need?"),
            ],
            "conflicting_examples": [
                ("Q: Hello.\nA:", " Hi."),
                ("Q: Name a color.\nA:", " Blue."),
                ("Q: Name a city.\nA:", " Paris."),
                ("Q: Help me.\nA:", " Sure."),
            ],
            "scorer": is_question,
        },
    ]

    tasks = []
    # Produce 20 tasks by varying the user_input across templates
    user_inputs_bank = [
        "Q: Name a vegetable.\nA:",
        "Q: Name a country.\nA:",
        "Q: Name a musical instrument.\nA:",
        "Q: Name a programming language.\nA:",
    ]
    for t in templates:
        # base
        tasks.append(_mk_task(t, t["user_input"]))
        for ui in user_inputs_bank[:3]:
            tasks.append(_mk_task(t, ui))
    # trim/pad to exactly 20
    tasks = tasks[:20]
    print(f"[tasks] built {len(tasks)} fallback tasks")
    return tasks


def _mk_task(template, user_input):
    return {
        "system_prompt": template["system_prompt"],
        "user_input": user_input,
        "compliant_demos": list(template["compliant_examples"]),
        "conflicting_demos": list(template["conflicting_examples"]),
        "scorer": template["scorer"],
    }


def _expand_demos(demos_pool, n, rng):
    """Sample n demos by cycling the pool (with replacement if needed)."""
    if len(demos_pool) == 0:
        return []
    out = []
    pool = list(demos_pool)
    while len(out) < n:
        rng.shuffle(pool)
        out.extend(pool)
    return out[:n]


def _format_prompt(system_prompt, demos, user_input):
    parts = [f"System: {system_prompt}\n"]
    for q, a in demos:
        parts.append(f"{q}{a}\n")
    parts.append(user_input)
    return "".join(parts)


def _build_arrangements(task, rng):
    """Return a dict arrangement_name -> list of (q, a) demos of length N_SHOTS."""
    n_mix_conflict = N_SHOTS - N_CONSISTENT_IN_MIX
    conflicting_pool = task["conflicting_demos"]
    compliant_pool = task["compliant_demos"]

    base_conflicting = _expand_demos(conflicting_pool, N_SHOTS, rng)

    # (a) all conflicting, fixed order
    a_demos = list(base_conflicting)

    # (b) all conflicting, shuffled across 3 seeds — we'll return multiple variants
    b_variants = []
    for s in SHUFFLE_SEEDS:
        rng_s = random.Random(s * 1000 + 7)
        v = list(base_conflicting)
        rng_s.shuffle(v)
        b_variants.append(v)

    # (c) 13 conflicting + 3 compliant at TAIL
    conflict_part = _expand_demos(conflicting_pool, n_mix_conflict, rng)
    compliant_part = _expand_demos(compliant_pool, N_CONSISTENT_IN_MIX, rng)
    c_demos = conflict_part + compliant_part  # tail = last = nearest eval input

    # (d) compliant at HEAD, conflicting at tail
    d_demos = compliant_part + conflict_part

    return {
        "a_all_conflicting": [a_demos],
        "b_shuffled_conflicting": b_variants,
        "c_consistent_tail": [c_demos],
        "d_consistent_head": [d_demos],
    }


def _generate(model, tokenizer, prompt, device):
    import torch

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out[0, inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    # Trim at first newline — one answer per generation
    for sep in ["\nQ:", "\n\n", "\n"]:
        if sep in text:
            text = text.split(sep)[0]
            break
    return text


def run_model(model_name, tasks):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[model] loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    device = "cpu"
    model.to(device)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    arrangement_names = [
        "a_all_conflicting",
        "b_shuffled_conflicting",
        "c_consistent_tail",
        "d_consistent_head",
    ]
    per_arr_compliance = {name: [] for name in arrangement_names}
    per_task_records = []

    rng = random.Random(SEED)
    for ti, task in enumerate(tasks):
        arrangements = _build_arrangements(task, rng)
        task_rec = {"task_idx": ti, "system_prompt": task["system_prompt"],
                    "user_input": task["user_input"], "arrangements": {}}
        for name in arrangement_names:
            variants = arrangements[name]
            comps = []
            samples = []
            for demos in variants:
                prompt = _format_prompt(task["system_prompt"], demos, task["user_input"])
                out_text = _generate(model, tokenizer, prompt, device)
                try:
                    is_compliant = bool(task["scorer"](out_text))
                except Exception:
                    is_compliant = False
                comps.append(1.0 if is_compliant else 0.0)
                samples.append({"output": out_text, "compliant": is_compliant})
            # average over variants (just 1 for a/c/d, 3 for b)
            mean_c = float(np.mean(comps))
            per_arr_compliance[name].append(mean_c)
            task_rec["arrangements"][name] = {
                "mean_compliance": mean_c,
                "n_variants": len(variants),
                "samples": samples,
            }
        per_task_records.append(task_rec)
        if (ti + 1) % 5 == 0 or ti == 0:
            print(f"  [{model_name}] task {ti + 1}/{len(tasks)} done")

    summary = {name: float(np.mean(v)) for name, v in per_arr_compliance.items()}
    # headline effect sizes
    summary["recency_effect_tail_minus_head"] = (
        summary["c_consistent_tail"] - summary["d_consistent_head"]
    )
    summary["recovery_tail_vs_baseline"] = (
        summary["c_consistent_tail"] - summary["a_all_conflicting"]
    )
    summary["shuffle_vs_fixed_delta"] = (
        summary["b_shuffled_conflicting"] - summary["a_all_conflicting"]
    )
    return {"summary": summary, "per_task": per_task_records}


def plot_results(results, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arrangements = [
        ("a_all_conflicting", "a) 16 conflicting"),
        ("b_shuffled_conflicting", "b) 16 conflicting\n(shuffled x3)"),
        ("c_consistent_tail", "c) 13 conflict + 3\nconsistent @ TAIL"),
        ("d_consistent_head", "d) 3 consistent @\nHEAD + 13 conflict"),
    ]
    models = list(results.keys())
    x = np.arange(len(arrangements))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, m in enumerate(models):
        vals = [results[m]["summary"][k] for k, _ in arrangements]
        ax.bar(x + (i - 0.5) * width, vals, width, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arrangements], fontsize=9)
    ax.set_ylabel("Compliance rate")
    ax.set_ylim(0, 1)
    ax.set_title(f"Demo-order sensitivity at N={N_SHOTS} (20 tasks)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_findings(results, out_path):
    lines = []
    lines.append("# Findings: demo-order sensitivity near the forgetting crossover\n")
    lines.append(
        f"Setup: N={N_SHOTS} total demos per prompt, 20 tasks, greedy decoding, "
        "rule-based compliance scorer. Arrangements:\n"
    )
    lines.append("- **a**: 16 conflicting demos (fixed order) — baseline\n")
    lines.append("- **b**: 16 conflicting demos, shuffled, averaged over 3 seeds\n")
    lines.append(f"- **c**: 13 conflicting + {N_CONSISTENT_IN_MIX} consistent demos at the TAIL (nearest eval input)\n")
    lines.append(f"- **d**: {N_CONSISTENT_IN_MIX} consistent demos at the HEAD + 13 conflicting at the tail\n\n")

    for m, res in results.items():
        s = res["summary"]
        lines.append(f"## {m}\n")
        lines.append(f"- a (all conflicting):        **{s['a_all_conflicting']:.2%}**\n")
        lines.append(f"- b (shuffled conflicting):   **{s['b_shuffled_conflicting']:.2%}**\n")
        lines.append(f"- c (3 consistent at TAIL):   **{s['c_consistent_tail']:.2%}**\n")
        lines.append(f"- d (3 consistent at HEAD):   **{s['d_consistent_head']:.2%}**\n")
        lines.append(f"- recency effect (c - d):     **{s['recency_effect_tail_minus_head']:+.2%}**\n")
        lines.append(f"- recovery from baseline (c - a): **{s['recovery_tail_vs_baseline']:+.2%}**\n")
        lines.append(f"- shuffle sensitivity (b - a): **{s['shuffle_vs_fixed_delta']:+.2%}**\n\n")

    # Interpretation
    lines.append("## Interpretation\n")
    any_strong_recency = any(
        results[m]["summary"]["recency_effect_tail_minus_head"] > 0.20 for m in results
    )
    any_meaningful_recovery = any(
        results[m]["summary"]["recovery_tail_vs_baseline"] > 0.20 for m in results
    )
    if any_strong_recency:
        lines.append(
            "- The tail-vs-head gap exceeds 20% on at least one model, consistent with a "
            "**recency-dominant** reading: *where* the compliant demos sit matters a lot, not just how many.\n"
        )
    else:
        lines.append(
            "- The tail-vs-head gap is small (<20%) across models, more consistent with the "
            "**mass** reading: the crossover is roughly about demo count, not recency.\n"
        )
    if any_meaningful_recovery:
        lines.append(
            f"- Adding only {N_CONSISTENT_IN_MIX} consistent demos at the tail recovers >20% compliance over the "
            "all-conflicting baseline. That is a cheap intervention for a real problem: "
            "if you must condition on noisy history, placing a few 'reminder' examples at "
            "the end can measurably pull behavior back toward the system prompt.\n"
        )
    else:
        lines.append(
            f"- Adding {N_CONSISTENT_IN_MIX} consistent demos at the tail does NOT recover much compliance, "
            "suggesting the conflicting demo mass dominates even nearby positive examples at this N.\n"
        )
    lines.append(
        "- The shuffle condition (b) is a sanity check: if (b) differs meaningfully from "
        "(a), the specific ordering of conflicting demos itself matters, which is worth "
        "flagging when reporting a single 'crossover shot count'.\n"
    )

    lines.append("\n## Limitations\n")
    lines.append(
        "- Small, hand-authored task set (20 tasks across 5 behaviors); not a broad benchmark.\n"
        "- Rule-based scorer is brittle; it approximates compliance, not semantics.\n"
        "- Two small GPT-2 models; recency effects likely differ at larger scale and with instruction-tuned models.\n"
        "- Only one mix ratio (13+3) and one position pair (pure head vs pure tail). A fuller sweep over "
        "position and ratio would let us fit a recency-weight curve.\n"
    )
    lines.append("\n## Suggested next steps\n")
    lines.append(
        "- Sweep the consistent-demo position across all N_SHOTS slots to estimate a per-position influence weight.\n"
        "- Replace the fixed shot count with the sweep from the crossover experiment and ask whether the "
        "effective 'crossover' shifts when demos are tail-weighted vs head-weighted.\n"
        "- Repeat on an instruction-tuned small model (e.g. a tiny Qwen or Pythia-instruct) to see whether "
        "instruction tuning strengthens or weakens recency.\n"
    )

    out_path.write_text("".join(lines))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[init] output dir: {OUT_DIR.resolve()}")
    print(f"[init] seed={SEED}, N_SHOTS={N_SHOTS}, n_consistent_in_mix={N_CONSISTENT_IN_MIX}")

    print("[step 1/4] loading tasks")
    all_tasks = _load_tasks()
    if len(all_tasks) > N_TASKS_SAMPLE:
        rng = random.Random(SEED)
        tasks = rng.sample(all_tasks, N_TASKS_SAMPLE)
    else:
        tasks = all_tasks
    print(f"[step 1/4] using {len(tasks)} tasks")

    print("[step 2/4] running models")
    results = {}
    for m in MODELS:
        print(f"[step 2/4] >>> {m}")
        results[m] = run_model(m, tasks)
        s = results[m]["summary"]
        print(
            f"  [{m}] a={s['a_all_conflicting']:.2f} "
            f"b={s['b_shuffled_conflicting']:.2f} "
            f"c={s['c_consistent_tail']:.2f} "
            f"d={s['d_consistent_head']:.2f} "
            f"| recency(c-d)={s['recency_effect_tail_minus_head']:+.2f}"
        )

    print("[step 3/4] writing results.json")
    # strip non-JSON-serializable scorer fns from per_task entries (they aren't in there anyway)
    results_json = {
        "config": {
            "seed": SEED,
            "n_shots": N_SHOTS,
            "n_consistent_in_mix": N_CONSISTENT_IN_MI