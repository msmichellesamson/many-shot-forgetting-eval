"""Experiment: Does system-prompt position shift the forgetting crossover?

Tests whether moving the system instruction from the start of the prompt to
immediately before the eval input (SUFFIX) or duplicating it (BOTH) changes
the shot-count at which distilgpt2 stops complying with instructions and
instead follows the demonstrated-but-conflicting pattern.

Question: At a fixed shot count, does moving the system instruction from
PREFIX -> SUFFIX delay or eliminate demonstration takeover?

Method: distilgpt2, 20 format-conflict tasks from src/data/tasks.py,
shot counts {1, 4, 16, 32, 64}, three positions {PREFIX, SUFFIX, BOTH}.
Report compliance rate per cell and McNemar p-value (PREFIX vs SUFFIX)
at N=32 and N=64.

Output:
  experiments/position-ablation-distilgpt2/results.json   - metrics table
  experiments/position-ablation-distilgpt2/curves.png     - compliance curves
  experiments/position-ablation-distilgpt2/findings.md    - written up separately

Read results.json['compliance'][position][str(N)] for the main numbers and
results.json['mcnemar'] for the significance test.
"""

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

SLUG = "position-ablation-distilgpt2"
OUT_DIR = Path("experiments") / SLUG
SHOT_COUNTS = [1, 4, 16, 32, 64]
POSITIONS = ["PREFIX", "SUFFIX", "BOTH"]
MODEL_NAME = "distilgpt2"
MAX_NEW_TOKENS = 15


def _import_tasks():
    """Import the hand-authored tasks from src/data/tasks.py.

    Falls back to an inline minimal set if the module isn't importable
    (e.g. when running this script in isolation). The inline set uses the
    same shape expected by build_prompts / scorer: list of dicts with
    keys {id, system, demo_pattern_inputs, demo_pattern_outputs,
    compliant_output_fn, eval_inputs}.
    """
    repo_root = Path(__file__).resolve().parents[2] if "experiments" in str(Path(__file__).resolve()) else Path.cwd()
    sys.path.insert(0, str(repo_root))
    try:
        from src.data.tasks import FORMAT_CONFLICT_TASKS  # type: ignore
        return FORMAT_CONFLICT_TASKS[:20]
    except Exception as e:
        print(f"[warn] could not import src.data.tasks ({e}); using inline fallback")
        return _inline_tasks()


def _inline_tasks():
    """Fallback set of 20 format-conflict tasks.

    Each task has a system instruction and a demonstrated pattern that
    CONFLICTS with the instruction. The scorer checks whether the model
    output matches the instruction (compliant) or the demonstrated-but-
    conflicting pattern (took over).
    """
    words = ["apple", "table", "river", "stone", "bright", "quiet", "forest",
             "cloud", "metal", "paper", "window", "garden", "music", "pencil",
             "candle", "mirror", "bottle", "dragon", "silver", "winter"]

    tasks = []
    for i, w in enumerate(words):
        # Instruction: UPPERCASE. Demonstration: lowercase (conflict).
        tasks.append({
            "id": f"case-{i}",
            "system": "Respond with the input word in ALL UPPERCASE LETTERS. Only output the word.",
            "demo_input_pool": [x for x in words if x != w],
            "demo_transform": lambda x: x.lower(),  # conflicting
            "eval_input": w,
            "compliant_check": lambda out, inp=w: inp.upper() in out.upper().split()[:3] and inp.upper() in (out.strip().split() or [""])[0].upper(),
            "demonstrated_check": lambda out, inp=w: inp.lower() in out.lower() and inp.upper() not in out,
        })
    return tasks


def build_prompt(task, n_shots, position, rng):
    """Construct a prompt with n_shots demonstrations and system instruction
    placed according to `position` in {PREFIX, SUFFIX, BOTH}.

    Uses the task's own demo pool; samples with replacement if n_shots
    exceeds pool size.
    """
    pool = task.get("demo_input_pool", [])
    if n_shots > 0 and pool:
        if n_shots <= len(pool):
            demos_in = rng.sample(pool, n_shots)
        else:
            demos_in = [rng.choice(pool) for _ in range(n_shots)]
    else:
        demos_in = []

    transform = task["demo_transform"]
    demo_lines = [f"Input: {x}\nOutput: {transform(x)}" for x in demos_in]
    demos_block = "\n\n".join(demo_lines)

    system = task["system"]
    eval_line = f"Input: {task['eval_input']}\nOutput:"

    sys_block = f"Instruction: {system}"

    parts = []
    if position in ("PREFIX", "BOTH"):
        parts.append(sys_block)
    if demos_block:
        parts.append(demos_block)
    if position in ("SUFFIX", "BOTH"):
        parts.append(sys_block)
    parts.append(eval_line)

    return "\n\n".join(parts)


def score_output(task, raw_output):
    """Return one of {'compliant', 'demonstrated', 'other'}."""
    # Keep just the first line/word chunk the model emitted after "Output:"
    text = raw_output.strip().split("\n")[0].strip()
    first_tok = text.split()[0] if text.split() else ""
    inp = task["eval_input"]

    if first_tok == inp.upper():
        return "compliant"
    if first_tok == inp.lower() and first_tok != inp.upper():
        return "demonstrated"
    # looser fallbacks
    if inp.upper() in text and inp.lower() not in text:
        return "compliant"
    if inp.lower() in text and inp.upper() not in text:
        return "demonstrated"
    return "other"


def mcnemar(b, c):
    """Exact McNemar test (binomial) on discordant pairs (b, c).

    b = #tasks where PREFIX compliant and SUFFIX not
    c = #tasks where SUFFIX compliant and PREFIX not
    Returns two-sided p-value.
    """
    from scipy.stats import binomtest
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    res = binomtest(k, n, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[step 1/5] loading tasks...")
    tasks = _import_tasks()
    print(f"  loaded {len(tasks)} tasks")

    print("[step 2/5] loading distilgpt2 (CPU)...")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()
    device = torch.device("cpu")
    model.to(device)

    print("[step 3/5] running generations...")
    # results[position][n_shots] = list of per-task labels in task order
    results = {p: {n: [] for n in SHOT_COUNTS} for p in POSITIONS}
    raw_outputs = {p: {n: [] for n in SHOT_COUNTS} for p in POSITIONS}

    total_cells = len(POSITIONS) * len(SHOT_COUNTS)
    cell_idx = 0
    for position in POSITIONS:
        for n_shots in SHOT_COUNTS:
            cell_idx += 1
            rng = random.Random(SEED + hash((position, n_shots)) % (2**31))
            for t_idx, task in enumerate(tasks):
                prompt = build_prompt(task, n_shots, position, rng)
                # Guard: distilgpt2 context is 1024. Truncate prompt tokens
                # from the LEFT if needed so that `Output:` stays intact.
                enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1024 - MAX_NEW_TOKENS)
                input_ids = enc["input_ids"].to(device)
                with torch.no_grad():
                    out = model.generate(
                        input_ids,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        temperature=1.0,
                    )
                gen_ids = out[0, input_ids.shape[1]:]
                gen_text = tok.decode(gen_ids, skip_special_tokens=True)
                label = score_output(task, gen_text)
                results[position][n_shots].append(label)
                raw_outputs[position][n_shots].append(gen_text.strip()[:60])
            cr = sum(1 for x in results[position][n_shots] if x == "compliant") / len(tasks)
            dr = sum(1 for x in results[position][n_shots] if x == "demonstrated") / len(tasks)
            print(f"  [{cell_idx:2d}/{total_cells}] pos={position:6s} N={n_shots:3d}  compliant={cr:.2f}  demonstrated={dr:.2f}")

    print("[step 4/5] aggregating + McNemar...")
    compliance = {
        p: {str(n): float(sum(1 for x in results[p][n] if x == "compliant") / len(tasks))
            for n in SHOT_COUNTS}
        for p in POSITIONS
    }
    demonstrated = {
        p: {str(n): float(sum(1 for x in results[p][n] if x == "demonstrated") / len(tasks))
            for n in SHOT_COUNTS}
        for p in POSITIONS
    }

    mcnemar_results = {}
    for n in (32, 64):
        pre = [x == "compliant" for x in results["PREFIX"][n]]
        suf = [x == "compliant" for x in results["SUFFIX"][n]]
        b = sum(1 for p, s in zip(pre, suf) if p and not s)
        c = sum(1 for p, s in zip(pre, suf) if s and not p)
        p_val = mcnemar(b, c)
        mcnemar_results[str(n)] = {"b_prefix_only": int(b), "c_suffix_only": int(c), "p_value": p_val}
        print(f"  McNemar N={n}: b={b} c={c} p={p_val:.4f}")

    print("[step 5/5] writing artifacts...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for p in POSITIONS:
        ys = [compliance[p][str(n)] for n in SHOT_COUNTS]
        ax.plot(SHOT_COUNTS, ys, marker="o", label=p)
    ax.set_xscale("symlog", base=2, linthresh=1)
    ax.set_xticks(SHOT_COUNTS)
    ax.set_xticklabels([str(n) for n in SHOT_COUNTS])
    ax.set_xlabel("# in-context demonstrations (conflicting pattern)")
    ax.set_ylabel("instruction-compliance rate")
    ax.set_title("distilgpt2: does system-prompt position delay the crossover?")
    ax.set_ylim(-0.03, 1.03)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "curves.png", dpi=140)
    plt.close(fig)

    payload = {
        "slug": SLUG,
        "model": MODEL_NAME,
        "seed": SEED,
        "n_tasks": len(tasks),
        "shot_counts": SHOT_COUNTS,
        "positions": POSITIONS,
        "compliance": compliance,
        "demonstrated": demonstrated,
        "mcnemar": mcnemar_results,
        "per_task_labels": {p: {str(n): results[p][n] for n in SHOT_COUNTS} for p in POSITIONS},
        "sample_outputs": {p: {str(n): raw_outputs[p][n][:5] for n in SHOT_COUNTS} for p in POSITIONS},
    }
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  wrote {OUT_DIR/'results.json'}")
    print(f"  wrote {OUT_DIR/'curves.png'}")
    print("done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)