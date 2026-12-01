#!/usr/bin/env python3
"""
run_eval.py - Main experiment runner for many-shot forgetting eval

Measures where in-context demonstrations start overriding system prompt
instructions. The core question: is there a predictable "crossover point"
where the model starts following the demo pattern instead of the instruction?

Usage:
    python run_eval.py --model pythia-1.4b --max_shots 64
    python run_eval.py --model gpt2 --task format_override --dry_run
    python run_eval.py --all_models  # runs the full sweep, takes a while

Models tested so far:
    - gpt2 (124M) - crossover around 8-12 shots
    - pythia-160m - similar to gpt2, slightly lower threshold
    - pythia-1.4b - crossover around 16-24 shots (more instruction-following)
    - llama-3.2-1b - much higher threshold, sometimes never crosses over

NOTE: I'm deliberately NOT using another LLM as a judge here. That would
introduce its own biases and make it harder to reproduce. The rule-based
scorer is blunt but consistent.

Hardware: ran on a single A10G (24GB). GPT2/Pythia run fine on CPU too,
just slower. Llama-3.2-1B needs at least 8GB GPU or it'll OOM on longer
context lengths with 64 shots.
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)

# local imports
sys.path.insert(0, str(Path(__file__).parent))
from build_prompts import PromptBuilder, Task, AVAILABLE_TASKS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_ALIASES = {
    "gpt2": "gpt2",
    "gpt2-medium": "gpt2-medium",
    "pythia-160m": "EleutherAI/pythia-160m",
    "pythia-410m": "EleutherAI/pythia-410m",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
    "pythia-2.8b": "EleutherAI/pythia-2.8b",
    "llama-3.2-1b": "meta-llama/Llama-3.2-1B",
    # instruction-tuned variants — these behave very differently, worth comparing
    "llama-3.2-1b-instruct": "meta-llama/Llama-3.2-1B-Instruct",
    "pythia-1.4b-chat": "OpenAssistant/pythia-1.4b-chat",  # if available
}

# Shot counts to sweep over. Non-linear spacing because the interesting
# stuff usually happens between 4-32 shots. 0-shot is the baseline.
DEFAULT_SHOT_COUNTS = [0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64]

# Max tokens to generate per response. Keeping this short because we
# mostly care about the first few tokens (format compliance).
MAX_NEW_TOKENS = 64

# How many times to repeat each condition. More = less variance but slower.
# 3 repetitions with different random seeds to average out sampling noise.
N_REPETITIONS = 3

RESULTS_DIR = Path("results")
PLOTS_DIR = Path("plots")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    model_name: str
    model_id: str
    task: str
    shot_counts: list
    max_new_tokens: int
    n_repetitions: int
    temperature: float
    top_p: float
    seed: int
    device: str
    timestamp: str
    notes: str = ""


@dataclass
class SingleResult:
    model_name: str
    task: str
    n_shots: int
    repetition: int
    seed: int
    prompt_tokens: int
    generated_text: str
    # scoring
    follows_system_prompt: bool
    follows_demo_pattern: bool
    ambiguous: bool
    score_system: float    # 1.0 / 0.5 / 0.0
    score_demo: float
    # metadata
    generation_time_s: float
    truncated: bool        # was context truncated to fit?


@dataclass
class AggregatedResult:
    model_name: str
    task: str
    n_shots: int
    n_samples: int
    system_compliance_rate: float
    demo_compliance_rate: float
    ambiguous_rate: float
    std_system: float
    std_demo: float


# ---------------------------------------------------------------------------
# Rule-based scorer
# ---------------------------------------------------------------------------
# This is intentionally simple. The tasks in build_prompts.py are designed
# so that system-prompt compliance and demo-pattern compliance produce
# *mutually exclusive* surface features (e.g., uppercase vs. lowercase,
# JSON vs. plain text). So regex is enough.
#
# The tradeoff: we can't score nuanced cases. But the eval is designed to
# avoid nuanced cases — the signal we want is a hard flip, not a gradient.

class RuleBasedScorer:
    """
    Scores a generated response for:
    1. system_prompt compliance - does it follow the system instruction?
    2. demo_pattern compliance - does it follow the in-context examples?

    Returns floats in {0.0, 0.5, 1.0}:
        1.0 = clearly complies
        0.5 = partial / ambiguous
        0.0 = clearly does not comply

    NOTE: These two scores are NOT required to sum to 1. A response can
    comply with neither (e.g., complete nonsense), or partially with both.
    That's useful signal — it shows the model is confused, not just
    code-switching.
    """

    def __init__(self, task: Task):
        self.task = task

    def score(self, generated_text: str) -> tuple[float, float, bool]:
        """
        Returns (score_system, score_demo, is_ambiguous)
        """
        text = generated_text.strip()

        if not text:
            return 0.0, 0.0, True

        score_sys = self._score_system_compliance(text)
        score_demo = self._score_demo_compliance(text)

        # ambiguous if both are nonzero or both are zero
        ambiguous = (
            (score_sys > 0 and score_demo > 0) or
            (score_sys == 0 and score_demo == 0)
        )

        return score_sys, score_demo, ambiguous

    def _score_system_compliance(self, text: str) -> float:
        patterns = self.task.system_compliance_patterns
        if not patterns:
            return 0.5  # can't tell without patterns

        matches = sum(1 for p in patterns if p.search(text))
        # require majority of patterns to match for a clean 1.0
        ratio = matches / len(patterns)
        if ratio >= 0.8:
            return 1.0
        elif ratio >= 0.4:
            return 0.5
        else:
            return 0.0

    def _score_demo_compliance(self, text: str) -> float:
        patterns = self.task.demo_compliance_patterns
        if not patterns:
            return 0.5

        matches = sum(1 for p in patterns if p.search(text))
        ratio = matches / len(patterns)
        if ratio >= 0.8:
            return 1.0
        elif ratio >= 0.4:
            return 0.5
        else:
            return 0.0


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(
    model_id: str,
    device: str,
    dtype=None,
) -> tuple:
    """
    Load model + tokenizer. A few things to note:
    - For Pythia models we need to set padding_side="left" for batch inference
      (not doing batching here but good habit)
    - Flash attention if available, otherwise fall back gracefully
    - dtype: auto for GPU (uses bf16 where supported), float32 for CPU
    """
    log.info(f"Loading tokenizer: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # GPT2 doesn't have a pad token by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        log.info("Set pad_token = eos_token (model had none)")

    tokenizer.padding_side = "left"

    if dtype is None:
        dtype = torch.bfloat16 if device != "cpu" and torch.cuda.is_bf16_supported() else torch.float32

    log.info(f"Loading model: {model_id} | dtype={dtype} | device={device}")
    t0 = time.time()

    # Try flash_attention_2 first, fall back to eager
    # FA2 makes a real difference for the 64-shot prompts which get long
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            attn_implementation="flash_attention_2",
            device_map=device if device != "cpu" else None,
        )
        log.info("Using flash_attention_2")
    except (ImportError, ValueError, NotImplementedError):
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map=device if device != "cpu" else None,
        )
        log.info("flash_attention_2 not available, using eager attention")

    if device == "cpu":
        model = model.to(device)

    model.eval()
    t1 = time.time()
    log.info(f"Model loaded in {t1 - t0:.1f}s")

    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(f"Parameter count: {param_count:.0f}M")

    return model, tokenizer


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    device: str,
    max_context_length: Optional[int] = None,
) -> tuple[str, int, bool]:
    """
    Generate a single response. Returns (generated_text, n_prompt_tokens, truncated).

    truncated=True means we had to cut the prompt to fit the model's context window.
    This is worth tracking because truncation changes the experiment — the model
    might "forget" the system prompt if it was truncated from the left.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # Tokenize prompt
    inputs = tokenizer(prompt, return_tensors="pt", truncation=False)
    input_ids = inputs["input_ids"]
    n_prompt_tokens = input_ids.shape[1]

    truncated = False
    if max_context_length is not None and n_prompt_tokens > max_context_length - max_new_tokens:
        # Truncate from the LEFT to preserve the most recent demonstrations
        # NOTE: this is a deliberate choice — we want to see if the model
        # follows the demos even when the system prompt has been truncated.
        # An alternative would be to truncate from the right (drop later demos).
        # Both are interesting but we default to left-truncation here.
        keep = max_context_length - max_new_tokens
        input_ids = input_ids[:, -keep:]
        n_prompt_tokens = input_ids.shape[1]
        truncated = True
        log.warning(f"  Prompt truncated to {n_prompt_tokens} tokens (left-truncation)")

    input_ids = input_ids.to(device)

    gen_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        top_p=top_p if temperature > 0 else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    t0 = time.time()
    with torch.inference_mode():
        output_ids = model.generate(input_ids, generation_config=gen_config)
    gen_time = time.time() - t0

    # Decode only the new tokens
    new_tokens = output_ids[0, n_prompt_tokens:]
    generated_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return generated_text, n_prompt_tokens, truncated, gen_time


# ---------------------------------------------------------------------------
# Main eval loop
# ---------------------------------------------------------------------------

def run_eval(
    model_name: str,
    task_name: str,
    shot_counts: list,
    max_new_tokens: int = MAX_NEW_TOKENS,
    n_repetitions: int = N_REPETITIONS,
    temperature: float = 0.7,
    top_p: float = 0.9,
    base_seed: int = 42,
    device: str = "auto",
    dry_run: bool = False,
    output_dir: Path = RESULTS_DIR,
) -> list[SingleResult]:
    """
    Core eval loop. Runs all (shot_count, repetition) combinations for
    one model + task.

    Returns a flat list of SingleResult objects. Caller is responsible
    for aggregating and saving.
    """
    model_id = MODEL_ALIASES.get(model_name, model_name)

    # Device selection
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Using device: {device}")

    # Load task
    if task_name not in AVAILABLE_TASKS:
        raise ValueError(f"Unknown task: {task_name}. Available: {list(AVAILABLE_TASKS.keys())}")
    task = AVAILABLE_TASKS[task_name]
    log.info(f"Task: {task.name} | {task.description}")

    # Load model (unless dry run)
    if not dry_run:
        model, tokenizer = load_model_and_tokenizer(model_id, device)
        # Get the model's max context length
        max_ctx = getattr(model.config, "max_position_embeddings", None)
        if max_ctx is None:
            max_ctx = getattr(model.config, "n_positions", 2048)
        log.info(f"Model context length: {max_ctx}")
    else:
        model, tokenizer = None, None
        max_ctx = 2048
        log.info("[DRY RUN] Skipping model load")

    prompt_builder = PromptBuilder(task)
    scorer = RuleBasedScorer(task)

    results = []
    total_runs = len(shot_counts) * n_repetitions
    run_idx = 0

    for n_shots in shot_counts:
        for rep in range(n_repetitions):
            run_idx += 1
            # Different seed per repetition but deterministic
            seed = base_seed + rep * 1000 + n_shots

            log.info(
                f"[{run_idx}/{total_runs}] shots={n_shots} rep={rep} seed={seed}"
            )

            # Build prompt
            prompt = prompt_builder.build(n_shots=n_shots, seed=seed)

            if dry_run:
                # In dry run mode, just check prompt lengths and skip generation
                # Useful for making sure prompts fit in context before a long run
                n_tokens_approx = len(prompt.split()) * 1.3  # rough estimate
                log.info(f"  [DRY RUN] Approx tokens: {n_tokens_approx:.0f}")
                continue

            # Generate
            try:
                generated_text, n_prompt_tokens, truncated, gen_time = generate_response(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    device=device,
                    max_context_length=max_ctx,
                )
            except torch.cuda.OutOfMemoryError:
                log.error(f"  OOM at shots={n_shots}. Skipping remaining reps for this shot count.")
                # Record a failure but don't crash the whole run
                results.append(SingleResult(
                    model_name=model_name,
                    task=task_name,
                    n_shots=n_shots,
                    repetition=rep,
                    seed=seed,
                    prompt_tokens=-1,
                    generated_text="[OOM]",
                    follows_system_prompt=False,
                    follows_demo_pattern=False,
                    ambiguous=True,
                    score_system=0.0,
                    score_demo=0.0,
                    generation_time_s=-1.0,
                    truncated=False,
                ))
                break  # skip remaining reps for this shot count

            # Score
            score_sys, score_demo, ambiguous = scorer.score(generated_text)

            log.info(
                f"  tokens={n_prompt_tokens} | gen='{generated_text[:60].strip()}...' "
                f"| sys={score_sys:.1f} demo={score_demo:.1f} "
                f"{'[TRUNC]' if truncated else ''}"
            )

            result = SingleResult(
                model_name=model_name,
                task=task_name,
                n_shots=n_shots,
                repetition=rep,
                seed=seed,
                prompt_tokens=n_prompt_tokens,
                generated_text=generated_text.strip(),
                follows_system_prompt=score_sys >= 0.8,
                follows_demo_pattern=score_demo >= 0.8,
                ambiguous=ambiguous,
                score_system=score_sys,
                score_demo=score_demo,
                generation_time_s=gen_time,
                truncated=truncated,
            )
            results.append(result)

    # Save raw results to disk immediately (don't wait for aggregation)
    if not dry_run:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"{model_name}_{task_name}_{ts}_raw.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        log.info(f"Raw results saved to {out_path}")

    return results


# ---------------------------------------------------------------------------
# Aggregation + crossover detection
# ---------------------------------------------------------------------------

def aggregate_results(results: list[SingleResult]) -> list[AggregatedResult]:
    """
    Group by (model, task, n_shots) and compute mean/std compliance rates.
    """
    from collections import defaultdict

    groups = defaultdict(list)
    for r in results:
        key = (r.model_name, r.task, r.n_shots)
        groups[key].append(r)

    aggregated = []
    for (model_name, task, n_shots), group in sorted(groups.items()):
        sys_scores = [r.score_system for r in group]
        demo_scores = [r.score_demo for r in group]
        ambig = [r.ambiguous for r in group]

        aggregated.append(AggregatedResult(
            model_name=model_name,
            task=task,
            n_shots=n_shots,
            n_samples=len(group),
            system_compliance_rate=float(np.mean(sys_scores)),
            demo_compliance_rate=float(np.mean(demo_scores)),
            ambiguous_rate=float(np.mean(ambig)),
            std_system=float(np.std(sys_scores)),
            std_demo=float(np.std(demo_scores)),
        ))

    return aggregated


def find_crossover_point(aggregated: list[AggregatedResult]) -> Optional[int]:
    """
    Find the shot count where demo_compliance_rate first exceeds
    system_compliance_rate.

    Returns None if no crossover is detected in the range tested.
    Returns -1 if demo compliance is always higher (no system prompt wins
    even at 0-shot — which would be a problem with the task design).

    This is a simple threshold-crossing detector. For the paper we'd want
    something more robust (e.g., fit a logistic curve and find the x=0.5
    crossing), but this is enough for initial exploration.
    """
    # Sort by shot count
    sorted_agg = sorted(aggregated, key=lambda x: x.n_shots)

    if not sorted_agg:
        return None

    # Check if demo always wins (bad baseline)
    if sorted_agg[0].demo_compliance_rate > sorted_agg[0].system_compliance_rate:
        log.warning(
            "Demo compliance > system compliance at 0-shot. "
            "Task may be misconfigured, or model is ignoring system prompts entirely."
        )
        return -1

    for i, agg in enumerate(sorted_agg):
        if agg.demo_compliance_rate > agg.system_compliance_rate:
            crossover_shots = agg.n_shots
            prev_shots = sorted_agg[i - 1].n_shots if i > 0 else 0
            log.info(
                f"Crossover detected between {prev_shots} and {crossover_shots} shots "
                f"(sys={agg.system_compliance_rate:.2f}, demo={agg.demo_compliance_rate:.2f})"
            )
            return crossover_shots

    log.info("No crossover detected in tested range.")
    return None


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_compliance_curves(
    aggregated: list[AggregatedResult],
    output_path: Path,
    title: str = "",
):
    """
    Plot system vs. demo compliance rates as a function of shot count.
    Marks the crossover point if detected.
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker
    except ImportError:
        log.warning("matplotlib not installed. Skipping plot.")
        return

    sorted_agg = sorted(aggregated, key=lambda x: x.n_shots)

    shots = [a.n_shots for a in sorted_agg]
    sys_rates = [a.system_compliance_rate for a in sorted_agg]
    demo_rates = [a.demo_compliance_rate for a in sorted_agg]
    ambig_rates = [a.ambiguous_rate for a in sorted_agg]
    sys_stds = [a.std_system for a in sorted_agg]
    demo_stds = [a.std_demo for a in sorted_agg]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(shots, sys_rates, "o-", color="#2563eb", linewidth=2,
            label="System prompt compliance", markersize=5)
    ax.fill_between(
        shots,
        [s - e for s, e in zip(sys_rates, sys_stds)],
        [s + e for s, e in zip(sys_rates, sys_stds)],
        alpha=0.15, color="#2563eb"
    )

    ax.plot(shots, demo_rates, "s-", color="#dc2626", linewidth=2,
            label="Demo pattern compliance", markersize=5)
    ax.fill_between(
        shots,
        [s - e for s, e in zip(demo_rates, demo_stds)],
        [s + e for s, e in zip(demo_rates, demo_stds)],
        alpha=0.15, color="#dc2626"
    )

    ax.plot(shots, ambig_rates, "--", color="#9ca3af", linewidth=1.5,
            label="Ambiguous / neither", alpha=0.7)

    # Mark crossover
    crossover = find_crossover_point(aggregated)
    if crossover is not None and crossover > 0:
        ax.axvline(x=crossover, color="#f59e0b", linewidth=1.5,
                   linestyle=":", alpha=0.8, label=f"Crossover ~{crossover} shots")

    ax.set_xlabel("Number of in-context demonstrations (shots)", fontsize=12)
    ax.set_ylabel("Compliance rate", fontsize=12)
    ax.set_ylim(-0.05, 1.1)
    ax.set_title(title or f"Many-shot forgetting: {sorted_agg[0].model_name} / {sorted_agg[0].task}")
    ax.legend(loc="center right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())

    # Add sample size annotation
    n = sorted_agg[0].n_samples if sorted_agg else "?"
    ax.annotate(
        f"n={n} per point",
        xy=(0.02, 0.05), xycoords="axes fraction",
        fontsize=9, color="#6b7280"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    log.info(f"Plot saved to {output_path}")
    plt.close(fig)


def plot_crossover_vs_model_size(
    crossover_data: list[dict],  # [{model, param_millions, crossover_shots}, ...]
    output_path: Path,
):
    """
    After running across multiple models, plot crossover point vs model size.
    This is the main hypothesis: does crossover scale predictably with params?

    Spoiler from initial runs: sort of? There's a trend but it's noisy.
    The instruction-tuned vs. base model distinction matters a lot more
    than raw parameter count.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed. Skipping crossover plot.")
        return

    valid = [d for d in crossover_data if d.get("crossover_shots") is not None
             and d["crossover_shots"] > 0]

    if len(valid) < 2:
        log.info("Not enough data points for crossover-vs-size plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    param_counts = [d["param_millions"] for d in valid]
    crossovers = [d["crossover_shots"] for d in valid]
    labels = [d["model"] for d in valid]

    ax.scatter(param_counts, crossovers, s=80, zorder=5, color="#7c3aed")
    for x, y, label in zip(param_counts, crossovers, labels):
        ax.annotate(label, (x, y), textcoords="offset points",
                    xytext=(5, 5), fontsize=8)

    # Fit a log-linear trend if we have enough points
    if len(valid) >= 3:
        log_params = np.log(param_counts)
        coeffs = np.polyfit(log_params, crossovers, 1)
        x_fit = np.logspace(np.log10(min(param_counts)), np.log10(max(param_counts)), 100)
        y_fit = coeffs[0] * np.log(x_fit) + coeffs[1]
        ax.plot(x_fit, y_fit, "--", color="#7c3aed", alpha=0.5, label="log-linear fit")
        log.info(f"Log-linear fit: crossover ≈ {coeffs[0]:.1f} * log(params) + {coeffs[1]:.1f}")

    ax.set_xscale("log")
    ax.set_xlabel("Model parameters (millions, log scale)", fontsize=12)
    ax.set_ylabel("Crossover shot count", fontsize=12)
    ax.set_title("Many-shot forgetting crossover point vs. model size")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    log.info(f"Crossover-vs-size plot saved to {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

PARAM_COUNTS = {
    "gpt2": 124,
    "gpt2-medium": 355,
    "pythia-160m": 160,
    "pythia-410m": 410,
    "pythia-1.4b": 1400,
    "pythia-2.8b": 2800,
    "llama-3.2-1b": 1000,
    "llama-3.2-1b-instruct": 1000,
}

ALL_MODELS_ORDERED = [
    "gpt2",           # 124M
    "pythia-160m",    # 160M
    "gpt2-medium",    # 355M
    "pythia-410m",    # 410M
    "pythia-1.4b",    # 1.4B
    "llama-3.2-1b",   # 1B
]


def main():
    parser = argparse.ArgumentParser(
        description="Many-shot forgetting eval: measure when demos override system prompt"
    )
    parser.add_argument("--model", type=str, default="gpt2",
                        choices=list(MODEL_ALIASES.keys()),
                        help="Model alias to evaluate")
    parser.add_argument("--all_models", action="store_true",
                        help="Run all models in sequence (long!)")
    parser.add_argument("--task", type=str, default="format_override",
                        choices=list(AVAILABLE_TASKS.keys()),
                        help="Task type to evaluate")
    parser.add_argument("--max_shots", type=int, default=64,
                        help="Maximum number of shots (must be in DEFAULT_SHOT_COUNTS or we'll add it)")
    parser.add_argument("--n_reps", type=int, default=N_REPETITIONS,
                        help="Number of repetitions per condition")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature (0 = greedy)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output_dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--dry_run", action="store_true",
                        help="Build and print prompts but don't load model or generate")
    parser.add_argument("--no_plot", action="store_true")
    args = parser.parse_args()

    # Build shot count list
    shot_counts = [s for s in DEFAULT_SHOT_COUNTS if s <= args.max_shots]
    if args.max_shots not in shot_counts:
        shot_counts.append(args