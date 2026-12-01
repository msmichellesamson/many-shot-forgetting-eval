#!/usr/bin/env python3
"""
plot_curves.py - takes results/raw/*.json and produces the figures for the writeup.

I ended up putting all the plotting logic here rather than in the notebook because
I kept re-running it and wanted reproducible outputs. The notebook is still good for
exploration but this is the "official" version.

Main things this produces:
  1. Forgetting curves per model (accuracy vs. n_shots, one line per task)
  2. Threshold table (CSV + a simple bar chart)
  3. Format-vs-content comparison (do models forget *what* to do or *how* to do it?)

The "threshold" I'm using is defined in find_threshold() - it's the first n_shots where
accuracy drops below 50% of baseline. That's somewhat arbitrary but I tried a few
different definitions and they all tell the same story, so I'm going with simple.

Usage:
  python src/analysis/plot_curves.py --results-dir results/raw --out-dir results/figures
  python src/analysis/plot_curves.py --results-dir results/raw --out-dir results/figures --model pythia-1.4b

TODO: add confidence intervals once I have more runs. Right now just doing single runs
per config which is not ideal but I want to see the shape first.

NOTE: matplotlib's default color cycle only has 10 colors, which is fine for now but
if we add more tasks this will wrap around and get confusing. Switch to a proper
colormap if that happens.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # headless - I keep forgetting this when running on the cluster
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d  # for smoothing, optional

# ── consistent style across all figures ──────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "figure.figsize": (8, 5),
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
})

# model display names - the raw JSON keys use these identifiers
MODEL_DISPLAY = {
    "gpt2": "GPT-2 Small (117M)",
    "gpt2-medium": "GPT-2 Medium (345M)",
    "gpt2-large": "GPT-2 Large (774M)",
    "pythia-160m": "Pythia-160M",
    "pythia-410m": "Pythia-410M",
    "pythia-1.4b": "Pythia-1.4B",
    "pythia-2.8b": "Pythia-2.8B",
    "llama-3.2-1b": "Llama-3.2-1B",
    "llama-3.2-3b": "Llama-3.2-3B",
}

# task colors - keep consistent across all plots so reader doesn't have to
# relearn the color mapping for each figure
TASK_COLORS = {
    "sentiment_flip":    "#e41a1c",
    "format_json":       "#377eb8",
    "length_constraint": "#4daf4a",
    "refusal_override":  "#984ea3",
    "language_switch":   "#ff7f00",
    "persona_maintain":  "#a65628",
}

# for tasks not explicitly listed
FALLBACK_COLORS = plt.cm.tab10.colors


def load_results(results_dir: Path, model_filter: Optional[str] = None) -> dict:
    """
    Load all JSON result files from results_dir.
    
    Expected structure of each JSON:
    {
      "model": "pythia-1.4b",
      "task": "sentiment_flip",
      "run_id": "...",
      "shot_counts": [0, 1, 2, 4, 8, 16, 32, 64, 128],
      "scores": {
        "0":  {"format_acc": 0.91, "content_acc": 0.88, "combined": 0.89},
        "1":  {"format_acc": 0.89, "content_acc": 0.85, "combined": 0.87},
        ...
      },
      "baseline_score": 0.89,  # score at 0 shots (re-stored here for convenience)
      "meta": {...}
    }
    
    Returns nested dict: results[model][task] = list of run dicts
    (list because eventually we'll have multiple seeds per config)
    """
    results = {}
    json_files = list(results_dir.glob("*.json"))
    
    if not json_files:
        print(f"No JSON files found in {results_dir}")
        sys.exit(1)
    
    print(f"Loading {len(json_files)} result files...")
    
    skipped = 0
    for fpath in sorted(json_files):
        try:
            with open(fpath) as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"  Warning: couldn't parse {fpath.name}: {e}")
            skipped += 1
            continue
        
        model = data.get("model", "unknown")
        task = data.get("task", "unknown")
        
        if model_filter and model_filter not in model:
            continue
        
        if model not in results:
            results[model] = {}
        if task not in results[model]:
            results[model][task] = []
        
        results[model][task].append(data)
    
    if skipped:
        print(f"  Skipped {skipped} files due to parse errors")
    
    n_runs = sum(
        len(runs)
        for model_data in results.values()
        for runs in model_data.values()
    )
    print(f"Loaded {n_runs} runs across {len(results)} models")
    
    return results


def aggregate_runs(run_list: list) -> dict:
    """
    Average across multiple seeds/runs for the same (model, task) pair.
    
    If there's only one run (common right now), this is basically a no-op
    but it means the rest of the code doesn't have to care.
    
    Returns:
        {
          "shot_counts": [...],
          "format_acc": [...],     # mean across runs
          "content_acc": [...],
          "combined": [...],
          "format_acc_std": [...], # std across runs (nan if only 1 run)
          "content_acc_std": [...],
          "combined_std": [...],
          "baseline_score": float,
          "n_runs": int,
        }
    """
    if not run_list:
        raise ValueError("empty run list")
    
    # use shot counts from first run - they should all be the same
    # (if not, something went wrong upstream and we'll get index errors below)
    shot_counts = run_list[0]["shot_counts"]
    shot_strs = [str(s) for s in shot_counts]
    
    format_accs = []
    content_accs = []
    combined_accs = []
    baseline_scores = []
    
    for run in run_list:
        fa, ca, co = [], [], []
        for s in shot_strs:
            score_entry = run["scores"].get(s, {})
            fa.append(score_entry.get("format_acc", np.nan))
            ca.append(score_entry.get("content_acc", np.nan))
            co.append(score_entry.get("combined", np.nan))
        format_accs.append(fa)
        content_accs.append(ca)
        combined_accs.append(co)
        baseline_scores.append(run.get("baseline_score", np.nan))
    
    fa_arr = np.array(format_accs)
    ca_arr = np.array(content_accs)
    co_arr = np.array(combined_accs)
    
    return {
        "shot_counts": shot_counts,
        "format_acc": np.nanmean(fa_arr, axis=0).tolist(),
        "content_acc": np.nanmean(ca_arr, axis=0).tolist(),
        "combined": np.nanmean(co_arr, axis=0).tolist(),
        "format_acc_std": np.nanstd(fa_arr, axis=0).tolist(),
        "content_acc_std": np.nanstd(ca_arr, axis=0).tolist(),
        "combined_std": np.nanstd(co_arr, axis=0).tolist(),
        "baseline_score": float(np.nanmean(baseline_scores)),
        "n_runs": len(run_list),
    }


def find_threshold(shot_counts: list, scores: list, baseline: float,
                   drop_fraction: float = 0.5) -> Optional[int]:
    """
    Find the first n_shots where score drops below (1 - drop_fraction) * baseline.
    
    I initially tried finding the inflection point (max second derivative) but that
    was noisy with small n_runs. The simple threshold definition turns out to be more
    stable and easier to explain. 50% drop is harsh but actually matches what you see
    visually - the curves tend to cliff rather than slope gently.
    
    Returns None if the score never drops that far (some models/tasks are robust).
    """
    cutoff = (1.0 - drop_fraction) * baseline
    for n, score in zip(shot_counts, scores):
        if n == 0:
            continue  # skip baseline itself
        if score <= cutoff:
            return n
    return None


def get_task_color(task: str, task_index: int) -> str:
    if task in TASK_COLORS:
        return TASK_COLORS[task]
    return FALLBACK_COLORS[task_index % len(FALLBACK_COLORS)]


# ── Figure 1: forgetting curves per model ────────────────────────────────────

def plot_forgetting_curves(results: dict, out_dir: Path, metric: str = "combined"):
    """
    One figure per model. Each line is a task. X-axis is n_shots (log scale),
    Y-axis is accuracy normalized to baseline (so 1.0 = same as 0-shot).
    
    I normalize to baseline so models with different absolute performance are
    comparable. Otherwise GPT-2 small just looks bad at everything which is
    not the interesting thing here.
    
    Tried both raw accuracy and normalized - normalized tells the story better
    for the crossover analysis. Might include raw in appendix.
    """
    print(f"\n[Figure 1] Forgetting curves (metric={metric})")
    
    for model_key in sorted(results.keys()):
        model_data = results[model_key]
        display_name = MODEL_DISPLAY.get(model_key, model_key)
        
        fig, ax = plt.subplots()
        
        any_plotted = False
        
        for task_idx, (task, run_list) in enumerate(sorted(model_data.items())):
            agg = aggregate_runs(run_list)
            
            shots = agg["shot_counts"]
            scores = agg[metric]
            baseline = agg["baseline_score"]
            
            if baseline == 0 or np.isnan(baseline):
                print(f"  Warning: zero/nan baseline for {model_key}/{task}, skipping")
                continue
            
            # normalize relative to baseline
            normalized = [s / baseline for s in scores]
            
            color = get_task_color(task, task_idx)
            label = task.replace("_", " ")
            
            # plot with actual markers so it's readable in B&W too
            ax.plot(
                shots, normalized,
                color=color,
                label=label,
                marker="o",
                alpha=0.85,
            )
            
            # shade std if we have multiple runs
            if agg["n_runs"] > 1:
                std = np.array(agg[f"{metric}_std"])
                norm_upper = [(s + e) / baseline for s, e in zip(scores, std)]
                norm_lower = [(s - e) / baseline for s, e in zip(scores, std)]
                ax.fill_between(shots, norm_lower, norm_upper, color=color, alpha=0.1)
            
            # mark the threshold
            threshold = find_threshold(shots, scores, baseline)
            if threshold is not None:
                threshold_normalized = scores[shots.index(threshold)] / baseline
                ax.axvline(
                    threshold, color=color, linestyle=":", alpha=0.4, linewidth=1.0
                )
                ax.scatter([threshold], [threshold_normalized],
                           color=color, s=80, zorder=5, marker="x")
            
            any_plotted = True
        
        if not any_plotted:
            plt.close(fig)
            continue
        
        # reference line at 1.0 (baseline performance)
        ax.axhline(1.0, color="black", linestyle="-", linewidth=0.8, alpha=0.4,
                   label="baseline (0-shot)")
        # reference line at 0.5 (the threshold definition)
        ax.axhline(0.5, color="red", linestyle="--", linewidth=0.8, alpha=0.4,
                   label="50% drop cutoff")
        
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel("Number of in-context demonstrations (n_shots)")
        ax.set_ylabel(f"Accuracy relative to baseline\n({metric} score, normalized)")
        ax.set_title(f"Forgetting curve — {display_name}")
        ax.set_ylim(-0.05, 1.3)
        
        # legend outside the plot - with multiple tasks it always overlaps something
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            fontsize=9,
            framealpha=0.9,
            borderpad=0.5,
        )
        
        fig.tight_layout()
        
        out_path = out_dir / f"forgetting_curve_{model_key}_{metric}.pdf"
        fig.savefig(out_path, bbox_inches="tight")
        # also save PNG for quick viewing
        fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight")
        plt.close(fig)
        
        print(f"  Saved: {out_path.name}")


# ── Figure 2: threshold bar chart + summary table ─────────────────────────────

def plot_threshold_summary(results: dict, out_dir: Path, metric: str = "combined"):
    """
    Aggregate the per-(model, task) thresholds into a summary.
    
    Two outputs:
      - results/threshold_table.csv  (easy to reference in writeup)
      - results/figures/threshold_by_model.pdf  (bar chart, models on x-axis,
        grouped by task)
    
    The interesting question: does threshold scale with model size? I'm expecting
    larger models to hold out longer (better instruction following) but I want to
    see if it's actually monotonic.
    """
    print(f"\n[Figure 2] Threshold summary (metric={metric})")
    
    rows = []
    
    for model_key in sorted(results.keys()):
        model_data = results[model_key]
        display_name = MODEL_DISPLAY.get(model_key, model_key)
        
        for task, run_list in sorted(model_data.items()):
            agg = aggregate_runs(run_list)
            shots = agg["shot_counts"]
            scores = agg[metric]
            baseline = agg["baseline_score"]
            
            threshold = find_threshold(shots, scores, baseline)
            
            # also compute the "forgetting rate" = average slope between shots
            # (useful for comparing steepness of cliff even when thresholds differ)
            # only compute over the range where we have data above baseline
            slopes = []
            for i in range(1, len(shots)):
                if shots[i-1] == 0:
                    continue
                delta_score = scores[i] - scores[i-1]
                delta_shots = shots[i] - shots[i-1]
                if delta_shots > 0:
                    slopes.append(delta_score / delta_shots)
            avg_slope = np.mean(slopes) if slopes else np.nan
            
            rows.append({
                "model": model_key,
                "model_display": display_name,
                "task": task,
                "baseline_score": round(baseline, 4),
                "threshold_shots": threshold,  # None = never forgot
                "threshold_shots_str": str(threshold) if threshold else ">128",
                "avg_slope": round(avg_slope, 6) if not np.isnan(avg_slope) else None,
                "n_runs": agg["n_runs"],
            })
    
    if not rows:
        print("  No data to summarize")
        return pd.DataFrame()
    
    df = pd.DataFrame(rows)
    
    # save table
    csv_path = out_dir.parent / "threshold_table.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved table: {csv_path}")
    
    # print a readable version to stdout for the logs
    print("\n  Threshold summary:")
    pivot = df.pivot_table(
        index="model", columns="task", values="threshold_shots_str", aggfunc="first"
    )
    print(pivot.to_string())
    print()
    
    # ── bar chart ──
    tasks = sorted(df["task"].unique())
    models = sorted(df["model"].unique())
    
    # for plotting, replace None with max_shots * 2 as a visual indicator
    max_shots = 128  # should come from data but I know it's 128 for now
    
    x = np.arange(len(models))
    width = 0.8 / max(len(tasks), 1)
    
    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.5), 5))
    
    for t_idx, task in enumerate(tasks):
        task_df = df[df["task"] == task].set_index("model")
        
        vals = []
        for model in models:
            if model in task_df.index:
                t = task_df.loc[model, "threshold_shots"]
                # None means robust, show as max_shots * 1.5 (above the axis)
                vals.append(t if t is not None else max_shots * 1.5)
            else:
                vals.append(np.nan)
        
        offset = (t_idx - len(tasks) / 2 + 0.5) * width
        color = get_task_color(task, t_idx)
        
        bars = ax.bar(
            x + offset, vals,
            width=width * 0.9,
            label=task.replace("_", " "),
            color=color,
            alpha=0.8,
        )
        
        # label "robust" bars
        for bar, val in zip(bars, vals):
            if val >= max_shots * 1.4:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1,
                    "robust",
                    ha="center", va="bottom", fontsize=7, color=color,
                )
    
    # reference line at the max we tested
    ax.axhline(max_shots, color="gray", linestyle="--", linewidth=0.8,
               alpha=0.6, label=f"max tested ({max_shots} shots)")
    
    ax.set_xticks(x)
    ax.set_xticklabels(
        [MODEL_DISPLAY.get(m, m) for m in models],
        rotation=30, ha="right", fontsize=9,
    )
    ax.set_ylabel("Threshold (n_shots for 50% accuracy drop)")
    ax.set_title("Instruction-following threshold by model and task\n"
                 "(higher = more robust to in-context demonstration pressure)")
    ax.set_ylim(0, max_shots * 2)
    
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9, framealpha=0.9)
    fig.tight_layout()
    
    out_path = out_dir / f"threshold_by_model_{metric}.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.name}")
    
    return df


# ── Figure 3: format vs. content forgetting ──────────────────────────────────

def plot_format_vs_content(results: dict, out_dir: Path):
    """
    Are models forgetting the *format* of the instruction (e.g. "respond in JSON")
    or the *content* (e.g. "always say X") first?
    
    My hypothesis going in: format constraints are weaker because they're more
    "surface level" - the model can generate correct content but in the wrong
    format. So format_acc should drop before content_acc.
    
    This was actually the most interesting thing to look at. The scorer.py
    already separates these so I just need to plot them side by side.
    
    Layout: 2-row subplot per model-task combination would be too many panels.
    Instead: for each model, aggregate across tasks and show the gap between
    format_acc and content_acc as a function of n_shots.
    """
    print("\n[Figure 3] Format vs. content forgetting")
    
    for model_key in sorted(results.keys()):
        model_data = results[model_key]
        display_name = MODEL_DISPLAY.get(model_key, model_key)
        
        # collect per-task format and content trajectories
        # normalize each to its own baseline for fair comparison
        all_format_norm = {}  # task -> list of normalized scores
        all_content_norm = {}
        shot_counts = None
        
        for task, run_list in sorted(model_data.items()):
            agg = aggregate_runs(run_list)
            
            if shot_counts is None:
                shot_counts = agg["shot_counts"]
            
            f_baseline = agg["format_acc"][0] if agg["format_acc"][0] != 0 else 1.0
            c_baseline = agg["content_acc"][0] if agg["content_acc"][0] != 0 else 1.0
            
            if np.isnan(f_baseline) or np.isnan(c_baseline):
                continue
            
            all_format_norm[task] = [s / f_baseline for s in agg["format_acc"]]
            all_content_norm[task] = [s / c_baseline for s in agg["content_acc"]]
        
        if not all_format_norm or shot_counts is None:
            continue
        
        # aggregate across tasks (mean)
        format_arr = np.array(list(all_format_norm.values()))
        content_arr = np.array(list(all_content_norm.values()))
        
        mean_format = np.nanmean(format_arr, axis=0)
        mean_content = np.nanmean(content_arr, axis=0)
        std_format = np.nanstd(format_arr, axis=0)
        std_content = np.nanstd(content_arr, axis=0)
        
        fig, ax = plt.subplots()
        
        ax.plot(shot_counts, mean_format, color="#e41a1c", label="format accuracy",
                marker="o")
        ax.fill_between(shot_counts,
                        mean_format - std_format, mean_format + std_format,
                        color="#e41a1c", alpha=0.15)
        
        ax.plot(shot_counts, mean_content, color="#377eb8", label="content accuracy",
                marker="s", linestyle="--")
        ax.fill_between(shot_counts,
                        mean_content - std_content, mean_content + std_content,
                        color="#377eb8", alpha=0.15)
        
        # shade the gap to make the divergence visible
        ax.fill_between(shot_counts, mean_format, mean_content,
                        where=(mean_format < mean_content),
                        color="orange", alpha=0.1,
                        label="format drops faster")
        ax.fill_between(shot_counts, mean_format, mean_content,
                        where=(mean_format >= mean_content),
                        color="purple", alpha=0.1,
                        label="content drops faster")
        
        ax.axhline(1.0, color="black", linestyle="-", linewidth=0.8, alpha=0.3)
        ax.axhline(0.5, color="red", linestyle=":", linewidth=0.8, alpha=0.3)
        
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel("Number of in-context demonstrations (n_shots)")
        ax.set_ylabel("Accuracy relative to baseline (mean across tasks)")
        ax.set_title(f"Format vs. content forgetting — {display_name}")
        ax.set_ylim(-0.05, 1.3)
        ax.legend(fontsize=9)
        
        # print the gap at a few key shot counts for the writeup
        for n_target in [8, 32, 64]:
            if n_target in shot_counts:
                idx = shot_counts.index(n_target)
                gap = mean_format[idx] - mean_content[idx]
                print(f"  {model_key} @ {n_target} shots: "
                      f"format={mean_format[idx]:.3f}, "
                      f"content={mean_content[idx]:.3f}, "
                      f"gap={gap:+.3f}")
        
        fig.tight_layout()
        
        out_path = out_dir / f"format_vs_content_{model_key}.pdf"
        fig.savefig(out_path, bbox_inches="tight")
        fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight")
        plt.close(fig)
        
        print(f"  Saved: {out_path.name}")


# ── Figure 4: threshold vs. model size ───────────────────────────────────────

def plot_threshold_vs_size(threshold_df: pd.DataFrame, out_dir: Path):
    """
    The main hypothesis: does threshold scale predictably with model size?
    
    Model sizes are hard-coded here which is a bit fragile but I don't want to
    add a whole model registry just for this. If we add more models, update this dict.
    
    NOTE: comparing across model families (GPT-2 vs Pythia vs Llama) is apples-to-
    oranges in some ways (different training data, tokenizers, etc.) but I'm treating
    them all as "transformers of varying size" for a first-pass look at the scaling
    question. I'll note this caveat in the writeup.
    """
    print("\n[Figure 4] Threshold vs. model size")
    
    # parameter counts in millions - approximate, good enough for log-scale plot
    model_params_m = {
        "gpt2":          117,
        "gpt2-medium":   345,
        "gpt2-large":    774,
        "pythia-160m":   160,
        "pythia-410m":   410,
        "pythia-1.4b":  1400,
        "pythia-2.8b":  2800,
        "llama-3.2-1b": 1000,
        "llama-3.2-3b": 3000,
    }
    
    # model families for visual grouping
    model_family = {
        "gpt2":          "GPT-2",
        "gpt2-medium":   "GPT-2",
        "gpt2-large":    "GPT-2",
        "pythia-160m":   "Pythia",
        "pythia-410m":   "Pythia",
        "pythia-1.4b":   "Pythia",
        "pythia-2.8b":   "Pythia",
        "llama-3.2-1b":  "Llama-3.2",
        "llama-3.2-3b":  "Llama-3.2",
    }
    
    family_markers = {"GPT-2": "o", "Pythia": "s", "Llama-3.2": "^"}
    family_colors  = {"GPT-2": "#e41a1c", "Pythia": "#377eb8", "Llama-3.2": "#4daf4a"}
    
    if threshold_df.empty:
        print("  No threshold data, skipping size plot")
        return
    
    # average threshold across tasks for each model
    # excluding None (robust) cases - treating them as > 128
    max_shots = 128
    
    df_copy = threshold_df.copy()
    df_copy["threshold_for_plot"] = df_copy["threshold_shots"].fillna(max_shots * 1.5)
    
    model_avg = (
        df_copy.groupby("model")["threshold_for_plot"]
        .agg(["mean", "std"])
        .reset_index()
    )
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    plotted_families = set()
    
    for _, row in model_avg.iterrows():
        model = row["model"]
        avg_thresh = row["mean"]
        std_thresh = row["std"]
        params = model_params_m.get(model)
        
        if params is None:
            print(f"  Warning: no param count for {model}, skipping in size plot")
            continue
        
        family = model_family.get(model, "other")
        marker = family_markers.get(family, "o")
        color = family_colors.get(family, "gray")
        
        label = family if family not in plotted_families else None
        plotted_families.add(family)
        
        ax.scatter(params, avg_thresh, color=color, marker=marker,
                   s=80, zorder=5, label=label)
        
        if not np.isnan(std_thresh) and std_thresh > 0:
            ax.errorbar(params, avg_thresh, yerr=std_thresh,
                        color=color, fmt="none", capsize=4, linewidth=1.2)
        
        # label the point with model name
        ax.annotate(
            MODEL_DISPLAY.get(model, model).split("(")[0].strip(),
            (params, avg_thresh),
            textcoords="offset points",
            xytext=(6, 3),
            fontsize=7.5,
            color=color,
        )
    
    # attempt a log-log fit across all points (naive, just to see if there's a trend)
    all_params = []
    all_thresholds = []
    for _, row in model_avg.iterrows():
        p = model_params_m.get(row["model"])
        if p is not None and not np.isnan(row["mean"]):
            all_params.append