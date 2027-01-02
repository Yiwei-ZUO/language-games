"""Exercise 3(a)(b)(c): Zipf's law of abbreviation."""

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

import lg
import run
from metrics import bosdis

PRIOR_CONDITIONS = ["zipf0", "zipf0.5", "zipf1"]
COST_CONDITIONS = ["zipf0.5", "cost0.001", "cost0.002", "cost0.005", "cost0.01"]
RUNS = {condition: range(5) for condition in PRIOR_CONDITIONS + COST_CONDITIONS[1:]}
PLOT_SEED = 0


def frequency_and_length(saved_run: dict[str, Any]) -> tuple[list[float], list[int]]:
    """Get the training target probabilities and the lengths charged to the sender.

    Args:
        saved_run: One result from run.load_runs(), including its prior and lexicon.

    Returns:
        Parallel lists of target probabilities and message lengths for the training
        objects. Each length includes the end-of-message symbol if it was sent.
    """
    prior = saved_run["prior"]
    if prior is None:
        # The runner only saves the prior when the distribution is non-uniform.
        train_objects, _ = lg.split_objects()
        prior = [(obj, 1 / len(train_objects)) for obj in train_objects]

    probabilities = [probability for _, probability in prior]
    lengths = [len(saved_run["lexicon"][tuple(obj)]) for obj, _ in prior]
    return probabilities, lengths


def score_run(saved_run: dict[str, Any]) -> dict[str, str | int | float]:
    """Summarise one run for the prior and length-cost comparisons.

    Args:
        saved_run: One result from run.load_runs(), with settings and saved scores.

    Returns:
        One table row with settings, accuracies, length and composition measures.
    """
    probabilities, lengths = frequency_and_length(saved_run)
    # Spearman is undefined if probabilities or message lengths are constant.
    rho = float("nan")
    if len(set(probabilities)) > 1 and len(set(lengths)) > 1:
        rho = float(spearmanr(probabilities, lengths).statistic)

    # Remove EOS for the code structure measures while keeping it in length costs.
    content = {
        obj: message[:-1] if message and message[-1] == 0 else message
        for obj, message in saved_run["lexicon"].items()
    }
    n_messages, entropy = lg.usage(content)
    scores = saved_run["scores"]
    config = saved_run["config"]
    return {
        "condition": saved_run["condition"],
        "seed": saved_run["seed"],
        "zipf_s": config["zipf"] or 0.0,
        "length_cost": config["length_cost"],
        "acc_seen": scores["acc_seen"],
        "acc_unseen": scores["acc_unseen"],
        "acc_prior": scores.get("acc_prior", float("nan")),
        "mean_length": sum(lengths) / len(lengths),
        "frequency_length_rho": rho,
        "n_messages": n_messages,
        "entropy": entropy,
        "topsim": lg.topsim(content) if n_messages > 1 else float("nan"),
        "bosdis": bosdis(content),
    }


def plot_length_cost(saved_runs: list[dict[str, Any]], scores: pd.DataFrame) -> None:
    """Plot target probability against message length for one run per cost.

    Args:
        saved_runs: All results from run.load_runs().
        scores: One row per run, with the Spearman coefficient for the plot titles.

    Returns:
        None. Writes figures/ex3_zipf_length_cost.png.
    """
    selected = {row["condition"]: row for row in saved_runs if row["seed"] == PLOT_SEED}
    correlations = scores[scores["seed"] == PLOT_SEED].set_index("condition")
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.4), sharex=True, sharey=True,
                             layout="constrained")
    for ax, condition in zip(axes, COST_CONDITIONS):
        saved_run = selected[condition]
        probabilities, lengths = frequency_and_length(saved_run)
        cost = saved_run["config"]["length_cost"]
        rho = correlations.loc[condition, "frequency_length_rho"]
        rho_label = f"{rho:.2f}" if pd.notna(rho) else "undefined"
        ax.scatter(probabilities, lengths, s=12, alpha=0.6)
        ax.set(xscale="log", yticks=range(1, 7), ylim=(0.7, 6.3),
               title=f"Cost {cost:g}\nρ = {rho_label}")
        ax.set_xticks([0.005, 0.01, 0.02, 0.05], ["0.5%", "1%", "2%", "5%"])
        ax.set_xticks([], minor=True)  # Keep the automatic log labels from overlapping.
        ax.grid(axis="y", alpha=0.25)

    # Using the same seed keeps the assignment of frequency ranks fixed across costs.
    fig.suptitle(f"Length cost with Zipf s = 0.5 (seed {PLOT_SEED})")
    fig.supxlabel("Target probability (log scale)")
    fig.supylabel("Length (symbols, incl. EOS)")
    fig.savefig(run.FIGURES / "ex3_zipf_length_cost.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Compare saved Zipf and length-cost runs and show the spread across seeds.

    Returns:
        None. Writes per-run and summary CSV files and the length-cost plot.
    """
    saved_runs = run.load_runs(RUNS)
    scores = pd.DataFrame([score_run(saved_run) for saved_run in saved_runs])
    scores.to_csv(run.FIGURES / "ex3_zipf_runs.csv", index=False, float_format="%.4f")

    # Keep the number of defined correlations visible when averaging over seeds.
    grouped = scores.drop(columns=["seed", "zipf_s", "length_cost"]).groupby("condition", sort=False)
    summary = grouped.agg(["mean", "min", "max"])
    summary[("frequency_length_rho", "count")] = grouped["frequency_length_rho"].count()
    summary.to_csv(run.FIGURES / "ex3_zipf_table.csv", float_format="%.4f")
    print(summary[["acc_seen", "acc_prior", "mean_length", "frequency_length_rho"]]
          .round(3).to_string())
    plot_length_cost(saved_runs, scores)
