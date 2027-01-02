"""Exercise 5: structure and stability."""

import json
import multiprocessing as mp
import os
from typing import Any

import pandas as pd

import run
from exercises.ex2 import score_lexicon
from exercises.ex3_zipf import score_run as score_zipf_run

SEEDS = range(5)
ENTROPY = "entropy0.01"
STRUCTURE = {
    0.0: ("baseline", ENTROPY),
    0.25: ("hard0.25", "ex5_hard0.25_entropy0.01"),
    0.5: ("hard0.5", "ex5_hard0.5_entropy0.01"),
}
LENGTH_COSTS = ("zipf0.5", "cost0.001")
NEW_CONDITIONS = {with_entropy: p for p, (_, with_entropy) in STRUCTURE.items() if p > 0}
ACCURACY = ["acc_seen", "acc_unseen", "acc_hard_seen", "acc_hard_unseen"]

# The shared runner handles the controls. This module handles the two combinations.
RUNS = {condition: SEEDS for pair in STRUCTURE.values() for condition in pair
        if condition not in NEW_CONDITIONS}
RUNS.update({condition: SEEDS for condition in LENGTH_COSTS})


def save_combination(job: tuple[str, int]) -> tuple[str, int]:
    """Train one hard-context run with the entropy bonus and save its result.

    Args:
        job: Exercise 5 condition name and random seed.

    Returns:
        The completed condition and seed.
    """
    condition, seed = job
    result = run.train_and_score(ENTROPY, seed, hard=NEW_CONDITIONS[condition])
    result["condition"] = condition
    run.result_file(condition, seed).write_text(json.dumps(result, default=float))
    return job


def train_combinations() -> None:
    """Train only the missing hard-context and entropy combinations.

    Returns:
        None. Writes one result file per missing condition and seed.
    """
    jobs = [(condition, seed) for condition in NEW_CONDITIONS for seed in SEEDS
            if not run.result_file(condition, seed).exists()]
    if jobs:
        workers = min(5, len(jobs), os.cpu_count() or 1)
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, (condition, seed) in enumerate(pool.imap_unordered(save_combination, jobs), 1):
                print(f"  [{i}/{len(jobs)}] {condition} seed {seed}", flush=True)


def structure_scores(trial: dict[str, Any]) -> dict[str, int | float]:
    """Score one fixed-length lexicon and add its saved game accuracies.

    Args:
        trial: A saved run with its lexicon and evaluation scores.

    Returns:
        The Exercise 2 metrics and the seen and unseen accuracies on both game types.
    """
    scores = score_lexicon(trial["lexicon"])
    scores.update({key: trial["scores"][key] for key in ACCURACY})
    return scores


def compare_structure() -> pd.DataFrame:
    """Compare the same seeds with and without entropy at each hard-game fraction.

    Returns:
        A summary of the mean scores and the spread of paired changes.
    """
    rows = []
    for p, (off, on) in STRUCTURE.items():
        controls = run.load_runs({off: SEEDS})
        treatments = run.load_runs({on: SEEDS})
        for control, treatment in zip(controls, treatments):
            # Each pair differs only in the entropy bonus, including on hard games.
            config = control["config"]
            if (config["hard"] != p or config["beta"] != 0.0
                    or {**config, "beta": 0.01} != treatment["config"]):
                raise ValueError(f"Unmatched settings for {off} and {on}, seed {control['seed']}.")
            before = structure_scores(control)
            after = structure_scores(treatment)
            for metric, value in before.items():
                rows.append({
                    "hard_fraction": p, "seed": control["seed"], "metric": metric,
                    "without_entropy": value, "with_entropy": after[metric],
                    "change": after[metric] - value,
                })

    pairs = pd.DataFrame(rows)
    pairs.to_csv(run.FIGURES / "ex5_a_pairs.csv", index=False, float_format="%.4f")
    # Undefined composition scores leave the pair out of that metric's change summary.
    return pairs.groupby(["hard_fraction", "metric"], sort=False).agg(
        without_mean=("without_entropy", "mean"), with_mean=("with_entropy", "mean"),
        mean_change=("change", "mean"), min_change=("change", "min"),
        max_change=("change", "max"), n_pairs=("change", "count"),
    )


def compare_stability() -> pd.DataFrame:
    """Compare message structure and reliability at the two Zipf length costs.

    Returns:
        One row per cost with composition scores, accuracy spread and collapse rates.
    """
    control, treatment = [run.load_runs({condition: SEEDS}) for condition in LENGTH_COSTS]
    for before, after in zip(control, treatment):
        config = before["config"]
        if (config["zipf"] != 0.5 or config["length_cost"] != 0.0
                or {**config, "length_cost": 0.001} != after["config"]):
            raise ValueError(f"Unmatched Zipf settings for seed {before['seed']}.")

    # Reuse the EOS handling from Exercise 3 and evaluate accuracy under the shared prior.
    scores = pd.DataFrame([score_zipf_run(trial) for trial in control + treatment])
    scores["collapsed"] = scores["n_messages"].eq(1)
    return scores.groupby("length_cost", sort=False).agg(
        n_seeds=("seed", "count"), collapsed_runs=("collapsed", "sum"),
        collapse_rate=("collapsed", "mean"),
        acc_prior_mean=("acc_prior", "mean"), acc_prior_sd=("acc_prior", "std"),
        acc_prior_min=("acc_prior", "min"), acc_prior_max=("acc_prior", "max"),
        bosdis_mean=("bosdis", "mean"), bosdis_min=("bosdis", "min"), bosdis_max=("bosdis", "max"),
        topsim_mean=("topsim", "mean"), topsim_min=("topsim", "min"), topsim_max=("topsim", "max"),
    )


def main() -> None:
    """Reproduce Exercise 5, training only the missing combinations.

    Returns:
        None. Writes the paired structure scores and the two summary tables.
    """
    train_combinations()
    structure = compare_structure()
    stability = compare_stability()
    structure.to_csv(run.FIGURES / "ex5_a_table.csv", float_format="%.4f")
    stability.to_csv(run.FIGURES / "ex5_b_table.csv", float_format="%.4f")
    print(structure.round(3).to_string())
    print(stability.round(3).to_string())
