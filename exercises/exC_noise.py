"""Optional exercise C(a): noisy channel."""

import json
import multiprocessing as mp
import os
from functools import partial
from itertools import combinations
from math import comb
from unittest.mock import patch

import pandas as pd
import torch
from torch.distributions import Categorical

import lg
import run

SEEDS = range(5)
NOISE_LEVELS = {"baseline": 0.0, "exC_noise0.05": 0.05, "exC_noise0.1": 0.1}
RUNS = {"baseline": SEEDS}


class NoisyReceiver(lg.SeqReceiver):
    """Read messages after independent random symbol replacement."""

    def __init__(self, vocab: int, epsilon: float, seed: int) -> None:
        """Set up the original receiver and its channel noise.

        Args:
            vocab: Number of possible message symbols.
            epsilon: Probability of drawing a replacement at a position.
            seed: Seed for the channel's separate random stream.

        Returns:
            None.
        """
        super().__init__(vocab)
        self.epsilon = epsilon
        self.noise_rng = torch.Generator().manual_seed(seed + 20_000)

    def forward(
        self, msg: torch.Tensor, length: torch.Tensor, cands: torch.Tensor,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, Categorical]:
        """Corrupt the message and let the starter receiver choose a candidate.

        Args:
            msg: Sender's symbols, one row per game.
            length: Length of each message.
            cands: One-hot representations of the candidates.
            greedy: Whether to choose the receiver's most probable candidate.

        Returns:
            The chosen candidate indices and their categorical distribution.
        """
        if self.epsilon > 0:
            # The replacement is uniform over the vocabulary, including the original symbol.
            mask = torch.rand(msg.shape, generator=self.noise_rng) < self.epsilon
            replacements = torch.randint(self.emb.num_embeddings, msg.shape, generator=self.noise_rng)
            msg = torch.where(mask, replacements, msg)
        return super().forward(msg, length, cands, greedy=greedy)


def save_noisy_run(job: tuple[str, int]) -> tuple[str, int]:
    """Run the baseline game with a noisy channel and save the result.

    Args:
        job: Noise condition name and random seed.

    Returns:
        The completed condition and seed.
    """
    condition, seed = job
    epsilon = NOISE_LEVELS[condition]
    # Use the same trainer and evaluator with a receiver that sees corrupted messages.
    receiver = partial(NoisyReceiver, epsilon=epsilon, seed=seed)
    with patch.object(lg, "SeqReceiver", receiver):
        result = run.train_and_score("baseline", seed)
    result["condition"] = condition
    result["config"]["noise"] = epsilon
    run.result_file(condition, seed).write_text(json.dumps(result, default=float))
    return job


def train_noisy_runs() -> None:
    """Train the missing runs in the two nonzero-noise conditions.

    Returns:
        None. Writes one result file per missing condition and seed.
    """
    jobs = [(condition, seed) for condition, epsilon in NOISE_LEVELS.items() if epsilon > 0
            for seed in SEEDS if not run.result_file(condition, seed).exists()]
    if jobs:
        workers = min(5, len(jobs), os.cpu_count() or 1)
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, (condition, seed) in enumerate(pool.imap_unordered(save_noisy_run, jobs), 1):
                print(f"  [{i}/{len(jobs)}] {condition} seed {seed}", flush=True)


def deletion_scores(lexicon: dict[tuple[int, ...], tuple[int, ...]]) -> tuple[float, float]:
    """Measure how many distinctions survive deletion of a random position.

    Args:
        lexicon: Maps each object to a fixed-length greedy message.

    Returns:
        The fraction of object pairs with different messages and the fraction
        of those distinctions retained after deleting a random position.
    """
    messages = list(lexicon.values())
    distinct_pairs, single_difference = 0, 0
    for first, second in combinations(messages, 2):
        differences = sum(a != b for a, b in zip(first, second))
        distinct_pairs += differences > 0
        single_difference += differences == 1

    separable = distinct_pairs / comb(len(messages), 2)
    if not distinct_pairs:
        return separable, float("nan")
    # A single deletion can erase a distinction only if exactly one position differs.
    retained = 1 - single_difference / (distinct_pairs * len(messages[0]))
    return separable, retained


def main() -> None:
    """Compare message redundancy and accuracy across the three noise levels.

    Returns:
        None. Writes the per-seed scores and a summary with ranges.
    """
    train_noisy_runs()
    saved = run.load_runs({condition: SEEDS for condition in NOISE_LEVELS})
    controls = {trial["seed"]: trial["config"] for trial in saved if trial["condition"] == "baseline"}
    rows = []
    for trial in saved:
        epsilon = NOISE_LEVELS[trial["condition"]]
        expected = controls[trial["seed"]].copy()
        if epsilon:
            expected["noise"] = epsilon
        if trial["config"] != expected:
            raise ValueError(f"Unmatched settings for {trial['condition']}, seed {trial['seed']}.")
        separable, retained = deletion_scores(trial["lexicon"])
        scores = trial["scores"]
        rows.append({
            "epsilon": epsilon,
            "seed": trial["seed"],
            "acc_seen": scores["acc_seen"],
            "acc_unseen": scores["acc_unseen"],
            "n_messages": scores["n_messages"],
            "separable_pairs": separable,
            "retention_after_deletion": retained,
        })

    scores = pd.DataFrame(rows)
    scores.to_csv(run.FIGURES / "exC_noise_runs.csv", index=False, float_format="%.4f")
    grouped = scores.drop(columns="seed").groupby("epsilon", sort=False)
    summary = grouped.agg(["mean", "min", "max"])
    summary[("retention_after_deletion", "count")] = grouped["retention_after_deletion"].count()
    summary.to_csv(run.FIGURES / "exC_noise_table.csv", float_format="%.4f")
    print(summary.round(3).to_string())
