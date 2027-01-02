"""Exercise 4(a–c): signalling, training plateaus and learning methods."""

import json
import multiprocessing as mp
import os
from math import isclose
from typing import Any
from unittest.mock import patch

import pandas as pd
import torch

import lg
import run

# The shared runner trains referential games. Lewis runs use their own loop.
RUNS = {}
PRIORS = {"uniform": (1 / 3, 1 / 3, 1 / 3), "skewed": (0.5, 0.3, 0.2)}
SEEDS = range(30)
STEPS = 3000
LONG_STEPS = 10000
CURVE_INTERVAL = 500
OUTCOMES = ["signalling_system", "partial_pooling", "total_pooling", "other"]
DEFAULT_METHOD = "Running-average baseline"
DEFAULT_SETTINGS = {"baseline": True, "beta": 0.0, "lr": 0.05}
METHODS = {
    DEFAULT_METHOD: {},
    "No baseline": {"baseline": False},
    "Entropy β = 0.01": {"beta": 0.01},
    "Entropy β = 0.05": {"beta": 0.05},
    "Learning rate 0.2": {"lr": 0.2},
}
Job = tuple[str, int, int, str]


def classify_outcome(n_actions: int, n_correct: int) -> str:
    """Classify what the final greedy policies communicate.

    Args:
        n_actions: Number of distinct receiver actions for the three states.
        n_correct: Number of states correctly decoded by the greedy receiver.

    Returns:
        The outcome label. Pooling refers to states leading to the same
        action. A separate check determines whether this is an equilibrium.
    """
    if n_correct == 3:
        return "signalling_system"
    if n_actions == 2 and n_correct == 2:
        return "partial_pooling"
    if n_actions == 1:
        return "total_pooling"
    return "other"


def is_pure_equilibrium(
    messages: list[int], actions: list[int], prior: tuple[float, ...]
) -> bool:
    """Check whether both greedy policies are best responses.

    Args:
        messages: Greedy message index for each state.
        actions: Greedy action index for each message.
        prior: Probability of each state in the game.

    Returns:
        True if neither agent can improve its expected success by deviating.
    """
    # A misdecoded sender can improve if another message has the right action.
    for state, message in enumerate(messages):
        if actions[message] != state and state in actions:
            return False

    # For each used message, the best action is a most probable state in its group.
    for message, action in enumerate(actions):
        group = [state for state, sent in enumerate(messages) if sent == message]
        if group and (action not in group or prior[action] < max(prior[s] for s in group)):
            return False
    return True


def train_seed(job: Job) -> dict[str, Any]:
    """Train one Lewis run with the course starter code.

    Args:
        job: Prior name, random seed, step budget and method name.

    Returns:
        Final success, greedy policy maps and success sampled every 500 steps.
    """
    prior_name, seed, steps, method = job
    torch.set_num_threads(1)

    # Each remedy changes one of the starter's default training settings.
    settings = {**DEFAULT_SETTINGS, **METHODS[method]}
    # Forward every call to the original scorer and record its final inputs.
    # The trainer returns only success, which can hide the pooling pattern.
    with patch.object(lg, "lewis_success", wraps=lg.lewis_success) as scorer:
        success, history = lg.train_lewis(
            PRIORS[prior_name], steps=steps, seed=seed, curve=True, **settings
        )
    sender_logits, receiver_logits, _ = scorer.call_args.args
    messages = sender_logits.detach().argmax(dim=1).tolist()
    actions = receiver_logits.detach().argmax(dim=1).tolist()

    return {
        "prior": prior_name,
        "seed": seed,
        "steps": steps,
        "method": method,
        "settings": settings,
        "success": success,
        "sender_map": ",".join(map(str, messages)),
        "receiver_map": ",".join(map(str, actions)),
        "history": history,
    }


def train_jobs(jobs: list[Job]) -> list[dict[str, Any]]:
    """Train several Lewis runs in parallel.

    Args:
        jobs: Prior, seed, step budget and method for each run.

    Returns:
        The run records in job order.
    """
    workers = min(5, os.cpu_count() or 1)
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(train_seed, jobs)


def describe_code(trial: dict[str, Any]) -> dict[str, int | str | bool]:
    """Describe the communication outcome of a saved greedy policy pair.

    Args:
        trial: Run record with its prior and the sender and receiver maps.

    Returns:
        The pooling label, counts and whether the policies form a pure equilibrium.
    """
    messages = [int(value) for value in trial["sender_map"].split(",")]
    actions = [int(value) for value in trial["receiver_map"].split(",")]
    decoded = [actions[message] for message in messages]
    n_actions = len(set(decoded))
    n_correct = sum(action == state for state, action in enumerate(decoded))
    return {
        "outcome": classify_outcome(n_actions, n_correct),
        "n_messages": len(set(messages)),
        "n_actions": n_actions,
        "n_correct": n_correct,
        "pure_equilibrium": is_pure_equilibrium(messages, actions, PRIORS[trial["prior"]]),
    }


def part_a() -> pd.DataFrame:
    """Run or load the 60 trials and summarise the outcomes by prior.

    Returns:
        The 3,000-step results for both priors, also written to CSV.
    """
    path = run.RESULTS / "ex4_lewis_a_runs.csv"
    jobs = [(prior, seed) for prior in PRIORS for seed in SEEDS]
    if path.exists():
        trials = pd.read_csv(path, float_precision="round_trip")
    else:
        trials = pd.DataFrame(train_jobs([(prior, seed, STEPS, DEFAULT_METHOD) for prior, seed in jobs]))

    actual_jobs = set(zip(trials["prior"], trials["seed"]))
    if len(trials) != len(jobs) or actual_jobs != set(jobs) or not trials["steps"].eq(STEPS).all():
        raise ValueError(f"Expected 30 runs of {STEPS} steps per prior in {path}.")

    # Classify from the saved maps so the same score can reveal different outcomes.
    raw_columns = ["prior", "seed", "steps", "success", "sender_map", "receiver_map"]
    trials = pd.DataFrame([
        {**trial, **describe_code(trial)} for trial in trials[raw_columns].to_dict("records")
    ])
    trials.to_csv(path, index=False)

    counts = pd.crosstab(trials["prior"], trials["outcome"]).reindex(
        index=list(PRIORS), columns=OUTCOMES, fill_value=0
    ).rename_axis(columns=None)
    counts["pure_equilibria"] = trials.groupby("prior")["pure_equilibrium"].sum()
    success = trials.groupby("prior")["success"].agg(["mean", "min", "max"])
    table = counts.join(success.add_prefix("success_"))
    table.to_csv(run.FIGURES / "ex4_lewis_a_table.csv", float_format="%.4f")
    print(table.round(4).to_string())
    return trials


def plot_plateaus(pairs: pd.DataFrame, curves: dict[int, list[float]]) -> None:
    """Plot one seed per starting outcome and escape status.

    Args:
        pairs: Paired 3,000-step and 10,000-step outcomes for the skewed prior.
        curves: Greedy success at each 500-step checkpoint, including the endpoint.

    Returns:
        None. Writes figures/ex4_lewis_b_curves.png.
    """
    import matplotlib.pyplot as plt

    # Use the first seed in each group so selection does not depend on curve shape.
    examples = pairs.sort_values("seed").drop_duplicates(["outcome_3000", "escaped"])
    steps = range(0, LONG_STEPS + 1, CURVE_INTERVAL)
    fig, axes = plt.subplots(1, len(examples), figsize=(3 * len(examples), 3.3),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, row in zip(axes[0], examples.itertuples(index=False)):
        ax.step(steps, curves[row.seed], where="post")
        ax.axvline(STEPS, color="0.5", linestyle="--", linewidth=1)
        ax.set(title=f"Seed {row.seed}  ({row.success_3000:.2f} → {row.success_10000:.2f})",
               xticks=[0, 3000, 6000, 10000], ylim=(0.15, 1.05))
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Lewis game with a skewed prior")
    fig.supxlabel("Training steps (dashed line at 3,000)")
    fig.supylabel("Greedy success every 500 steps")
    fig.savefig(run.FIGURES / "ex4_lewis_b_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def part_b(short_runs: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare the same skewed-prior seeds at 3,000 and 10,000 steps.

    Args:
        short_runs: The verified 3,000-step results from part_a().

    Returns:
        The 10,000-step run records. Also saves a paired CSV and a learning-curve plot.
    """
    path = run.RESULTS / "ex4_lewis_b_runs.json"
    if path.exists():
        long_runs = json.loads(path.read_text())
    else:
        long_runs = train_jobs([("skewed", seed, LONG_STEPS, DEFAULT_METHOD) for seed in SEEDS])
        path.write_text(json.dumps(long_runs, indent=2) + "\n")

    short = short_runs[short_runs["prior"] == "skewed"].set_index("seed")
    if len(long_runs) != len(SEEDS) or {trial["seed"] for trial in long_runs} != set(SEEDS):
        raise ValueError(f"Expected the same 30 seeds in {path}.")

    rows = []
    curves = {}
    for trial in long_runs:
        seed = trial["seed"]
        before = short.loc[seed]
        after = describe_code(trial)
        # The starter logs before each update and returns the endpoint separately.
        curve = trial["history"] + [trial["success"]]
        if (trial["prior"] != "skewed" or trial["steps"] != LONG_STEPS
                or len(curve) != LONG_STEPS // CURVE_INTERVAL + 1):
            raise ValueError(f"Unexpected settings or checkpoints for seed {seed}.")
        if not isclose(curve[STEPS // CURVE_INTERVAL], before["success"], abs_tol=1e-7):
            raise ValueError(f"The 3,000-step checkpoint does not match part 4(a) for seed {seed}.")

        curves[seed] = curve
        rows.append({
            "seed": seed,
            "success_3000": before["success"],
            "success_10000": trial["success"],
            "outcome_3000": before["outcome"],
            "outcome_10000": after["outcome"],
            "pure_equilibrium_3000": before["pure_equilibrium"],
            "pure_equilibrium_10000": after["pure_equilibrium"],
            "escaped": before["outcome"] != "signalling_system" and after["outcome"] == "signalling_system",
        })

    pairs = pd.DataFrame(rows).sort_values("seed")
    pairs.to_csv(run.FIGURES / "ex4_lewis_b_table.csv", index=False, float_format="%.4f")
    not_signalling = pairs[pairs["outcome_3000"] != "signalling_system"]
    print(f"4(b) {not_signalling['escaped'].sum()} of {len(not_signalling)} "
          "runs below perfect success at 3,000 steps are perfect at 10,000 steps.")
    plot_plateaus(pairs, curves)
    return long_runs


def load_remedy_runs() -> list[dict[str, Any]]:
    """Run or load the four non-default methods for part 4(c).

    Returns:
        120 run records with final scores and 500-step checkpoints.
    """
    path = run.RESULTS / "ex4_lewis_c_runs.json"
    if path.exists():
        return json.loads(path.read_text())
    jobs = [("skewed", seed, STEPS, method) for method in METHODS
            if method != DEFAULT_METHOD for seed in SEEDS]
    trials = train_jobs(jobs)
    path.write_text(json.dumps(trials, indent=2) + "\n")
    return trials


def plot_remedies(curves: dict[str, list[list[float]]]) -> None:
    """Plot mean greedy success over time and the spread of final scores.

    Args:
        curves: Greedy success at each checkpoint for every seed and method.

    Returns:
        None. Writes figures/ex4_lewis_c_curves.png.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    steps = range(0, STEPS + 1, CURVE_INTERVAL)
    fig, (ax_time, ax_final) = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    final_scores = {}
    for method, histories in curves.items():
        values = pd.DataFrame(histories)
        # Use all 30 seeds at every checkpoint, including runs that never signal.
        ax_time.plot(steps, values.mean(axis=0), marker="o", markersize=4, label=method)
        final_scores[method] = values.iloc[:, -1].round(2).value_counts(normalize=True)

    ax_time.set(title="Learning curves", xlabel="Training steps", ylabel="Mean greedy success")
    ax_time.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax_time.grid(axis="y", alpha=0.25)
    fig.legend(*ax_time.get_legend_handles_labels(), fontsize=8, ncol=2, loc="outside lower left")

    distribution = pd.DataFrame(final_scores).T.fillna(0).sort_index(axis=1)
    distribution.plot.barh(stacked=True, ax=ax_final, colormap="viridis", width=0.65, legend=False)
    ax_final.invert_yaxis()
    ax_final.set(title="Final greedy success", xlabel="Share of seeds", xlim=(0, 1))
    ax_final.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.legend(*ax_final.get_legend_handles_labels(), title="Success", fontsize=8, ncol=4,
               loc="outside lower right")

    fig.suptitle("Lewis game with a skewed prior (30 seeds per method)")
    fig.savefig(run.FIGURES / "ex4_lewis_c_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def part_c(short_runs: pd.DataFrame, long_runs: list[dict[str, Any]]) -> None:
    """Compare Lewis learning methods at the course's fixed 3,000-step budget.

    Args:
        short_runs: Part 4(a) results, including the default greedy success values.
        long_runs: Part 4(b) histories, used up to step 3,000 for the default curves.

    Returns:
        None. Saves the condition table and learning-curve plot for part 4(c).
    """
    short = short_runs[short_runs["prior"] == "skewed"].set_index("seed")
    long_by_seed = {trial["seed"]: trial for trial in long_runs}
    checkpoint = STEPS // CURVE_INTERVAL
    curves = {method: [] for method in METHODS}
    # Reuse the default endpoints from 4(a) and the matching prefix from 4(b).
    for seed in SEEDS:
        history = long_by_seed[seed]["history"]
        final = short.loc[seed, "success"]
        if not isclose(history[checkpoint], final, abs_tol=1e-7):
            raise ValueError(f"Default checkpoint does not match part 4(a) for seed {seed}.")
        curves[DEFAULT_METHOD].append(history[:checkpoint] + [final])

    remedies = load_remedy_runs()
    expected = {(method, seed) for method in METHODS if method != DEFAULT_METHOD for seed in SEEDS}
    if len(remedies) != len(expected) or {(r["method"], r["seed"]) for r in remedies} != expected:
        raise ValueError("Expected the same 30 seeds for each non-default method.")
    for trial in remedies:
        method = trial["method"]
        if (trial["prior"] != "skewed" or trial["steps"] != STEPS
                or len(trial["history"]) != checkpoint
                or trial["settings"] != {**DEFAULT_SETTINGS, **METHODS[method]}):
            raise ValueError(f"Unexpected settings or checkpoints for {method}, seed {trial['seed']}.")
        curves[method].append(trial["history"] + [trial["success"]])

    rows = []
    for method, histories in curves.items():
        final_scores = [curve[-1] for curve in histories]
        perfect = [isclose(value, 1.0, abs_tol=1e-7) for value in final_scores]
        # A sampled pooling plateau is two consecutive scores at 0.7 or 0.8.
        plateau = [any(round(a, 2) == round(b, 2) and round(a, 2) in (0.7, 0.8)
                       for a, b in zip(curve, curve[1:])) for curve in histories]
        rows.append({
            "method": method,
            "n_seeds": len(histories),
            "signalling_systems": sum(perfect),
            "signalling_rate": sum(perfect) / len(histories),
            "pooling_plateaus": sum(plateau),
            "plateau_then_signalling": sum(a and b for a, b in zip(plateau, perfect)),
            "success_mean": sum(final_scores) / len(histories),
            "success_min": min(final_scores),
            "success_max": max(final_scores),
        })

    table = pd.DataFrame(rows).set_index("method")
    table.to_csv(run.FIGURES / "ex4_lewis_c_table.csv", float_format="%.4f")
    print(table.round(4).to_string())
    plot_remedies(curves)


def main() -> None:
    """Reproduce parts 4(a)–(c), training any missing runs.

    Returns:
        None. Saves the result tables and the learning curves.
    """
    short_runs = part_a()
    long_runs = part_b(short_runs)
    part_c(short_runs, long_runs)
