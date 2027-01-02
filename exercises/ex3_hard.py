"""Exercise 3(d): hard contexts."""
import matplotlib.pyplot as plt

import run
from exercises.ex1 import smooth
from metrics import bosdis

RUNS = {c: range(5) for c in ["baseline", "hard0.25", "hard0.5", "hard1"]}
LABELS = ["0", "0.25", "0.5", "1"]  # proportion p of hard games in training

SCORES = {"acc_seen": "accuracy, ordinary games", "acc_hard_seen": "accuracy, hard games",
          "n_messages": "messages used", "topsim": "topographic similarity",
          "bosdis": "bosdis"}


def make_table(df):
    """Mean, minimum and maximum over the seeds, one row per condition."""
    scores = ["acc_seen", "acc_unseen", "acc_hard_seen", "acc_hard_unseen",
              "n_messages", "topsim", "bosdis"]
    table = df.groupby("condition", sort=False)[scores].agg(["mean", "min", "max"]).round(2)
    table.to_csv(run.FIGURES / "ex3_hard_table.csv")
    print(table.T.to_string())
    # topsim and bosdis are undefined for a run that sends one message for all the objects
    print("runs with a single message:",
          (df.n_messages == 1).groupby(df.condition, sort=False).sum().to_dict())


def plot_scores(df):
    """One point per seed; the bar is the mean."""
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.8), layout="constrained")
    for ax, (score, title) in zip(axes, SCORES.items()):
        for i, condition in enumerate(RUNS):
            values = df[df.condition == condition][score]
            ax.plot([i] * len(values), values, "o", color="C0", alpha=0.5)
            ax.plot([i - 0.25, i + 0.25], [values.mean()] * 2, color="black")
        if score.startswith("acc"):
            ax.axhline(0.2, color="grey", ls=":")  # chance
            ax.set_ylim(0, 1)
        if score in ("topsim", "bosdis"):
            ax.set_ylim(0, 1)
        ax.set_xticks(range(len(LABELS)), LABELS)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("proportion of hard games, p")
    fig.savefig(run.FIGURES / "ex3_hard_scores.png", dpi=300)


def plot_curves(runs):
    """Success on the training games, which are harder when p is larger."""
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.5), sharey=True, layout="constrained")
    for ax, condition, label in zip(axes, RUNS, LABELS):
        for d in runs:
            if d["condition"] == condition:
                ax.plot(d["log"].step, smooth(d["log"].success), color="C0", alpha=0.7)
        ax.axhline(0.2, color="grey", ls=":")  # chance
        ax.set(title=f"p = {label}", xlabel="training step", ylim=(0, 1))
    axes[0].set_ylabel("training success")
    fig.savefig(run.FIGURES / "ex3_hard_curves.png", dpi=300)


def main():
    runs = run.load_runs(RUNS)
    df = run.load_table(RUNS)
    df["bosdis"] = [bosdis(d["lexicon"]) for d in runs]
    make_table(df)
    plot_scores(df)
    plot_curves(runs)
