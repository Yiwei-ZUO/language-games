"""Exercise 3(e)(f): vocabulary size, and compositionality against generalisation."""
import matplotlib.pyplot as plt

import run
from metrics import bosdis

CHANNEL = ["V5", "baseline", "V30"]  # V = 5, 10, 30
HARD = ["hard0.25", "hard0.5", "hard1"]
RUNS = {c: range(5) for c in CHANNEL + HARD}

SCORES = {"acc_seen": "accuracy, seen objects", "acc_unseen": "accuracy, unseen objects",
          "n_messages": "messages used", "topsim": "topographic similarity",
          "bosdis": "bosdis"}


def make_table(df):
    """(e) Mean, minimum and maximum over the seeds, one row per vocabulary."""
    table = df.groupby("condition", sort=False)[[*SCORES, "entropy"]]
    table = table.agg(["mean", "min", "max"]).round(2)
    table.to_csv(run.FIGURES / "ex3_channel_table.csv")
    print(table.T.to_string())


def plot_scores(df):
    """(e) One point per seed; the bar is the mean."""
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.8), layout="constrained")
    for ax, (score, title) in zip(axes, SCORES.items()):
        for i, condition in enumerate(CHANNEL):
            values = df[df.condition == condition][score]
            ax.plot([i] * len(values), values, "o", color="C0", alpha=0.5)
            ax.plot([i - 0.25, i + 0.25], [values.mean()] * 2, color="black")
        if score.startswith("acc"):
            ax.axhline(0.2, color="grey", ls=":")  # chance
            ax.set_ylim(0, 1)
        if score in ("topsim", "bosdis"):
            ax.set_ylim(0, 1)
        ax.set_xticks(range(3), ["5", "10", "30"])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("vocabulary size, V")
    fig.savefig(run.FIGURES / "ex3_channel_scores.png", dpi=300)


def plot_generalisation(df):
    """(f) All the runs of (d) and (e), coloured by the number of messages.
    Runs with a single message have no topographic similarity: they are left out."""
    df = df.dropna(subset="topsim")
    fig, ax = plt.subplots(figsize=(5.5, 3.4), layout="constrained")
    groups = {"vocabulary size, V = 5, 10, 30": ("o", CHANNEL),
              "hard games, p = 0.25, 0.5, 1": ("^", HARD)}
    for label, (marker, conditions) in groups.items():
        d = df[df.condition.isin(conditions)]
        points = ax.scatter(d.topsim, d.acc_unseen, c=d.n_messages, marker=marker, s=50,
                            cmap="viridis_r", vmin=1, vmax=df.n_messages.max(),
                            edgecolor="black", linewidth=0.5, label=label)
    ax.axhline(0.2, color="grey", ls=":")  # chance
    ax.set(xlabel="topographic similarity", ylabel="accuracy, unseen objects",
           xlim=(0, 0.8), ylim=(0, 1))
    ax.legend(fontsize=8, loc="lower left")
    fig.colorbar(points, label="messages used")
    fig.savefig(run.FIGURES / "ex3_generalisation.png", dpi=300)

    def spearman(x, y):
        return f"{df[x].corr(df[y], method='spearman'):.2f}"
    print(f"(f) Spearman correlations over {len(df)} runs")
    print("  topsim and accuracy on unseen objects:", spearman("topsim", "acc_unseen"))
    print("  bosdis and accuracy on unseen objects:", spearman("bosdis", "acc_unseen"))
    print("  topsim and number of messages:", spearman("topsim", "n_messages"))
    print("  number of messages and accuracy on unseen objects:",
          spearman("n_messages", "acc_unseen"))


def main():
    df = run.load_table(RUNS)
    df["bosdis"] = [bosdis(d["lexicon"]) for d in run.load_runs(RUNS)]
    channel = df[df.condition.isin(CHANNEL)]
    make_table(channel)
    plot_scores(channel)
    plot_generalisation(df)
