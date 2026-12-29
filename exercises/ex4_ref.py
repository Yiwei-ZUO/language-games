"""Exercise 4(d)(e): learning methods on the referential game."""
import matplotlib.pyplot as plt
from scipy.stats import levene, mannwhitneyu

import run
from exercises.ex1 import smooth, steps_to

METHODS = {"baseline": "default", "entropy0.01": "entropy\nβ = 0.01",
           "tau_anneal": "temperature\n2 to 1", "lrR_fast": "receiver\n10 × faster",
           "no_baseline": "no baseline"}
RUNS = {c: range(10) for c in METHODS}

SCORES = {"acc_seen": "final accuracy, seen objects", "n_messages": "messages used",
          "steps_to_0.6": "steps to 0.6 of training success"}


def make_table(df):
    """(d) Mean and spread over the seeds, one row per method."""
    groups = df.groupby("condition", sort=False)
    table = groups[["acc_seen", "acc_unseen", "n_messages", "topsim", "steps_to_0.6"]]
    table = table.agg(["mean", "std", "min", "max"]).round(2)
    # The mean of steps_to_0.6 is over the runs that reach 0.6 only
    table["reached_0.6"] = groups["steps_to_0.6"].count()
    table.to_csv(run.FIGURES / "ex4_ref_table.csv")
    print(table.T.to_string())


def compare(df):
    """(e) Each method against the default: is the mean different? The spread?"""
    default = df[df.condition == "baseline"].acc_seen
    print("p-values against the default, final accuracy on seen objects")
    for condition in list(METHODS)[1:]:
        x = df[df.condition == condition].acc_seen
        print(f"  {condition}: level {mannwhitneyu(x, default).pvalue:.3f} (Mann-Whitney), "
              f"spread {levene(x, default).pvalue:.3f} (Levene)")


def plot_scores(df):
    """One point per seed; the bar is the mean."""
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 6.5), sharex=True, layout="constrained")
    for ax, (score, title) in zip(axes, SCORES.items()):
        for i, condition in enumerate(METHODS):
            values = df[df.condition == condition][score]
            ax.plot([i] * len(values), values, "o", color="C0", alpha=0.5)
            ax.plot([i - 0.25, i + 0.25], [values.mean()] * 2, color="black")
            if score == "steps_to_0.6":
                ax.text(i, 5100, f"{values.count()}/{len(values)} runs", ha="center", fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].axhline(0.2, color="grey", ls=":")  # chance
    axes[0].set_ylim(0, 1)
    axes[2].set_ylim(0, 5600)
    axes[2].set_xticks(range(len(METHODS)), METHODS.values())
    fig.savefig(run.FIGURES / "ex4_ref_scores.png", dpi=300)


def plot_curves(runs):
    """Learning curves of the 10 seeds of each method."""
    fig, axes = plt.subplots(1, len(METHODS), figsize=(11, 2.6), sharey=True,
                             layout="constrained")
    for ax, (condition, name) in zip(axes, METHODS.items()):
        for d in runs:
            if d["condition"] == condition:
                ax.plot(d["log"].step, smooth(d["log"].success), color="C0", alpha=0.6)
        ax.axhline(0.2, color="grey", ls=":")  # chance
        ax.set_title(name, fontsize=10)
        ax.set(xlabel="training step", ylim=(0, 1))
    axes[0].set_ylabel("training success")
    fig.savefig(run.FIGURES / "ex4_ref_curves.png", dpi=300)


def main():
    runs = run.load_runs(RUNS)
    df = run.load_table(RUNS)
    df["steps_to_0.6"] = [steps_to(d["log"]) for d in runs]
    make_table(df)
    compare(df)
    plot_scores(df)
    plot_curves(runs)
