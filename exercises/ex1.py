"""Exercise 1: the baseline and its variability."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run

RUNS = {"baseline": range(10)}

ATTRIBUTES = {"digit": list(range(10)), "colour": ["R", "G", "B", "W"], "size": ["S", "M", "L"]}


def smooth(success):
    """Mean of the last 5 points of the log: each one is a single batch."""
    return success.rolling(5).mean()


def steps_to(log, level=0.6):
    """First step where the smoothed training success reaches the level."""
    return log.step[smooth(log.success) >= level].min()  # nan if never reached


def plot_curves(runs):
    """(a) Learning curves: raw in pale, smoothed in bold."""
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    runs = sorted(runs, key=lambda d: -d["scores"]["acc_seen"])
    for d, colour in zip(runs, plt.cm.viridis(np.linspace(0, 0.9, len(runs)))):
        log = d["log"]
        ax.plot(log.step, log.success, color=colour, alpha=0.15, lw=0.7)
        ax.plot(log.step, smooth(log.success), color=colour,
                label=f"seed {d['seed']} ({d['scores']['acc_seen']:.2f})")
    ax.axhline(0.2, color="grey", ls=":", label="chance")
    ax.set(xlabel="training step", ylabel="training success", ylim=(0, 1))
    ax.legend(title="final accuracy, seen", fontsize=7, title_fontsize=7,
              loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(run.FIGURES / "ex1_curves.png", dpi=300, bbox_inches="tight")


def make_table(runs):
    """(b) One row per seed, then the mean and the spread."""
    df = run.load_table(RUNS).set_index("seed")
    df["steps_to_0.6"] = [steps_to(d["log"]) for d in runs]
    df = df[["acc_seen", "acc_unseen", "n_messages", "entropy", "topsim", "steps_to_0.6"]]
    table = pd.concat([df, df.agg(["mean", "std", "min", "max"])]).round(2).rename_axis("seed")
    table.to_csv(run.FIGURES / "ex1_table.csv")
    print(table.to_string())
    return df


def symbol_table(lexicon, position, k):
    """Symbols x values of attribute k: share of the objects with this value
    that have this symbol at this position (each column sums to 1)."""
    values = [o[k] for o in lexicon]
    symbols = [m[position] for m in lexicon.values()]
    return pd.crosstab(symbols, values, normalize="columns")


def information(table):
    """Share of the attribute told by the symbol, from 0 to 1:
    mutual information divided by the entropy of the attribute."""
    p = table.to_numpy()
    ratio = p / p.mean(1, keepdims=True)  # p(symbol | value) / p(symbol)
    terms = p * np.log2(ratio, where=p > 0, out=np.zeros_like(p))
    return max(0, terms.sum()) / p.shape[1] / np.log2(p.shape[1])  # rounding can give -1e-17


def plot_heatmap(d, label):
    """(c) One row per position of the message, one column per attribute."""
    fig, axes = plt.subplots(3, 3, figsize=(6.3, 5), width_ratios=[10, 4, 3],
                             layout="constrained")
    for position in range(3):
        for k, (name, values) in enumerate(ATTRIBUTES.items()):
            table = symbol_table(d["lexicon"], position, k)
            ax = axes[position, k]
            image = ax.imshow(table, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(values)), values)
            ax.set_yticks(range(len(table)), table.index)
            ax.set_title(f"{name}: {information(table):.0%} told", fontsize=9)
        axes[position, 0].set_ylabel(f"position {position + 1}\nsymbol")
    fig.colorbar(image, ax=axes, shrink=0.6, label="share of the objects with this value")
    fig.suptitle(f"Seed {d['seed']}: topsim {d['scores']['topsim']:.2f} ({label}), "
                 f"{d['scores']['n_messages']:.0f} messages", fontsize=10)
    fig.savefig(run.FIGURES / f"ex1_heatmap_{label}.png", dpi=300)


def main():
    runs = run.load_runs(RUNS)
    plot_curves(runs)
    df = make_table(runs)
    plot_heatmap(runs[df.topsim.argmax()], "highest")
    plot_heatmap(runs[df.topsim.argmin()], "lowest")

    # (d) Can 5 seeds per condition show a difference of 0.05 in topsim?
    sd = df.topsim.std()
    print(f"standard error of a difference, 5 seeds each: {sd * np.sqrt(2 / 5):.3f}")
    # Test at 5 % with a power of 80 %, normal approximation
    print(f"seeds needed per condition: {2 * ((1.96 + 0.84) * sd / 0.05) ** 2:.0f}")
