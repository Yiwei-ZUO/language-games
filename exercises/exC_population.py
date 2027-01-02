"""Optional exercise C(b): populations."""
import json
import multiprocessing as mp
import random
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import lg
import run
from metrics import bosdis

RUNS = {"baseline": range(5)}  # the single pairs
SEEDS = range(5)
N = 3  # senders, and receivers
# Each agent plays one batch in N: same number of batches per agent as in a single pair
STEPS = N * lg.DEFAULT["steps"]

SCORES = {"acc_seen": "accuracy, seen objects", "n_messages": "messages used",
          "topsim": "topographic similarity", "bosdis": "bosdis",
          "agreement": "same message from\ntwo senders"}


def train_population(pool, seed, steps):
    """The loop of lg.train with the default settings, and a random pair at each batch."""
    cfg = lg.DEFAULT
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    senders = [lg.SeqSender(cfg["V"], cfg["L"]) for _ in range(N)]
    receivers = [lg.SeqReceiver(cfg["V"]) for _ in range(N)]
    # Adam skips the agents that did not play: they have no gradient
    opt = torch.optim.Adam([p for agent in senders + receivers for p in agent.parameters()],
                           lr=cfg["lr_S"])
    b = 0.0
    for _ in range(steps):
        S, R = random.choice(senders), random.choice(receivers)
        cands, t = lg.sample_batch(pool, cfg["batch"], cfg["K"])
        x = lg.one_hot(cands)
        m, logp, _, length = S(x[torch.arange(len(t)), t])
        a, pi = R(m, length, x)
        r = (a == t).float()
        loss = -((r - b) * (logp + pi.log_prob(a))).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        b = 0.99 * b + 0.01 * r.mean().item()
    return senders, receivers


def result_file(seed):
    return run.RESULTS / f"exC_population_seed{seed}.json"


def save_run(seed, steps=STEPS):
    """Save the code of each sender and the accuracy of the N x N pairs."""
    torch.set_num_threads(1)
    train_pool, test_pool = lg.split_objects()
    senders, receivers = train_population(train_pool, seed, steps)
    accuracy = {name: [[lg.evaluate(S, R, pool).correct.mean() for R in receivers]
                       for S in senders]
                for name, pool in [("acc_seen", train_pool), ("acc_unseen", test_pool)]}
    result = dict(seed=seed, steps=steps, **accuracy,
                  lexicons=[list(lg.messages(S).items()) for S in senders])
    result_file(seed).write_text(json.dumps(result))


def agreement(lexicon1, lexicon2):
    """Share of the objects that get the same message in the two codes."""
    return np.mean([lexicon1[o] == lexicon2[o] for o in lexicon1])


def score_population(seed):
    """Scores of one population: mean over its senders, or over its pairs."""
    d = json.loads(result_file(seed).read_text())
    lexicons = [{tuple(o): tuple(m) for o, m in lexicon} for lexicon in d["lexicons"]]
    return dict(group="population", seed=seed,
                acc_seen=np.mean(d["acc_seen"]), acc_unseen=np.mean(d["acc_unseen"]),
                worst_pair=np.min(d["acc_seen"]), best_pair=np.max(d["acc_seen"]),
                n_messages=np.mean([lg.usage(x)[0] for x in lexicons]),
                topsim=np.mean([lg.topsim(x) for x in lexicons]),
                bosdis=np.mean([bosdis(x) for x in lexicons]),
                agreement=np.mean([agreement(x, y) for x, y in combinations(lexicons, 2)]))


def score_single_pairs():
    """Scores of the baseline runs. Their agreement is between separate runs:
    it is what senders that never met have in common."""
    runs = run.load_runs(RUNS)
    rows = []
    for d in runs:
        others = [agreement(d["lexicon"], e["lexicon"]) for e in runs if e is not d]
        s = d["scores"]
        rows.append(dict(group="single pair", seed=d["seed"], acc_seen=s["acc_seen"],
                         acc_unseen=s["acc_unseen"], n_messages=s["n_messages"],
                         topsim=s["topsim"], bosdis=bosdis(d["lexicon"]),
                         agreement=np.mean(others)))
    return rows


def plot_scores(df):
    """One point per seed; the bar is the mean."""
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.8), layout="constrained")
    groups = ["single pair", "population"]
    for ax, (score, title) in zip(axes, SCORES.items()):
        for i, group in enumerate(groups):
            values = df[df.group == group][score]
            ax.plot([i] * len(values), values, "o", color="C0", alpha=0.5)
            ax.plot([i - 0.25, i + 0.25], [values.mean()] * 2, color="black")
        if score == "acc_seen":
            ax.axhline(0.2, color="grey", ls=":")  # chance
        ax.set_ylim(0, None if score == "n_messages" else 1)
        ax.set_xlim(-0.5, 1.5)
        ax.set_xticks([0, 1], groups)
        ax.set_title(title, fontsize=10)
    fig.savefig(run.FIGURES / "exC_population_scores.png", dpi=300)


def main():
    missing = [s for s in SEEDS if not result_file(s).exists()]
    if missing:
        print(f"  training {len(missing)} populations")
        with mp.get_context("spawn").Pool(len(missing)) as pool:
            pool.map(save_run, missing)

    df = pd.DataFrame(score_single_pairs() + [score_population(s) for s in SEEDS])
    df.round(3).to_csv(run.FIGURES / "exC_population_runs.csv", index=False)
    print(df.round(2).to_string(index=False))
    table = df.drop(columns="seed").groupby("group", sort=False).agg(["mean", "min", "max"])
    table.round(2).to_csv(run.FIGURES / "exC_population_table.csv")
    print(table.T.round(2).to_string())
    plot_scores(df)
