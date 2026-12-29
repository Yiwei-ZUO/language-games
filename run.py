"""Train the referential game under each condition and save the results.

Each run gives one file, results/<condition>_seed<k>.json, with its
configuration, learning curve, lexicon and scores.
"""
import json
import multiprocessing as mp
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import lg

RESULTS = Path("results")
FIGURES = Path("figures")

# Variable-length messages: symbol 0 ends the message (Exercise 3, part i)
VARIABLE = dict(eos=True, V=11, L=6)

# Condition -> arguments of lg.train that differ from the default game
CONDITIONS = {
    "baseline": {},
    # Exercise 3(a): Zipfian prior
    "zipf0": dict(VARIABLE),
    "zipf0.5": dict(VARIABLE, zipf=0.5),
    "zipf1": dict(VARIABLE, zipf=1.0),
    # Exercise 3(b): length cost (zipf0.5 is the case c = 0)
    "cost0.001": dict(VARIABLE, zipf=0.5, length_cost=0.001),
    "cost0.002": dict(VARIABLE, zipf=0.5, length_cost=0.002),
    "cost0.005": dict(VARIABLE, zipf=0.5, length_cost=0.005),
    "cost0.01": dict(VARIABLE, zipf=0.5, length_cost=0.01),
    # Exercise 3(d): proportion of hard games
    "hard0.25": dict(hard=0.25),
    "hard0.5": dict(hard=0.5),
    "hard1": dict(hard=1.0),
    # Exercise 3(e): vocabulary size
    "V5": dict(V=5),
    "V30": dict(V=30),
    # Exercise 4(d): learning methods
    "entropy0.01": dict(beta=0.01),
    "entropy_decay": dict(beta=0.05, beta_end=0.0),
    "tau_anneal": dict(tau=2.0, tau_end=1.0),
    "critic": dict(baseline="critic"),
    "no_baseline": dict(baseline="none"),
    "lrR_fast": dict(lr_R=1e-2),
    "lrR_slow": dict(lr_R=1e-4),
}


def result_file(condition, seed):
    return RESULTS / f"{condition}_seed{seed}.json"


def accuracy(S, R, pool, K, **kw):
    """Greedy accuracy on 1000 games; kw are options of lg.sample_batch."""
    cands, t = lg.sample_batch(pool, 1000, K, **kw)
    x = lg.one_hot(cands)
    with torch.no_grad():
        m, _, _, length = S(x[torch.arange(len(t)), t], greedy=True)
        a, _ = R(m, length, x, greedy=True)
    return (a == t).float().mean().item()


def train_and_score(condition, seed, **kw):
    """Train one pair of agents. Returns everything we keep about the run."""
    torch.set_num_threads(1)  # one thread per run: the runs are in parallel
    cfg = {**lg.DEFAULT, **CONDITIONS[condition], "seed": seed, **kw}
    train_pool, test_pool = lg.split_objects()
    S, R, log = lg.train(train_pool, **cfg)

    # Same test games for all the conditions
    torch.manual_seed(10_000 + seed)
    random.seed(10_000 + seed)
    np.random.seed(10_000 + seed)
    everything = dict(distractor_pool=lg.OBJECTS)  # as in lg.evaluate
    scores = dict(
        acc_seen=accuracy(S, R, train_pool, cfg["K"], **everything),
        acc_unseen=accuracy(S, R, test_pool, cfg["K"], **everything),
        acc_hard_seen=accuracy(S, R, train_pool, cfg["K"], hard=True, **everything),
        acc_hard_unseen=accuracy(S, R, test_pool, cfg["K"], hard=True, **everything))

    prior = None
    if cfg["zipf"]:
        # The ranks of the objects depend on the seed: same call as in lg.train
        weights = lg.zipf_weights(train_pool, cfg["zipf"], seed)
        scores["acc_prior"] = accuracy(S, R, train_pool, cfg["K"], weights=weights)
        prior = list(zip(train_pool, weights))

    lex = lg.messages(S)
    scores["n_messages"], scores["entropy"] = lg.usage(lex)
    # Undefined if all the objects have the same message
    scores["topsim"] = lg.topsim(lex) if scores["n_messages"] > 1 else np.nan
    scores["mean_length"] = np.mean([len(m) for m in lex.values()])  # counts the final 0
    return dict(condition=condition, seed=seed, config=cfg, scores=scores,
                log=log.to_dict("list"), lexicon=list(lex.items()), prior=prior)


def save_run(job):
    condition, seed = job
    result = train_and_score(condition, seed)
    result_file(condition, seed).write_text(json.dumps(result, default=float))
    return job


def run_many(runs):
    """Train the runs {condition: seeds} that are not saved yet, in parallel."""
    jobs = [(c, s) for c, seeds in runs.items() for s in seeds
            if not result_file(c, s).exists()]
    with mp.get_context("spawn").Pool() as pool:
        for i, (c, s) in enumerate(pool.imap_unordered(save_run, jobs), 1):
            print(f"  [{i}/{len(jobs)}] {c} seed {s}", flush=True)


def load_runs(runs):
    """Saved runs, as a list of dictionaries."""
    out = []
    for c, seeds in runs.items():
        for s in seeds:
            d = json.loads(result_file(c, s).read_text())
            d["log"] = pd.DataFrame(d["log"])
            # JSON has no tuples: back to {object: message}, as lg.messages
            d["lexicon"] = {tuple(o): tuple(m) for o, m in d["lexicon"]}
            out.append(d)
    return out


def load_table(runs):
    """Scores of the saved runs, one row per run."""
    return pd.DataFrame([dict(condition=d["condition"], seed=d["seed"], **d["scores"])
                         for d in load_runs(runs)])
