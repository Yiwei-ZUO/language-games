"""Starter code for the language games project (symbolic referential game)."""
import itertools, math, random
from collections import Counter
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
from torch.distributions import Categorical
from scipy.stats import spearmanr

# ---------------------------------------------------------------- world
# object = (digit 0..9, colour 0..3, size 0..2): 120 objects
OBJECTS = list(itertools.product(range(10), range(4), range(3)))
N_IN = 10 + 4 + 3

def one_hot(objs): # (..., 3) -> (..., 17)
    return torch.cat([F.one_hot(objs[..., 0], 10), F.one_hot(objs[..., 1], 4),
                    F.one_hot(objs[..., 2], 3)], -1).float()

def split_objects(n_test=20, seed=0):
    """Hold out n_test objects; every attribute value stays in training."""
    rng = random.Random(seed)
    while True:
        test = rng.sample(OBJECTS, n_test)
        train = [o for o in OBJECTS if o not in test]
        if all(len({o[i] for o in train}) == n for i, n in enumerate((10, 4, 3))):
            return train, test

def zipf_weights(pool, s=1.0, seed=0):
    """Zipfian prior over the objects of the pool (random ranks)."""
    ranks = np.random.default_rng(seed).permutation(len(pool)) + 1
    w = 1.0 / ranks ** s
    return w / w.sum()

def sample_batch(pool, batch, K, weights=None, hard=False, distractor_pool=None):
    """K candidates per game, the target at a random position.
    weights: prior over the targets; hard: proportion of games (True = all)
    whose distractors differ from the target in exactly one attribute. With weights, distractors are drawn
    from the same prior, so that the receiver cannot guess the target
    from its frequency alone."""
    dpool = distractor_pool or pool
    tidx = np.random.choice(len(pool), batch, p=weights)
    games = []
    for i in tidx:
        tgt = pool[i]
        if hard and random.random() < float(hard):
            near = [o for o in dpool if sum(a != b for a, b in zip(o, tgt)) == 1]
            others = random.sample(near, K - 1)
        elif weights is not None: # distractors follow the prior too
            j = np.random.choice(len(pool), K, replace=False, p=weights)
            others = [pool[k] for k in j if k != i][:K - 1]
        else:
            others = random.sample([o for o in dpool if o != tgt], K - 1)
        games.append([tgt] + others)
    cands = torch.tensor(games) # (B, K, 3), target first
    perm = torch.argsort(torch.rand(batch, K), 1) # shuffle the candidates
    cands = cands[torch.arange(batch)[:, None], perm]
    target = (perm == 0).float().argmax(1) # new position of the target
    return cands, target

# ---------------------------------------------------------------- agents
class SeqSender(nn.Module):
    """Emits up to L symbols. With eos=True, symbol 0 ends the message."""
    def __init__(self, vocab, length, eos=False, hidden=64):
        super().__init__()
        self.vocab, self.length, self.eos = vocab, length, eos
        self.inp = nn.Linear(N_IN, hidden)
        self.emb = nn.Embedding(vocab + 1, hidden) # +1: start symbol
        self.cell = nn.LSTMCell(hidden, hidden)
        self.out = nn.Linear(hidden, vocab)
    def forward(self, x, greedy=False, tau=1.0):
        B = x.size(0)
        h = torch.tanh(self.inp(x)); c = torch.zeros_like(h)
        w = torch.full((B,), self.vocab, dtype=torch.long)
        alive = torch.ones(B) # 1 until EOS was sent
        msg, logp, ent, length = [], 0, 0, 0
        for _ in range(self.length):
            h, c = self.cell(self.emb(w), (h, c))
            pi = Categorical(logits=self.out(h) / tau)
            w = pi.probs.argmax(-1) if greedy else pi.sample()
            msg.append(w * alive.long()) # padding (0) after EOS
            logp = logp + alive * pi.log_prob(w)
            ent = ent + alive * pi.entropy()
            length = length + alive
            if self.eos:
                alive = alive * (w != 0).float()
        return torch.stack(msg, 1), logp, ent, length.long()

class SeqReceiver(nn.Module):
    """Reads the message with an LSTM, scores the K candidates."""
    def __init__(self, vocab, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.obj = nn.Sequential(nn.Linear(N_IN, hidden), nn.ReLU(),
                               nn.Linear(hidden, hidden))
    def forward(self, msg, length, cands, greedy=False):
        out, _ = self.lstm(self.emb(msg)) # (B, L, H)
        v = out[torch.arange(msg.size(0)), length - 1] # last real symbol
        scores = (self.obj(cands) @ v.unsqueeze(-1)).squeeze(-1)
        pi = Categorical(logits=scores)
        return (pi.probs.argmax(-1) if greedy else pi.sample()), pi

# ---------------------------------------------------------------- training
DEFAULT = dict(V=10, L=3, K=5, eos=False, steps=5000, batch=64,
              lr_S=1e-3, lr_R=1e-3, baseline="mean",
              beta=0.0, beta_end=None, # entropy bonus (linearly decayed to beta_end)
              tau=1.0, tau_end=None, # sampling temperature (annealed to tau_end)
              length_cost=0.0, zipf=None, hard=False,
              reset_receiver=None, seed=0)

def train(train_pool, **kw):
    cfg = {**DEFAULT, **kw}
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    S = SeqSender(cfg["V"], cfg["L"], cfg["eos"]); R = SeqReceiver(cfg["V"])
    critic = nn.Linear(N_IN, 1) # used if baseline == "critic"
    new_opt = lambda: torch.optim.Adam(
        [{"params": S.parameters(), "lr": cfg["lr_S"]},
         {"params": R.parameters(), "lr": cfg["lr_R"]},
         {"params": critic.parameters(), "lr": 1e-2}])
    opt = new_opt()
    weights = zipf_weights(train_pool, cfg["zipf"], cfg["seed"]) if cfg["zipf"] else None
    b, log = 0.0, []
    for step in range(cfg["steps"]):
        frac = step / cfg["steps"]
        beta = cfg["beta"] if cfg["beta_end"] is None else \
            cfg["beta"] + frac * (cfg["beta_end"] - cfg["beta"])
        tau = cfg["tau"] if cfg["tau_end"] is None else \
            cfg["tau"] + frac * (cfg["tau_end"] - cfg["tau"])
        if cfg["reset_receiver"] and step > 0 and step % cfg["reset_receiver"] == 0:
            R = SeqReceiver(cfg["V"]); opt = new_opt() # a new listener
        cands, t = sample_batch(train_pool, cfg["batch"], cfg["K"], weights, cfg["hard"])
        x = one_hot(cands); xt = x[torch.arange(len(t)), t]
        m, logpS, entS, length = S(xt, tau=tau)
        a, piR = R(m, length, x)
        success = (a == t).float()
        r = success - cfg["length_cost"] * length.float()
        if cfg["baseline"] == "mean":
            base = b
        elif cfg["baseline"] == "critic":
            base = critic(xt).squeeze(-1)
        else:
            base = 0.0
        adv = r - (base.detach() if torch.is_tensor(base) else base)
        loss = -(adv * (logpS + piR.log_prob(a))).mean() - beta * entS.mean()
        if cfg["baseline"] == "critic":
            loss = loss + F.mse_loss(base, r)
        opt.zero_grad(); loss.backward(); opt.step()
        b = 0.99 * b + 0.01 * r.mean().item()
        if step % 100 == 0:
            log.append(dict(step=step, success=success.mean().item(),
                          length=length.float().mean().item()))
    return S, R, pd.DataFrame(log)

# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def messages(S, objs=OBJECTS):
    """Greedy message of the sender for each object (tuples, EOS/padding removed)."""
    m, _, _, length = S(one_hot(torch.tensor(objs)), greedy=True)
    return {o: tuple(m[i, :length[i]].tolist()) for i, o in enumerate(objs)}

@torch.no_grad()
def evaluate(S, R, pool, n_games=1000, K=5, hard=False, run=0, split="seen"):
    """One row per test game: run, split, correct (0 or 1)."""
    cands, t = sample_batch(pool, n_games, K, hard=hard, distractor_pool=OBJECTS)
    x = one_hot(cands)
    m, _, _, length = S(x[torch.arange(n_games), t], greedy=True)
    a, _ = R(m, length, x, greedy=True)
    return pd.DataFrame(dict(run=run, split=split, correct=(a == t).int().numpy()))

def edit_distance(u, v):
    d = list(range(len(v) + 1))
    for i, x in enumerate(u, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(v, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]

def topsim(lex):
    """Spearman correlation between meaning and message distances."""
    objs = list(lex)
    mean_d, msg_d = [], []
    for o1, o2 in itertools.combinations(objs, 2):
        mean_d.append(sum(a != b for a, b in zip(o1, o2)))
        msg_d.append(edit_distance(lex[o1], lex[o2]))
    return spearmanr(mean_d, msg_d).correlation

def usage(lex):
    """Number of distinct messages and entropy (bits) of their use."""
    c = Counter(lex.values()); p = np.array(list(c.values())) / len(lex)
    return len(c), -(p * np.log2(p)).sum()

# ---------------------------------------------------------------- Lewis game (Track B)
def lewis_success(thS, thR, prior):
    """Expected success of the greedy policies."""
    with torch.no_grad():
        mS, aR = thS.argmax(1), thR.argmax(1)
        return (prior * (aR[mS] == torch.arange(len(prior))).float()).sum().item()

def train_lewis(prior, steps=3000, batch=64, lr=0.05, beta=0.0, baseline=True,
                seed=0, curve=False):
    """n x n x n Lewis game with tabular softmax policies. Returns the final
    success, and with curve=True also the success every 500 steps."""
    torch.manual_seed(seed)
    n = len(prior); prior = torch.tensor(prior, dtype=torch.float)
    thS = torch.zeros(n, n, requires_grad=True) # state -> message logits
    thR = torch.zeros(n, n, requires_grad=True) # message -> act logits
    opt = torch.optim.SGD([thS, thR], lr=lr); b = 0.0; hist = []
    for step in range(steps):
        if step % 500 == 0:
            hist.append(lewis_success(thS, thR, prior))
        t = torch.multinomial(prior, batch, replacement=True)
        piS = Categorical(logits=thS[t]); m = piS.sample()
        piR = Categorical(logits=thR[m]); a = piR.sample()
        r = (a == t).float()
        loss = -((r - b) * (piS.log_prob(m) + piR.log_prob(a))).mean() \
               - beta * piS.entropy().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if baseline: b = 0.99 * b + 0.01 * r.mean().item()
    final = lewis_success(thS, thR, prior)
    return (final, hist) if curve else final
