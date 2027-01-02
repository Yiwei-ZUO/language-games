# Exercise 5 — Structure and stability

## 5(a) — Does entropy regularisation change the code?

We chose the entropy bonus `β=0.01` because it gave the best accuracy in our referential-game comparison in Exercise 4(d). Across the 10 seeds in that exercise, seen accuracy rose from 67.6% to 81.1% and its standard deviation fell from 0.100 to 0.072. We then asked whether the same method also improves the structure of the messages.

We use the same five seeds (0–4) at each hard-game fraction `p` and keep the training budget fixed at 5,000 steps. At each `p`, the entropy bonus is the only training change. The two combinations at `p=0.25` and `p=0.5` required 10 new runs. We reuse the other four groups from Exercises 1, 3(d) and 4(d). Every model is evaluated on ordinary and hard games with seen and held-out targets.

| Hard-game fraction | Distinct messages | TopSim | BOSDIS | Hard-game accuracy on seen targets |
| --- | ---: | ---: | ---: | ---: |
| 0 | 7.6 → 18.8 | 0.497 → 0.427 | 0.524 → 0.294 | 30.8% → 38.4% |
| 0.25 | 7.6 → 39.2 | 0.403 → 0.368 | 0.272 → 0.152 | 36.6% → 61.4% |
| 0.5 | 7.4 → 30.4 | 0.275 → 0.171 | 0.370 → 0.178 | 43.5% → 56.3% |

Values are means without and with the bonus. The [paired results](../figures/ex5_a_pairs.csv) and [summary table](../figures/ex5_a_table.csv) give the full spread across seeds. The bonus increased the mean number of distinct messages and reduced both mean compositionality scores at every hard-game fraction. At `p=0.25`, hard-game seen accuracy improved for all five seeds, with gains from 8.4 to 37.7 percentage points. Hard-game accuracy on held-out targets changed from 47.5% to 45.4% on average. At `p=0.5`, the hard-game seen accuracy changes ranged from −46.9 to +38.0 percentage points. The benefit to communication depends on the evaluation and can vary substantially by seed.

## 5(b) — Does the length cost change reliability?

We chose `c=0.001` because it gave the largest observed BOSDIS gain among the length costs tested in Exercise 3(b). We use BOSDIS as the main measure because Exercise 2 showed that reordering the same symbols can change TopSim. We report TopSim too. Its largest gain in the cost sweep was at `c=0.002`, where BOSDIS fell. We compare `c=0.001` with `c=0` at the same Zipf exponent `s=0.5` using the same seeds 0–4. A run counts as collapsed if it uses one message for every object.

| Length cost | Mean BOSDIS | Mean TopSim | Mean accuracy under the shared prior | Accuracy SD | Collapsed runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.337 | 0.377 | 62.6% | 13.4 percentage points | 0/5 |
| 0.001 | 0.415 | 0.404 | 63.8% | 15.1 percentage points | 0/5 |

Both composition scores increased on average, with seed-level variation. The paired BOSDIS differences ranged from −0.383 to +0.477. Accuracy ranged from 39.7% to 73.2% without the cost and from 39.1% to 78.1% with it. These runs give little evidence that the length cost improves reliability. The comparison reuses the runs on which the cost was selected, so the structural gain is exploratory. See the [stability table](../figures/ex5_b_table.csv) for the score ranges.

## 5(c) — What we can conclude

- **Code structure.** The small length cost increased both composition scores in this comparison. The broader Zipf experiment showed shorter messages at moderate costs, with little evidence that frequent targets consistently received shorter messages. We distinguish these two kinds of efficiency.
- **Learning success.** Entropy regularisation increased accuracy on the default referential game and on seen hard targets at `p=0.25`, while both mean composition scores fell. Hard contexts also improved accuracy on held-out hard games in Exercise 3(d), with no comparable gain in the two composition scores. The higher learning rate improved success at 3,000 steps in the Lewis game, which is a separate setting.
- **Both.** The `c=0.001` group had higher composition scores and slightly higher mean accuracy. With only five seeds and a wider accuracy spread, this is a candidate for both effects and needs confirmation on fresh seeds.

We trust the apparent absence of collapse under the two length costs least. Zero collapses in five runs leaves a one-sided 95% upper bound of about 45% on the collapse probability. If we want that upper bound below 10%, and no further runs collapse, we would need 29 seeds per condition, or **24 more per condition**. This follows from `0.9^29 < 0.05`. The target of 10% is a planning choice. The calculation bounds each condition's collapse rate separately.

Run `python main.py --only ex5` from the repository root to reproduce the tables. The combined conditions are defined in the exercise and use the shared training and evaluation functions.
