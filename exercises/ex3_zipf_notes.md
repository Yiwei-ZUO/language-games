# Exercise 3(a–c) — Zipfian priors and message length

## Experimental setup

All conditions use variable-length messages with `V=11`, `L=6` and `0` as the end-of-message symbol (EOS). In 3(a), we vary the Zipf exponent `s` and leave the length cost at zero. In 3(b), we fix `s=0.5` and vary the cost `c`. The `s=0.5, c=0` runs serve both comparisons. Each reported condition uses seeds 0–4 and the starter code's budget of 5,000 training steps per seed.

- **Accuracy.** `acc_seen` and `acc_unseen` use the shared runner's uniform evaluation with seen and held-out targets, respectively. `acc_prior` is a separate evaluation under the training prior for the skewed conditions. The runner does not record a separate `acc_prior` for the uniform condition. With five candidates, chance accuracy is 20%.
- **Length and abbreviation.** Use the 100 training objects, matching each object's probability under that run's prior to the length of its greedy message. Count EOS when sent because the starter reward charges for it. A negative Spearman correlation means frequent targets tend to have shorter messages. A smaller mean length alone shows compression. If frequency or length is constant, Spearman correlation is undefined.
- **Code structure.** Count distinct messages and compute message entropy, TopSim and BOSDIS over all 120 objects. Strip the terminal EOS for these measures. For the frequency plots in 3(b), use seed 0 at every cost so that all five panels have the same object-to-frequency assignment. Use the per-seed table and the condition ranges to assess variability.

## 3(a) — Can the agents still communicate?

| Zipf exponent | Uniform accuracy on seen targets | Accuracy under the training prior | Distinct messages |
| --- | ---: | ---: | ---: |
| 0 | 67.7% (61.3–76.5%) | — | 5–40 |
| 0.5 | 62.2% (35.3–72.7%) | 62.6% (39.7–73.2%) | 2–10 |
| 1 | 19.9% (18.6–21.5%) | 25.9% (23.0–28.9%) | 1–2 |

Accuracy cells give the mean and range across five seeds. The agents can communicate under the uniform and moderately skewed priors, although performance varies more at `s=0.5`. At `s=1`, uniform accuracy on seen targets is close to chance, and the codes use only one or two messages. Accuracy is slightly higher on games drawn from that prior, with limited evidence of communication across the full object set.

## 3(b) — Does a length cost produce abbreviation?

| Cost | Accuracy under `s=0.5` | Mean length | Spearman ρ | Seeds with defined ρ |
| --- | ---: | ---: | ---: | ---: |
| 0 | 62.6% (39.7–73.2%) | 3.82 (2.82–6.00) | +0.086 (+0.030 to +0.135) | 4/5 |
| 0.001 | 63.8% (39.1–78.1%) | 3.72 (2.48–6.00) | +0.046 (−0.014 to +0.094) | 4/5 |
| 0.002 | 67.6% (63.0–70.9%) | 3.27 (2.55–3.78) | +0.035 (−0.055 to +0.127) | 5/5 |
| 0.005 | 67.1% (60.2–77.8%) | 3.14 (2.27–3.85) | +0.031 (−0.042 to +0.079) | 5/5 |
| 0.01 | 29.7% (19.2–65.1%) | 1.42 (1.00–3.09) | +0.015 (only one seed) | 1/5 |

Values give the mean and range across seeds. The correlation summary includes only seeds where it is defined. Without a cost, the four defined correlations are positive. Moderate costs shorten messages on average. The correlations do not become consistently negative, so these runs provide little evidence for frequency-based abbreviation.

At `c=0.01`, four seeds send EOS immediately for every object and their accuracy is near chance. Seed 2 still reaches 65.1% under the training prior with a mean length of 3.09. A higher penalty rewards ending the message early, and during learning the agents can settle on a short message that gives the receiver no distinguishing information. The surviving run shows that a useful code is still possible at this cost.

## 3(c) — Literature and a possible implementation

Rita, Chaabouni and Dupoux (2020) pair a speaker that is penalised for long messages with an **impatient listener**. Their listener predicts after every symbol during training. The loss averages cross-entropy over the valid prefixes, so the model is encouraged to identify the target early. At evaluation the paper uses the prediction at EOS. [LazImpa, sections 2.1.2 and 2.2](https://aclanthology.org/2020.conll-1.26.pdf#page=3)

In the course game, the receiver LSTM already produces a hidden state at every message position. Apply the same candidate scorer to each of those states, then average the cross-entropy against the true candidate over positions up to and including EOS. Exclude padding. Train the receiver with this loss and use its detached negative value, minus the length penalty, as the sender's reward in REINFORCE. The final valid prediction can still be used for accuracy. This is the proposed adaptation for 3(c), whose implementation is optional.

## Reproduce the results

Run `python main.py --only ex3_zipf` from the repository root to regenerate the two tables and the plot from the 35 saved runs. Add `--full` to train any missing runs. The per-run table includes all composition scores and the condition table shows their spread across seeds.
