# Optional exercise C(a) — Noisy channel

We keep the default fixed-length referential game (three symbols, vocabulary of ten) and compare `ε=0`, `0.05` and `0.1`. Before the receiver reads a message, each symbol independently has probability `ε` of being replaced by a uniform draw from the vocabulary. The draw may reproduce the original symbol, so the probability that a position actually changes is `0.9ε`. We use the same noise level in training and evaluation. All groups use seeds 0–4 and 5,000 training steps. We reuse the five matching baseline runs for `ε=0` and train the other ten runs with the shared trainer and evaluator.

To measure redundancy, first find the object pairs whose original greedy messages are different. Delete one uniformly chosen position from both messages and ask whether they remain distinct. If a pair differs at two or more positions, the distinction survives any single deletion. We also report the proportion of all object pairs that have different original messages, since a code can retain its remaining distinctions while representing fewer objects separately.

| Replacement probability | Distinct messages | Originally separable pairs | Distinctions retained after one deletion | Seen accuracy under the assigned channel |
| --- | ---: | ---: | ---: | ---: |
| 0 | 7.6 (4–18) | 78.7% (72.3–93.2%) | 89.5% (87.2–94.0%) | 69.5% (60.3–88.3%) |
| 0.05 | 4.8 (4–7) | 76.1% (72.6–84.0%) | 89.4% (83.3–95.6%) | 62.5% (55.5–69.3%) |
| 0.10 | 5.0 (4–8) | 75.8% (72.5–86.8%) | 89.5% (87.2–94.6%) | 60.3% (55.6–71.9%) |

Values are means and ranges over five seeds. The deletion scores are almost identical on average, with overlapping ranges. These runs give little evidence that the noisier channel increased redundancy by our measure. The noisy groups use fewer distinct messages and distinguish fewer object pairs before deletion. Seen accuracy is also lower in the noisy groups, but each group is tested at its own noise level, so that comparison includes the immediate effects of testing with noise. The deletion test measures distinguishability of the sender's code, independently of the trained receiver. It does not measure receiver accuracy under a deletion.

Run `python main.py --only exC_noise` to reproduce the [per-seed results](../figures/exC_noise_runs.csv) and [summary table](../figures/exC_noise_table.csv).
