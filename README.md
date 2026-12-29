# Shaping Emergent Languages
 
Two neural agents learn to communicate in a referential game (REINFORCE).
We study which pressures make their language more human-like, and which
learning methods make them succeed more often.
 
## Install
 
Python 3.10 or later, no GPU. If `python` is not found, use `python3`.
 
```
pip install -r requirements.txt
```
 
## Run
 
| Command | What it does |
| --- | --- |
| `python main.py` | Figures and tables, from the saved results |
| `python main.py --quick` | 200 training steps per condition, to check the code |
| `python main.py --full` | Trains the runs missing from `results/`, then makes the figures |
| `python main.py --only ex1` | Some exercises only; works with the options above |
 
To train everything again, empty `results/` and use `--full`. The same seed can
give different numbers on another computer.
 
## Structure
 
```
language-games/
├── main.py                  entry point (Yiwei)
├── lg.py                    starter code of the course, unchanged
├── run.py                   conditions, training, saving and loading of the results (Yiwei)
├── metrics.py               bosdis, a measure of compositionality without positions (Peng)
├── exercises/
│   ├── ex1.py               baseline and its variability (Yiwei)
│   ├── ex2.py               what topographic similarity measures (Peng)
│   ├── ex3_zipf.py          Zipf's law and length cost (Peng)
│   ├── ex3_hard.py          hard contexts (Yiwei)
│   ├── ex3_channel.py       vocabulary size, compositionality and generalisation (Yiwei)
│   ├── ex4_lewis.py         learning methods on the Lewis game (Peng)
│   ├── ex4_ref.py           learning methods on the referential game (Yiwei)
│   ├── ex5.py               structure and stability (Peng)
│   ├── exC_noise.py         optional: noisy channel (Peng)
│   └── exC_population.py    optional: populations (Yiwei)
├── results/                 one JSON file per run: configuration, learning curve,
│                            lexicon, scores
├── figures/                 figures and tables, made by main.py
└── requirements.txt
```
 