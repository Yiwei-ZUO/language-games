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

## Files

| File | Content |
| --- | --- |
| `main.py` | Entry point |
| `lg.py` | Starter code of the course, unchanged |
| `run.py` | Conditions, training, saving and loading of the results |
| `exercises/` | One file per exercise |
| `results/` | One file per run: configuration, learning curve, lexicon, scores |
| `figures/` | Figures and tables |
