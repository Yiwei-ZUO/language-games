"""Exercise 2: what does topographic similarity see?"""

from itertools import product
from random import Random

import pandas as pd

import lg
import run
from metrics import bosdis

RUNS = {"baseline": range(10)}
Lexicon = dict[tuple[int, ...], tuple[int, ...]]


def make_lexicons() -> dict[str, Lexicon]:
    """Build four codes with length-three messages and a vocabulary of ten.

    Returns:
        A dictionary mapping each code name to its object-to-message lexicon.
    """
    # Use 0–3 for colour and 4–6 for size in both compositional codes.
    # This gives (3, red, small) the message (3, 0, 4) before swapping.
    # The separate ranges keep the message decodable when the order changes.
    compositional: Lexicon = {
        (digit, colour, size): (digit, colour, size + 4)
        for digit, colour, size in lg.OBJECTS
    }
    # Swap colour and size for odd digits while keeping each object's symbol counts.
    scrambled: Lexicon = {}
    for obj, message in compositional.items():
        digit, colour, size_symbol = message
        scrambled[obj] = (digit, size_symbol, colour) if digit % 2 else message

    # A fixed seed makes the random codes reproducible.
    rng = Random(0)
    # Sampling without replacement gives each object a distinct holistic message.
    messages = list(product(range(10), repeat=3))
    holistic: Lexicon = dict(zip(lg.OBJECTS, rng.sample(messages, len(lg.OBJECTS))))

    # Give five randomly chosen objects their own messages and pool the rest.
    pooling: Lexicon = dict.fromkeys(lg.OBJECTS, (0, 0, 0))
    for symbol, obj in enumerate(rng.sample(lg.OBJECTS, 5), start=1):
        pooling[obj] = (0, 0, symbol)

    return {
        "compositional": compositional,
        "scrambled": scrambled,
        "holistic": holistic,
        "pooling": pooling,
    }


def score_lexicon(lexicon: Lexicon) -> dict[str, int | float]:
    """Measure vocabulary use and compositionality for one code.

    Args:
        lexicon: Maps each (digit, colour, size) tuple to its message tuple.

    Returns:
        The number of distinct messages, the TopSim score and the BOSDIS score.
    """
    n_messages, _ = lg.usage(lexicon)
    # With one message, all message distances are zero and TopSim is undefined.
    return {
        "n_messages": n_messages,
        "topsim": lg.topsim(lexicon) if n_messages > 1 else float("nan"),
        "bosdis": bosdis(lexicon),
    }


def main() -> None:
    """Print and save the comparison table for the four codes and 10 runs.

    Returns:
        None. Results are saved in figures/ex2_table.csv.
    """
    lexicons = make_lexicons()
    # Use the saved baseline lexicons so every row goes through the same scoring code.
    for result in run.load_runs(RUNS):
        lexicons[f"baseline_seed{result['seed']}"] = result["lexicon"]

    scores = {name: score_lexicon(lexicon) for name, lexicon in lexicons.items()}
    table = pd.DataFrame.from_dict(scores, orient="index").rename_axis("lexicon")
    table.to_csv(run.FIGURES / "ex2_table.csv", float_format="%.4f")
    print(table.round(4).to_string())
