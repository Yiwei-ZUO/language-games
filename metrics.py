"""Compositionality metrics for object-to-message lexicons."""

from collections import Counter
from collections.abc import Hashable, Iterable
from math import log2


def _entropy(values: Iterable[Hashable]) -> float:
    """Compute Shannon entropy from observed frequencies.

    Args:
        values: Discrete observations, such as symbol counts or
            (attribute value, count) pairs.

    Returns:
        The entropy in bits.
    """
    frequencies = Counter(values)
    total = sum(frequencies.values())
    probabilities = (frequency / total for frequency in frequencies.values())
    return -sum((p * log2(p) for p in probabilities), start=0.0)


def bosdis(lexicon: dict[tuple[int, ...], tuple[int, ...]]) -> float:
    """Bag-of-symbols disentanglement (Chaabouni et al., 2020, Eq. 2).

    Args:
        lexicon: Maps each object tuple (e.g. digit, colour, size) to its
            message tuple. Each object must have at least two attributes.
            Remove the end-of-message marker before calling this function
            if it should be excluded from the symbol counts.

    Returns:
        A score from 0 to 1, or NaN if no symbol's count varies across objects.
    """
    # Group the object values by attribute so we can score each attribute separately.
    attributes = list(zip(*lexicon))
    attribute_entropies = [_entropy(values) for values in attributes]

    # Count occurrences of each symbol. Counter returns zero for an absent symbol.
    messages = [Counter(message) for message in lexicon.values()]
    symbols = sorted({symbol for message in messages for symbol in message})

    scores = []
    for symbol in symbols:
        counts = [message[symbol] for message in messages]
        count_entropy = _entropy(counts)
        if count_entropy == 0:
            continue  # This symbol's count is the same in every message.

        # Mutual information: I(A; N) = H(A) + H(N) - H(A, N).
        information = [
            attr_entropy + count_entropy - _entropy(zip(values, counts))
            for values, attr_entropy in zip(attributes, attribute_entropies)
        ]
        # Compare the two best attributes and divide their gap by the count entropy.
        # A large score means the symbol mainly tells us about one attribute.
        best, second = sorted(information, reverse=True)[:2]
        scores.append((best - second) / count_entropy)

    # Average only over symbols whose counts vary across objects.
    if not scores:
        return float("nan")
    return min(1.0, sum(scores) / len(scores))  # Bound rounding error.
