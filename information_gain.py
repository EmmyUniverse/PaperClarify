"""PaperClarify IG module (owner: C).

Uniform prior over candidate intents + deterministic slot answers:
IG = H(I) - E[H(I|answer)] = entropy of the slot-value distribution (bits).
"""
from __future__ import annotations

import math
from collections import Counter


def entropy(counts) -> float:
    """Shannon entropy (bits) of a distribution given as counts."""
    n = sum(counts)
    return -sum(c / n * math.log2(c / n) for c in counts if c > 0)


def information_gain(intents: list, slot: str) -> float:
    """IG (bits) of asking about `slot` over the candidate `intents`.

    Raises ValueError for an empty intent list and KeyError if any intent lacks `slot`.
    """
    if not intents:
        raise ValueError("intents is empty")
    missing = [i for i, it in enumerate(intents) if slot not in it]
    if missing:
        raise KeyError(f"slot '{slot}' missing in intents at index {missing}")
    n = len(intents)
    groups = Counter(str(it[slot]) for it in intents)
    h_prior = math.log2(n)
    h_post = sum(c / n * math.log2(c) for c in groups.values())
    return max(0.0, h_prior - h_post)  # -0.0 / tiny negatives -> 0.0
