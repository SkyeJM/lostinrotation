"""Token classes and covariates for the token table.

Milestone M5. Spec: Metrics > Features.

Every feature is read from the document's text and a token's character span,
so nothing here needs a tokenizer. Both tokenizers put a leading space inside
the token's span (`` world`` is one span), so a token's own first character is
the first one after any leading whitespace.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# In matching order: a token gets the first class that fits.
TOKEN_CLASSES = ("whitespace", "digit", "symbol", "cap_word", "word", "piece", "other")
FREQ_BINS = 5


def _first(text: str, start: int, end: int) -> tuple[str, int]:
    """The token's text after any leading whitespace, and where that begins in the document."""
    core = text[start:end].lstrip()
    return core, end - len(core)


def is_word_start(text: str, start: int, end: int) -> bool:
    """Whether the token begins a word: its first character is a letter or digit and the one before it is not."""
    core, at = _first(text, start, end)
    if not core or not core[0].isalnum():
        return False
    return at == 0 or not text[at - 1].isalnum()


def token_class(text: str, start: int, end: int) -> str:
    """The token's class, by first match on its text.

    ``whitespace``; ``digit``, if it contains a digit; ``symbol``, if it has no
    letter or digit; ``cap_word``, if it starts a word with a capital letter;
    ``word``, if it starts a word in lower case; ``piece``, if it continues a
    word; ``other``. A token that starts with a symbol and goes on with letters,
    a word in a script without case and a token with an empty span are ``other``.
    """
    token = text[start:end]
    core, at = _first(text, start, end)
    if not token:
        return "other"
    if not core:
        return "whitespace"
    if any(ch.isdigit() for ch in token):
        return "digit"
    if not any(ch.isalnum() for ch in token):
        return "symbol"
    if core[0].isalpha():
        if at == 0 or not text[at - 1].isalnum():
            if core[0].isupper():
                return "cap_word"
            if core[0].islower():
                return "word"
            return "other"
        return "piece"
    return "other"


def token_features(text: str, starts: Sequence[int], ends: Sequence[int]) -> dict[str, np.ndarray]:
    """``token_class``, ``is_word_start`` and ``n_chars`` for a document's tokens, from their spans."""
    spans = [(int(a), int(b)) for a, b in zip(starts, ends)]
    return {
        "token_class": np.array([token_class(text, a, b) for a, b in spans], dtype=object),
        "is_word_start": np.array([is_word_start(text, a, b) for a, b in spans], dtype=bool),
        "n_chars": np.array([b - a for a, b in spans], dtype=np.int16),
    }


@dataclass(frozen=True)
class FrequencyBins:
    """Each seen token id's frequency bin, 1 for the rarest fifth of the text to 5 for the commonest."""

    token_ids: np.ndarray   # the ids seen, ascending
    bins: np.ndarray        # (ids,) int8, 1 to FREQ_BINS

    def lookup(self, token_ids: Sequence[int]) -> np.ndarray:
        """One bin per id, with 0 for an id never seen."""
        wanted = np.asarray(token_ids, dtype=np.int64)
        if len(self.token_ids) == 0:
            return np.zeros(len(wanted), dtype=np.int8)
        at = np.clip(np.searchsorted(self.token_ids, wanted), 0, len(self.token_ids) - 1)
        return np.where(self.token_ids[at] == wanted, self.bins[at], 0).astype(np.int8)


def frequency_bins(token_ids: Sequence[int]) -> FrequencyBins:
    """Quintiles of each id's count, weighted by occurrence.

    Every token of the text is one observation whose value is the count of its
    id. An id's bin is the fifth of those observations its count falls in, taken
    at the middle of its tie group, so ids with equal counts share a bin and a
    higher count never gets a lower bin. Each bin then holds about a fifth of
    the text's tokens. Counting each id once instead would put most ids in a
    bin with a count of 1 and most tokens in the top bin.
    """
    ids, counts = np.unique(np.asarray(token_ids, dtype=np.int64), return_counts=True)
    if len(ids) == 0:
        return FrequencyBins(ids, np.zeros(0, dtype=np.int8))
    values, group = np.unique(counts, return_inverse=True)      # the distinct counts, ascending
    mass = np.bincount(group, weights=counts)                   # tokens whose id has each count
    upper = np.cumsum(mass) / mass.sum()
    middle = upper - mass / mass.sum() / 2
    bin_of_count = np.minimum(FREQ_BINS, 1 + np.floor(middle * FREQ_BINS)).astype(np.int8)
    return FrequencyBins(ids, bin_of_count[group])
