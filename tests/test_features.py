"""Token classes and covariates (M5). Spec: Metrics > Features."""

import numpy as np
import pytest

from lir.features import FREQ_BINS, TOKEN_CLASSES, frequency_bins, is_word_start, token_class, token_features

# A passage cut the way the two tokenizers cut text: a leading space sits inside the token's span.
TEXT = "Hello world, it's 2024!  The cafés (résumé)\nA1 日本語"
TOKENS = [
    ("Hello", "cap_word", True),      # starts the document
    (" world", "word", True),
    (",", "symbol", False),
    (" it", "word", True),
    ("'s", "other", False),           # starts with a symbol and goes on with a letter
    (" ", "whitespace", False),
    ("20", "digit", True),
    ("24", "digit", False),           # continues a number
    ("!", "symbol", False),
    ("  ", "whitespace", False),
    ("The", "cap_word", True),
    (" c", "word", True),
    ("af", "piece", False),
    ("és", "piece", False),           # a letter with an accent is a letter
    (" (", "symbol", False),
    ("rés", "word", True),            # a bracket ends the word before it
    ("umé", "piece", False),
    (")\n", "symbol", False),
    ("A1", "digit", True),            # the first match wins: it contains a digit
    (" 日本", "other", True),          # starts a word in a script without case
    ("語", "piece", False),
]


def spans():
    out, at = [], 0
    for token, _, _ in TOKENS:
        assert TEXT[at:at + len(token)] == token, (token, TEXT[at:at + len(token)])
        out.append((at, at + len(token)))
        at += len(token)
    assert at == len(TEXT)
    return out


def test_every_token_gets_the_first_class_that_fits():
    for (a, b), (token, expected, _) in zip(spans(), TOKENS):
        assert token_class(TEXT, a, b) == expected, token
    assert {expected for _, expected, _ in TOKENS} == set(TOKEN_CLASSES)
    assert token_class(TEXT, 5, 5) == "other"                      # an empty span


def test_word_starts():
    for (a, b), (token, _, expected) in zip(spans(), TOKENS):
        assert is_word_start(TEXT, a, b) == expected, token
    assert not is_word_start(TEXT, 5, 5)


def test_features_of_a_document():
    starts, ends = zip(*spans())
    features = token_features(TEXT, starts, ends)
    assert features["token_class"].tolist() == [expected for _, expected, _ in TOKENS]
    assert features["is_word_start"].tolist() == [expected for _, _, expected in TOKENS]
    assert features["n_chars"].tolist() == [len(token) for token, _, _ in TOKENS]
    assert features["is_word_start"].dtype == bool and features["n_chars"].dtype == np.int16


def test_frequency_bins_follow_the_counts():
    # Counts 50, 20 and 10, then five ids seen twice and ten ids seen once: 100 tokens in all.
    ids = [0] * 50 + [1] * 20 + [2] * 10 + [i for i in range(3, 8) for _ in range(2)] + list(range(8, 18))
    bins = frequency_bins(ids)
    assert bins.token_ids.tolist() == list(range(18)) and bins.bins.dtype == np.int8
    # The middle of each tie group on the scale of all tokens: .05, .15, .25, .40 and .75.
    assert bins.lookup([8, 17]).tolist() == [1, 1] and bins.lookup([3, 7]).tolist() == [1, 1]
    assert bins.lookup([2]).tolist() == [2] and bins.lookup([1]).tolist() == [3] and bins.lookup([0]).tolist() == [4]
    assert bins.lookup([99, -1, 18]).tolist() == [0, 0, 0]          # never seen
    assert frequency_bins([]).lookup([3]).tolist() == [0]


def test_frequency_bins_split_the_text_into_fifths():
    rng = np.random.default_rng(0)
    ids = rng.zipf(1.3, 40000)
    ids = ids[ids < 5000]
    bins = frequency_bins(ids)
    counts = np.array([(ids == i).sum() for i in bins.token_ids])
    order = np.argsort(counts, kind="stable")
    assert (np.diff(bins.bins[order]) >= 0).all()                    # a higher count never gets a lower bin
    for count in np.unique(counts):
        assert len(set(bins.bins[counts == count])) == 1             # equal counts share a bin
    share = np.bincount(bins.lookup(ids), minlength=FREQ_BINS + 1) / len(ids)
    assert share[0] == 0 and share[1:].sum() == pytest.approx(1)
    assert set(np.unique(bins.bins)) <= set(range(1, FREQ_BINS + 1))
    assert share[1:].max() < 0.45                                    # no bin swallows the text
    # Counting each id once would put most ids at a count of 1 and most tokens in the top bin.
    assert (counts == 1).mean() > 0.4
