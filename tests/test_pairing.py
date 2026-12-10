"""Position pairing across tokenizers (M2).

``pair_positions`` is a port of TransLatent's function. The tests check it
against the upstream test case, against a slow reading of the spec's rule, and
against the upstream package where that is installed.
"""

import numpy as np
import pytest

from lir.pairing import pair_document, pair_positions


def random_spans(rng, length):
    """A start position, then tokens that cover ``length`` characters with no gaps or overlaps."""
    cuts = np.sort(rng.choice(np.arange(1, length), size=int(rng.integers(1, max(2, length // 3))), replace=False))
    edges = [0, *cuts.tolist(), length]
    return [(0, 0)] + list(zip(edges[:-1], edges[1:]))


def by_the_rule(spans_a, spans_b):
    """The spec's sentence, read slowly: each B position takes the last A position whose token
    ends at or before the end of B's token. Position 0 of either model never pairs."""
    ia, ib = [], []
    for j in range(1, len(spans_b)):
        ends_in_time = [i for i in range(1, len(spans_a)) if spans_a[i][1] <= spans_b[j][1]]
        if ends_in_time:
            ia.append(ends_in_time[-1])
            ib.append(j)
    return ia, ib


def test_upstream_case():
    # From TransLatent's own test. A splits "hello world" as "hel|lo| world" and B as "hello| wor|ld".
    a = [(0, 0), (0, 3), (3, 5), (5, 11)]
    b = [(0, 0), (0, 5), (5, 9), (9, 11)]
    ia, ib = pair_positions(a, b)
    assert ia.tolist() == [2, 2, 3] and ib.tolist() == [1, 2, 3]


def test_matches_the_rule_on_random_tokenizations():
    rng = np.random.default_rng(0)
    for _ in range(300):
        length = int(rng.integers(4, 60))
        a, b = random_spans(rng, length), random_spans(rng, length)
        ia, ib = pair_positions(a, b)
        assert (ia.tolist(), ib.tolist()) == by_the_rule(a, b)
        assert 0 not in ia and 0 not in ib
        assert np.all(np.diff(ib) > 0) and np.all(np.diff(ia) >= 0)


def test_a_position_with_nothing_read_yet_stays_unpaired():
    a = [(0, 0), (0, 5)]            # A reads "hello" in one token
    b = [(0, 0), (0, 2), (2, 5)]    # B reads "he" first: A has finished no token by then
    pairing = pair_document(a, b)
    assert pairing.pos_rcv.tolist() == [2] and pairing.pos_src.tolist() == [1]
    assert pairing.n_rcv == 2 and pairing.share == 0.5


def test_exact_marks_tokens_that_end_together():
    a = [(0, 0), (0, 3), (3, 5), (5, 11)]
    b = [(0, 0), (0, 5), (5, 9), (9, 11)]
    pairing = pair_document(a, b)
    # "hello" ends with "lo"; " wor" ends inside " world"; "ld" ends with " world".
    assert pairing.exact.tolist() == [True, False, True]
    assert pairing.share == 1.0


def test_pairing_is_not_symmetric():
    a = [(0, 0), (0, 3), (3, 5), (5, 11)]
    b = [(0, 0), (0, 5), (5, 9), (9, 11)]
    back = pair_document(b, a)  # now A's positions are the receivers
    assert back.pos_rcv.tolist() == [2, 3] and back.pos_src.tolist() == [1, 3]


def test_agrees_with_translatent_on_20_documents():
    translatent = pytest.importorskip("translatent")
    rng = np.random.default_rng(1)
    for _ in range(20):
        length = int(rng.integers(200, 1200))
        a, b = random_spans(rng, length), random_spans(rng, length)
        mine, theirs = pair_positions(a, b), translatent.pair_positions(a, b)
        assert np.array_equal(mine[0], theirs[0]) and np.array_equal(mine[1], theirs[1])
