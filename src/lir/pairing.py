"""Pair token positions across the two tokenizers.

Milestone M2. Spec: Method step 1.

``pair_positions`` is ported from TransLatent, file ``src/translatent/align_text.py``
at commit 3ce7836c294ac3db888aa0ac36947197a17debec (2026-12-08),
https://github.com/poloclub/TransLatent. Its behaviour is kept exactly. TransLatent
is MIT-licensed, and its notice follows.

    MIT License

    Copyright (c) 2026 The TransLatent authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def pair_positions(offsets_a, offsets_b):
    """Pair each token of B with the last token of A that ends at or before it.

    offsets_a, offsets_b: (n, 2) arrays of character (start, end) for each token, as returned by a tokenizer with
    return_offsets_mapping=True. Position 0 of each sequence is a start token or the first token of the document.
    It is never paired, because its state is an outlier in most models.

    Returns two integer arrays (ia, ib) of the same length: position ia[k] of A pairs with position ib[k] of B.
    A position of B pairs only when A has a token ending inside B's token or before it, and after A's position 0.
    """
    offsets_a, offsets_b = np.asarray(offsets_a), np.asarray(offsets_b)
    # the furthest character A has read by each of its positions
    end_a = offsets_a[:, 1].astype(np.int64).copy()
    end_a[0] = -1
    read_a = np.maximum.accumulate(end_a)
    # B's token may extend up to where its next token starts
    end_b = offsets_b[:, 1].astype(np.int64)
    limit = end_b.copy()
    limit[:-1] = np.minimum(end_b[:-1], offsets_b[1:, 0])
    match = np.searchsorted(read_a, limit, side="right") - 1
    ok = match >= 1
    ok[0] = False
    ib = np.nonzero(ok)[0]
    return match[ib], ib


# Everything below is this project's own code, not part of the port.


@dataclass(frozen=True)
class Pairing:
    """The paired positions of one document, source to receiver."""

    pos_src: np.ndarray   # the source position each paired receiver position reads from
    pos_rcv: np.ndarray   # the paired receiver positions, ascending
    exact: np.ndarray     # True where both tokens end at the same character
    n_rcv: int            # receiver positions that could have paired: all but position 0

    @property
    def share(self) -> float:
        return len(self.pos_rcv) / self.n_rcv if self.n_rcv else 0.0


def pair_document(spans_src, spans_rcv) -> Pairing:
    """Pair one document's receiver positions with source positions and mark the exact ones.

    Position 0 of either model is never paired.
    """
    spans_src, spans_rcv = np.asarray(spans_src, dtype=np.int64), np.asarray(spans_rcv, dtype=np.int64)
    pos_src, pos_rcv = pair_positions(spans_src, spans_rcv)
    exact = spans_src[pos_src, 1] == spans_rcv[pos_rcv, 1]
    return Pairing(pos_src.astype(np.int64), pos_rcv.astype(np.int64), exact, len(spans_rcv) - 1)
