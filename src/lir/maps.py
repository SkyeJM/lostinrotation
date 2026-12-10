"""Fit the maps and controls: centered rotation plus scale, ridge, and the control tables.

Milestone M4. Spec: Method steps 2 and 4. Stage command: ``lir fit`` (CPU).
Writes ``runs/<run_id>/maps/<direction>/``.

Built so far (M3): the rotation fit and the token table, which the layer sweep
needs. Ridge, the other controls and the stage itself come in M4.

A map sends a source state to a receiver state, with states as row vectors:

    h_rcv = mu_rcv + s * (h_src - mu_src) @ R

``R`` has shape (d_src, d_rcv) with orthonormal rows or columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

STANDARDIZE = ("none", "diag")
FIT_STREAM = 11   # keeps the draw of fit positions apart from any other use of the seed


@dataclass(frozen=True)
class RotationMap:
    mu_src: np.ndarray            # (d_src,) mean of the source fit states
    mu_rcv: np.ndarray            # (d_rcv,) mean of the receiver fit states
    rotation: np.ndarray          # (d_src, d_rcv)
    scale: float
    sd_src: np.ndarray | None = None   # per-coordinate standard deviations, when standardize is "diag"
    sd_rcv: np.ndarray | None = None

    def apply(self, states: np.ndarray) -> np.ndarray:
        """Translate source states, one per row, into the receiver's space. Returns float32."""
        z = np.asarray(states, dtype=np.float64) - self.mu_src
        if self.sd_src is not None:
            z = z / self.sd_src
        out = self.scale * (z @ self.rotation)
        if self.sd_rcv is not None:
            out = out * self.sd_rcv
        return (out + self.mu_rcv).astype(np.float32)


def _spread(centered: np.ndarray) -> np.ndarray:
    """Per-coordinate standard deviation, with 1 in place of a coordinate that never varies."""
    sd = centered.std(axis=0)
    return np.where(sd > 0, sd, 1.0)


def fit_rotation(src: np.ndarray, rcv: np.ndarray, standardize: str = "none") -> RotationMap:
    """Centered rotation plus one scale, fit on paired states with one pair per row.

    The rotation is ``U V^T`` from the thin SVD of the cross-covariance
    ``Z_src^T Z_rcv``, and the scale is the ratio of Frobenius norms
    ``|Z_rcv| / |Z_src|``. With ``standardize="diag"`` each coordinate is divided
    by its standard deviation before the rotation, and the receiver's is restored
    after it. Everything is computed in float64.
    """
    if standardize not in STANDARDIZE:
        raise ValueError(f"standardize must be one of {STANDARDIZE}, not {standardize!r}")
    src = np.asarray(src, dtype=np.float64)
    rcv = np.asarray(rcv, dtype=np.float64)
    if len(src) != len(rcv):
        raise ValueError(f"paired states must have the same number of rows: {len(src)} and {len(rcv)}")
    mu_src, mu_rcv = src.mean(axis=0), rcv.mean(axis=0)
    z_src, z_rcv = src - mu_src, rcv - mu_rcv
    sd_src = sd_rcv = None
    if standardize == "diag":
        sd_src, sd_rcv = _spread(z_src), _spread(z_rcv)
        z_src, z_rcv = z_src / sd_src, z_rcv / sd_rcv
    u, _, vt = np.linalg.svd(z_src.T @ z_rcv, full_matrices=False)
    scale = float(np.linalg.norm(z_rcv) / np.linalg.norm(z_src))
    return RotationMap(mu_src, mu_rcv, u @ vt, scale, sd_src, sd_rcv)


def select_positions(available: int, wanted: int, seed: int, key: Sequence[int] = ()) -> np.ndarray:
    """Which of ``available`` paired positions a map is fit on: all of them, or a seeded draw of ``wanted``.

    ``key`` names the draw, for example the direction and the class, so that two
    maps never share a random stream by accident and the same map always gets
    the same positions. The result is sorted, so the fit reads the states in
    corpus order.
    """
    if available <= wanted:
        return np.arange(available)
    rng = np.random.default_rng([seed, FIT_STREAM, *key])
    return np.sort(rng.choice(available, size=wanted, replace=False))


@dataclass(frozen=True)
class TokenTable:
    """A model's mean state for each token id: what token identity alone carries."""

    token_ids: np.ndarray   # (tokens,) the ids seen, in ascending order
    means: np.ndarray       # (tokens, d) each id's shrunk mean state, float32
    overall: np.ndarray     # (d,) the mean over every state, float32

    def lookup(self, token_ids: Sequence[int]) -> np.ndarray:
        """One state per id. An id never seen gets the overall mean."""
        wanted = np.asarray(token_ids, dtype=np.int64)
        if len(self.token_ids) == 0:
            return np.tile(self.overall, (len(wanted), 1))
        at = np.clip(np.searchsorted(self.token_ids, wanted), 0, len(self.token_ids) - 1)
        seen = self.token_ids[at] == wanted
        return np.where(seen[:, None], self.means[at], self.overall)


def fit_token_table(token_ids: Sequence[int], states: np.ndarray) -> TokenTable:
    """Mean state per token id, shrunk toward the overall mean.

    Each id's mean is computed as if one extra occurrence of the overall mean
    had been seen: (sum of its states + overall mean) / (count + 1).
    """
    ids = np.asarray(token_ids, dtype=np.int64)
    states = np.asarray(states)
    if len(ids) != len(states):
        raise ValueError(f"one token id per state: {len(ids)} ids and {len(states)} states")
    overall = states.mean(axis=0, dtype=np.float64)
    order = np.argsort(ids, kind="stable")
    unique, starts, counts = np.unique(ids[order], return_index=True, return_counts=True)
    sums = np.add.reduceat(states[order].astype(np.float64), starts, axis=0)
    means = (sums + overall) / (counts[:, None] + 1)
    return TokenTable(unique, means.astype(np.float32), overall.astype(np.float32))

