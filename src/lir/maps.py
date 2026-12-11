"""Fit the maps and controls: centered rotation plus scale, ridge, and the control tables.

Milestone M4. Spec: Method steps 2 and 4. Stage command: ``lir fit`` (CPU).

Writes under ``runs/<run_id>/maps/<direction>/``:

- ``pairs.parquet``: every paired position of every document, with the rows of
  the two states in their ``.npy`` files and the ``exact`` flag.
- ``global.npz``, ``pooled.npz`` and ``local_<class>.npz``: rotation maps.
- ``flex_<class>.npz``: ridge maps, on the same positions as ``local``.
- ``controls.npz``: the receiver's mean state, its token table and the random
  rotation for ``randrot``.

A map sends a source state to a receiver state, with states as row vectors:

    h_rcv = mu_rcv + s * (h_src - mu_src) @ R

``R`` has shape (d_src, d_rcv) with orthonormal rows or columns.

Every fit goes through ``Moments``: sums over paired states that add up across
chunks and classes. So ``pooled`` never holds all nine classes in memory, and a
ridge map is fit and scored on held-out documents from the sums alone. All sums
and every decomposition are in float64. Maps are stored as float32.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

STANDARDIZE = ("none", "diag")
FIT_STREAM = 11       # keeps the draw of fit positions apart from any other use of the seed
RANDROT_STREAM = 17   # the random rotation of the randrot control
NULL_STREAM = 19      # the shuffled pairings of the M4 null
HELD_OUT_EVERY = 5    # spec: the flex penalty is chosen on a held-out fifth of the class's fit documents
ORTHONORMAL_TOLERANCE = 1e-5   # spec, M4: R R^T or R^T R equals the identity within 1e-5
CHUNK = 16384
DIRECTIONS = {"A2B": ("A", "B"), "B2A": ("B", "A")}


class FitError(RuntimeError):
    """The stage cannot run: for example, the states on disk do not match the frozen layers."""


# --------------------------------------------------------------------------- sums over paired states


@dataclass
class Moments:
    """Sums over paired states x (source) and y (receiver), one pair per row. Two of these add."""

    n: int
    sx: np.ndarray                  # (d_src,) sum of x
    sy: np.ndarray                  # (d_rcv,) sum of y
    sxx: np.ndarray                 # (d_src,) sum of x squared, per coordinate
    syy: np.ndarray                 # (d_rcv,) sum of y squared, per coordinate
    xty: np.ndarray                 # (d_src, d_rcv) x^T y
    xtx: np.ndarray | None = None   # (d_src, d_src) x^T x; only a ridge fit needs it

    @classmethod
    def of(cls, x: np.ndarray, y: np.ndarray, with_xtx: bool = False) -> "Moments":
        if len(x) != len(y):
            raise ValueError(f"paired states must have the same number of rows: {len(x)} and {len(y)}")
        d_src, d_rcv = x.shape[1], y.shape[1]
        m = cls(0, np.zeros(d_src), np.zeros(d_rcv), np.zeros(d_src), np.zeros(d_rcv), np.zeros((d_src, d_rcv)),
                np.zeros((d_src, d_src)) if with_xtx else None)
        for start in range(0, len(x), CHUNK):
            a = np.asarray(x[start:start + CHUNK], dtype=np.float64)
            b = np.asarray(y[start:start + CHUNK], dtype=np.float64)
            m.n += len(a)
            m.sx += a.sum(axis=0)
            m.sy += b.sum(axis=0)
            m.sxx += (a * a).sum(axis=0)
            m.syy += (b * b).sum(axis=0)
            m.xty += a.T @ b
            if with_xtx:
                m.xtx += a.T @ a
        return m

    def __add__(self, other: "Moments") -> "Moments":
        both = self.xtx is not None and other.xtx is not None
        return Moments(
            self.n + other.n, self.sx + other.sx, self.sy + other.sy, self.sxx + other.sxx, self.syy + other.syy,
            self.xty + other.xty, self.xtx + other.xtx if both else None,
        )


def _spread(sum_squares: np.ndarray, centered_sum_squares: np.ndarray, n: int) -> np.ndarray:
    """Per-coordinate standard deviation, with 1 in place of a coordinate that never varies."""
    sd = np.sqrt(np.maximum(centered_sum_squares, 0.0) / n)
    constant = sd <= 1e-6 * np.sqrt(sum_squares / n)
    return np.where(constant, 1.0, sd)


def _centered(m: Moments, standardize: str) -> dict[str, Any]:
    """Means, centered cross products and spreads from the sums, standardized if asked."""
    if standardize not in STANDARDIZE:
        raise ValueError(f"standardize must be one of {STANDARDIZE}, not {standardize!r}")
    if m.n < 2:
        raise ValueError("a map needs at least two paired positions")
    mu_x, mu_y = m.sx / m.n, m.sy / m.n
    out = {
        "mu_x": mu_x, "mu_y": mu_y, "sd_x": None, "sd_y": None,
        "cxy": m.xty - m.n * np.outer(mu_x, mu_y),
        "ss_x": m.sxx - m.n * mu_x * mu_x,      # centered sum of squares, per coordinate
        "ss_y": m.syy - m.n * mu_y * mu_y,
        "cxx": None if m.xtx is None else m.xtx - m.n * np.outer(mu_x, mu_x),
    }
    if standardize == "diag":
        sd_x, sd_y = _spread(m.sxx, out["ss_x"], m.n), _spread(m.syy, out["ss_y"], m.n)
        out.update(sd_x=sd_x, sd_y=sd_y, cxy=out["cxy"] / sd_x[:, None] / sd_y[None, :],
                   ss_x=out["ss_x"] / sd_x**2, ss_y=out["ss_y"] / sd_y**2)
        if out["cxx"] is not None:
            out["cxx"] = out["cxx"] / sd_x[:, None] / sd_x[None, :]
    return out


# --------------------------------------------------------------------------- the rotation map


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

    def orthonormality_error(self) -> float:
        """The largest entry of ``R R^T - I`` or ``R^T R - I``, whichever is the smaller square."""
        r = np.asarray(self.rotation, dtype=np.float64)
        square = r @ r.T if r.shape[0] <= r.shape[1] else r.T @ r
        return float(np.abs(square - np.eye(len(square))).max())

    def save(self, path: Path) -> None:
        arrays = {"kind": "rotation", "mu_src": self.mu_src, "mu_rcv": self.mu_rcv, "rotation": self.rotation, "scale": self.scale}
        if self.sd_src is not None:
            arrays.update(sd_src=self.sd_src, sd_rcv=self.sd_rcv)
        _savez(path, arrays)

    @classmethod
    def load(cls, path: Path) -> "RotationMap":
        with np.load(path) as z:
            sd = (z["sd_src"], z["sd_rcv"]) if "sd_src" in z else (None, None)
            return cls(z["mu_src"], z["mu_rcv"], z["rotation"], float(z["scale"]), *sd)


def rotation_from_moments(m: Moments, standardize: str = "none") -> RotationMap:
    """Centered rotation plus one scale.

    The rotation is ``U V^T`` from the thin SVD of the cross-covariance
    ``Z_src^T Z_rcv``, and the scale is the ratio of Frobenius norms
    ``|Z_rcv| / |Z_src|``. With ``standardize="diag"`` each coordinate is divided
    by its standard deviation before the rotation, and the receiver's is restored
    after it.
    """
    c = _centered(m, standardize)
    u, _, vt = np.linalg.svd(c["cxy"], full_matrices=False)
    scale = float(np.sqrt(c["ss_y"].sum() / c["ss_x"].sum()))
    return RotationMap(c["mu_x"], c["mu_y"], u @ vt, scale, c["sd_x"], c["sd_y"])


def fit_rotation(src: np.ndarray, rcv: np.ndarray, standardize: str = "none") -> RotationMap:
    """``rotation_from_moments`` on paired states held in memory, one pair per row."""
    if standardize not in STANDARDIZE:
        raise ValueError(f"standardize must be one of {STANDARDIZE}, not {standardize!r}")
    return rotation_from_moments(Moments.of(np.asarray(src), np.asarray(rcv)), standardize)


def random_rotation(d_src: int, d_rcv: int, seed: int, key: Sequence[int] = ()) -> np.ndarray:
    """A random (d_src, d_rcv) matrix with orthonormal rows or columns: a corner of a uniformly random rotation."""
    rng = np.random.default_rng([seed, RANDROT_STREAM, *key])
    d = max(d_src, d_rcv)
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    q = q * np.sign(np.diag(r))     # without this the draw is not uniform over rotations
    return q[:d_src, :d_rcv]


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


# --------------------------------------------------------------------------- the ridge map


@dataclass(frozen=True)
class RidgeMap:
    """Ridge regression in place of the rotation, with every output rescaled to one centered norm."""

    mu_src: np.ndarray
    mu_rcv: np.ndarray
    weights: np.ndarray      # (d_src, d_rcv), acting on centered source states
    norm: float              # the receiver's mean centered norm over the fit positions
    penalty: float           # the chosen multiple of the mean diagonal of Z_src^T Z_src

    def predict(self, states: np.ndarray) -> np.ndarray:
        """The ridge prediction itself, before the rescaling. float64."""
        return (np.asarray(states, dtype=np.float64) - self.mu_src) @ self.weights + self.mu_rcv

    def apply(self, states: np.ndarray) -> np.ndarray:
        """Translate source states: the prediction, moved to the receiver's mean centered norm. Returns float32."""
        moved = (np.asarray(states, dtype=np.float64) - self.mu_src) @ self.weights
        length = np.maximum(np.linalg.norm(moved, axis=1, keepdims=True), 1e-6)
        return (self.mu_rcv + moved * (self.norm / length)).astype(np.float32)

    def save(self, path: Path) -> None:
        _savez(path, {"kind": "ridge", "mu_src": self.mu_src, "mu_rcv": self.mu_rcv, "weights": self.weights,
                      "norm": self.norm, "penalty": self.penalty})

    @classmethod
    def load(cls, path: Path) -> "RidgeMap":
        with np.load(path) as z:
            return cls(z["mu_src"], z["mu_rcv"], z["weights"], float(z["norm"]), float(z["penalty"]))


def ridge_weights(m: Moments, multiplier: float, standardize: str = "none") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``W = (Z_src^T Z_src + lambda I)^-1 Z_src^T Z_rcv``, with lambda a multiple of the mean diagonal.

    Returns the source mean, the receiver mean and W. With ``standardize="diag"``
    the regression runs on standardized coordinates and W is returned in raw
    ones, so the prediction is always ``mu_rcv + (x - mu_src) @ W``.
    """
    from scipy.linalg import solve

    if m.xtx is None:
        raise ValueError("a ridge fit needs x^T x: build the moments with with_xtx=True")
    c = _centered(m, standardize)
    d = len(c["cxx"])
    penalty = multiplier * np.trace(c["cxx"]) / d
    w = solve(c["cxx"] + penalty * np.eye(d), c["cxy"], assume_a="pos")
    if standardize == "diag":
        w = w / c["sd_x"][:, None] * c["sd_y"][None, :]
    return c["mu_x"], c["mu_y"], w


def held_out_error(mu_x: np.ndarray, mu_y: np.ndarray, w: np.ndarray, m: Moments) -> tuple[float, float]:
    """Mean squared error per position and R^2 of ``mu_y + (x - mu_x) @ W`` on other pairs, from their sums alone."""
    if m.xtx is None:
        raise ValueError("scoring a ridge map needs x^T x of the held-out pairs")
    c = mu_y - mu_x @ w                       # the prediction is x W + c
    rss = (
        m.syy.sum() + ((m.xtx @ w) * w).sum() + m.n * (c @ c)
        - 2 * (w * m.xty).sum() - 2 * (m.sy @ c) + 2 * ((m.sx @ w) @ c)
    )
    tss = m.syy.sum() - (m.sy @ m.sy) / m.n
    return float(rss / m.n), float(1 - rss / tss)


def fit_ridge(
    train: Moments, held_out: Moments, multipliers: Sequence[float], norm: float, standardize: str = "none"
) -> tuple[RidgeMap, dict[str, Any]]:
    """Choose the penalty by squared error on the held-out pairs, then refit on all pairs.

    ``norm`` is the receiver's mean centered norm over all the pairs. Returns
    the map and the search's record: the error and R^2 of every penalty.
    """
    if train.n < 2 or held_out.n < 1:
        raise ValueError("the penalty search needs fit pairs on both sides of the split")
    errors, r2 = {}, {}
    for multiplier in multipliers:
        mu_x, mu_y, w = ridge_weights(train, multiplier, standardize)
        errors[multiplier], r2[multiplier] = held_out_error(mu_x, mu_y, w, held_out)
    best = min(multipliers, key=lambda k: errors[k])     # the first of equal penalties, so the smaller
    mu_x, mu_y, w = ridge_weights(train + held_out, best, standardize)
    record = {
        "penalty": float(best),
        "held_out_mse": {str(k): v for k, v in errors.items()},
        "held_out_r2": {str(k): v for k, v in r2.items()},
        "at_edge_of_grid": best in (min(multipliers), max(multipliers)),
        "train_positions": int(train.n),
        "held_out_positions": int(held_out.n),
        "norm": float(norm),
    }
    return RidgeMap(mu_x, mu_y, w, float(norm), float(best)), record


# --------------------------------------------------------------------------- the token table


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


@dataclass
class TokenTableBuilder:
    """Builds a token table from chunks of states, so that no more than one chunk is in memory."""

    token_ids: np.ndarray                       # every id that will be added, in ascending order without repeats
    width: int
    sums: np.ndarray = field(init=False)
    counts: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.sums = np.zeros((len(self.token_ids), self.width))
        self.counts = np.zeros(len(self.token_ids), dtype=np.int64)

    def add(self, token_ids: Sequence[int], states: np.ndarray) -> None:
        ids = np.asarray(token_ids, dtype=np.int64)
        if len(ids) != len(states):
            raise ValueError(f"one token id per state: {len(ids)} ids and {len(states)} states")
        for start in range(0, len(ids), CHUNK):
            part = ids[start:start + CHUNK]
            order = np.argsort(part, kind="stable")
            unique, starts, counts = np.unique(part[order], return_index=True, return_counts=True)
            rows = np.searchsorted(self.token_ids, unique)
            if not np.array_equal(self.token_ids[np.clip(rows, 0, len(self.token_ids) - 1)], unique):
                raise ValueError("a token id was added that the table was not built for")
            chunk = np.asarray(states[start:start + CHUNK], dtype=np.float64)[order]
            self.sums[rows] += np.add.reduceat(chunk, starts, axis=0)
            self.counts[rows] += counts

    def finish(self) -> TokenTable:
        """Each id's mean, shrunk as if one extra occurrence of the overall mean had been seen."""
        overall = self.sums.sum(axis=0) / self.counts.sum()
        means = (self.sums + overall) / (self.counts[:, None] + 1)
        return TokenTable(self.token_ids, means.astype(np.float32), overall.astype(np.float32))


def fit_token_table(token_ids: Sequence[int], states: np.ndarray) -> TokenTable:
    """Mean state per token id, shrunk toward the overall mean.

    Each id's mean is computed as if one extra occurrence of the overall mean
    had been seen: (sum of its states + overall mean) / (count + 1).
    """
    ids = np.asarray(token_ids, dtype=np.int64)
    states = np.asarray(states)
    if len(ids) != len(states):
        raise ValueError(f"one token id per state: {len(ids)} ids and {len(states)} states")
    builder = TokenTableBuilder(np.unique(ids), states.shape[1])
    builder.add(ids, states)
    return builder.finish()


# --------------------------------------------------------------------------- files


@dataclass(frozen=True)
class Controls:
    mean: np.ndarray          # the receiver's mean state over every fit position: the `mean` floor
    tokens: TokenTable        # the `tokonly` table; its overall mean is `mean`
    randrot: RotationMap      # the `global` map with a random rotation in place of R


def _savez(path: Path, arrays: dict[str, Any]) -> None:
    """Write an .npz in one step, with float arrays as float32."""
    out = {}
    for name, value in arrays.items():
        value = np.asarray(value)
        out[name] = value.astype(np.float32) if value.dtype == np.float64 and value.ndim > 0 else value
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, **out)
    os.replace(tmp, path)


def maps_dir(cfg: Any, direction: str) -> Path:
    return cfg.run_dir / "maps" / direction


def save_controls(path: Path, controls: Controls) -> None:
    r = controls.randrot
    arrays = {
        "mean": controls.mean, "token_ids": controls.tokens.token_ids, "token_means": controls.tokens.means,
        "randrot_mu_src": r.mu_src, "randrot_mu_rcv": r.mu_rcv, "randrot_rotation": r.rotation, "randrot_scale": r.scale,
    }
    if r.sd_src is not None:
        arrays.update(randrot_sd_src=r.sd_src, randrot_sd_rcv=r.sd_rcv)
    _savez(path, arrays)


def load_controls(cfg: Any, direction: str) -> Controls:
    with np.load(maps_dir(cfg, direction) / "controls.npz") as z:
        sd = (z["randrot_sd_src"], z["randrot_sd_rcv"]) if "randrot_sd_src" in z else (None, None)
        randrot = RotationMap(z["randrot_mu_src"], z["randrot_mu_rcv"], z["randrot_rotation"], float(z["randrot_scale"]), *sd)
        return Controls(z["mean"], TokenTable(z["token_ids"], z["token_means"], z["mean"]), randrot)


def load_map(cfg: Any, direction: str, name: str, cls: str | None = None) -> RotationMap | RidgeMap:
    """One fitted map: ``global`` or ``pooled``, or ``local`` or ``flex`` for a class."""
    path = maps_dir(cfg, direction) / (f"{name}.npz" if name in ("global", "pooled") else f"{name}_{cls}.npz")
    return RidgeMap.load(path) if name == "flex" else RotationMap.load(path)


def load_pairs(cfg: Any, direction: str, cls: str | None = None, split: str | None = None):
    """The paired positions of one direction as a data frame, optionally for one class and split."""
    import pyarrow.parquet as pq

    filters = [(column, "=", value) for column, value in (("class", cls), ("split", split)) if value]
    return pq.read_table(maps_dir(cfg, direction) / "pairs.parquet", filters=filters or None).to_pandas()


# --------------------------------------------------------------------------- the stage


def _documents(index: Any) -> dict[str, dict[str, Any]]:
    """Per document, from a model's index: its class and split, the row of position 1 and its tokens' spans."""
    docs: dict[str, dict[str, Any]] = {}
    for doc_id, part in index.groupby("doc_id", sort=False):
        spans = np.zeros((len(part) + 1, 2), dtype=np.int64)      # row 0 is position 0, which never pairs
        spans[1:, 0], spans[1:, 1] = part["char_start"].to_numpy(), part["char_end"].to_numpy()
        docs[doc_id] = {
            "class": part["class"].iloc[0], "split": part["split"].iloc[0], "row": int(part["row"].iloc[0]),
            "spans": spans, "token_ids": part["token_id"].to_numpy(),
        }
    return docs


def build_pairs(docs_src: dict[str, dict], docs_rcv: dict[str, dict]):
    """Pair every document's positions. Returns the table and, by class and split, the paired share and exact rate."""
    import pandas as pd

    from lir.pairing import pair_document

    columns: dict[str, list] = {k: [] for k in ("class", "split", "doc_id", "pos_src", "pos_rcv", "exact", "row_src", "row_rcv")}
    stats: dict[str, dict[str, dict[str, int]]] = {}
    for doc_id, rcv in docs_rcv.items():
        src = docs_src[doc_id]
        pairing = pair_document(src["spans"], rcv["spans"])
        n = len(pairing.pos_rcv)
        columns["class"] += [rcv["class"]] * n
        columns["split"] += [rcv["split"]] * n
        columns["doc_id"] += [doc_id] * n
        columns["pos_src"].append(pairing.pos_src)
        columns["pos_rcv"].append(pairing.pos_rcv)
        columns["exact"].append(pairing.exact)
        columns["row_src"].append(src["row"] + pairing.pos_src - 1)
        columns["row_rcv"].append(rcv["row"] + pairing.pos_rcv - 1)
        cell = stats.setdefault(rcv["class"], {}).setdefault(rcv["split"], {"docs": 0, "positions": 0, "paired": 0, "exact": 0})
        cell["docs"] += 1
        cell["positions"] += pairing.n_rcv
        cell["paired"] += n
        cell["exact"] += int(pairing.exact.sum())
    table = pd.DataFrame({
        "class": columns["class"], "split": columns["split"], "doc_id": columns["doc_id"],
        "pos_src": np.concatenate(columns["pos_src"]).astype(np.int16),
        "pos_rcv": np.concatenate(columns["pos_rcv"]).astype(np.int16),
        "exact": np.concatenate(columns["exact"]),
        "row_src": np.concatenate(columns["row_src"]).astype(np.int32),
        "row_rcv": np.concatenate(columns["row_rcv"]).astype(np.int32),
    })
    for by_split in stats.values():
        for cell in by_split.values():
            cell["paired_share"] = cell["paired"] / cell["positions"]
            cell["exact_rate"] = cell["exact"] / cell["paired"]
    return table, stats


def _centered_cosine(a: np.ndarray, b: np.ndarray, mean: np.ndarray) -> float:
    """Mean cosine between rows of a and b after subtracting a mean state from both."""
    a, b = np.asarray(a, dtype=np.float64) - mean, np.asarray(b, dtype=np.float64) - mean
    return float(((a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))).mean())


def check_inputs(cfg: Any, manifest: dict[str, Any], frozen: dict[str, Any]) -> None:
    """Refuse states that were not extracted at the frozen layers, or before the corpus or the sweep on record."""
    stages = manifest.get("stages", {})
    if frozen["stale"]:
        raise FitError("the sweep on record was run with other settings. Rerun `lir sweep` and `lir extract`.")
    for role in ("A", "B"):
        record = stages.get(f"extract_{role}")
        if record is None:
            raise FitError(f"model {role} has no states on disk. Run `lir extract --model {role}` first.")
        if record["layer"] != frozen["layers"][role]:
            raise FitError(
                f"model {role}'s states are from block {record['layer']} and the frozen layer is block "
                f"{frozen['layers'][role]}. Rerun `lir extract --model {role}`."
            )
        for earlier in ("corpus", "sweep"):
            if earlier in stages and stages[earlier]["finished_at"] > record["finished_at"]:
                raise FitError(
                    f"`lir {earlier}` ran after model {role}'s states were written. Rerun `lir extract --model {role}`."
                )


def fit_direction(cfg: Any, direction: str, frozen: dict[str, Any], indexes: dict[str, Any], docs: dict[str, dict], echo) -> dict[str, Any]:
    """Pair positions and fit every map and control of one direction. Returns the direction's record."""
    from lir.config import CLASSES
    from lir.extract import load_states

    src, rcv = DIRECTIONS[direction]
    key = list(DIRECTIONS).index(direction)
    standardize = frozen["standardize"]
    wanted = cfg["map"]["n_fit_positions"]
    multipliers = [float(x) for x in cfg["map"]["ridge_lambdas"]]
    on_disk = set(indexes[rcv][indexes[rcv]["split"] == "fit"]["class"])
    classes = [cls for cls in cfg["corpus"]["classes"] if cls in on_disk]
    out_dir = maps_dir(cfg, direction)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs, pair_stats = build_pairs(docs[src], docs[rcv])
    tmp = out_dir / "pairs.tmp"
    pairs.to_parquet(tmp, compression="zstd", index=False)
    os.replace(tmp, out_dir / "pairs.parquet")
    echo(f"{direction}: {len(pairs)} paired positions in {pairs['doc_id'].nunique()} documents")

    # The receiver's mean state and token table, over every position after 0 of every fit document.
    fit_index = indexes[rcv][indexes[rcv]["split"] == "fit"]
    width = load_states(cfg, rcv, classes[0], "fit").shape[1]
    builder = TokenTableBuilder(np.unique(fit_index["token_id"].to_numpy()), width)
    for cls in classes:
        builder.add(fit_index[fit_index["class"] == cls]["token_id"].to_numpy(), load_states(cfg, rcv, cls, "fit"))
    tokens = builder.finish()
    mean_state = tokens.overall

    record: dict[str, Any] = {
        "classes": classes,
        "pairs": {"rows": int(len(pairs)), "by_class": pair_stats},
        "maps": {"local": {}, "flex": {}},
        "controls": {"fit_positions": int(builder.counts.sum()), "token_ids_seen": int(len(tokens.token_ids))},
    }
    pooled: Moments | None = None
    global_map: RotationMap | None = None
    check: dict[str, Any] = {}
    for cls in classes:
        tick = time.time()
        part = pairs[(pairs["class"] == cls) & (pairs["split"] == "fit")]
        x = np.asarray(load_states(cfg, src, cls, "fit"))[part["row_src"].to_numpy()].astype(np.float32)
        y = np.asarray(load_states(cfg, rcv, cls, "fit"))[part["row_rcv"].to_numpy()].astype(np.float32)
        keep = np.zeros(len(part), dtype=bool)
        keep[select_positions(len(part), wanted, cfg.seed, key=(key, CLASSES.index(cls)))] = True
        ordinal = part["doc_id"].map({doc_id: i for i, doc_id in enumerate(dict.fromkeys(part["doc_id"]))}).to_numpy()
        held = ordinal % HELD_OUT_EVERY == HELD_OUT_EVERY - 1

        if not held.any() or held.all():
            raise FitError(
                f"{cls} has {len(set(ordinal))} fit documents with paired positions; the flex penalty search needs "
                f"at least {HELD_OUT_EVERY}, so that one fifth can be held out"
            )
        train = Moments.of(x[keep & ~held], y[keep & ~held], with_xtx=True)
        held_out = Moments.of(x[keep & held], y[keep & held], with_xtx=True)
        local_moments = train + held_out
        every = local_moments + Moments.of(x[~keep], y[~keep]) if not keep.all() else local_moments
        every = Moments(every.n, every.sx, every.sy, every.sxx, every.syy, every.xty)     # pooled needs no x^T x
        pooled = every if pooled is None else pooled + every

        local = rotation_from_moments(local_moments, standardize)
        local.save(out_dir / f"local_{cls}.npz")
        norm = float(np.linalg.norm(y[keep].astype(np.float64) - local.mu_rcv, axis=1).mean())
        flex, search = fit_ridge(train, held_out, multipliers, norm, standardize)
        flex.save(out_dir / f"flex_{cls}.npz")
        record["maps"]["local"][cls] = {
            "positions": int(keep.sum()), "positions_available": int(len(part)), "scale": local.scale,
            "orthonormality_error": local.orthonormality_error(),
        }
        record["maps"]["flex"][cls] = {**search, "held_out_documents": int(len(set(ordinal[held])))}
        echo(
            f"  {cls}: local on {int(keep.sum())} of {len(part)} positions, scale {local.scale:.4f}; flex penalty "
            f"{search['penalty']:g}, held-out R^2 {search['held_out_r2'][str(search['penalty'])]:.3f}; {time.time() - tick:.0f}s"
        )

        if cls == "web":
            # For web, local equals global by construction: the same positions and the same fit.
            global_map = local
            global_map.save(out_dir / "global.npz")
            record["maps"]["global"] = dict(record["maps"]["local"][cls])
            # The M4 check, on web validation positions that no map was fit on.
            validation = pairs[(pairs["class"] == "web") & (pairs["split"] == "validation")]
            if len(validation):
                vx = np.asarray(load_states(cfg, src, "web", "validation"))[validation["row_src"].to_numpy()]
                vy = np.asarray(load_states(cfg, rcv, "web", "validation"))[validation["row_rcv"].to_numpy()]
                rng = np.random.default_rng([cfg.seed, NULL_STREAM, key])
                shuffled = fit_rotation(x[keep], y[keep][rng.permutation(int(keep.sum()))], standardize)
                check = {
                    "positions": int(len(validation)),
                    "cos_global": _centered_cosine(global_map.apply(vx), vy, mean_state),
                    "cos_shuffled_fit": _centered_cosine(shuffled.apply(vx), vy, mean_state),
                    "cos_shuffled_targets": _centered_cosine(global_map.apply(vx), vy[rng.permutation(len(vy))], mean_state),
                }
    if global_map is None or pooled is None:
        raise FitError("the global map is fit on web fit documents, and the corpus has none")

    pooled_map = rotation_from_moments(pooled, standardize)
    pooled_map.save(out_dir / "pooled.npz")
    record["maps"]["pooled"] = {"positions": int(pooled.n), "scale": pooled_map.scale, "orthonormality_error": pooled_map.orthonormality_error()}
    random = random_rotation(*global_map.rotation.shape, cfg.seed, key=(key,))
    randrot = RotationMap(global_map.mu_src, global_map.mu_rcv, random, global_map.scale, global_map.sd_src, global_map.sd_rcv)
    save_controls(out_dir / "controls.npz", Controls(mean_state, tokens, randrot))
    record["maps"]["randrot"] = {"orthonormality_error": randrot.orthonormality_error()}

    wanted_files = {"pairs.parquet", "global.npz", "pooled.npz", "controls.npz"} | {f"{kind}_{cls}.npz" for kind in ("local", "flex") for cls in classes}
    for stale in out_dir.glob("*.npz"):
        if stale.name not in wanted_files:      # a map from an earlier run of this stage with other classes
            stale.unlink()

    errors = [record["maps"]["global"]["orthonormality_error"], record["maps"]["pooled"]["orthonormality_error"],
              record["maps"]["randrot"]["orthonormality_error"], *(v["orthonormality_error"] for v in record["maps"]["local"].values())]
    record["checks"] = {"max_orthonormality_error": float(max(errors)), "held_out_web": check}
    echo(
        f"  pooled on {pooled.n} positions, scale {pooled_map.scale:.4f}; "
        f"largest departure from orthonormal rows or columns {max(errors):.1e}"
    )
    if check:
        echo(
            f"  held-out web cosine: global {check['cos_global']:.3f}; map fit on shuffled pairs "
            f"{check['cos_shuffled_fit']:.3f}; global against shuffled targets {check['cos_shuffled_targets']:.3f}"
        )
    return record


def assess(record: dict[str, Any]) -> list[str]:
    """The M4 acceptance checks that failed, as messages."""
    failures = []
    for direction, part in record["directions"].items():
        checks = part["checks"]
        if not checks["max_orthonormality_error"] <= ORTHONORMAL_TOLERANCE:
            failures.append(f"{direction}: a rotation departs from orthonormal by {checks['max_orthonormality_error']:.1e}")
        held = checks["held_out_web"]
        if not held:
            failures.append(f"{direction}: there are no held-out web positions to check the global map on")
        elif not held["cos_global"] > max(held["cos_shuffled_fit"], held["cos_shuffled_targets"]):
            failures.append(
                f"{direction}: the global cosine {held['cos_global']:.3f} does not beat the shuffled-pairing null "
                f"({held['cos_shuffled_fit']:.3f} and {held['cos_shuffled_targets']:.3f})"
            )
        missing = [cls for cls, flex in part["maps"]["flex"].items() if flex.get("penalty") is None]
        if missing:
            failures.append(f"{direction}: no flex penalty for {', '.join(missing)}")
    return failures


def run(cfg: Any, echo: Callable[[str], None] = print) -> dict[str, Any]:
    from lir.extract import load_index, states_dir
    from lir.manifest import frozen_settings, read_manifest, update_manifest

    started = time.time()
    manifest = read_manifest(cfg)
    frozen = frozen_settings(cfg)
    check_inputs(cfg, manifest, frozen)
    for role in ("A", "B"):
        if not (states_dir(cfg, role) / "index.parquet").is_file():
            raise FitError(f"model {role}'s index is missing. Run `lir extract --model {role}` first.")
    indexes = {role: load_index(cfg, role) for role in ("A", "B")}
    docs = {role: _documents(indexes[role]) for role in ("A", "B")}
    if list(docs["A"]) != list(docs["B"]):
        raise FitError("the two models' states cover different documents. Rerun both extracts.")
    echo(
        f"fitting from block {frozen['layers']['A']} of A and block {frozen['layers']['B']} of B "
        f"(from the {frozen['from']}), standardize {frozen['standardize']}"
    )
    record: dict[str, Any] = {
        "layers": frozen["layers"], "standardize": frozen["standardize"], "settings_from": frozen["from"],
        "n_fit_positions": cfg["map"]["n_fit_positions"], "ridge_lambdas": [float(x) for x in cfg["map"]["ridge_lambdas"]],
        "held_out_every": HELD_OUT_EVERY, "directions": {},
    }
    for direction in DIRECTIONS:
        if direction in cfg["evaluate"]["directions"]:
            record["directions"][direction] = fit_direction(cfg, direction, frozen, indexes, docs, echo)
    record["failures"] = assess(record)
    update_manifest(cfg, "fit", extra=record)
    echo(f"fit finished in {time.time() - started:.0f}s; maps are under {cfg.run_dir / 'maps'}")
    return record
