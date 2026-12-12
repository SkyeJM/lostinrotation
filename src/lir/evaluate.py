"""GPU stage: patched forward passes, one batch row per condition, scored per token.

Milestone M5. Spec: Method steps 3, 4 and 6, Metrics. Stage command:
``lir evaluate --direction A2B|B2A``.

For each eval document the receiver runs once with one batch row per condition.
In each row the output of the frozen block is replaced, at every paired
position, by that condition's states. The loss, the KL divergence from the
receiver's own prediction and the agreement of the top prediction are read at
every paired position that has a next token. Then the isolated swap patches
one position at a time, for a few positions of each document.

Writes under ``runs/<run_id>/results/``:

- ``tokens.parquet``: one row per evaluated token and direction.
- ``tokens_isolated.parquet``: the isolated swap, for the ``global`` and
  ``local`` maps.
- ``gallery_preds.parquet``: the top predictions under every condition, for the
  first documents of each gallery class.

A run replaces its own direction's rows in each table and keeps the other
direction's. Only the receiver is loaded. ``src_loss``, the source model's own
loss at the paired position, is the other direction's ``loss_native``, so it is
filled once both directions have run.

No table holds text. ``tokens.parquet`` also holds no token id for a class
whose text may not be shown (``web`` and ``code``): with the receiver's
tokenizer, a document's ids decode back into its text. The ids of the gallery
classes stay, and the explorer's export reads them (``DECISIONS.md``, D34).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from lir.config import CLASSES, GALLERY_CLASSES, MAPS, Config
from lir.models import LM, encode, forward, load_lm, patch, unload

DIRECTIONS = {"A2B": ("A", "B"), "B2A": ("B", "A")}
OPPOSITE = {"A2B": "B2A", "B2A": "A2B"}
ISOLATED_MAPS = ("global", "local")
ISOLATED_STREAM = 23       # keeps the isolated swap's random stream apart from any other use of the seed
ISOLATED_GROUP = 4         # isolated positions per forward pass
TOP_K = 3
SELFMAP_TOLERANCE = 1e-3   # nats: how far a class's selfmap loss may sit from its native loss
CONTROL_LIMIT = 0.15       # the recovery that randrot and otherdoc must stay under on web
RECOVERY_MIN_GAP = 0.5     # nats: recovery is reported only where the floor is this far above the ceiling
TABLES = {"tokens": "tokens.parquet", "isolated": "tokens_isolated.parquet", "gallery": "gallery_preds.parquet"}
ID_COLUMNS = ("token_id", "next_token_id")   # kept for the gallery classes only: ids decode back into text


class EvaluateError(RuntimeError):
    """The stage cannot run, or a patched pass produced a loss that is not a number."""


# --------------------------------------------------------------------------- scoring


def scored_positions(pos_rcv: np.ndarray, n_tokens: int) -> np.ndarray:
    """The paired receiver positions that have a next token. These are the evaluated tokens."""
    pos_rcv = np.asarray(pos_rcv)
    return pos_rcv[pos_rcv < n_tokens - 1]


def patched_log_probs(lm: LM, layer: int, ids: Sequence[int], patches: Sequence[tuple | None], read: np.ndarray) -> Any:
    """Next-token log-probabilities of one document under several patches: (patches, len(read), vocab).

    The receiver runs once, with one batch row per entry of ``patches``. An
    entry is None, which leaves the model untouched, or ``(positions, states)``:
    the block's output is replaced by ``states[k]`` at ``positions[k]``. Every
    other position keeps the model's own state. ``read`` lists the positions
    whose predictions are returned. The tensor stays on the model's device.
    """
    import torch

    n_tokens = len(ids)
    states = torch.zeros((len(patches), n_tokens, lm.width), dtype=torch.float32)
    mask = torch.zeros((len(patches), n_tokens), dtype=torch.bool)
    for k, item in enumerate(patches):
        if item is None:
            continue
        positions, new = item
        if len(new) != len(positions):
            raise ValueError(f"row {k} has {len(new)} states for {len(positions)} positions")
        index = torch.from_numpy(np.asarray(positions, dtype=np.int64))
        states[k, index] = torch.from_numpy(np.asarray(new, dtype=np.float32))
        mask[k, index] = True
    batch = torch.tensor([list(ids)] * len(patches), dtype=torch.long)
    with patch(lm.model, layer, states, mask):
        logits = forward(lm, batch, at=np.asarray(read, dtype=np.int64))
    return torch.log_softmax(logits, dim=-1)


def score_rows(
    lm: LM, layer: int, ids: Sequence[int], rows: Sequence[np.ndarray | None], pos_rcv: np.ndarray
) -> np.ndarray:
    """Next-token loss under each condition, in nats: shape (conditions, evaluated tokens).

    The receiver runs once, with one batch row per condition. ``rows[k]`` holds
    that condition's states for the paired positions, one row per entry of
    ``pos_rcv``, or None to leave the model untouched (the native ceiling). In a
    patched row the block's output is replaced at every paired position.
    Position 0 and unpaired positions keep the model's own states.
    """
    return score_document(lm, layer, ids, rows, pos_rcv)["loss"]


def score_document(
    lm: LM, layer: int, ids: Sequence[int], rows: Sequence[np.ndarray | None], pos_rcv: np.ndarray,
    native: int | None = None, top_k: int = 0,
) -> dict[str, Any]:
    """Every metric of one document's evaluated tokens under each condition.

    ``loss`` is the cross-entropy of the actual next token, shape (conditions,
    tokens). With ``native``, the index of the untouched row, the result also
    has ``kl``, the divergence from that row's distribution to each patched one,
    ``top1``, whether the top prediction matches that row's, and
    ``native_log_probs``, that row's log-probabilities on the model's device.
    With ``top_k`` it has ``top_ids`` and ``top_probs``, (conditions, tokens, k).
    """
    import torch

    pos_rcv = np.asarray(pos_rcv, dtype=np.int64)
    for k, row in enumerate(rows):
        if row is not None and len(row) != len(pos_rcv):
            raise ValueError(f"condition {k} has {len(row)} states for {len(pos_rcv)} paired positions")
    scored = scored_positions(pos_rcv, len(ids))
    log_probs = patched_log_probs(lm, layer, ids, [None if row is None else (pos_rcv, row) for row in rows], scored)
    targets = torch.tensor([ids[p + 1] for p in scored], dtype=torch.long, device=log_probs.device)
    loss = -log_probs.gather(2, targets[None, :, None].expand(len(rows), -1, 1))[..., 0]
    out: dict[str, Any] = {"loss": loss.cpu().numpy(), "vocab": int(log_probs.shape[-1])}
    if native is not None:
        own = log_probs[native]
        p_own = own.exp()
        kl = torch.stack([(p_own * (own - log_probs[k])).sum(dim=-1) for k in range(len(rows))])
        best = log_probs.argmax(dim=-1)
        out["kl"] = kl.clamp_min(0).cpu().numpy()
        out["top1"] = (best == best[native]).cpu().numpy()
        out["native_log_probs"] = own
    if top_k:
        top = log_probs.topk(top_k, dim=-1)
        out["top_ids"] = top.indices.cpu().numpy().astype(np.int32)
        out["top_probs"] = top.values.exp().cpu().numpy()
    return out


def isolated_positions(n_scored: int, wanted: int, seed: int, key: Sequence[int] = ()) -> np.ndarray:
    """Which of a document's evaluated tokens get the isolated swap: all, or a seeded draw of ``wanted``. Sorted."""
    if n_scored <= wanted:
        return np.arange(n_scored)
    rng = np.random.default_rng([seed, ISOLATED_STREAM, *key])
    return np.sort(rng.choice(n_scored, size=wanted, replace=False))


def score_isolated(
    lm: LM, layer: int, ids: Sequence[int], positions: np.ndarray, states: dict[str, np.ndarray], native_log_probs: Any
) -> dict[str, dict[str, np.ndarray]]:
    """Patch one position at a time and score that position's prediction, for each map in ``states``.

    ``positions`` are receiver positions in ascending order. ``states[name]``
    holds the map's state for each, and ``native_log_probs`` the untouched
    model's log-probabilities at each. Every other position stays native, so a
    row's prediction at its position depends on nothing after it. Each pass
    therefore stops at the last position it reads.
    """
    import torch

    names = list(states)
    out = {name: {"loss": np.zeros(len(positions), np.float32), "kl": np.zeros(len(positions), np.float32),
                  "top1": np.zeros(len(positions), bool)} for name in names}
    for start in range(0, len(positions), ISOLATED_GROUP):
        group = np.asarray(positions[start:start + ISOLATED_GROUP], dtype=np.int64)
        length = int(group.max()) + 1
        patches = [(group[j:j + 1], states[name][start + j][None]) for name in names for j in range(len(group))]
        log_probs = patched_log_probs(lm, layer, ids[:length], patches, group)
        device = log_probs.device
        column = torch.arange(len(group), device=device).repeat(len(names))
        picked = log_probs[torch.arange(len(patches), device=device), column]       # (rows, vocab): each row at its position
        own = native_log_probs[start:start + len(group)].repeat(len(names), 1)
        targets = torch.tensor([ids[p + 1] for p in group] * len(names), dtype=torch.long, device=device)
        loss = -picked.gather(1, targets[:, None])[:, 0]
        kl = (own.exp() * (own - picked)).sum(dim=-1).clamp_min(0)
        top1 = picked.argmax(dim=-1) == own.argmax(dim=-1)
        for i, name in enumerate(names):
            rows = slice(i * len(group), (i + 1) * len(group))
            out[name]["loss"][start:start + len(group)] = loss[rows].cpu().numpy()
            out[name]["kl"][start:start + len(group)] = kl[rows].cpu().numpy()
            out[name]["top1"][start:start + len(group)] = top1[rows].cpu().numpy()
    return out


def recovery(loss_mean: float, loss_condition: float, loss_native: float) -> float:
    """The share of the gap between the floor and the ceiling that a condition closes."""
    return (loss_mean - loss_condition) / (loss_mean - loss_native)


def condition_states(
    conditions: Sequence[str], x: np.ndarray, own: np.ndarray, token_ids: np.ndarray, other: np.ndarray | None,
    controls: Any, maps: dict[str, Any], ready: dict[str, np.ndarray] | None = None,
) -> list[np.ndarray | None]:
    """The states each condition writes at a document's paired positions, in the order of ``conditions``.

    ``x`` holds the source's states and ``own`` the receiver's, one row per
    paired position. ``other`` holds the ``global`` translation of the next
    document, which ``otherdoc`` repeats to the length needed. ``ready`` passes
    in translations that are already computed.
    """
    n = len(own)
    rows: list[np.ndarray | None] = []
    for name in conditions:
        if name == "native":
            rows.append(None)
        elif ready and name in ready:
            rows.append(ready[name])
        elif name == "mean":
            rows.append(np.tile(np.asarray(controls.mean, dtype=np.float32), (n, 1)))
        elif name == "tokonly":
            rows.append(controls.tokens.lookup(token_ids))
        elif name == "randrot":
            rows.append(controls.randrot.apply(x))
        elif name == "otherdoc":
            rows.append(other[np.arange(n) % len(other)])
        elif name == "selfmap":
            rows.append(np.asarray(own, dtype=np.float32))
        else:
            rows.append(maps[name].apply(x))
    return rows


def centered_cosines(new: np.ndarray, own: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Cosine between each translated state and the receiver's own, after subtracting the receiver's mean state."""
    a = np.asarray(new, dtype=np.float64) - mean
    b = np.asarray(own, dtype=np.float64) - mean
    return ((a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))).astype(np.float32)


# --------------------------------------------------------------------------- tables


def table_schemas(conditions: Sequence[str]) -> dict[str, Any]:
    """The three result tables' schemas. No column holds text, and ``withhold_ids`` empties the ids that would decode into it."""
    import pyarrow as pa

    identity = [("direction", pa.string()), ("class", pa.string()), ("doc_id", pa.string()), ("pos", pa.int16()), ("pos_src", pa.int16())]
    maps = [c for c in conditions if c in MAPS]
    tokens = pa.schema(
        identity
        + [("char_start", pa.int32()), ("char_end", pa.int32()), ("token_id", pa.int32()), ("next_token_id", pa.int32())]
        + [("exact", pa.bool_()), ("ctx_tokens", pa.int16())]
        + [(f"loss_{c}", pa.float32()) for c in conditions]
        + [(f"kl_{c}", pa.float32()) for c in conditions]
        + [(f"top1_{c}", pa.bool_()) for c in conditions]
        + [(f"cos_{c}", pa.float32()) for c in maps]
        + [("token_class", pa.string()), ("freq_bin", pa.int8()), ("is_word_start", pa.bool_()), ("n_chars", pa.int16())]
        + [("src_comparable", pa.bool_()), ("src_loss", pa.float32())]
    )
    isolated = pa.schema(
        identity
        + [("loss_native", pa.float32())]
        + [(f"{metric}_{name}", kind) for metric, kind in (("loss", pa.float32()), ("kl", pa.float32()), ("top1", pa.bool_()))
           for name in ISOLATED_MAPS]
    )
    gallery = pa.schema(
        [("direction", pa.string()), ("class", pa.string()), ("doc_id", pa.string()), ("pos", pa.int16()), ("condition", pa.string())]
        + [(f"id_{k}", pa.int32()) for k in range(1, TOP_K + 1)]
        + [(f"p_{k}", pa.float32()) for k in range(1, TOP_K + 1)]
    )
    return {"tokens": tokens, "isolated": isolated, "gallery": gallery}


def _frame(columns: list[dict[str, np.ndarray]], schema: Any):
    """Stack per-document columns into one data frame with the schema's columns, in its order."""
    import pandas as pd

    if not columns:
        return schema.empty_table().to_pandas()
    return pd.DataFrame({name: np.concatenate([doc[name] for doc in columns]) for name in schema.names})


def _write(frame: Any, schema: Any, path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, path)


def ids_as_integers(tokens: Any) -> Any:
    """Make the token table's id columns nullable integers, in place, so that an empty id does not turn the column into floats."""
    for name in ID_COLUMNS:
        if name in tokens.columns:
            tokens[name] = tokens[name].astype("Int32")
    return tokens


def withhold_ids(tokens: Any) -> Any:
    """The token table with empty id columns for every class whose text may not be shown.

    Anyone with the receiver's tokenizer can decode a document's ids back into
    its text, so a table with the ids of ``web`` or ``code`` documents would
    hold their text in all but name. The scores, offsets and features of every
    class stay, and no number in the analysis reads an id. The gallery classes
    keep their ids: their text is shown anyway, and the explorer's export
    decodes each token's actual next token from them.
    """
    tokens = ids_as_integers(tokens.copy())
    hidden = ~tokens["class"].isin(GALLERY_CLASSES)
    for name in ID_COLUMNS:
        tokens[name] = tokens[name].mask(hidden)
    return tokens


def read_table(cfg: Config, name: str = "tokens", direction: str | None = None):
    """One of the result tables as a data frame: ``tokens``, ``isolated`` or ``gallery``.

    The token table's ``token_id`` and ``next_token_id`` are nullable integers,
    and empty outside the gallery classes.
    """
    import pyarrow.parquet as pq

    filters = [("direction", "=", direction)] if direction else None
    frame = pq.read_table(cfg.run_dir / "results" / TABLES[name], filters=filters).to_pandas()
    return ids_as_integers(frame) if name == "tokens" else frame


def fill_src_loss(tokens: Any) -> Any:
    """Set ``src_loss`` from the other direction's rows: the source model's own loss at the paired position.

    It is filled only where ``src_comparable`` is true, that is where the
    pairing is exact and both tokenizers produce the same next token, and where
    the source position is itself an evaluated token of the other direction.
    """
    import pandas as pd

    tokens = tokens.copy()
    tokens["src_loss"] = np.float32("nan")
    for direction, other in OPPOSITE.items():
        native = tokens[tokens["direction"] == other].set_index(["doc_id", "pos"])["loss_native"]
        rows = ((tokens["direction"] == direction) & tokens["src_comparable"]).to_numpy()
        if not rows.any() or not len(native):
            continue
        keys = pd.MultiIndex.from_frame(tokens.loc[rows, ["doc_id", "pos_src"]])
        tokens.loc[rows, "src_loss"] = native.reindex(keys).to_numpy(dtype=np.float32)
    return tokens


def _merge(new: Any, path: Path, direction: str, keep_other: bool, schema: Any):
    """This direction's new rows with the other direction's rows from disk, in the order of DIRECTIONS."""
    import pandas as pd
    import pyarrow.parquet as pq

    parts = {direction: new}
    if keep_other and path.is_file():
        old = pq.read_table(path).to_pandas()
        parts[OPPOSITE[direction]] = old[old["direction"] == OPPOSITE[direction]]
    frames = [parts[d][schema.names] for d in DIRECTIONS if d in parts and len(parts[d])]
    return pd.concat(frames, ignore_index=True) if frames else new


# --------------------------------------------------------------------------- one class


def _spans_of(index: Any, cls: str, split: str) -> dict[str, np.ndarray]:
    """A model's stored positions of one class and split, as arrays in row order."""
    part = index[(index["class"] == cls) & (index["split"] == split)].sort_values("row")
    return {name: part[name].to_numpy() for name in ("pos", "token_id", "char_start", "char_end")}


def evaluate_class(
    cfg: Config, direction: str, cls: str, split: str, lm: LM, layer: int, rule: str, docs: Any, pairs: Any,
    indexes: dict[str, Any], controls: Any, maps: dict[str, Any], bins: Any, schemas: dict[str, Any],
) -> dict[str, Any]:
    """Score every document of one class. Returns the class's rows for the three tables."""
    from lir.extract import load_states
    from lir.features import token_features

    src, rcv = DIRECTIONS[direction]
    conditions = list(cfg["evaluate"]["conditions"])
    native = conditions.index("native")
    wanted_isolated = int(cfg["evaluate"]["isolated_positions_per_doc"])
    gallery_docs = int(cfg["evaluate"]["gallery_docs_per_class"]) if cls in GALLERY_CLASSES else 0
    key = (list(DIRECTIONS).index(direction), CLASSES.index(cls))
    states_src, states_rcv = load_states(cfg, src, cls, split), load_states(cfg, rcv, cls, split)
    stored_src, stored_rcv = _spans_of(indexes[src], cls, split), _spans_of(indexes[rcv], cls, split)
    by_doc = {doc_id: part for doc_id, part in pairs.groupby("doc_id", sort=False)}
    doc_ids = [doc_id for doc_id in docs["doc_id"] if doc_id in by_doc]
    texts = dict(zip(docs["doc_id"], docs["text"]))
    if "otherdoc" in conditions and len(doc_ids) < 2:
        raise EvaluateError(f"{cls} has {len(doc_ids)} {split} documents with paired positions; otherdoc needs a next document")
    # The global translation of every document: its own condition, and the next document's for otherdoc.
    translated = [maps["global"].apply(np.asarray(states_src[by_doc[doc_id]["row_src"].to_numpy()])) for doc_id in doc_ids]

    tables: dict[str, list] = {name: [] for name in TABLES}
    for ordinal, doc_id in enumerate(doc_ids):
        part, text = by_doc[doc_id], texts[doc_id]
        ids, spans = encode(lm.tokenizer, text, rule, cfg["corpus"]["max_tokens"])
        pos_rcv = part["pos_rcv"].to_numpy().astype(np.int64)
        pos_src = part["pos_src"].to_numpy().astype(np.int64)
        row_src, row_rcv = part["row_src"].to_numpy(), part["row_rcv"].to_numpy()
        ids_at = np.asarray(ids, dtype=np.int64)
        if pos_rcv.max() >= len(ids) or not np.array_equal(stored_rcv["token_id"][row_rcv], ids_at[pos_rcv]):
            raise EvaluateError(
                f"{doc_id} does not tokenize the way it did when model {rcv}'s states were stored. "
                f"Rerun `lir extract --model {rcv}` and `lir fit`."
            )
        x, own = np.asarray(states_src[row_src]), np.asarray(states_rcv[row_rcv])
        rows = condition_states(
            conditions, x, own, ids_at[pos_rcv], translated[(ordinal + 1) % len(doc_ids)], controls, maps,
            ready={"global": translated[ordinal]},
        )
        want_top = TOP_K if ordinal < gallery_docs else 0
        scores = score_document(lm, layer, ids, rows, pos_rcv, native=native, top_k=want_top)
        for name in ("loss", "kl"):
            if not np.isfinite(scores[name]).all():
                bad = [conditions[k] for k in np.flatnonzero(~np.isfinite(scores[name]).all(axis=1))]
                raise EvaluateError(f"{doc_id}: the {name} under {', '.join(bad)} is not a number. Nothing was written.")

        has_next = pos_rcv < len(ids) - 1
        pos = pos_rcv[has_next]
        n = len(pos)
        starts = np.array([spans[p][0] for p in pos], dtype=np.int32)
        ends = np.array([spans[p][1] for p in pos], dtype=np.int32)
        # The source's next token, where there is one in the same document, against the receiver's.
        next_src = np.minimum(row_src[has_next] + 1, len(stored_src["pos"]) - 1)
        same_doc = stored_src["pos"][next_src] == pos_src[has_next] + 1
        next_starts = np.array([spans[p + 1][0] for p in pos], dtype=np.int64)
        next_ends = np.array([spans[p + 1][1] for p in pos], dtype=np.int64)
        same_next = same_doc & (stored_src["char_start"][next_src] == next_starts) & (stored_src["char_end"][next_src] == next_ends)
        exact = part["exact"].to_numpy()[has_next]
        columns: dict[str, np.ndarray] = {
            "direction": np.array([direction] * n, dtype=object), "class": np.array([cls] * n, dtype=object),
            "doc_id": np.array([doc_id] * n, dtype=object), "pos": pos.astype(np.int16),
            "pos_src": pos_src[has_next].astype(np.int16), "char_start": starts, "char_end": ends,
            "token_id": ids_at[pos].astype(np.int32), "next_token_id": ids_at[pos + 1].astype(np.int32),
            "exact": exact, "ctx_tokens": pos.astype(np.int16),
            **token_features(text, starts, ends), "freq_bin": bins.lookup(ids_at[pos]),
            "src_comparable": exact & same_next, "src_loss": np.full(n, np.nan, dtype=np.float32),
        }
        for k, name in enumerate(conditions):
            columns[f"loss_{name}"] = scores["loss"][k]
            columns[f"kl_{name}"] = scores["kl"][k]
            columns[f"top1_{name}"] = scores["top1"][k]
            if name in MAPS:
                columns[f"cos_{name}"] = centered_cosines(rows[k][has_next], own[has_next], controls.mean)
        tables["tokens"].append(columns)

        if want_top:
            repeat = lambda values: np.tile(values, len(conditions))      # noqa: E731
            block = {
                "direction": repeat(columns["direction"]), "class": repeat(columns["class"]), "doc_id": repeat(columns["doc_id"]),
                "pos": repeat(columns["pos"]), "condition": np.repeat(np.array(conditions, dtype=object), n),
            }
            for rank in range(TOP_K):
                block[f"id_{rank + 1}"] = scores["top_ids"][:, :, rank].reshape(-1)
                block[f"p_{rank + 1}"] = scores["top_probs"][:, :, rank].reshape(-1)
            tables["gallery"].append(block)

        if wanted_isolated and n:
            picked = isolated_positions(n, wanted_isolated, cfg.seed, key=(*key, ordinal))
            at = np.flatnonzero(has_next)[picked]                     # rows of the paired positions that were picked
            states = {name: (rows[conditions.index(name)] if name in conditions else maps[name].apply(x))[at] for name in ISOLATED_MAPS}
            alone = score_isolated(lm, layer, ids, pos[picked], states, scores["native_log_probs"][picked])
            block = {name: columns[name][picked] for name in ("direction", "class", "doc_id", "pos", "pos_src")}
            block["loss_native"] = scores["loss"][native][picked]
            for name in ISOLATED_MAPS:
                for metric in ("loss", "kl", "top1"):
                    if metric != "top1" and not np.isfinite(alone[name][metric]).all():
                        raise EvaluateError(f"{doc_id}: the isolated {metric} under {name} is not a number. Nothing was written.")
                    block[f"{metric}_{name}"] = alone[name][metric]
            tables["isolated"].append(block)
        del scores
    return {name: _frame(tables[name], schemas[name]) for name in TABLES}


# --------------------------------------------------------------------------- summary and checks


def summarize(tokens: Any, conditions: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Per class: each condition's loss, KL and top-1 agreement, averaged within documents and then across them."""
    summary: dict[str, dict[str, Any]] = {}
    for cls, part in tokens.groupby("class", sort=False):
        names = [f"{metric}_{c}" for metric in ("loss", "kl", "top1") for c in conditions]
        means = part.groupby("doc_id", sort=False)[names].mean().mean()
        loss = {c: float(means[f"loss_{c}"]) for c in conditions}
        kl = {c: float(means[f"kl_{c}"]) for c in conditions}
        cell: dict[str, Any] = {
            "docs": int(part["doc_id"].nunique()), "tokens": int(len(part)), "exact_rate": float(part["exact"].mean()),
            "loss": loss, "kl": kl, "top1": {c: float(means[f"top1_{c}"]) for c in conditions},
        }
        if "mean" in conditions and "native" in conditions:
            gap = loss["mean"] - loss["native"]
            cell["floor_gap"] = gap
            cell["recovery_reported"] = bool(gap > RECOVERY_MIN_GAP)
            cell["recovery"] = {c: recovery(loss["mean"], loss[c], loss["native"]) for c in conditions}
            cell["fidelity"] = {c: 1 - kl[c] / kl["mean"] for c in conditions}
        if "selfmap" in conditions and "native" in conditions:
            cell["selfmap_largest_token_gap"] = float((part["loss_selfmap"] - part["loss_native"]).abs().max())
        summary[cls] = cell
    return summary


def assess(summary: dict[str, dict[str, Any]], direction: str, vocab: int) -> tuple[dict[str, Any], list[str]]:
    """The M5 acceptance checks. Returns their record and the ones that failed, as messages."""
    checks: dict[str, Any] = {"selfmap": {}, "web": {}}
    failures: list[str] = []
    for cls, cell in summary.items():
        if "selfmap" not in cell["loss"]:
            continue
        gap = abs(cell["loss"]["selfmap"] - cell["loss"]["native"])
        checks["selfmap"][cls] = gap
        if not gap <= SELFMAP_TOLERANCE:
            failures.append(
                f"{direction}, {cls}: selfmap loss {cell['loss']['selfmap']:.4f} differs from native loss "
                f"{cell['loss']['native']:.4f} by more than {SELFMAP_TOLERANCE:g} nats"
            )
    web = summary.get("web")
    if web is None or "recovery" not in web:
        failures.append(f"{direction}: no web documents were scored, so the control checks could not run")
        return checks, failures
    uniform = math.log(vocab)
    checks["web"] = {
        "floor_loss": web["loss"]["mean"], "uniform_guess_loss": uniform,
        "uniform_guess_recovery": recovery(web["loss"]["mean"], uniform, web["loss"]["native"]),
    }
    for control in ("randrot", "otherdoc"):
        if control not in web["recovery"]:
            continue
        value = web["recovery"][control]
        checks["web"][f"{control}_recovery"] = value
        if not value < CONTROL_LIMIT:
            message = f"{direction}, web: {control} recovers {value:.3f}, and the limit is {CONTROL_LIMIT:g}"
            if web["loss"]["mean"] > uniform:
                message += (
                    f". The mean floor costs {web['loss']['mean']:.2f} nats, more than a uniform guess over the "
                    f"vocabulary ({uniform:.2f}), which would itself recover {checks['web']['uniform_guess_recovery']:.3f}"
                )
            failures.append(message)
    if "global" in web["recovery"] and "tokonly" in web["recovery"]:
        checks["web"]["global_recovery"] = web["recovery"]["global"]
        checks["web"]["tokonly_recovery"] = web["recovery"]["tokonly"]
        if not web["loss"]["global"] < web["loss"]["tokonly"]:
            failures.append(
                f"{direction}, web: global recovers {web['recovery']['global']:.3f} and tokonly "
                f"{web['recovery']['tokonly']:.3f}, so the translation does not beat token identity. "
                f"Work through the spec's Pitfalls before treating this as a result"
            )
    return checks, failures


# --------------------------------------------------------------------------- the stage


def _git(root: Path, *args: str) -> Any:
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None


def decision_rule_record(root: Path) -> dict[str, Any]:
    """Where the decision rule stood in git when eval documents were scored.

    The rule lives in ``FINDINGS.md`` and must be committed before the eval
    run. A checkout where it is untracked or modified is refused. A directory
    with no ``FINDINGS.md``, or one that is not a git checkout, cannot be
    checked, and the record says so.
    """
    if not (root / "FINDINGS.md").is_file():
        return {"file": None, "note": "no FINDINGS.md beside the config"}
    inside = _git(root, "rev-parse", "--is-inside-work-tree")
    if inside is None or inside.returncode != 0:
        return {"file": "FINDINGS.md", "commit": None, "note": "not a git checkout, so the rule's commit could not be checked"}
    log = _git(root, "log", "-1", "--format=%H %cI", "--", "FINDINGS.md").stdout.strip()
    dirty = _git(root, "status", "--porcelain", "--", "FINDINGS.md").stdout.strip()
    if not log or dirty:
        raise EvaluateError(
            "FINDINGS.md holds the decision rule, which must be committed to git before eval documents are scored. "
            "Commit FINDINGS.md and rerun."
        )
    commit, when = log.split(" ", 1)
    return {"file": "FINDINGS.md", "commit": commit, "committed_at": when, "head": _git(root, "rev-parse", "HEAD").stdout.strip()}


def check_inputs(cfg: Config, manifest: dict[str, Any], frozen: dict[str, Any], direction: str) -> dict[str, Any]:
    """Refuse maps that were not fit at the frozen layers, or before the states on record. Returns what the run rests on."""
    stages = manifest.get("stages", {})
    if frozen["stale"]:
        raise EvaluateError("the sweep on record was run with other settings. Rerun `lir sweep`, `lir extract` and `lir fit`.")
    fit = stages.get("fit")
    if fit is None:
        raise EvaluateError("there are no maps on disk. Run `lir fit` first.")
    if fit["layers"] != frozen["layers"] or fit["standardize"] != frozen["standardize"]:
        raise EvaluateError(
            f"the maps were fit at blocks {fit['layers']} with standardize {fit['standardize']}, and the frozen setting is "
            f"{frozen['layers']} with standardize {frozen['standardize']}. Rerun `lir fit`."
        )
    if direction not in fit["directions"]:
        raise EvaluateError(f"`lir fit` wrote no maps for {direction}. Add it to evaluate.directions and rerun `lir fit`.")
    if fit.get("failures"):
        raise EvaluateError("`lir fit` recorded failed checks. Fix them before any eval document is scored.")
    for earlier in ("corpus", "sweep", "extract_A", "extract_B"):
        if earlier.startswith("extract") and earlier not in stages:
            raise EvaluateError(f"model {earlier[-1]} has no states on disk. Run `lir extract --model {earlier[-1]}` first.")
        if earlier in stages and stages[earlier]["finished_at"] > fit["finished_at"]:
            raise EvaluateError(f"`lir {earlier.replace('_', ' --model ')}` ran after the maps were fit. Rerun `lir fit`.")
    return {
        "fit": fit["finished_at"], "extract_A": stages["extract_A"]["finished_at"], "extract_B": stages["extract_B"]["finished_at"],
        "seed": cfg.seed, "conditions": list(cfg["evaluate"]["conditions"]),
        "isolated_positions_per_doc": int(cfg["evaluate"]["isolated_positions_per_doc"]),
        "gallery_docs_per_class": int(cfg["evaluate"]["gallery_docs_per_class"]),
    }


def _report(echo: Callable[[str], None], direction: str, summary: dict[str, dict[str, Any]], conditions: Sequence[str]) -> None:
    shown = [c for c in conditions if c not in ("native", "mean")]
    echo(f"{direction}: loss in nats for native and mean, then recovery. Averaged within documents, then across them.")
    echo("  " + f"{'class':10s} {'docs':>4} {'tokens':>6} {'native':>6} {'mean':>6}  " + " ".join(f"{c:>8}" for c in shown))
    for cls, cell in summary.items():
        if "recovery" not in cell:
            continue
        values = " ".join(f"{cell['recovery'][c]:8.3f}" for c in shown)
        note = "" if cell["recovery_reported"] else f"  (floor within {RECOVERY_MIN_GAP} nats of native: use fidelity)"
        echo(f"  {cls:10s} {cell['docs']:4d} {cell['tokens']:6d} {cell['loss']['native']:6.3f} {cell['loss']['mean']:6.3f}  {values}{note}")


def run(
    cfg: Config, direction: str, echo: Callable[[str], None] = print, device: str | None = None, resume: bool = False
) -> dict[str, Any]:
    import pandas as pd
    import pyarrow.parquet as pq

    from lir.corpus import read_corpus
    from lir.extract import load_index
    from lir.features import frequency_bins
    from lir.manifest import frozen_settings, read_manifest, update_manifest
    from lir.maps import load_controls, load_map, load_pairs

    started = time.time()
    if direction not in DIRECTIONS:
        raise EvaluateError(f"unknown direction {direction!r}")
    if direction not in cfg["evaluate"]["directions"]:
        raise EvaluateError(f"{direction} is not in evaluate.directions")
    src, rcv = DIRECTIONS[direction]
    conditions = list(cfg["evaluate"]["conditions"])
    if "native" not in conditions:
        raise EvaluateError("evaluate.conditions must include native: the KL and the top-1 agreement are measured against it")
    manifest = read_manifest(cfg)
    frozen = frozen_settings(cfg)
    inputs = check_inputs(cfg, manifest, frozen, direction)
    rule_record = decision_rule_record(cfg.root)
    try:
        corpus = read_corpus(cfg)
    except RuntimeError as err:
        raise EvaluateError(str(err)) from err
    corpus = corpus[corpus["split"] == "eval"]
    fit_classes = manifest["stages"]["fit"]["directions"][direction]["classes"]
    classes = [cls for cls in cfg["corpus"]["classes"] if cls in fit_classes and (corpus["class"] == cls).any()]
    if not classes:
        raise EvaluateError("the corpus has no eval documents of a class that has maps")

    schemas = table_schemas(conditions)
    results = cfg.run_dir / "results"
    other = manifest["stages"].get(f"evaluate_{OPPOSITE[direction]}")
    keep_other = other is not None and other.get("inputs") == inputs
    for name, file in TABLES.items():
        if keep_other and (results / file).is_file() and pq.read_schema(results / file).names != schemas[name].names:
            raise EvaluateError(
                f"{results / file} has other columns than this run would write. Remove it, or rerun both directions."
            )
    if other is not None and not keep_other:
        echo(f"  the {OPPOSITE[direction]} rows on disk were scored from other maps or settings and will be dropped. Rerun that direction.")

    indexes = {role: load_index(cfg, role) for role in (src, rcv)}
    web_fit = indexes[rcv][(indexes[rcv]["class"] == "web") & (indexes[rcv]["split"] == "fit")]
    bins = frequency_bins(web_fit["token_id"].to_numpy())
    controls = load_controls(cfg, direction)
    shared = {"global": load_map(cfg, direction, "global"), "pooled": load_map(cfg, direction, "pooled")}
    rule = manifest["stages"][f"extract_{rcv}"]["start_rule"]
    layer = frozen["layers"][rcv]
    work = cfg.run_dir / "work" / f"evaluate_{direction}"
    if not resume and work.is_dir():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    lm = load_lm(cfg["models"][rcv], rcv, device)
    try:
        recorded = manifest.get("models", {}).get(rcv, {})
        if recorded.get("commit") != lm.commit:
            raise EvaluateError(f"model {rcv} is at commit {lm.commit}, and its states were stored from {recorded.get('commit')}")
        vocab = int(lm.model.config.vocab_size)
        echo(
            f"{direction}: {lm.hf} on {lm.device} in {lm.dtype} receives at block {layer} of {lm.n_blocks}; "
            f"{len(conditions)} conditions, standardize {frozen['standardize']}, start rule {rule}"
        )
        parts: dict[str, list] = {name: [] for name in TABLES}
        for cls in classes:
            tick = time.time()
            marker = work / f"{cls}.json"
            paths = {name: work / f"{cls}.{name}.parquet" for name in TABLES}
            if resume and marker.is_file() and json.loads(marker.read_text()) == inputs:
                frames = {name: pq.read_table(paths[name]).to_pandas() for name in TABLES}
                echo(f"  {cls}: {frames['tokens']['doc_id'].nunique()} documents taken from an interrupted run")
            else:
                maps = {**shared, "local": load_map(cfg, direction, "local", cls), "flex": load_map(cfg, direction, "flex", cls)}
                frames = evaluate_class(
                    cfg, direction, cls, "eval", lm, layer, rule, corpus[corpus["class"] == cls],
                    load_pairs(cfg, direction, cls, "eval"), indexes, controls, maps, bins, schemas,
                )
                for name in TABLES:
                    _write(frames[name], schemas[name], paths[name])
                marker.write_text(json.dumps(inputs))
                echo(
                    f"  {cls}: {frames['tokens']['doc_id'].nunique()} documents, {len(frames['tokens'])} tokens, "
                    f"{len(frames['isolated'])} isolated swaps, {time.time() - tick:.0f}s"
                )
            for name in TABLES:
                parts[name].append(frames[name])
        device_used, dtype_used = lm.device, lm.dtype
    finally:
        unload(lm)

    new = {name: pd.concat(parts[name], ignore_index=True) for name in TABLES}
    merged = {name: _merge(new[name], results / TABLES[name], direction, keep_other, schemas[name]) for name in TABLES}
    merged["tokens"] = withhold_ids(fill_src_loss(merged["tokens"]))
    for name in TABLES:
        _write(merged[name], schemas[name], results / TABLES[name])
    shutil.rmtree(work)

    own = merged["tokens"][merged["tokens"]["direction"] == direction]
    summary = summarize(own, conditions)
    checks, failures = assess(summary, direction, vocab)
    _report(echo, direction, summary, conditions)
    record = {
        "direction": direction, "source": src, "receiver": rcv, "layers": frozen["layers"], "standardize": frozen["standardize"],
        "start_rule": rule, "device": device_used, "dtype": dtype_used, "conditions": conditions, "classes_scored": classes,
        "documents": int(own["doc_id"].nunique()), "tokens": int(len(own)),
        "isolated_rows": int((merged["isolated"]["direction"] == direction).sum()),
        "gallery_rows": int((merged["gallery"]["direction"] == direction).sum()),
        "src_loss_filled": int(own["src_loss"].notna().sum()),
        "vocab": vocab, "classes": summary, "checks": checks, "failures": failures,
        "decision_rule": rule_record, "inputs": inputs, "other_direction_kept": bool(keep_other),
        "tables": {name: f"results/{file}" for name, file in TABLES.items()},
        "seconds": round(time.time() - started),
    }
    update_manifest(cfg, f"evaluate_{direction}", extra=record)
    echo(
        f"evaluate {direction} finished in {time.time() - started:.0f}s: {record['tokens']} tokens of {record['documents']} "
        f"documents in {results / TABLES['tokens']}"
    )
    return record


# --------------------------------------------------------------------------- the fit-size check (spec, Analysis)

SIZE_KEY = 1000            # names the draw of the size check's fit positions; class draws use the class's index here
SIZE_ROWS = ("native", "mean", "pooled", "pooled_n")
SIZE_TABLE = "size_check.parquet"


def fit_pooled_n(cfg: Config, direction: str, standardize: str) -> tuple[Any, dict[str, Any]]:
    """The ``pooled`` rotation refit on ``map.n_fit_positions`` positions in total. Returns the map and what it was fit on.

    ``pooled`` is fit on every fit position of every class, several times what
    ``global`` and ``local`` see. This refit holds the content mix and shrinks
    the count: the positions are one seeded draw from all fit pairs at once, so
    each class keeps about the share it has in ``pooled``.
    """
    from lir.extract import load_states
    from lir.maps import Moments, load_pairs, rotation_from_moments, select_positions

    src, rcv = DIRECTIONS[direction]
    pairs = load_pairs(cfg, direction, split="fit")
    wanted = int(cfg["map"]["n_fit_positions"])
    keep = np.zeros(len(pairs), dtype=bool)
    keep[select_positions(len(pairs), wanted, cfg.seed, key=(list(DIRECTIONS).index(direction), SIZE_KEY))] = True
    total = None
    by_class: dict[str, int] = {}
    for cls in dict.fromkeys(pairs["class"]):
        part = pairs[keep & (pairs["class"] == cls).to_numpy()]
        by_class[cls] = int(len(part))
        if not len(part):
            continue
        x = np.asarray(load_states(cfg, src, cls, "fit"))[part["row_src"].to_numpy()]
        y = np.asarray(load_states(cfg, rcv, cls, "fit"))[part["row_rcv"].to_numpy()]
        moments = Moments.of(x, y)
        total = moments if total is None else total + moments
    if total is None:
        raise EvaluateError(f"there are no fit pairs for {direction}. Run `lir fit` first.")
    refit = rotation_from_moments(total, standardize)
    return refit, {
        "positions": int(total.n), "positions_available": int(len(pairs)), "by_class": by_class,
        "scale": refit.scale, "orthonormality_error": refit.orthonormality_error(),
    }


def size_check_summary(rows: Any) -> dict[str, dict[str, float]]:
    """Per class: the recovery of ``pooled`` and of its refit, and how far the refit moved it. Averaged across documents."""
    summary: dict[str, dict[str, float]] = {}
    for cls, part in rows.groupby("class", sort=False):
        mean = part[[f"loss_{name}" for name in SIZE_ROWS]].mean()
        full = recovery(mean["loss_mean"], mean["loss_pooled"], mean["loss_native"])
        small = recovery(mean["loss_mean"], mean["loss_pooled_n"], mean["loss_native"])
        summary[cls] = {"recovery_pooled": float(full), "recovery_pooled_n": float(small), "moved": float(small - full)}
    return summary


def size_check(cfg: Config, direction: str, echo: Callable[[str], None] = print, device: str | None = None) -> dict[str, Any]:
    """Score ``pooled`` and its refit on N positions on every eval document, and write ``results/size_check.parquet``.

    One row per document and direction: the document's mean loss under
    ``native``, ``mean``, ``pooled`` and ``pooled_n``, all from one pass, so the
    two maps are compared at the same batch shape. The check follows the eval
    run: it needs that direction's ``lir evaluate`` on record, scored from the
    maps now on disk.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from lir.corpus import read_corpus
    from lir.extract import load_index, load_states
    from lir.manifest import frozen_settings, read_manifest, update_manifest
    from lir.maps import load_controls, load_map, load_pairs

    started = time.time()
    if direction not in DIRECTIONS:
        raise EvaluateError(f"unknown direction {direction!r}")
    src, rcv = DIRECTIONS[direction]
    manifest = read_manifest(cfg)
    frozen = frozen_settings(cfg)
    inputs = check_inputs(cfg, manifest, frozen, direction)
    scored = manifest["stages"].get(f"evaluate_{direction}")
    if scored is None or scored.get("inputs") != inputs:
        raise EvaluateError(
            f"the size check follows the eval run, and {direction} has none on record from the maps on disk. "
            f"Run `lir evaluate --direction {direction}` first."
        )
    try:
        corpus = read_corpus(cfg)
    except RuntimeError as err:
        raise EvaluateError(str(err)) from err
    corpus = corpus[corpus["split"] == "eval"]
    classes = list(scored["classes_scored"])

    refit, fitted = fit_pooled_n(cfg, direction, frozen["standardize"])
    pooled = load_map(cfg, direction, "pooled")
    controls = load_controls(cfg, direction)
    echo(
        f"{direction}: pooled refit on {fitted['positions']} of {fitted['positions_available']} fit positions, "
        f"scale {refit.scale:.4f} against {pooled.scale:.4f}"
    )
    index = load_index(cfg, rcv)
    rule = manifest["stages"][f"extract_{rcv}"]["start_rule"]
    layer = frozen["layers"][rcv]
    columns: dict[str, list] = {name: [] for name in ("direction", "class", "doc_id", "tokens", *(f"loss_{r}" for r in SIZE_ROWS))}
    lm = load_lm(cfg["models"][rcv], rcv, device)
    try:
        for cls in classes:
            tick = time.time()
            docs = corpus[corpus["class"] == cls]
            texts = dict(zip(docs["doc_id"], docs["text"]))
            pairs = load_pairs(cfg, direction, cls, "eval")
            states_src = load_states(cfg, src, cls, "eval")
            stored = _spans_of(index, cls, "eval")
            for doc_id, part in pairs.groupby("doc_id", sort=False):
                ids, _ = encode(lm.tokenizer, texts[doc_id], rule, cfg["corpus"]["max_tokens"])
                pos_rcv = part["pos_rcv"].to_numpy().astype(np.int64)
                ids_at = np.asarray(ids, dtype=np.int64)
                if pos_rcv.max() >= len(ids) or not np.array_equal(stored["token_id"][part["row_rcv"].to_numpy()], ids_at[pos_rcv]):
                    raise EvaluateError(
                        f"{doc_id} does not tokenize the way it did when model {rcv}'s states were stored. "
                        f"Rerun `lir extract --model {rcv}` and `lir fit`."
                    )
                x = np.asarray(states_src[part["row_src"].to_numpy()])
                rows = [None, np.tile(controls.mean, (len(pos_rcv), 1)), pooled.apply(x), refit.apply(x)]
                loss = score_rows(lm, layer, ids, rows, pos_rcv)
                if not loss.size:
                    continue
                if not np.isfinite(loss).all():
                    raise EvaluateError(f"{doc_id}: a loss in the size check is not a number. Nothing was written.")
                columns["direction"].append(direction)
                columns["class"].append(cls)
                columns["doc_id"].append(doc_id)
                columns["tokens"].append(loss.shape[1])
                for name, value in zip(SIZE_ROWS, loss.astype(np.float64).mean(axis=1)):
                    columns[f"loss_{name}"].append(float(value))
            echo(f"  {cls}: {sum(c == cls for c in columns['class'])} documents, {time.time() - tick:.0f}s")
    finally:
        unload(lm)

    new = pd.DataFrame(columns)
    path = cfg.run_dir / "results" / SIZE_TABLE
    other = manifest["stages"].get(f"size_check_{OPPOSITE[direction]}")
    if other is not None and other.get("inputs") == inputs and path.is_file():
        old = pq.read_table(path).to_pandas()
        both = {direction: new, OPPOSITE[direction]: old[old["direction"] == OPPOSITE[direction]]}
        new_and_old = pd.concat([both[d] for d in DIRECTIONS if len(both[d])], ignore_index=True)
    else:
        new_and_old = new
    schema = pa.schema(
        [("direction", pa.string()), ("class", pa.string()), ("doc_id", pa.string()), ("tokens", pa.int32())]
        + [(f"loss_{name}", pa.float64()) for name in SIZE_ROWS]
    )
    _write(new_and_old, schema, path)

    summary = size_check_summary(new)
    echo(f"{direction}: recovery of pooled on every fit position, then on {fitted['positions']}, then the difference")
    for cls, cell in summary.items():
        echo(f"  {cls:10s} {cell['recovery_pooled']:7.3f} {cell['recovery_pooled_n']:7.3f} {cell['moved']:+7.3f}")
    record = {
        "direction": direction, "inputs": inputs, "refit": fitted, "classes": summary, "documents": int(len(new)),
        "table": f"results/{SIZE_TABLE}", "seconds": round(time.time() - started),
    }
    update_manifest(cfg, f"size_check_{direction}", extra=record)
    echo(f"size check {direction} finished in {time.time() - started:.0f}s: {len(new)} documents in {path}")
    return record


def rehydrate(cfg: Config, echo: Callable[[str], None] = print) -> Path:
    """Rebuild each evaluated token's text from its document and character offsets, for local use only.

    The result tables hold no text, because some sources may not be
    redistributed. This writes ``runs/<run_id>/rehydrated/tokens.parquet``, the
    token table with a ``text`` column, outside the committed ``results/``.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from lir.corpus import read_corpus

    path = cfg.run_dir / "results" / TABLES["tokens"]
    if not path.is_file():
        raise EvaluateError(f"{path} does not exist. Run `lir evaluate` first.")
    try:
        corpus = read_corpus(cfg)
    except RuntimeError as err:
        raise EvaluateError(str(err)) from err
    texts = dict(zip(corpus["doc_id"], corpus["text"]))
    tokens = ids_as_integers(pq.read_table(path).to_pandas())
    missing = sorted(set(tokens["doc_id"]) - set(texts))
    if missing:
        raise EvaluateError(f"{len(missing)} documents of the token table are not in the corpus, for example {missing[0]}. Rerun `lir corpus`.")
    tokens["text"] = [texts[doc_id][a:b] for doc_id, a, b in zip(tokens["doc_id"], tokens["char_start"], tokens["char_end"])]
    out = cfg.run_dir / "rehydrated" / TABLES["tokens"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pandas(tokens, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, out)
    echo(f"rehydrated {len(tokens)} tokens of {tokens['doc_id'].nunique()} documents into {out}")
    return out
