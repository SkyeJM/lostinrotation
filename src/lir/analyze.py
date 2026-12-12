"""Stage 6: the tables, the loss ledger, the anatomy, the structure ladder and the figures.

Everything comes from files under ``runs/<run_id>/results/``:

- ``tokens.parquet``: the class tables, the ledger, the decision rule, the
  anatomy and the source-knowledge check.
- ``tokens_isolated.parquet``: the isolated-swap summary.
- ``size_check.parquet``, from ``lir evaluate --size-check``: the ledger's
  fit-size check. Without it the analysis says the check has not run.
- the stored states and maps, when they are on disk: the structure ladder. Its
  table is kept in ``results/tables/ladder.csv``, so a clone that holds only
  the results reuses it and still rebuilds every other table and figure.

The stage writes ``results/tables/*.csv``, ``results/figures/*.png``, a copy of
the manifest in ``results/manifest.json``, and every section of ``FINDINGS.md``
except the decision rule, which it carries over unchanged.

Class numbers average within each document first and then across documents.
Intervals are 95% bootstrap intervals over documents. One set of resamples per
direction and class serves every statistic, so a ratio and its parts move
together.
"""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from lir.config import CLASSES, MAPS, Config
from lir.evaluate import CONTROL_LIMIT, DIRECTIONS, RECOVERY_MIN_GAP, SIZE_TABLE, TABLES

LEDGER = ("coverage", "curvature", "shape", "residual")
LEDGER_TERMS = {"coverage": ("global", "pooled"), "curvature": ("pooled", "local"), "shape": ("local", "flex")}
ONE_KEY_SHARE, ONE_KEY_CLASSES = 0.10, 7      # the decision rule, as written in FINDINGS.md before the eval run
KEYRING_SHARE, KEYRING_CLASSES = 0.25, 3
SIZE_LIMIT = 0.02            # spec: a recovery that moves by more than this makes the ledger sensitive to fit size
SOURCE_GAP = 1.0             # nats: the source "did not know" a token when its loss is this far above the receiver's
ANATOMY_FEATURES = ("class", "token_class", "freq_bin", "exact", "context_band")
ANATOMY_CONDITIONS = ("tokonly", *MAPS)
ANATOMY_PENALTY = 1.0        # the ridge penalty of the anatomy model, in tokens
NEIGHBOURS = 10              # the ladder's local rung: mutual 10-nearest-neighbour overlap
RUNGS = ("local", "global", "metric")
RUNG_STATISTIC = {
    "local": "mutual 10-nearest-neighbour overlap by cosine",
    "global": "linear CKA",
    "metric": "mean cosine after the class's local rotation",
}
BOOT_STREAM = 41             # keeps the bootstrap apart from any other use of the seed
LADDER_STREAM = 43
LADDER_KEY = 500             # names the ladder's random rotations; the randrot control uses the direction alone
# Figures quoted from other work in the limits of FINDINGS.md, each read at its source on QUOTED_ON (DECISIONS.md, R54).
# They are the only numbers in FINDINGS.md that no file under results/ holds.
QUOTED_ON = "December 12, 2026"
IMPRINT = {
    "link": "[Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint)", "by": "Divergent Labs, November 30, 2026",
    "small": ("49%", "0.5B"), "large": ("86%", "32B"),
}
TRANSLATENT = {
    "link": "[TransLatent](https://arxiv.org/abs/2612.09098)", "by": "a preprint of December 5, 2026",
    "recovery": {"web": ("held-out web text", "0.888"), "code": ("Python code", "0.748")},
}
FINDINGS = "FINDINGS.md"
RULE_HEADING = "## Decision rule"
UNRELEASED_STAGES = ("analyze", "export_site")
TABLE_FILES = ("classes", "ledger", "decision", "anatomy", "anatomy_model", "pairing", "source_knowledge", "isolated", "size_check", "ladder")
FIGURES = ("recovery_heatmap", "ledger", "excess_by_token_class", "recovery_by_context", "ladder")


class AnalyzeError(RuntimeError):
    """The analysis cannot run, or would write something it must not."""


# --------------------------------------------------------------------------- document means and the bootstrap


def document_table(tokens: Any, columns: Sequence[str]):
    """One row per document, in table order: its class and the mean of each column over its evaluated tokens."""
    values = tokens[list(columns)].astype("float64")
    values.insert(0, "doc_id", tokens["doc_id"].to_numpy())
    values.insert(0, "class", tokens["class"].to_numpy())
    return values.groupby(["class", "doc_id"], sort=False).mean().reset_index()


def resample_weights(n_docs: int, resamples: int, seed: int, key: Sequence[int]) -> np.ndarray:
    """How often each document is drawn in each bootstrap resample: (resamples, n_docs), rows summing to n_docs."""
    rng = np.random.default_rng([seed, BOOT_STREAM, *key])
    drawn = rng.integers(0, n_docs, size=(resamples, n_docs))
    weights = np.zeros((resamples, n_docs))
    np.add.at(weights, (np.arange(resamples)[:, None], drawn), 1.0)
    return weights


def class_weights(classes: Sequence[str], resamples: int, seed: int, direction: str) -> np.ndarray:
    """Resample weights for documents listed class by class: every class is resampled on its own.

    ``classes`` gives each document's class, with a class's documents side by
    side. The draw for a class depends only on the seed, the direction and the
    class, so every table resamples the same documents.
    """
    classes = np.asarray(classes)
    weights = np.zeros((resamples, len(classes)))
    for cls in dict.fromkeys(classes.tolist()):
        at = np.flatnonzero(classes == cls)
        if not np.array_equal(at, np.arange(at[0], at[0] + len(at))):
            raise AnalyzeError(f"the documents of {cls} are not side by side in the table")
        key = (list(DIRECTIONS).index(direction), CLASSES.index(cls) if cls in CLASSES else len(CLASSES))
        weights[:, at] = resample_weights(len(at), resamples, seed, key)
    return weights


def weighted_means(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The mean of each column in each resample, skipping documents where the column is empty: (resamples, columns)."""
    present = np.isfinite(values)
    totals = weights @ np.where(present, values, 0.0)
    counts = weights @ present.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return totals / counts


def document_mean(values: np.ndarray) -> np.ndarray:
    """The mean of each column over the documents that have it. A column no document has gives NaN, without a warning."""
    return weighted_means(values, np.ones((1, len(values))))[0]


def interval(samples: np.ndarray) -> tuple[Any, Any]:
    """The 95% percentile interval of a bootstrap, along the first axis. NaN where every resample is empty."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    return lo, hi


def _ratio(top: Any, bottom: Any) -> Any:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.asarray(bottom) != 0, np.asarray(top) / np.asarray(bottom), np.nan)


def _stat(row: dict[str, Any], name: str, point: Any, samples: Any) -> None:
    lo, hi = interval(np.asarray(samples))
    row[name], row[f"{name}_lo"], row[f"{name}_hi"] = float(point), float(lo), float(hi)


# --------------------------------------------------------------------------- class tables


def class_table(tokens: Any, direction: str, conditions: Sequence[str], resamples: int, seed: int):
    """Per class and condition: loss, excess, both recoveries and fidelity, each with its interval.

    Recovery is measured up from the ``mean`` floor and context recovery from
    the ``tokonly`` floor. Each is flagged as reported only where its floor is
    more than 0.5 nats above ``native``, the spec's rule for the first and the
    same rule read across to the second.
    """
    import pandas as pd

    columns = [f"{metric}_{c}" for metric in ("loss", "kl", "top1") for c in conditions]
    docs = document_table(tokens, columns)
    weights = class_weights(docs["class"], resamples, seed, direction)
    rows = []
    for cls in dict.fromkeys(docs["class"]):
        at = np.flatnonzero(docs["class"].to_numpy() == cls)
        values = docs.iloc[at][columns].to_numpy()
        point = dict(zip(columns, values.mean(axis=0)))
        boot = dict(zip(columns, weighted_means(values, weights[:, at]).T))
        n_tokens = int((tokens["class"] == cls).sum())
        for c in conditions:
            row: dict[str, Any] = {"direction": direction, "class": cls, "condition": c, "docs": len(at), "tokens": n_tokens}

            def derive(store: dict[str, Any], c: str = c) -> dict[str, Any]:
                loss, native = store[f"loss_{c}"], store["loss_native"]
                derived = {"loss": loss, "excess": loss - native, "kl": store[f"kl_{c}"], "top1": store[f"top1_{c}"]}
                if "mean" in conditions:
                    derived["recovery"] = _ratio(store["loss_mean"] - loss, store["loss_mean"] - native)
                    derived["fidelity"] = 1 - _ratio(store[f"kl_{c}"], store["kl_mean"])
                if "tokonly" in conditions:
                    derived["context_recovery"] = _ratio(store["loss_tokonly"] - loss, store["loss_tokonly"] - native)
                return derived

            points, samples = derive(point), derive(boot)
            for stat in points:
                _stat(row, stat, points[stat], samples[stat])
            if "mean" in conditions:
                row["recovery_reported"] = bool(point["loss_mean"] - point["loss_native"] > RECOVERY_MIN_GAP)
            if "tokonly" in conditions:
                row["context_reported"] = bool(point["loss_tokonly"] - point["loss_native"] > RECOVERY_MIN_GAP)
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the ledger and the decision rule


def ledger_lines(excess: dict[str, Any]) -> dict[str, Any]:
    """The four ledger lines from the excess loss under each map. They sum to ``excess['global']``.

    The split is sequential: coverage first, then curvature, then shape, and
    the residual is what ``flex`` still loses.
    """
    lines = {line: excess[first] - excess[second] for line, (first, second) in LEDGER_TERMS.items()}
    lines["residual"] = excess["flex"]
    return lines


def ledger_table(tokens: Any, direction: str, resamples: int, seed: int):
    """Per class: ``excess_global`` and its four lines in nats, and each line as a share of ``excess_global``."""
    import pandas as pd

    columns = ["loss_native", *(f"loss_{m}" for m in MAPS)]
    docs = document_table(tokens, columns)
    weights = class_weights(docs["class"], resamples, seed, direction)
    rows = []
    for cls in dict.fromkeys(docs["class"]):
        at = np.flatnonzero(docs["class"].to_numpy() == cls)
        values = docs.iloc[at][columns].to_numpy()
        point = dict(zip(columns, values.mean(axis=0)))
        boot = dict(zip(columns, weighted_means(values, weights[:, at]).T))
        excess = {m: point[f"loss_{m}"] - point["loss_native"] for m in MAPS}
        excess_boot = {m: boot[f"loss_{m}"] - boot["loss_native"] for m in MAPS}
        lines, lines_boot = ledger_lines(excess), ledger_lines(excess_boot)
        lines["excess_global"], lines_boot["excess_global"] = excess["global"], excess_boot["global"]
        for line in ("excess_global", *LEDGER):
            row: dict[str, Any] = {"direction": direction, "class": cls, "line": line, "docs": len(at)}
            _stat(row, "nats", lines[line], lines_boot[line])
            _stat(row, "share", _ratio(lines[line], excess["global"]), _ratio(lines_boot[line], excess_boot["global"]))
            rows.append(row)
    return pd.DataFrame(rows)


def decide(ledger: Any, nats: str = "nats", share: str = "share") -> dict[str, Any]:
    """Apply the decision rule to one direction's ledger.

    One key: curvature is under 10% of ``excess_global`` in at least seven
    classes. Keyring: curvature is over 25% of it, with an interval that
    excludes zero, in at least three. Mixed: anything else. The share is
    signed, so a negative curvature counts as under 10%. The interval is that
    of the curvature in nats.
    """
    curvature = ledger[ledger["line"] == "curvature"]
    one_key = [r["class"] for _, r in curvature.iterrows() if r[share] < ONE_KEY_SHARE]
    keyring = [
        r["class"] for _, r in curvature.iterrows()
        if r[share] > KEYRING_SHARE and (r[f"{nats}_lo"] > 0 or r[f"{nats}_hi"] < 0)
    ]
    if len(one_key) >= ONE_KEY_CLASSES:
        verdict = "One key"
    elif len(keyring) >= KEYRING_CLASSES:
        verdict = "Keyring"
    else:
        verdict = "Mixed"
    return {"verdict": verdict, "classes": int(len(curvature)), "one_key_classes": one_key, "keyring_classes": keyring}


# --------------------------------------------------------------------------- the anatomy


def band_labels(edges: Sequence[int]) -> list[str]:
    edges = [int(e) for e in edges]
    return [f"{lo}-{hi - 1}" for lo, hi in zip(edges, edges[1:])] + [f"{edges[-1]}+"]


def context_bands(ctx_tokens: Any, edges: Sequence[int]) -> np.ndarray:
    """The context band of each token: its label, from the number of receiver tokens before it."""
    labels = np.array(band_labels(edges), dtype=object)
    at = np.searchsorted(np.asarray(edges), np.asarray(ctx_tokens), side="right") - 1
    if (at < 0).any():
        raise AnalyzeError(f"a token has fewer than {edges[0]} tokens of context, below the first band")
    return labels[at]


def anatomy_levels(tokens: Any, edges: Sequence[int]) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Each anatomy feature as (the level of every token, the levels in display order). Levels are strings."""
    from lir.features import FREQ_BINS, TOKEN_CLASSES

    exact = np.where(tokens["exact"].to_numpy(), "exact", "inexact").astype(object)
    freq = tokens["freq_bin"].to_numpy().astype(int).astype(str).astype(object)
    seen = lambda values, order: [level for level in order if level in set(values.tolist())]      # noqa: E731
    classes = tokens["class"].to_numpy().astype(object)
    token_class = tokens["token_class"].to_numpy().astype(object)
    bands = context_bands(tokens["ctx_tokens"].to_numpy(), edges)
    return {
        "class": (classes, list(dict.fromkeys(classes.tolist()))),
        "token_class": (token_class, seen(token_class, TOKEN_CLASSES)),
        "freq_bin": (freq, seen(freq, [str(b) for b in range(FREQ_BINS + 1)])),
        "exact": (exact, seen(exact, ["exact", "inexact"])),
        "context_band": (bands, seen(bands, band_labels(edges))),
    }


def anatomy_table(tokens: Any, direction: str, edges: Sequence[int], resamples: int, seed: int):
    """Excess loss, recovery and KL for each level of each feature, pooled over the classes.

    A level's number is the mean over the documents that have such tokens of
    each document's own mean. Documents are resampled within their class.
    """
    import pandas as pd

    conditions = ("native", "mean", *ANATOMY_CONDITIONS)
    columns = [f"loss_{c}" for c in conditions] + ["kl_global"]
    doc_order = tokens[["class", "doc_id"]].drop_duplicates().reset_index(drop=True)
    weights = class_weights(doc_order["class"], resamples, seed, direction)
    values = tokens[columns].astype("float64")
    values.insert(0, "doc_id", tokens["doc_id"].to_numpy())
    rows = []
    for feature, (levels_of, levels) in anatomy_levels(tokens, edges).items():
        for level in levels:
            mask = levels_of == level
            part = values[mask].groupby("doc_id", sort=False).mean().reindex(doc_order["doc_id"]).to_numpy()
            point = dict(zip(columns, document_mean(part)))
            boot = dict(zip(columns, weighted_means(part, weights).T))
            base = {"direction": direction, "feature": feature, "level": level, "tokens": int(mask.sum()),
                    "docs": int(np.isfinite(part[:, 0]).sum())}
            for c in ANATOMY_CONDITIONS:
                for measure, stat in (
                    ("excess", lambda s, c=c: s[f"loss_{c}"] - s["loss_native"]),
                    ("recovery", lambda s, c=c: _ratio(s["loss_mean"] - s[f"loss_{c}"], s["loss_mean"] - s["loss_native"])),
                ):
                    row = {**base, "measure": measure, "condition": c}
                    _stat(row, "value", stat(point), stat(boot))
                    rows.append(row)
            row = {**base, "measure": "kl", "condition": "global"}
            _stat(row, "value", point["kl_global"], boot["kl_global"])
            rows.append(row)
    return pd.DataFrame(rows)


def _centered_effects(beta: np.ndarray, counts: np.ndarray, groups: Sequence[slice]) -> np.ndarray:
    """Move each feature's coefficients to deviations from their token-weighted mean. The fitted values do not change."""
    beta = np.array(beta, dtype=np.float64)
    for group in groups:
        w = counts[..., group]
        shift = (beta[..., group] * w).sum(axis=-1, keepdims=True) / w.sum(axis=-1, keepdims=True)
        beta[..., group] -= shift
        beta[..., :1] += shift
    return beta


def anatomy_model(tokens: Any, direction: str, edges: Sequence[int], resamples: int, seed: int, penalty: float = ANATOMY_PENALTY):
    """One ridge model of ``log(1 + kl_global)`` on the one-hot features, with bootstrap intervals.

    Every token counts once. The intercept is not penalized. Each feature's
    coefficients are reported as deviations from their token-weighted mean, so
    a coefficient reads as "this much above or below the average token, other
    features equal", and a rare level does not move the others.
    """
    import pandas as pd

    features = anatomy_levels(tokens, edges)
    names: list[tuple[str, str]] = [("intercept", "")]
    blocks = [np.ones((len(tokens), 1))]
    groups: list[slice] = []
    for feature in ANATOMY_FEATURES:
        levels_of, levels = features[feature]
        groups.append(slice(len(names), len(names) + len(levels)))
        names += [(feature, level) for level in levels]
        blocks.append((levels_of[:, None] == np.array(levels, dtype=object)[None, :]).astype(np.float64))
    x = np.concatenate(blocks, axis=1)
    y = np.log1p(tokens["kl_global"].to_numpy().astype(np.float64))
    doc_order = tokens[["class", "doc_id"]].drop_duplicates().reset_index(drop=True)
    starts = np.flatnonzero(np.r_[True, tokens["doc_id"].to_numpy()[1:] != tokens["doc_id"].to_numpy()[:-1]])
    if len(starts) != len(doc_order):
        raise AnalyzeError("a document's tokens are not side by side in the token table")
    bounds = np.r_[starts, len(tokens)]
    p = x.shape[1]
    gram = np.stack([x[a:b].T @ x[a:b] for a, b in zip(bounds, bounds[1:])])           # (docs, p, p)
    moment = np.stack([x[a:b].T @ y[a:b] for a, b in zip(bounds, bounds[1:])])         # (docs, p)
    ridge = penalty * np.diag(np.r_[0.0, np.ones(p - 1)])

    def solve(g: np.ndarray, b: np.ndarray) -> np.ndarray:
        beta = np.linalg.solve(g + ridge, b[..., None])[..., 0]
        return _centered_effects(beta, np.diagonal(g, axis1=-2, axis2=-1), groups)

    point = solve(gram.sum(axis=0), moment.sum(axis=0))
    weights = class_weights(doc_order["class"], resamples, seed, direction)
    boot = solve((weights @ gram.reshape(len(gram), -1)).reshape(resamples, p, p), weights @ moment)
    lo, hi = interval(boot)
    counts = x.sum(axis=0).astype(int)
    return pd.DataFrame({
        "direction": direction, "feature": [n[0] for n in names], "level": [n[1] for n in names],
        "tokens": counts, "coefficient": point, "coefficient_lo": lo, "coefficient_hi": hi,
    })


def largest_effects(model: Any, n: int = 3):
    """The ``n`` coefficients furthest from zero among those whose interval excludes zero.

    A feature with two levels counts once, by its larger coefficient: the other
    level says the same thing with the sign turned.
    """
    sure = model[(model["feature"] != "intercept") & ((model["coefficient_lo"] > 0) | (model["coefficient_hi"] < 0))]
    ranked = sure.reindex(sure["coefficient"].abs().sort_values(ascending=False).index)
    two_level = {feature for feature, levels in model.groupby("feature")["level"].nunique().items() if levels == 2}
    return ranked[~(ranked["feature"].isin(two_level) & ranked.duplicated("feature"))].head(n)


# --------------------------------------------------------------------------- pairing, source knowledge and the isolated swap


def pairing_table(tokens: Any, direction: str, resamples: int, seed: int):
    """Where the excess loss sits by pairing: on tokens whose two tokenizers end together, and on the rest.

    An inexactly paired position receives the state of a source token that ends
    earlier, so the source had not read all of the receiver's token. The shares
    say how much of ``excess_global`` and of the residual, ``excess_flex``,
    falls on those positions.
    """
    import pandas as pd

    native = tokens["loss_native"].to_numpy(np.float64)
    inexact = ~tokens["exact"].to_numpy()
    frame = pd.DataFrame({"class": tokens["class"].to_numpy(), "doc_id": tokens["doc_id"].to_numpy(), "inexact": inexact.astype(np.float64)})
    for m in ("global", "flex"):
        excess = tokens[f"loss_{m}"].to_numpy(np.float64) - native
        frame[f"{m}_all"] = excess
        frame[f"{m}_on_inexact"] = excess * inexact                      # summed over the document, as a share of all its tokens
        frame[f"{m}_exact"] = np.where(inexact, np.nan, excess)          # the mean over the document's exact tokens
        frame[f"{m}_inexact"] = np.where(inexact, excess, np.nan)
    columns = [c for c in frame.columns if c not in ("class", "doc_id")]
    docs = frame.groupby(["class", "doc_id"], sort=False)[columns].mean().reset_index()
    weights = class_weights(docs["class"], resamples, seed, direction)
    rows = []
    for cls in dict.fromkeys(docs["class"]):
        at = np.flatnonzero(docs["class"].to_numpy() == cls)
        values = docs.iloc[at][columns].to_numpy()
        point = dict(zip(columns, document_mean(values)))
        boot = dict(zip(columns, weighted_means(values, weights[:, at]).T))
        row: dict[str, Any] = {"direction": direction, "class": cls, "docs": len(at), "tokens": int((tokens["class"] == cls).sum()),
                               "exact_rate": float(1 - point["inexact"])}
        for m in ("global", "flex"):
            _stat(row, f"excess_{m}_exact", point[f"{m}_exact"], boot[f"{m}_exact"])
            _stat(row, f"excess_{m}_inexact", point[f"{m}_inexact"], boot[f"{m}_inexact"])
            _stat(row, f"inexact_share_of_excess_{m}", _ratio(point[f"{m}_on_inexact"], point[f"{m}_all"]),
                  _ratio(boot[f"{m}_on_inexact"], boot[f"{m}_all"]))
        rows.append(row)
    return pd.DataFrame(rows)



def source_knowledge_table(tokens: Any, direction: str, resamples: int, seed: int, gap: float = SOURCE_GAP):
    """How much of ``excess_flex`` falls on tokens the source itself predicted badly.

    Only tokens with ``src_loss`` count: the pairing is exact and both models
    predict the same next characters. A token is flagged when the source's own
    loss is more than ``gap`` nats above the receiver's.
    """
    import pandas as pd

    known = tokens[tokens["src_loss"].notna()]
    rows = []
    if not len(known):
        return pd.DataFrame(rows)
    excess = known["loss_flex"].to_numpy(np.float64) - known["loss_native"].to_numpy(np.float64)
    behind = known["src_loss"].to_numpy(np.float64) - known["loss_native"].to_numpy(np.float64) > gap
    frame = pd.DataFrame({
        "class": known["class"].to_numpy(), "doc_id": known["doc_id"].to_numpy(), "excess": excess,
        "flagged_excess": excess * behind, "flagged": behind.astype(np.float64),
        "src_loss": known["src_loss"].to_numpy(np.float64), "loss_native": known["loss_native"].to_numpy(np.float64),
    })
    columns = ["excess", "flagged_excess", "flagged", "src_loss", "loss_native"]
    docs = frame.groupby(["class", "doc_id"], sort=False)[columns].mean().reset_index()
    weights = class_weights(docs["class"], resamples, seed, direction)
    for cls in dict.fromkeys(docs["class"]):
        at = np.flatnonzero(docs["class"].to_numpy() == cls)
        values = docs.iloc[at][columns].to_numpy()
        point = dict(zip(columns, values.mean(axis=0)))
        boot = dict(zip(columns, weighted_means(values, weights[:, at]).T))
        of_class = tokens["class"] == cls
        row: dict[str, Any] = {
            "direction": direction, "class": cls, "docs": len(at), "tokens": int(of_class.sum()),
            "comparable_share": float(tokens.loc[of_class, "src_loss"].notna().mean()),
            "src_loss": float(point["src_loss"]), "loss_native": float(point["loss_native"]),
            "flagged_token_share": float(point["flagged"]),
        }
        _stat(row, "excess_flex", point["excess"], boot["excess"])
        _stat(row, "flagged_excess_share", _ratio(point["flagged_excess"], point["excess"]), _ratio(boot["flagged_excess"], boot["excess"]))
        rows.append(row)
    return pd.DataFrame(rows)


def isolated_table(tokens: Any, isolated: Any, direction: str):
    """The isolated swap beside the full swap at the same positions: mean KL and loss, per class and map."""
    import pandas as pd

    maps = [m for m in MAPS if f"kl_{m}" in isolated.columns]
    full = tokens[["class", "doc_id", "pos", *(f"{metric}_{m}" for metric in ("loss", "kl") for m in maps)]]
    both = isolated.merge(full, on=["class", "doc_id", "pos"], suffixes=("_one", "_all"), validate="one_to_one")
    columns = ["loss_native", *(f"{metric}_{m}_{which}" for metric in ("loss", "kl") for m in maps for which in ("one", "all"))]
    docs = both[["class", "doc_id"]].join(both[columns].astype("float64")).groupby(["class", "doc_id"], sort=False).mean().reset_index()
    rows = []
    for cls in dict.fromkeys(docs["class"]):
        mean = docs[docs["class"] == cls][columns].mean()
        for m in maps:
            rows.append({
                "direction": direction, "class": cls, "map": m, "positions": int((both["class"] == cls).sum()),
                "loss_native": float(mean["loss_native"]),
                "kl_one_state": float(mean[f"kl_{m}_one"]), "kl_every_state": float(mean[f"kl_{m}_all"]),
                "loss_one_state": float(mean[f"loss_{m}_one"]), "loss_every_state": float(mean[f"loss_{m}_all"]),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the fit-size check


def size_check_table(size_rows: Any, tokens: Any, ledger: Any, direction: str, resamples: int, seed: int):
    """What refitting ``pooled`` on N positions does to its recovery and to the curvature line.

    ``moved`` is the recovery of the refit minus that of ``pooled``, both from
    the size check's own pass. ``curvature_n`` puts the refit in ``pooled``'s
    place in the ledger: its excess from that pass minus ``excess_local`` from
    the eval run.
    """
    import pandas as pd

    docs = document_table(tokens, ["loss_native", "loss_local", "loss_global"]).rename(
        columns={"loss_native": "eval_native", "loss_local": "eval_local", "loss_global": "eval_global"})
    merged = docs.merge(size_rows.drop(columns=["direction", "class"]), on="doc_id", how="inner", validate="one_to_one")
    if len(merged) != len(docs) or len(merged) != len(size_rows):
        raise AnalyzeError(
            f"the size check and the token table cover different documents for {direction}. "
            f"Rerun `lir evaluate --direction {direction} --size-check`."
        )
    columns = ["loss_native", "loss_mean", "loss_pooled", "loss_pooled_n", "eval_native", "eval_local", "eval_global"]
    weights = class_weights(merged["class"], resamples, seed, direction)
    rows = []
    for cls in dict.fromkeys(merged["class"]):
        at = np.flatnonzero(merged["class"].to_numpy() == cls)
        values = merged.iloc[at][columns].to_numpy(np.float64)
        point = dict(zip(columns, values.mean(axis=0)))
        boot = dict(zip(columns, weighted_means(values, weights[:, at]).T))
        row: dict[str, Any] = {"direction": direction, "class": cls, "docs": len(at)}

        def stats(s: dict[str, Any]) -> dict[str, Any]:
            floor = s["loss_mean"] - s["loss_native"]
            full = _ratio(s["loss_mean"] - s["loss_pooled"], floor)
            small = _ratio(s["loss_mean"] - s["loss_pooled_n"], floor)
            curvature = (s["loss_pooled_n"] - s["loss_native"]) - (s["eval_local"] - s["eval_native"])
            return {"recovery_pooled": full, "recovery_pooled_n": small, "moved": small - full, "curvature_n": curvature,
                    "curvature_n_share": _ratio(curvature, s["eval_global"] - s["eval_native"])}

        points, samples = stats(point), stats(boot)
        for name in points:
            _stat(row, name, points[name], samples[name])
        row["sensitive"] = bool(abs(points["moved"]) > SIZE_LIMIT)
        rows.append(row)
    table = pd.DataFrame(rows)
    line = ledger[(ledger["line"] == "curvature")][["class", "nats", "share"]].rename(columns={"nats": "curvature", "share": "curvature_share"})
    return table.merge(line, on="class", how="left", validate="one_to_one")


# --------------------------------------------------------------------------- the structure ladder


def _unit_rows(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=0)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def neighbour_sets(x: np.ndarray, k: int = NEIGHBOURS) -> np.ndarray:
    """Which rows are among each row's ``k`` nearest by cosine, after centering: a boolean (n, n) matrix."""
    unit = _unit_rows(np.asarray(x, dtype=np.float64))
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)
    nearest = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
    sets = np.zeros(similarity.shape, dtype=bool)
    np.put_along_axis(sets, nearest, True, axis=1)
    return sets


def neighbour_overlap(sets_a: np.ndarray, sets_b: np.ndarray, k: int = NEIGHBOURS) -> float:
    """The share of each row's ``k`` nearest neighbours that the two models agree on, averaged over rows."""
    return float((sets_a & sets_b).sum() / (len(sets_a) * k))


def centered_gram(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0)
    return x @ x.T


def cka_from_grams(gram_a: np.ndarray, gram_b: np.ndarray) -> float:
    """Linear CKA from two centered Gram matrices."""
    return float((gram_a * gram_b).sum() / np.sqrt((gram_a * gram_a).sum() * (gram_b * gram_b).sum()))


def ladder_scores(x: np.ndarray, y: np.ndarray, local: Any, mean: np.ndarray, random_rotations: Sequence[np.ndarray], rng: Any) -> list[dict[str, Any]]:
    """The three rungs for paired states ``x`` (source) and ``y`` (receiver), each raw and against its nulls.

    The first two nulls shuffle the pairing: the same rows of ``y`` in another
    order. The third puts a random rotation in place of the local one.
    """
    from lir.evaluate import centered_cosines
    from lir.maps import RotationMap

    n = len(x)
    sets_x, sets_y = neighbour_sets(x), neighbour_sets(y)
    gram_x, gram_y = centered_gram(x), centered_gram(y)
    raw = {
        "local": neighbour_overlap(sets_x, sets_y),
        "global": cka_from_grams(gram_x, gram_y),
        "metric": float(centered_cosines(local.apply(x), y, mean).mean()),
    }
    nulls: dict[str, list[float]] = {rung: [] for rung in RUNGS}
    for rotation in random_rotations:
        order = rng.permutation(n)
        shuffled = np.ix_(order, order)
        nulls["local"].append(neighbour_overlap(sets_x, sets_y[shuffled]))
        nulls["global"].append(cka_from_grams(gram_x, gram_y[shuffled]))
        other = RotationMap(local.mu_src, local.mu_rcv, rotation, local.scale, local.sd_src, local.sd_rcv)
        nulls["metric"].append(float(centered_cosines(other.apply(x), y, mean).mean()))
    return [
        {"rung": rung, "statistic": RUNG_STATISTIC[rung], "positions": n, "raw": raw[rung],
         "null_mean": float(np.mean(nulls[rung])), "null_sd": float(np.std(nulls[rung])), "nulls": len(nulls[rung]),
         "minus_null": raw[rung] - float(np.mean(nulls[rung]))}
        for rung in RUNGS
    ]


def ladder_inputs_present(cfg: Config, directions: Sequence[str]) -> bool:
    from lir.extract import states_dir
    from lir.maps import maps_dir

    return all((states_dir(cfg, role) / "index.parquet").is_file() for role in ("A", "B")) and all(
        (maps_dir(cfg, d) / "pairs.parquet").is_file() for d in directions)


def ladder_table(cfg: Config, directions: Sequence[str], classes: Sequence[str], echo: Callable[[str], None] = print):
    """The structure ladder for every class and direction, on a seeded sample of paired eval positions."""
    import pandas as pd

    from lir.extract import load_states
    from lir.maps import load_controls, load_map, load_pairs, random_rotation

    sample, n_nulls = int(cfg["analysis"]["ladder_sample"]), int(cfg["analysis"]["ladder_nulls"])
    rows = []
    for direction in directions:
        tick = time.time()
        src, rcv = DIRECTIONS[direction]
        key = list(DIRECTIONS).index(direction)
        mean = load_controls(cfg, direction).mean
        rotations: list[np.ndarray] = []
        for cls in classes:
            pairs = load_pairs(cfg, direction, cls, "eval")
            if not len(pairs):
                continue
            rng = np.random.default_rng([cfg.seed, LADDER_STREAM, key, CLASSES.index(cls) if cls in CLASSES else len(CLASSES)])
            picked = np.sort(rng.choice(len(pairs), size=min(sample, len(pairs)), replace=False))
            x = np.asarray(load_states(cfg, src, cls, "eval"))[pairs["row_src"].to_numpy()[picked]].astype(np.float64)
            y = np.asarray(load_states(cfg, rcv, cls, "eval"))[pairs["row_rcv"].to_numpy()[picked]].astype(np.float64)
            local = load_map(cfg, direction, "local", cls)
            if not rotations:       # one set of random rotations per direction, shared by its classes
                rotations = [random_rotation(*local.rotation.shape, cfg.seed, key=(key, LADDER_KEY + k)) for k in range(n_nulls)]
            for row in ladder_scores(x, y, local, mean, rotations, rng):
                rows.append({"direction": direction, "class": cls, **row})
        echo(f"  ladder {direction}: {len(classes)} classes, {time.time() - tick:.0f}s")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures

INK, INK_SOFT, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")        # categorical slots 1 to 4 of the chart palette, in order
SEQUENTIAL = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
DPI = 200


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK_SOFT,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.titlesize": 9, "axes.titleweight": "regular",
        "axes.titlelocation": "left", "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 0, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "legend.fontsize": 7.5, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    return plt


def _save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=DPI, metadata={"Software": None})
    os.replace(tmp, path)
    import matplotlib.pyplot as plt

    plt.close(fig)


TITLE_BAND, NOTE_LINE, LEGEND_BAND, EDGE = 0.36, 0.115, 0.26, 0.05        # inches
NOTE_CHAR = 0.045                                                          # inches per character of the source note, about


def _frame(fig: Any, title: str, note: str, legend: tuple[list, list] | None = None, **legend_options: Any) -> None:
    """Put the title at the top left, the source note at the bottom left and the legend between the note and the panels.

    The bands are set in inches, so the three never meet whatever the figure's height. The note wraps to the
    figure's width.
    """
    width, height = fig.get_size_inches()
    lines = textwrap.wrap(note, max(20, int((width - 0.2) / NOTE_CHAR)))
    fig.suptitle(title, x=0.01, y=1 - EDGE / height, ha="left", va="top", fontsize=10, color=INK)
    fig.text(0.01, EDGE / height, "\n".join(lines), ha="left", va="bottom", fontsize=6.5, color=INK_SOFT, linespacing=1.25)
    bottom = 2 * EDGE + NOTE_LINE * len(lines)
    if legend is not None:
        handles, names = legend
        fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, bottom / height), ncols=len(names),
                   borderaxespad=0, columnspacing=1.6, **legend_options)
        bottom += LEGEND_BAND
    fig.get_layout_engine().set(rect=(0, bottom / height, 1, 1 - (bottom + TITLE_BAND) / height))


def _ink_on(color: tuple) -> str:
    """Dark or light text, whichever reads better on a fill of this colour."""
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color[:3]]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return SURFACE if luminance < 0.179 else INK


def figure_recovery_heatmap(classes_table: Any, labels: dict[str, str], path: Path) -> None:
    """Recovery by class and map, one panel per direction. One hue, darker for more."""
    plt = _pyplot()
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("recovery", SEQUENTIAL)
    shown = [c for c in ANATOMY_CONDITIONS if c in set(classes_table["condition"])]
    directions = list(dict.fromkeys(classes_table["direction"]))
    fig, axes = plt.subplots(1, len(directions), figsize=(3.6 * len(directions) + 0.6, 3.9), squeeze=False, layout="constrained")
    image = None
    for ax, direction in zip(axes[0], directions):
        part = classes_table[classes_table["direction"] == direction]
        rows = list(dict.fromkeys(part["class"]))
        grid = np.array([[part[(part["class"] == r) & (part["condition"] == c)]["recovery"].iloc[0] for c in shown] for r in rows])
        image = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(shown)):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color=_ink_on(cmap(float(np.clip(grid[i, j], 0.0, 1.0)))))
        ax.set_xticks(range(len(shown)), shown)
        ax.set_yticks(range(len(rows)), rows)
        ax.set_xticks(np.arange(-0.5, len(shown)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.xaxis.tick_top()
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(labels[direction], pad=18)
    bar = fig.colorbar(image, ax=axes[0].tolist(), shrink=0.7, pad=0.02)
    bar.outline.set_visible(False)
    bar.set_label("recovery (0 = mean floor, 1 = native)")
    _frame(fig, "Recovery of next-token loss by class and map", "Source: results/tables/classes.csv. Token identity alone is the tokonly column.")
    _save(fig, path)


def figure_ledger(ledger: Any, labels: dict[str, str], path: Path) -> None:
    """The four ledger lines of each class as one stacked bar, in ledger order. Negative lines stack left of zero."""
    plt = _pyplot()
    directions = list(dict.fromkeys(ledger["direction"]))
    fig, axes = plt.subplots(1, len(directions), figsize=(3.7 * len(directions) + 0.4, 3.9), squeeze=False, layout="constrained")
    for ax, direction in zip(axes[0], directions):
        part = ledger[ledger["direction"] == direction]
        rows = list(dict.fromkeys(part["class"]))
        reach = 0.0
        for i, cls in enumerate(rows):
            right = left = 0.0
            for line, color in zip(LEDGER, SERIES):
                value = float(part[(part["class"] == cls) & (part["line"] == line)]["nats"].iloc[0])
                start = right if value >= 0 else left + value
                ax.barh(i, abs(value), left=start, height=0.56, color=color, edgecolor=SURFACE, linewidth=1.2,
                        label=line if i == 0 else None)
                right, left = (right + value, left) if value >= 0 else (right, left + value)
            total = float(part[(part["class"] == cls) & (part["line"] == "excess_global")]["nats"].iloc[0])
            ax.text(right, i, f"  {total:.2f}", va="center", ha="left", fontsize=7, color=INK)
            reach = max(reach, right)
        ax.set_yticks(range(len(rows)), rows)
        ax.invert_yaxis()
        ax.axvline(0, color=AXIS, linewidth=0.8)
        if reach > 0:
            ax.set_xlim(right=reach * 1.14)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("nats per token")
        ax.set_title(labels[direction])
    _frame(fig, "The loss ledger: what the global map loses, split in order",
           "Source: results/tables/ledger.csv. The split is sequential: coverage, then curvature, then shape, then residual. "
           "The number at each bar's end is excess_global, the sum of the four lines. A negative line is drawn left of zero. "
           "The two panels have their own scales.",
           legend=axes[0][0].get_legend_handles_labels(), handlelength=1.2)
    _save(fig, path)


def figure_excess_by_token_class(anatomy: Any, labels: dict[str, str], path: Path) -> None:
    """Excess loss under the global map for each token class, with its interval."""
    plt = _pyplot()
    part = anatomy[(anatomy["feature"] == "token_class") & (anatomy["measure"] == "excess") & (anatomy["condition"] == "global")]
    directions = list(dict.fromkeys(part["direction"]))
    fig, axes = plt.subplots(1, len(directions), figsize=(3.5 * len(directions) + 0.4, 3.0), squeeze=False, layout="constrained")
    for ax, direction in zip(axes[0], directions):
        rows = part[part["direction"] == direction]
        at = np.arange(len(rows))
        ax.barh(at, rows["value"], height=0.5, color=SERIES[0])
        ax.hlines(at, rows["value_lo"], rows["value_hi"], color=INK, linewidth=0.9)
        for y, value, hi in zip(at, rows["value"], rows["value_hi"]):
            ax.text(max(value, hi), y, f"  {value:.2f}", va="center", ha="left", fontsize=7, color=INK)
        ax.set_yticks(at, rows["level"])
        ax.invert_yaxis()
        if float(rows["value_hi"].max()) > 0:
            ax.set_xlim(0, float(rows["value_hi"].max()) * 1.2)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("excess loss under global, nats per token")
        ax.set_title(labels[direction])
    _frame(fig, "Excess loss by token class",
           "Source: results/tables/anatomy.csv. Lines are 95% intervals over documents. All classes pooled. The two panels have their own scales.")
    _save(fig, path)


def figure_recovery_by_context(anatomy: Any, labels: dict[str, str], path: Path) -> None:
    """Recovery against how much context precedes the token, for token identity, the global map and the flex map."""
    plt = _pyplot()
    shown = ("global", "flex", "tokonly")
    part = anatomy[(anatomy["feature"] == "context_band") & (anatomy["measure"] == "recovery") & anatomy["condition"].isin(shown)]
    directions = list(dict.fromkeys(part["direction"]))
    fig, axes = plt.subplots(1, len(directions), figsize=(3.5 * len(directions) + 0.4, 3.1), squeeze=False, sharey=True, layout="constrained")
    for ax, direction in zip(axes[0], directions):
        rows = part[part["direction"] == direction]
        bands = list(dict.fromkeys(rows["level"]))
        for condition, color in zip(shown, SERIES):
            line = rows[rows["condition"] == condition].set_index("level").reindex(bands)
            at = np.arange(len(bands))
            ax.fill_between(at, line["value_lo"], line["value_hi"], color=color, alpha=0.12, linewidth=0)
            ax.plot(at, line["value"], color=color, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE,
                    markeredgewidth=1.2, label=condition, solid_capstyle="round")
        ax.set_xticks(np.arange(len(bands)), bands)
        ax.set_xlabel("receiver tokens of context before the token")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_title(labels[direction])
    axes[0][0].set_ylabel("recovery")
    _frame(fig, "Recovery by amount of context",
           "Source: results/tables/anatomy.csv. Bands are 95% intervals over documents. All classes pooled. The recovery axis does not start at zero.",
           legend=axes[0][0].get_legend_handles_labels(), handlelength=1.6)
    _save(fig, path)


def figure_ladder(ladder: Any, labels: dict[str, str], path: Path) -> None:
    """Each rung's score above its null, by class, one panel per rung. Each rung has its own scale."""
    plt = _pyplot()
    directions = list(dict.fromkeys(ladder["direction"]))
    titles = {"local": "Local: mutual 10-NN overlap", "global": "Global: linear CKA", "metric": "Metric: cosine after local rotation"}
    fig, axes = plt.subplots(1, len(RUNGS), figsize=(9.0, 3.5), squeeze=False, sharey=True, layout="constrained")
    for ax, rung in zip(axes[0], RUNGS):
        part = ladder[ladder["rung"] == rung]
        rows = list(dict.fromkeys(part["class"]))
        height = 0.36
        for k, (direction, color) in enumerate(zip(directions, SERIES)):
            values = part[part["direction"] == direction].set_index("class").reindex(rows)["minus_null"]
            ax.barh(np.arange(len(rows)) + (k - (len(directions) - 1) / 2) * height, values, height=height, color=color,
                    edgecolor=SURFACE, linewidth=1.0, label=labels[direction])
        ax.set_yticks(range(len(rows)), rows)
        ax.axvline(0, color=AXIS, linewidth=0.8)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("score minus the mean of its nulls")
        ax.set_title(titles[rung])
    axes[0][0].invert_yaxis()
    _frame(fig, "The structure ladder: shared structure above chance, by class",
           "Source: results/tables/ladder.csv. Each panel has its own scale. Nulls: a shuffled pairing for the first two rungs, a random rotation for the third.",
           legend=axes[0][0].get_legend_handles_labels(), handlelength=1.2)
    _save(fig, path)


# --------------------------------------------------------------------------- FINDINGS.md


def rule_block(text: str) -> str:
    """The decision-rule section of a ``FINDINGS.md``: from its heading up to the next second-level heading."""
    lines = text.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if line.rstrip() == RULE_HEADING]
    if len(starts) != 1:
        raise AnalyzeError(f"{FINDINGS} must hold exactly one '{RULE_HEADING}' section, and it has {len(starts)}")
    end = next((i for i in range(starts[0] + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "".join(lines[starts[0]:end]).rstrip("\n") + "\n"


def committed_rule(root: Path, commit: str | None) -> str | None:
    """The decision-rule section as it stood in ``commit``, or None where git cannot say."""
    if not commit:
        return None
    try:
        shown = subprocess.run(["git", "-C", str(root), "show", f"{commit}:{FINDINGS}"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return rule_block(shown.stdout) if shown.returncode == 0 else None


def _n(value: float, digits: int = 3) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _ci(row: Any, name: str, digits: int = 3) -> str:
    return f"{_n(row[name], digits)} ({_n(row[f'{name}_lo'], digits)} to {_n(row[f'{name}_hi'], digits)})"


def _pct(value: float, digits: int = 0) -> str:
    if not np.isfinite(value):
        return "n/a"
    text = f"{100 * value:.{digits}f}"
    return f"{text.lstrip('-') if float(text) == 0 else text}%"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(out)


def _names(items: Sequence[str]) -> str:
    return ", ".join(f"`{item}`" for item in items) if items else "none"


def _duration(seconds: float) -> str:
    minutes = int(round(seconds / 60))
    return f"{minutes} minutes" if minutes < 120 else f"{minutes // 60} hours {minutes % 60} minutes"


def render_findings(tables: dict[str, Any], facts: dict[str, Any], rule: str) -> str:
    """The whole of ``FINDINGS.md``. Every number is formatted here from a table or from the manifest."""
    classes_table, ledger, decisions = tables["classes"], tables["ledger"], tables["decision"]
    directions = list(dict.fromkeys(classes_table["direction"]))
    label, models, layers = facts["labels"], facts["models"], facts["layers"]
    arrow = {d: f"{DIRECTIONS[d][0]} into {DIRECTIONS[d][1]}" for d in directions}
    cell = lambda d, cls, c: classes_table[(classes_table["direction"] == d) & (classes_table["class"] == cls) & (classes_table["condition"] == c)].iloc[0]  # noqa: E731
    line = lambda d, cls, name: ledger[(ledger["direction"] == d) & (ledger["class"] == cls) & (ledger["line"] == name)].iloc[0]  # noqa: E731
    class_order = {d: list(dict.fromkeys(classes_table[classes_table["direction"] == d]["class"])) for d in directions}
    verdict = {d: decisions[decisions["direction"] == d].iloc[0] for d in directions}
    out: list[str] = []
    add = out.append

    add("# Findings\n")
    add(
        f"`lir analyze` writes this file from the tables under `{facts['results']}/`. The decision rule is carried over "
        "unchanged from the commit made before the eval run. To change anything else, change `src/lir/analyze.py` and rerun.\n"
    )
    add("## The question\n")
    add(
        "When the mid-layer states of one language model are rotated into another model and patched in, how much of the "
        "receiver's next-token loss comes back, and what is the missing part made of? The loss ledger splits what one "
        "rotation fit on web text still loses into coverage, curvature, shape and residual.\n"
    )
    add(
        f"Model A is `{models['A']}`, read at block {layers['A']}. Model B is `{models['B']}`, read at block {layers['B']}. "
        f"Each direction is scored on {facts['docs']:,} eval documents in {facts['n_classes']} classes. Losses are in nats per token. "
        "Numbers in parentheses are 95% bootstrap intervals over documents."
        + (" The `dialogue` class is SODA, whose dialogues are machine-generated." if facts["has_dialogue"] else "") + "\n"
    )
    add("Headline numbers:\n")
    for d in directions:
        web = class_order[d][0]
        g, t = cell(d, web, "global"), cell(d, web, "tokonly")
        part = ledger[ledger["direction"] == d]
        mean_line = {name: float(part[part["line"] == name]["nats"].mean()) for name in ("excess_global", *LEDGER)}
        shares = ", ".join(f"{name} {_pct(mean_line[name] / mean_line['excess_global'])}" for name in LEDGER)
        paired = ""
        pairing = tables.get("pairing")
        if pairing is not None and len(pairing):
            rows = pairing[pairing["direction"] == d].set_index("class")
            whole = part[part["line"] == "excess_global"].set_index("class")["nats"].reindex(rows.index)
            on_inexact = float((rows["inexact_share_of_excess_global"] * whole).sum() / whole.sum())
            paired = (
                f" Tokens whose pairing is inexact are {_pct(1 - facts['exact'][d])} of the eval tokens and carry "
                f"{_pct(on_inexact)} of that excess."
            )
        add(
            f"- **{arrow[d]}** ({label[d]}). On `{web}`, `global` recovers {_ci(g, 'recovery')} of the loss, and token identity "
            f"alone recovers {_ci(t, 'recovery')}. Averaged over the classes, `global` leaves an excess of "
            f"{_n(mean_line['excess_global'])} nats over the receiver's own loss. Of that: {shares}.{paired} "
            f"The decision rule reads **{verdict[d]['verdict']}**."
        )
    add("")
    add(rule)
    add("## What the data supports\n")
    add(
        "Curvature is `excess_pooled - excess_local`. Its share is of `excess_global` and is signed, so a negative curvature "
        "counts as under 10%. \"An interval that excludes zero\" is read as the interval of the curvature in nats.\n"
    )
    for d in directions:
        v = verdict[d]
        add(
            f"- **{arrow[d]}: {v['verdict']}.** Curvature is under {_pct(ONE_KEY_SHARE)} of `excess_global` in {v['one_key_count']} "
            f"of the {v['classes']} classes ({_names(v['one_key_classes'].split())}); one key needs {ONE_KEY_CLASSES}. "
            f"It is over {_pct(KEYRING_SHARE)} with an interval that excludes zero in {v['keyring_count']} "
            f"({_names(v['keyring_classes'].split())}); keyring needs {KEYRING_CLASSES}."
        )
    add("")
    header = ["Class"] + [f"{arrow[d]}: curvature, nats" for d in directions] + [f"{arrow[d]}: share" for d in directions]
    rows = []
    for cls in class_order[directions[0]]:
        present = [d for d in directions if cls in class_order[d]]
        rows.append([f"`{cls}`"] + [_ci(line(d, cls, "curvature"), "nats") if d in present else "" for d in directions]
                    + [_pct(line(d, cls, "curvature")["share"], 1) if d in present else "" for d in directions])
    add(_table(header, rows) + "\n")
    if facts["web_note"]:
        add(facts["web_note"] + "\n")
    size = tables.get("size_check")
    if size is not None and len(size):
        for d in directions:
            part = size[size["direction"] == d]
            if not len(part):
                continue
            moved = part.reindex(part["moved"].abs().sort_values(ascending=False).index).iloc[0]
            sensitive = [r["class"] for _, r in part.iterrows() if r["sensitive"]]
            small = decide(part.assign(line="curvature"), nats="curvature_n", share="curvature_n_share")
            state = (
                f"The ledger is sensitive to fit size in {len(sensitive)} of {len(part)} classes ({_names(sensitive)})"
                if sensitive else "No class moves by more than the limit, so the ledger is not sensitive to fit size by this check"
            )
            add(
                f"- **Size check, {arrow[d]}.** `pooled` sees {facts['size'][d]['positions_available']:,} fit positions and `global` "
                f"and `local` at most {facts['n_fit_positions']:,}. Refit on {facts['size'][d]['positions']:,} positions, `pooled` "
                f"moves most in `{moved['class']}`: its recovery changes by {moved['moved']:+.3f} "
                f"({moved['moved_lo']:+.3f} to {moved['moved_hi']:+.3f}). The limit is {SIZE_LIMIT}. {state}. "
                f"With the refit in `pooled`'s place the rule reads **{small['verdict']}** "
                f"(under {_pct(ONE_KEY_SHARE)} in {len(small['one_key_classes'])} classes, over {_pct(KEYRING_SHARE)} in {len(small['keyring_classes'])})."
            )
        add("")
    else:
        add("The size check has not run for this table (`lir evaluate --direction <d> --size-check`), so the ledger's sensitivity to fit size is not known.\n")

    add("## Recovery and fidelity by class and map\n")
    add(
        "Recovery is `(L_mean - L_c) / (L_mean - L_native)`: 0 at the `mean` floor and 1 at the receiver's own loss. "
        "Context recovery uses the `tokonly` floor in place of `mean`, so it is what a map adds to token identity. "
        "Fidelity is `1 - KL_c / KL_mean`. A recovery is left out where its floor is within "
        f"{RECOVERY_MIN_GAP} nats of `native`.\n"
    )
    shown = [c for c in ANATOMY_CONDITIONS if c in set(classes_table["condition"])]
    maps = [c for c in shown if c in MAPS]
    for d in directions:
        add(f"### {arrow[d]}: {label[d]}\n")
        add("Recovery from the `mean` floor:\n")
        rows = []
        for cls in class_order[d]:
            reported = bool(cell(d, cls, "native")["recovery_reported"])
            rows.append([f"`{cls}`", _n(cell(d, cls, "native")["loss"]), _n(cell(d, cls, "mean")["loss"])]
                        + [_ci(cell(d, cls, c), "recovery") if reported else "not reported" for c in shown])
        add(_table(["Class", "native loss", "mean loss"] + [f"`{c}`" for c in shown], rows) + "\n")
        add("Context recovery from the `tokonly` floor:\n")
        rows = []
        for cls in class_order[d]:
            reported = bool(cell(d, cls, "native")["context_reported"])
            rows.append([f"`{cls}`", _n(cell(d, cls, "tokonly")["loss"])]
                        + [_ci(cell(d, cls, c), "context_recovery") if reported else "not reported" for c in maps])
        add(_table(["Class", "tokonly loss"] + [f"`{c}`" for c in maps], rows) + "\n")
        add("Fidelity:\n")
        rows = [[f"`{cls}`"] + [_ci(cell(d, cls, c), "fidelity") for c in shown] for cls in class_order[d]]
        add(_table(["Class"] + [f"`{c}`" for c in shown], rows) + "\n")
    controls = [c for c in ("randrot", "otherdoc") if c in set(classes_table["condition"])]
    if controls:
        add("### Controls\n")
        rows = []
        for d in directions:
            for cls in class_order[d]:
                gap = cell(d, cls, "selfmap")["excess"] if "selfmap" in set(classes_table["condition"]) else float("nan")
                rows.append([arrow[d], f"`{cls}`"] + [_n(cell(d, cls, c)["recovery"]) for c in controls] + [f"{gap:+.5f}"])
        add(_table(["Direction", "Class"] + [f"`{c}` recovery" for c in controls] + ["`selfmap` loss minus `native`"], rows) + "\n")
        for d in directions:
            web = class_order[d][0]
            over = [(c, float(cell(d, web, c)["recovery"])) for c in controls if not cell(d, web, c)["recovery"] < CONTROL_LIMIT]
            for c, value in over:
                add(
                    f"- **A control check fails.** {arrow[d]}, `{c}` recovers {_n(value)} on `{web}`, and the limit set for the "
                    f"eval run is {CONTROL_LIMIT}. The limit was kept and the failure is on record. The next point gives its cause."
                )
        floors = []
        for d in directions:
            web = class_order[d][0]
            vocab = facts["vocab"].get(d)
            if vocab:
                floor = float(cell(d, web, "mean")["loss"])
                floors.append(
                    f"{arrow[d]}, the `mean` floor on `{web}` costs {_n(floor, 2)} nats, and a uniform guess over the receiver's "
                    f"{vocab:,} tokens would cost {_n(float(np.log(vocab)), 2)}."
                )
        if floors:
            add(
                "- **Recovery depends on the floor.** " + " ".join(floors) + " A floor above a uniform guess makes every "
                "recovery in that direction read high, and lets a control that carries no information recover some of it. "
                "Compare the two directions in nats, as the ledger does."
            )
        add("")

    add("## The ledger\n")
    add(
        "The split is sequential, in this order: coverage (`excess_global - excess_pooled`), curvature "
        "(`excess_pooled - excess_local`), shape (`excess_local - excess_flex`), residual (`excess_flex`). The four lines "
        "sum to `excess_global`. A line can be negative, and it is reported as measured.\n"
    )
    for d in directions:
        add(f"### {arrow[d]}: {label[d]}\n")
        rows = [[f"`{cls}`"] + [_ci(line(d, cls, name), "nats") for name in ("excess_global", *LEDGER)] for cls in class_order[d]]
        add(_table(["Class", "excess_global"] + list(LEDGER), rows) + "\n")
        add("As shares of `excess_global`:\n")
        rows = [[f"`{cls}`"] + [_pct(line(d, cls, name)["share"]) for name in LEDGER] for cls in class_order[d]]
        add(_table(["Class"] + list(LEDGER), rows) + "\n")
    ladder = tables.get("ladder")
    if ladder is not None and len(ladder):
        add("### The structure ladder\n")
        add(
            f"On up to {facts['ladder_sample']:,} paired eval positions per class. Each score is shown minus the mean of "
            f"{facts['ladder_nulls']} nulls: a shuffled pairing for the first two rungs and a random rotation for the third. "
            "A class that keeps the first two rungs and loses the third points to shape. A class that loses all three points to residual. "
            "These numbers come from the stored states, not from the token table.\n"
        )
        for d in directions:
            part = ladder[ladder["direction"] == d]
            if not len(part):
                continue
            value = lambda cls, rung: part[(part["class"] == cls) & (part["rung"] == rung)].iloc[0]  # noqa: E731
            rows = [[f"`{cls}`"] + [f"{_n(value(cls, r)['minus_null'])} (raw {_n(value(cls, r)['raw'])})" for r in RUNGS]
                    for cls in dict.fromkeys(part["class"])]
            add(f"{arrow[d]}:\n")
            add(_table(["Class", "local: 10-NN overlap", "global: linear CKA", "metric: cosine after `local`"], rows) + "\n")
    source = tables.get("source_knowledge")
    if source is not None and len(source):
        add("### What the source never knew\n")
        add(
            "Where the pairing is exact and both models predict the same next characters, the source's own loss can be set "
            f"beside the receiver's. A token is flagged where the source's loss is more than {SOURCE_GAP:g} nat above the "
            "receiver's. The last column is the share of `excess_flex`, on the comparable tokens, that falls on flagged ones. "
            "It is left out where `flex` leaves no excess on those tokens to split.\n"
        )
        rows = [[arrow[r["direction"]], f"`{r['class']}`", _pct(r["comparable_share"]), _n(r["src_loss"]), _n(r["loss_native"]),
                 _pct(r["flagged_token_share"]), _ci(r, "excess_flex"),
                 _ci(r, "flagged_excess_share", 2) if r["excess_flex_lo"] > 0 else "not reported"] for _, r in source.iterrows()]
        add(_table(["Direction", "Class", "tokens comparable", "source loss", "receiver loss", "tokens flagged",
                    "excess_flex on comparable tokens", "share of it on flagged tokens"], rows) + "\n")

    add("## The anatomy\n")
    add(
        "One ridge model per direction predicts `log(1 + kl_global)` for every eval token from its class, token class, "
        "frequency bin, pairing and context band. A coefficient is a level's distance from the average token of its "
        "feature, other features equal. The three largest whose intervals exclude zero:\n"
    )
    model = tables["anatomy_model"]
    for d in directions:
        top = largest_effects(model[model["direction"] == d])
        items = "; ".join(f"`{r['feature']}` = `{r['level']}` at {r['coefficient']:+.3f} ({r['coefficient_lo']:+.3f} to {r['coefficient_hi']:+.3f}, {r['tokens']:,} tokens)"
                          for _, r in top.iterrows()) or "none has an interval that excludes zero"
        add(f"- **{arrow[d]}**: {items}.")
    add("")
    anatomy = tables["anatomy"]
    for feature, title in (("token_class", "token class"), ("context_band", "context band"), ("freq_bin", "frequency bin"), ("exact", "pairing")):
        part = anatomy[(anatomy["feature"] == feature) & (anatomy["condition"] == "global") & anatomy["measure"].isin(["excess", "kl"])]
        levels = list(dict.fromkeys(part["level"]))
        rows = []
        for level in levels:
            row = [f"`{level}`"]
            for d in directions:
                for measure in ("excess", "kl"):
                    hit = part[(part["direction"] == d) & (part["level"] == level) & (part["measure"] == measure)]
                    row.append(_ci(hit.iloc[0], "value") if len(hit) else "")
            rows.append(row)
        add(f"By {title}, under `global`:\n")
        add(_table([title.capitalize()] + [f"{arrow[d]}: {m}" for d in directions for m in ("excess_global", "kl_global")], rows) + "\n")
    pairing = tables.get("pairing")
    if pairing is not None and len(pairing):
        add("### Where the pairing is inexact\n")
        add(
            "A receiver position is paired with the last source token that ends at or before it. Where the two tokenizers do "
            "not end together, that source token ends earlier, so its state was computed before the source had read all of the "
            "receiver's token. No map can restore what the state never held. The table gives the excess under `global` on "
            "each kind of position, and the share of `excess_global` and of the residual (`excess_flex`) that falls on the "
            "inexactly paired ones.\n"
        )
        rows = [[arrow[r["direction"]], f"`{r['class']}`", _pct(r["exact_rate"]), _ci(r, "excess_global_exact", 2), _ci(r, "excess_global_inexact", 2),
                 _pct(r["inexact_share_of_excess_global"]), _pct(r["inexact_share_of_excess_flex"])] for _, r in pairing.iterrows()]
        add(_table(["Direction", "Class", "exact", "excess_global, exact", "excess_global, inexact",
                    "share of excess_global on inexact", "share of residual on inexact"], rows) + "\n")
    isolated = tables.get("isolated")
    if isolated is not None and len(isolated):
        web_rows = isolated[(isolated["map"] == "global")]
        parts = []
        for d in directions:
            hit = web_rows[(web_rows["direction"] == d) & (web_rows["class"] == class_order[d][0])]
            if len(hit):
                r = hit.iloc[0]
                parts.append(f"{arrow[d]}, {_n(r['kl_one_state'])} nats of KL with one state swapped against {_n(r['kl_every_state'])} with every state swapped")
        if parts:
            add(
                f"The isolated swap patches one position and leaves the rest native. On `{class_order[directions[0]][0]}` under `global`, at the same "
                "positions: " + "; ".join(parts) + ". `results/tables/isolated.csv` has every class.\n"
            )

    add("## Limits\n")
    limits = [
        "The result covers one model pair and one layer pair, with both models under 3B parameters. "
        f"{IMPRINT['link']} ({IMPRINT['by']}) reports that transfer into a receiver rose from {IMPRINT['small'][0]} at {IMPRINT['small'][1]} "
        f"to {IMPRINT['large'][0]} at {IMPRINT['large'][1]}, so a small pair may overstate what larger models lose. That figure counts "
        "single-token fact swaps that succeed, from one donor model into six sizes of one receiver family. It is not a loss on running text.",
        "The ledger is sequential and depends on fit size. The size check above says by how much.",
        "Token positions line up only approximately across tokenizers. "
        + "; ".join(f"{arrow[d]}, {_pct(facts['exact'][d])} of eval tokens pair exactly" for d in directions) + ".",
        "Alignment in one pair says nothing about convergence across models. Those are separate questions.",
        "Recovery is measured from the `mean` floor, and that floor is not equally neutral in the two models (see Controls).",
    ]
    if facts["has_dialogue"]:
        limits.append("`dialogue` text is machine-generated (SODA), so its numbers describe model-written dialogue.")
    quoted = [cls for cls in TRANSLATENT["recovery"] if all(cls in class_order[d] for d in directions)]
    if quoted:
        theirs = " and ".join(f"{TRANSLATENT['recovery'][cls][1]} on {TRANSLATENT['recovery'][cls][0]}" for cls in quoted)
        ours = "; ".join(
            f"{arrow[d]}, " + " and ".join(f"{_ci(cell(d, cls, 'global'), 'recovery')} on `{cls}`" for cls in quoted) for d in directions
        )
        limits.append(
            f"{TRANSLATENT['link']} ({TRANSLATENT['by']}), whose pairing rule and recovery measure this run uses, reports a recovery of "
            f"{theirs} from one source model: the mean over 30 directed pairs of six models of 7B to 12B parameters (its Table A23). "
            f"The nearest numbers here are those of `global`: {ours}. They are not like for like. The models, their sizes and the map "
            "differ, and the `mean` floor is not equally neutral in the two models here."
        )
    limits.append(
        ("The two works quoted above are a blog post and a preprint" if quoted else "The work quoted above is a blog post")
        + f", not peer-reviewed papers. Their figures were read at the sources on {QUOTED_ON}."
    )
    limits.append(
        "The nearest prior work appeared within two weeks of this project's design. `README.md` dates the latest prior-work search "
        "and lists what it found."
    )
    out += [f"- {item}" for item in limits]
    add("")

    add("## Reproduction\n")
    add("```bash\n" + "\n".join(facts["commands"]) + "\n```\n")
    run = facts["run"]
    if run:
        add(
            f"The run behind these numbers: {run['platform']}, Python {run['python']}, torch {run['torch']}, on `{run['device']}` in "
            f"`{run['dtype']}`. " + " ".join(f"`lir evaluate --direction {d}` took {_duration(run['seconds'][d])}." for d in directions if d in run["seconds"])
            + f" Config hash `{facts['config_hash'][:12]}`, seed {facts['seed']}. The decision rule was committed as `{facts['rule_commit']}`"
            + (f" on {facts['rule_date']}" if facts.get("rule_date") else "") + ", before the eval run."
            + (
                f" `config.yaml` has changed since that run and now hashes to `{facts['config_hash_now'][:12]}`. `DECISIONS.md` records each change."
                if facts.get("config_hash_now") and facts["config_hash_now"] != facts["config_hash"] else ""
            )
        )
        add("")
    add("`lir analyze` needs only the files under `results/`. It reuses the ladder table when the stored states are not on disk.")
    return "\n".join(out).rstrip("\n") + "\n"


# --------------------------------------------------------------------------- the stage


def _read(path: Path):
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pandas()


def _write_csv(frame: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.8g", lineterminator="\n")
    os.replace(tmp, path)


def run_facts(cfg: Config) -> tuple[dict[str, Any], bool]:
    """The manifest the results rest on, and whether it is this run's own.

    A run directory with the eval stages on record uses its own manifest. A
    clone that holds only ``results/`` uses the copy kept there.
    """
    from lir.manifest import read_manifest

    manifest = read_manifest(cfg)
    if any(stage.startswith("evaluate_") for stage in manifest.get("stages", {})):
        return manifest, True
    released = cfg.run_dir / "results" / "manifest.json"
    if released.is_file():
        return json.loads(released.read_text(encoding="utf-8")), False
    raise AnalyzeError(f"there is no record of an eval run: neither {cfg.run_dir / 'manifest.json'} nor {released}. Run `lir evaluate` first.")


def run(cfg: Config, echo: Callable[[str], None] = print) -> dict[str, Any]:
    import pandas as pd

    from lir.manifest import update_manifest

    started = time.time()
    results = cfg.run_dir / "results"
    if not (results / TABLES["tokens"]).is_file():
        raise AnalyzeError(f"{results / TABLES['tokens']} does not exist. Run `lir evaluate` first.")
    manifest, own_manifest = run_facts(cfg)
    stages = manifest["stages"]
    tokens_all = _read(results / TABLES["tokens"])
    directions = [d for d in DIRECTIONS if (tokens_all["direction"] == d).any()]
    scored = {d: stages.get(f"evaluate_{d}") for d in directions}
    missing = [d for d in directions if scored[d] is None]
    if missing:
        raise AnalyzeError(f"the token table has rows for {', '.join(missing)} that no eval run on record wrote. Rerun `lir evaluate`.")
    if len({json.dumps(scored[d]["inputs"], sort_keys=True) for d in directions}) > 1:
        raise AnalyzeError("the two directions were scored from different maps or settings. Rerun `lir evaluate` for the older one.")
    conditions = list(scored[directions[0]]["conditions"])
    needed = {"native", "mean", "tokonly", *MAPS}
    if not needed <= set(conditions):
        raise AnalyzeError(f"the analysis needs the conditions {sorted(needed - set(conditions))}, and the eval run did not score them")
    resamples, seed = int(cfg["analysis"]["bootstrap_resamples"]), cfg.seed
    edges = [int(e) for e in cfg["analysis"]["context_band_edges"]]

    findings_path = cfg.root / FINDINGS
    rule = None
    if findings_path.is_file():
        rule = rule_block(findings_path.read_text(encoding="utf-8"))
        commit = (scored[directions[0]].get("decision_rule") or {}).get("commit")
        committed = committed_rule(cfg.root, commit)
        if committed is not None and committed != rule:
            raise AnalyzeError(
                f"the decision rule in {FINDINGS} differs from the one committed before the eval run ({commit[:7]}). "
                f"Restore it with `git show {commit[:7]}:{FINDINGS}`; the rule is never edited."
            )
        if committed is None:
            echo(f"  the decision rule's commit could not be read from git, so the rule in {FINDINGS} is carried over unchecked")

    isolated_all = _read(results / TABLES["isolated"]) if (results / TABLES["isolated"]).is_file() else None
    size_all = _read(results / SIZE_TABLE) if (results / SIZE_TABLE).is_file() else None
    size_facts: dict[str, Any] = {}
    for direction in directions:
        checked = stages.get(f"size_check_{direction}")
        if size_all is None or checked is None or not (size_all["direction"] == direction).any():
            continue
        if checked.get("inputs") != scored[direction]["inputs"]:
            echo(f"  the size check for {direction} was scored from other maps than the eval run and is left out. Rerun it.")
            continue
        size_facts[direction] = checked["refit"]
    parts: dict[str, list] = {name: [] for name in TABLE_FILES}
    for direction in directions:
        tick = time.time()
        tokens = tokens_all[tokens_all["direction"] == direction].reset_index(drop=True)
        parts["classes"].append(class_table(tokens, direction, conditions, resamples, seed))
        ledger = ledger_table(tokens, direction, resamples, seed)
        parts["ledger"].append(ledger)
        verdict = decide(ledger)
        parts["decision"].append(pd.DataFrame([{
            "direction": direction, "verdict": verdict["verdict"], "classes": verdict["classes"],
            "one_key_count": len(verdict["one_key_classes"]), "keyring_count": len(verdict["keyring_classes"]),
            "one_key_classes": " ".join(verdict["one_key_classes"]), "keyring_classes": " ".join(verdict["keyring_classes"]),
        }]))
        parts["anatomy"].append(anatomy_table(tokens, direction, edges, resamples, seed))
        parts["anatomy_model"].append(anatomy_model(tokens, direction, edges, resamples, seed))
        parts["pairing"].append(pairing_table(tokens, direction, resamples, seed))
        parts["source_knowledge"].append(source_knowledge_table(tokens, direction, resamples, seed))
        if isolated_all is not None:
            parts["isolated"].append(isolated_table(tokens, isolated_all[isolated_all["direction"] == direction], direction))
        if direction in size_facts:
            parts["size_check"].append(size_check_table(size_all[size_all["direction"] == direction], tokens, ledger, direction, resamples, seed))
        echo(f"  {direction}: {len(tokens)} tokens of {tokens['doc_id'].nunique()} documents, rule reads {verdict['verdict']}, {time.time() - tick:.0f}s")

    ladder_path = results / "tables" / "ladder.csv"
    class_list = list(dict.fromkeys(tokens_all["class"]))
    if ladder_inputs_present(cfg, directions) and own_manifest:
        parts["ladder"].append(ladder_table(cfg, directions, class_list, echo))
        ladder_source = "computed from the stored states"
    elif ladder_path.is_file():
        parts["ladder"].append(pd.read_csv(ladder_path))
        ladder_source = "reused from results/tables/ladder.csv; the stored states are not on disk"
        echo(f"  ladder: {ladder_source}")
    else:
        ladder_source = "not available: the stored states are not on disk and no ladder table is kept"
        echo(f"  ladder: {ladder_source}")
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items() if frames}

    # The ledger must add up, whatever else happens.
    ledger = tables["ledger"]
    total = ledger[ledger["line"].isin(LEDGER)].groupby(["direction", "class"], sort=False)["nats"].sum()
    whole = ledger[ledger["line"] == "excess_global"].set_index(["direction", "class"])["nats"]
    worst = float((total - whole.reindex(total.index)).abs().max())
    if not worst <= 1e-6:
        raise AnalyzeError(f"the ledger lines miss excess_global by {worst:.2e} nats in some class")

    for name in TABLE_FILES:
        path = results / "tables" / f"{name}.csv"
        if name in tables:
            _write_csv(tables[name], path)
        elif path.is_file():
            path.unlink()

    models = {role: manifest.get("models", {}).get(role, {}).get("hf", cfg["models"][role]["hf"]) for role in ("A", "B")}
    short = {role: models[role].split("/")[-1] for role in models}
    labels = {d: f"{short[DIRECTIONS[d][0]]} into {short[DIRECTIONS[d][1]]}" for d in directions}
    figures = results / "figures"
    figure_recovery_heatmap(tables["classes"], labels, figures / "recovery_heatmap.png")
    figure_ledger(tables["ledger"], labels, figures / "ledger.png")
    figure_excess_by_token_class(tables["anatomy"], labels, figures / "excess_by_token_class.png")
    figure_recovery_by_context(tables["anatomy"], labels, figures / "recovery_by_context.png")
    if "ladder" in tables:
        figure_ladder(tables["ladder"], labels, figures / "ladder.png")
    elif (figures / "ladder.png").is_file():
        (figures / "ladder.png").unlink()

    first = scored[directions[0]]
    rule_record = first.get("decision_rule") or {}
    web_note = ""
    if "web" in class_list:
        web_note = (
            "For `web`, `local` equals `global` by construction, so its curvature is the negative of its coverage and the "
            "class counts toward the rule as measured."
        )
    facts = {
        "results": f"runs/{cfg.run_id}/results", "labels": labels, "models": models, "layers": first["layers"],
        "docs": int(first["documents"]), "n_classes": len(class_list), "web_note": web_note,
        "failures": {d: list(scored[d].get("failures", [])) for d in directions},
        "vocab": {d: scored[d].get("vocab") for d in directions},
        "exact": {d: float(tokens_all[tokens_all["direction"] == d]["exact"].mean()) for d in directions},
        "has_dialogue": "dialogue" in class_list,        # spec, Data: say that SODA is machine-generated wherever it appears
        "n_fit_positions": int(cfg["map"]["n_fit_positions"]),
        "size": size_facts,
        "ladder_sample": int(cfg["analysis"]["ladder_sample"]), "ladder_nulls": int(cfg["analysis"]["ladder_nulls"]),
        "config_hash": first["config_hash"], "config_hash_now": cfg.hash, "seed": first["seed"],
        "rule_commit": (rule_record.get("commit") or "unknown")[:7], "rule_date": (rule_record.get("committed_at") or "")[:10],
        "commands": [
            "lir corpus", "lir sweep", "lir extract --model A", "lir extract --model B", "lir fit",
            *(f"lir evaluate --direction {d}" for d in directions), *(f"lir evaluate --direction {d} --size-check" for d in directions),
            "lir analyze",
        ],
        "run": {
            "platform": first["platform"], "python": first["python"], "torch": first["packages"].get("torch"),
            "device": first["device"], "dtype": first["dtype"], "seconds": {d: scored[d]["seconds"] for d in directions},
        },
    }
    wrote_findings = False
    if rule is not None:
        text = render_findings(tables, facts, rule)
        tmp = findings_path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, findings_path)
        wrote_findings = True
    else:
        echo(f"  there is no {FINDINGS} beside the config, so only the tables and figures were written")

    decisions = tables["decision"]
    record = {
        "directions": directions, "classes": class_list, "bootstrap_resamples": resamples,
        "verdicts": {r["direction"]: r["verdict"] for _, r in decisions.iterrows()},
        "ledger_sum_error": worst, "ladder": ladder_source, "size_check": sorted(facts["size"]),
        "tables": [f"results/tables/{name}.csv" for name in TABLE_FILES if name in tables],
        "figures": [f"results/figures/{name}.png" for name in FIGURES if (figures / f"{name}.png").is_file()],
        "findings_written": wrote_findings, "seconds": round(time.time() - started),
    }
    if own_manifest:
        # The released copy leaves out the stages that follow the eval run and only read results: their
        # timestamps would change the file on every rerun.
        released = {**manifest, "stages": {k: v for k, v in stages.items() if k not in UNRELEASED_STAGES}}
        tmp = results / "manifest.json.tmp"
        tmp.write_text(json.dumps(released, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, results / "manifest.json")
        update_manifest(cfg, "analyze", extra=record)
    for _, r in decisions.iterrows():
        echo(f"{r['direction']}: {r['verdict']} (curvature under {ONE_KEY_SHARE:.0%} in {r['one_key_count']} classes, over {KEYRING_SHARE:.0%} in {r['keyring_count']})")
    echo(f"analyze finished in {time.time() - started:.0f}s: tables and figures under {results}" + (f", and {findings_path}" if wrote_findings else ""))
    return record

