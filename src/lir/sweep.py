"""GPU stage, optional: pick the layer pair and the ``standardize`` setting on ``web`` validation.

Milestone M3. Spec: Method steps 2 and 5, Pitfalls. Stage command: ``lir sweep``.

For every pair of candidate layers, one from each model, and for each
``standardize`` setting, the ``global`` map is fit on ``web`` fit documents and
scored on ``web`` validation documents by patched loss. The candidate with the
highest recovery is kept and written to the manifest, where every later stage
reads it. No eval document is read here.

Both directions run, and one layer of each model has to serve both, because
``lir extract`` stores one layer per model. So a candidate's score is its
recovery averaged over the directions in ``evaluate.directions``
(DECISIONS.md, R15).

Per-document losses go to ``results/sweep.parquet``, and the choice is computed
from that table. Cosines, norms, the token-identity baseline and the other
ways of ranking the candidates are logged for the review. They never enter the
choice: the spec's Pitfalls table records what choosing layers by similarity
costs.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from lir.config import MODEL_ROLES, Config
from lir.corpus import read_corpus
from lir.evaluate import recovery, score_rows, scored_positions
from lir.extract import capture_layers
from lir.manifest import read_manifest, sweep_settings_hash, update_manifest
from lir.maps import fit_rotation, fit_token_table, select_positions
from lir.models import encode, layer_index, load_lm, unload
from lir.pairing import pair_document
from lir.probe import start_rule_for

DIRECTIONS = {"A2B": ("A", "B"), "B2A": ("B", "A")}
BASELINES = ("native", "mean", "tokonly")
BOOTSTRAP = 1000
BOOTSTRAP_STREAM = 13   # keeps the bootstrap's random stream apart from any other use of the seed
TABLE = "sweep.parquet"


class SweepError(RuntimeError):
    """The sweep cannot run, or must not: for example after eval documents have been scored."""


def candidate_layers(n_blocks: int, depths: list[float]) -> dict[int, float]:
    """The block for each relative depth, without repeats, as {block: depth}."""
    layers: dict[int, float] = {}
    for depth in depths:
        layers.setdefault(layer_index(n_blocks, depth), depth)
    return layers


def standardize_candidates(cfg: Config) -> list[str]:
    configured = cfg["map"]["standardize"]
    return ["none", "diag"] if configured == "sweep" else [configured]


# --------------------------------------------------------------------------- measuring


def _capture_model(cfg: Config, role: str, texts: list[str], validation: list[str], device: str | None, echo) -> dict:
    """Load one model, read every candidate layer on every document, and leave the model loaded."""
    tick = time.time()
    lm = load_lm(cfg["models"][role], role, device)
    rule = start_rule_for(cfg, lm, validation, echo)
    layers = candidate_layers(lm.n_blocks, cfg["layers"]["sweep"])
    ids, spans, states = [], [], {layer: [] for layer in layers}
    for text in texts:
        doc_ids, doc_spans = encode(lm.tokenizer, text, rule, cfg["corpus"]["max_tokens"])
        captured = capture_layers(lm, list(layers), doc_ids)
        ids.append(doc_ids)
        spans.append(doc_spans)
        for layer in layers:
            states[layer].append(captured[layer])
    for layer, docs in states.items():
        if not all(np.isfinite(doc[1:]).all() for doc in docs):
            raise SweepError(f"model {role} produced non-finite states at block {layer}")
    echo(
        f"model {role}: {lm.hf} on {lm.device} in {lm.dtype}, start rule {rule}, "
        f"candidate blocks {list(layers)}, {len(texts)} documents read in {time.time() - tick:.0f}s"
    )
    return {"lm": lm, "rule": rule, "layers": layers, "ids": ids, "spans": spans, "states": states}


def _score_direction(
    cfg: Config, direction: str, src: dict, rcv: dict, doc_ids: list[str], n_fit: int, standardize: list[str], echo
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit the ``global`` map for every candidate of one direction and score it on the validation documents.

    Documents 0 to n_fit - 1 are the ``web`` fit documents and the rest the
    validation documents. Returns one table row per validation document,
    receiver layer and condition, and the direction's counts.
    """
    tick = time.time()
    lm = rcv["lm"]
    n_docs = len(rcv["ids"])
    pairs = [pair_document(src["spans"][d], rcv["spans"][d]) for d in range(n_docs)]
    fit_rows = int(sum(len(pairs[d].pos_rcv) for d in range(n_fit)))
    keep = select_positions(fit_rows, cfg["map"]["n_fit_positions"], cfg.seed, key=(list(DIRECTIONS).index(direction), 0))

    def stack(model: dict, layer: int, which: str) -> np.ndarray:
        rows = [model["states"][layer][d][getattr(pairs[d], which)] for d in range(n_fit)]
        return np.concatenate(rows)[keep]

    fit_src = {layer: stack(src, layer, "pos_src") for layer in src["layers"]}
    maps: dict[tuple[int, int, str], Any] = {}
    tables: dict[int, Any] = {}
    fit_token_ids = np.concatenate([np.asarray(rcv["ids"][d][1:]) for d in range(n_fit)])
    for l_rcv in rcv["layers"]:
        fit_rcv = stack(rcv, l_rcv, "pos_rcv")
        for l_src in src["layers"]:
            for setting in standardize:
                maps[l_src, l_rcv, setting] = fit_rotation(fit_src[l_src], fit_rcv, setting)
        # Token identity alone, for the log: the receiver's mean state per token id over the web fit documents.
        tables[l_rcv] = fit_token_table(fit_token_ids, np.concatenate([rcv["states"][l_rcv][d][1:] for d in range(n_fit)]))
    fitted = time.time() - tick

    rows: list[dict[str, Any]] = []
    evaluated = 0
    keys = [(l_src, setting) for l_src in src["layers"] for setting in standardize]
    for d in range(n_fit, n_docs):
        pos_src, pos_rcv = pairs[d].pos_src, pairs[d].pos_rcv
        ids = rcv["ids"][d]
        tokens = len(scored_positions(pos_rcv, len(ids)))
        evaluated += tokens
        for l_rcv in rcv["layers"]:
            mean_state = maps[keys[0][0], l_rcv, keys[0][1]].mu_rcv
            translated = [maps[l_src, l_rcv, setting].apply(src["states"][l_src][d][pos_src]) for l_src, setting in keys]
            conditions = [None, np.tile(mean_state, (len(pos_rcv), 1)), tables[l_rcv].lookup(np.asarray(ids)[pos_rcv]), *translated]
            losses = score_rows(lm, l_rcv, ids, conditions, pos_rcv).mean(axis=1)
            base = {"direction": direction, "doc_id": doc_ids[d], "layer_rcv": int(l_rcv), "tokens": tokens}
            for name, loss in zip(BASELINES, losses):
                rows.append({**base, "condition": name, "layer_src": -1, "standardize": "", "loss": float(loss),
                             "cos": float("nan"), "norm_ratio": float("nan")})
            own = rcv["states"][l_rcv][d][pos_rcv].astype(np.float64) - mean_state
            own_norm = np.linalg.norm(own, axis=1)
            for (l_src, setting), new, loss in zip(keys, translated, losses[len(BASELINES):]):
                moved = new.astype(np.float64) - mean_state
                moved_norm = np.linalg.norm(moved, axis=1)
                rows.append({
                    **base, "condition": "global", "layer_src": int(l_src), "standardize": setting, "loss": float(loss),
                    "cos": float(((moved * own).sum(axis=1) / (moved_norm * own_norm)).mean()),
                    "norm_ratio": float(moved_norm.mean() / own_norm.mean()),
                })
    echo(
        f"  {direction}: {len(maps)} maps fitted on {len(keep)} of {fit_rows} paired web fit positions in {fitted:.0f}s; "
        f"{evaluated} tokens of {n_docs - n_fit} validation documents scored in {time.time() - tick - fitted:.0f}s"
    )
    counts = {
        "fit_positions": int(len(keep)),
        "fit_positions_available": fit_rows,
        "evaluated_tokens": int(evaluated),
        "paired_share": float(sum(len(p.pos_rcv) for p in pairs) / sum(p.n_rcv for p in pairs)),
    }
    return rows, counts


# --------------------------------------------------------------------------- choosing, from the table alone


def _cells(table: pd.DataFrame, direction: str, layers: dict[str, int], standardize: str) -> dict[str, np.ndarray]:
    """Per-document losses of one candidate in one direction, with documents in a fixed order."""
    src, rcv = DIRECTIONS[direction]
    part = table[(table["direction"] == direction) & (table["layer_rcv"] == layers[rcv])].sort_values("doc_id")
    cells = {name: part[part["condition"] == name]["loss"].to_numpy() for name in BASELINES}
    own = part[(part["condition"] == "global") & (part["layer_src"] == layers[src]) & (part["standardize"] == standardize)]
    cells["global"], cells["cos"], cells["norm_ratio"] = own["loss"].to_numpy(), own["cos"].to_numpy(), own["norm_ratio"].to_numpy()
    return cells


def score(table: pd.DataFrame, layers: dict[str, int], standardize: str, docs: np.ndarray | None = None) -> float:
    """A candidate's score: its ``global`` recovery, averaged over the directions in the table.

    Losses are averaged over documents first. ``docs`` picks documents by
    position, with repeats, for the bootstrap.
    """
    values = []
    for direction in sorted(table["direction"].unique()):
        cells = _cells(table, direction, layers, standardize)
        pick = (lambda v: v[docs]) if docs is not None else (lambda v: v)
        values.append(recovery(pick(cells["mean"]).mean(), pick(cells["global"]).mean(), pick(cells["native"]).mean()))
    return float(np.mean(values))


def summarize(table: pd.DataFrame, depths: dict[str, dict[int, float]], default_layers: dict[str, int]) -> list[dict[str, Any]]:
    """Every candidate with its score and diagnostics, the default first so that it wins an exact tie."""
    directions = sorted(table["direction"].unique())
    settings = [s for s in ("none", "diag") if s in set(table["standardize"])]
    candidates = []
    for setting in settings:
        for l_a, depth_a in depths["A"].items():
            for l_b, depth_b in depths["B"].items():
                layers = {"A": int(l_a), "B": int(l_b)}
                per_direction = {}
                for direction in directions:
                    c = {name: float(values.mean()) for name, values in _cells(table, direction, layers, setting).items()}
                    per_direction[direction] = {
                        "recovery": recovery(c["mean"], c["global"], c["native"]),
                        "loss": c["global"],
                        "excess": c["global"] - c["native"],
                        "tokonly_recovery": recovery(c["mean"], c["tokonly"], c["native"]),
                        "context_recovery": recovery(c["tokonly"], c["global"], c["native"]),
                        "cos": c["cos"],
                        "norm_ratio": c["norm_ratio"],
                    }
                candidates.append({
                    "layers": layers,
                    "depths": {"A": depth_a, "B": depth_b},
                    "standardize": setting,
                    "directions": per_direction,
                    "score": float(np.mean([v["recovery"] for v in per_direction.values()])),
                    "mean_excess": float(np.mean([v["excess"] for v in per_direction.values()])),
                    "mean_context_recovery": float(np.mean([v["context_recovery"] for v in per_direction.values()])),
                    "is_default": layers == default_layers and setting == "none",
                })
    candidates.sort(key=lambda c: not c["is_default"])
    return candidates


def choose(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """The candidate with the highest score. On an exact tie the earlier one wins."""
    return max(candidates, key=lambda c: c["score"])   # max returns the first of equal items


def margins(table: pd.DataFrame, candidates: list[dict[str, Any]], chosen: dict[str, Any], seed: int) -> dict[str, Any]:
    """How far the chosen candidate stands from the runner-up and from the default, with documents resampled together."""
    n_docs = table["doc_id"].nunique()
    rng = np.random.default_rng([seed, BOOTSTRAP_STREAM])
    resamples = [rng.integers(0, n_docs, n_docs) for _ in range(BOOTSTRAP)]
    ranked = sorted(candidates, key=lambda c: -c["score"])
    rivals = {
        "runner_up": ranked[1] if len(ranked) > 1 else None,
        "default": next((c for c in candidates if c["is_default"]), None),
    }
    out = {}
    for name, rival in rivals.items():
        if rival is None or rival is chosen:
            continue
        gaps = np.array([
            score(table, chosen["layers"], chosen["standardize"], docs) - score(table, rival["layers"], rival["standardize"], docs)
            for docs in resamples
        ])
        out[name] = {
            "layers": rival["layers"], "standardize": rival["standardize"], "score": rival["score"],
            "gap": chosen["score"] - rival["score"],
            "interval_95": [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))],
            "share_of_resamples_chosen_ahead": float((gaps > 0).mean()),
        }
    return out


def _brief(candidate: dict[str, Any]) -> dict[str, Any]:
    return {k: candidate[k] for k in ("layers", "depths", "standardize", "score", "mean_excess", "mean_context_recovery")}


# --------------------------------------------------------------------------- the stage


def run(cfg: Config, echo: Callable[[str], None] = print, device: str | None = None) -> dict[str, Any]:
    started = time.time()
    manifest = read_manifest(cfg)
    if any(stage.startswith("evaluate") for stage in manifest.get("stages", {})):
        raise SweepError(
            "this run has already scored eval documents, and the layer pair must be frozen before that. "
            "Use a new run_id to sweep again."
        )
    try:
        web = read_corpus(cfg, "web")
    except RuntimeError as err:
        raise SweepError(str(err)) from err
    fit = web[web["split"] == "fit"]
    held = web[web["split"] == "validation"]
    if not len(fit) or not len(held):
        raise SweepError("the sweep needs web fit and web validation documents")
    texts, n_fit = fit["text"].tolist() + held["text"].tolist(), len(fit)
    doc_ids = fit["doc_id"].tolist() + held["doc_id"].tolist()
    validation = held["text"].tolist()
    directions = [d for d in DIRECTIONS if d in cfg["evaluate"]["directions"]]
    settings = standardize_candidates(cfg)

    # One model in memory at a time. A is read, then B is read and receives, then A is loaded again to receive.
    captured: dict[str, dict] = {}
    rows: list[dict[str, Any]] = []
    counts: dict[str, dict] = {}
    models: dict[str, dict[str, Any]] = {}
    for role in MODEL_ROLES:
        captured[role] = _capture_model(cfg, role, texts, validation, device, echo)
        lm = captured[role]["lm"]
        models[role] = {
            "hf": lm.hf, "commit": lm.commit, "pinned": cfg["models"][role].get("revision") is not None,
            "blocks": lm.n_blocks, "width": lm.width, "start_rule": captured[role]["rule"],
        }
        device_used, dtype_used = lm.device, lm.dtype
        if role == "B" and "A2B" in directions:
            new, counts["A2B"] = _score_direction(cfg, "A2B", captured["A"], captured["B"], doc_ids, n_fit, settings, echo)
            rows += new
        unload(lm)
        captured[role]["lm"] = None
    if "B2A" in directions:
        lm = load_lm(cfg["models"]["A"], "A", device)
        captured["A"]["lm"] = lm
        new, counts["B2A"] = _score_direction(cfg, "B2A", captured["B"], captured["A"], doc_ids, n_fit, settings, echo)
        rows += new
        unload(lm)
        captured["A"]["lm"] = None

    table = pd.DataFrame(rows)
    path = cfg.run_dir / "results" / TABLE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    table.to_parquet(tmp, compression="zstd", index=False)
    os.replace(tmp, path)

    # Everything below is computed from the table alone.
    depths = {role: captured[role]["layers"] for role in MODEL_ROLES}
    default_layers = {role: layer_index(models[role]["blocks"], cfg["layers"]["relative_depth"]) for role in MODEL_ROLES}
    candidates = summarize(table, depths, default_layers)
    chosen = choose(candidates)
    floors = {
        direction: {
            str(layer): {name: float(part[part["condition"] == name]["loss"].mean()) for name in BASELINES}
            for layer, part in table[table["direction"] == direction].groupby("layer_rcv")
        }
        for direction in directions
    }
    record = {
        "chosen": {"layers": chosen["layers"], "depths": chosen["depths"], "standardize": chosen["standardize"], "score": chosen["score"]},
        "criterion": "global recovery by patched loss on web validation, averaged over the directions",
        "candidates": candidates,
        "margins": margins(table, candidates, chosen, cfg.seed),
        "other_rankings": {
            "lowest_mean_excess_loss": _brief(min(candidates, key=lambda c: c["mean_excess"])),
            "highest_mean_context_recovery": _brief(max(candidates, key=lambda c: c["mean_context_recovery"])),
            **{f"highest_recovery_{d}": _brief(max(candidates, key=lambda c: c["directions"][d]["recovery"])) for d in directions},
        },
        "baseline_losses": floors,
        "directions": counts,
        "documents": {"fit": n_fit, "validation": len(held)},
        "bootstrap_resamples": BOOTSTRAP,
        "table": f"results/{TABLE}",
        "settings_hash": sweep_settings_hash(cfg),
        "device": device_used,
        "dtype": dtype_used,
    }

    echo("candidates, best first. recovery decides; excess loss in nats and context recovery are for the review:")
    head = "  block A  block B  standardize  " + "  ".join(f"{d:>6}" for d in directions) + "    mean  excess  context"
    echo(head)
    for c in sorted(candidates, key=lambda c: -c["score"]):
        cells = "  ".join(f"{c['directions'][d]['recovery']:6.3f}" for d in directions)
        mark = " <- chosen" if c is chosen else (" (default)" if c["is_default"] else "")
        echo(
            f"  {c['layers']['A']:>7}  {c['layers']['B']:>7}  {c['standardize']:>11}  {cells}  {c['score']:6.3f}  "
            f"{c['mean_excess']:6.3f}  {c['mean_context_recovery']:7.3f}{mark}"
        )
    for direction in directions:
        for layer, cell in floors[direction].items():
            echo(
                f"  {direction}, receiver block {layer}: native {cell['native']:.3f}, mean {cell['mean']:.3f}, token identity "
                f"{cell['tokonly']:.3f} nats (recovery {recovery(cell['mean'], cell['tokonly'], cell['native']):.3f})"
            )
    for name, margin in record["margins"].items():
        low, high = margin["interval_95"]
        echo(f"  chosen minus {name.replace('_', ' ')}: {margin['gap']:+.4f}, 95% interval {low:+.4f} to {high:+.4f}")
    for name, other in record["other_rankings"].items():
        if other["layers"] != chosen["layers"] or other["standardize"] != chosen["standardize"]:
            echo(
                f"  note: {name.replace('_', ' ')} would pick block {other['layers']['A']} of A, block {other['layers']['B']} of B, "
                f"standardize {other['standardize']}"
            )
    update_manifest(cfg, "sweep", models=models, extra=record)
    echo(
        f"sweep finished in {time.time() - started:.0f}s: block {chosen['layers']['A']} of A, block {chosen['layers']['B']} of B, "
        f"standardize {chosen['standardize']}; frozen in {cfg.run_dir / 'manifest.json'}"
    )
    return record
