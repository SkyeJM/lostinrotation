"""The setup probe: start rule, patch identity, pairing share and a health check.

Milestone M2. Spec: Setup > Models, Milestones > M2, Pitfalls. Command: ``lir probe``.
It loads one model at a time, reads only ``web`` fit and validation documents,
and records what it finds in the manifest. Later stages take each model's start
rule from there.

What it checks:

- Start rule. The newline prefix against the tokenizer's own start token, on 20
  documents. The newline prefix is the default. The start token replaces it only
  where the tokenizer has one and its native loss is lower by more than noise
  (DECISIONS.md, R11 and D11).
- Patch identity. Writing a model's own captured states back into it must
  reproduce its native logits to within 1e-3.
- Pairing. The share of receiver positions that pair with a source position on
  ``web`` must be above 0.95.
- Health. Each model's participation ratio, its count of outsized states, and
  the linear CKA between the two models on ``web``. A ratio under 2 or a CKA
  under 0.2 draws a warning: both point to a start-token artifact, not to a
  finding.

The layers checked are the ones the run will use: the swept pair when
``lir sweep`` has run, and half depth otherwise.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import pyarrow.parquet as pq

from lir.config import Config
from lir.manifest import frozen_settings, read_manifest, update_manifest
from lir.models import LM, capture, encode, forward, has_start_position, load_lm, next_token_losses, patch, unload
from lir.pairing import pair_document

START_RULE_DOCS = 20        # spec: the probe compares the two rules on 20 documents
IDENTITY_DOCS = 5
IDENTITY_TOLERANCE = 1e-3   # spec: self-patching reproduces native logits to within 1e-3
PAIRED_SHARE_FLOOR = 0.95   # spec: the paired share on web is above 0.95
RATIO_WARNING = 2.0         # spec: warn if the participation ratio is below 2
CKA_WARNING = 0.2           # spec: warn if the CKA is below 0.2
RULE_MARGIN = 2.0           # standard errors by which the start token must beat the newline prefix
OUTSIZED = 10.0             # a state is outsized when its norm is over this many times the median norm
DIRECTIONS = {"A2B": ("A", "B"), "B2A": ("B", "A")}


class ProbeError(RuntimeError):
    """The probe cannot run, for example because the corpus has not been built."""


# --------------------------------------------------------------------------- statistics


def participation_ratio(states: np.ndarray) -> float:
    """(sum of eigenvalues)^2 / (sum of squared eigenvalues) of the covariance of the states.

    It counts the directions the states spread over. A value near 1 means one
    direction holds almost all the variance, which is what a start-token artifact
    looks like.
    """
    x = np.asarray(states, dtype=np.float64)
    x = x - x.mean(axis=0)
    cov = x.T @ x
    return float(np.trace(cov) ** 2 / np.sum(cov * cov))


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear centered kernel alignment between two sets of states with matching rows."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    cross = np.linalg.norm(x.T @ y) ** 2
    return float(cross / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


# --------------------------------------------------------------------------- per-model measurements


def start_rule_losses(lm: LM, texts: list[str], max_tokens: int) -> dict[str, list[float]]:
    """Native loss of each document under each start rule, averaged within the document.

    Both rules are scored on the same targets: every token of the document after
    its first. The first token has no context under one rule and a start position
    under the other, so it is left out of both.
    """
    losses: dict[str, list[float]] = {}
    for rule in ("newline", "tokenizer"):
        first = 1 if has_start_position(lm.tokenizer, rule) else 0
        losses[rule] = []
        for text in texts:
            ids, _ = encode(lm.tokenizer, text, rule, max_tokens)
            losses[rule].append(float(next_token_losses(forward(lm, ids)[0], ids)[first:].mean()))
    return losses


def choose_start_rule(losses: dict[str, list[float]], has_start_token: bool) -> dict[str, Any]:
    """Pick a start rule from per-document losses. The newline prefix is the default.

    A tokenizer with no start token leaves nothing to compare, so the default
    stays. Otherwise the start token wins only if its mean loss is lower by more
    than RULE_MARGIN standard errors of the paired difference. A smaller gap is
    noise, and a choice made on noise could differ from one machine to the next.
    """
    if not has_start_token:
        return {"rule": "newline", "reason": "the tokenizer has no start token to compare with"}
    newline, tokenizer = np.asarray(losses["newline"]), np.asarray(losses["tokenizer"])
    gap = tokenizer - newline
    mean, error = float(gap.mean()), float(gap.std(ddof=1) / np.sqrt(len(gap)))
    wins = mean < -RULE_MARGIN * error
    return {
        "rule": "tokenizer" if wins else "newline",
        "reason": "the start token lowers the loss by more than noise" if wins else "the start token does not lower the loss by more than noise",
        "loss_newline": float(newline.mean()),
        "loss_tokenizer": float(tokenizer.mean()),
        "gap": mean,
        "gap_standard_error": error,
        "documents": len(gap),
    }


def start_rule_for(cfg: Config, lm: LM, validation_texts: list[str], echo: Callable[[str], None] = print) -> str:
    """The start rule a stage must use for one model.

    A rule set in the config wins. Otherwise the rule the probe recorded for this
    model commit is reused, so every stage tokenizes the same way. A model that
    has not been probed is probed here.
    """
    if cfg["start_rule"] != "probe":
        return cfg["start_rule"]
    recorded = read_manifest(cfg).get("models", {}).get(lm.role, {})
    if recorded.get("start_rule") and recorded.get("commit") == lm.commit:
        return recorded["start_rule"]
    has_start_token = lm.tokenizer.bos_token_id is not None
    texts = validation_texts[:START_RULE_DOCS]
    losses = start_rule_losses(lm, texts, cfg["corpus"]["max_tokens"]) if has_start_token else {}
    choice = choose_start_rule(losses, has_start_token)
    echo(f"  start rule for model {lm.role}: {choice['rule']}, because {choice['reason']}")
    return choice["rule"]


def outsized_states(states: np.ndarray) -> int:
    """How many states have a norm over OUTSIZED times the median norm.

    Position 0 always does, which is why it is excluded everywhere. Any other
    position that does will dominate a fitted map.
    """
    norms = np.linalg.norm(np.asarray(states, dtype=np.float64), axis=1)
    return int((norms > OUTSIZED * np.median(norms)).sum())


def patch_identity(lm: LM, layer: int, texts: list[str], start_rule: str, max_tokens: int) -> dict[str, float]:
    """Largest logit change when a model's own states are written back, and when shifted states are.

    The first must be within tolerance. The second is a control: it must be
    large, or the hook is not writing anything.
    """
    import torch

    worst_self, least_control = 0.0, float("inf")
    for text in texts:
        ids, _ = encode(lm.tokenizer, text, start_rule, max_tokens)
        with capture(lm.model, layer) as store:
            native = forward(lm, ids)
        states = store["states"]
        mask = torch.ones(states.shape[:2], dtype=torch.bool)
        mask[:, 0] = False
        with patch(lm.model, layer, states, mask):
            again = forward(lm, ids)
        with patch(lm.model, layer, torch.roll(states, shifts=1, dims=1), mask):
            shifted = forward(lm, ids)
        worst_self = max(worst_self, float((again - native).abs().max()))
        least_control = min(least_control, float((shifted - native).abs().max()))
    return {"self_patch_max_abs_diff": worst_self, "control_min_abs_diff": least_control}


def collect_states(
    lm: LM, layer: int, texts: list[str], start_rule: str, max_tokens: int
) -> list[tuple[np.ndarray, list[tuple[int, int]]]]:
    """For each document, the states at every position (float32) and the tokens' character spans."""
    out = []
    for text in texts:
        ids, spans = encode(lm.tokenizer, text, start_rule, max_tokens)
        with capture(lm.model, layer) as store:
            forward(lm, ids)
        out.append((store["states"][0].float().cpu().numpy(), spans))
    return out


def assess(record: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Sort a probe record into failed acceptance checks and health warnings."""
    failures: list[str] = []
    warnings: list[str] = []
    for role in ("A", "B"):
        identity = record["patch_identity"][role]
        if not identity["self_patch_max_abs_diff"] <= IDENTITY_TOLERANCE:
            failures.append(f"model {role}: self-patching changed logits by {identity['self_patch_max_abs_diff']:.2e}")
        if not identity["control_min_abs_diff"] > IDENTITY_TOLERANCE:
            failures.append(f"model {role}: the patch hook wrote nothing")
        if record["nonfinite_states"][role]:
            failures.append(f"model {role}: {record['nonfinite_states'][role]} non-finite state values")
        if not record["participation_ratio"][role] >= RATIO_WARNING:
            warnings.append(f"model {role}: participation ratio {record['participation_ratio'][role]:.2f} is below {RATIO_WARNING}")
        if record["outsized_states"][role] > 0:
            warnings.append(f"model {role}: {record['outsized_states'][role]} states after position 0 are outsized")
    for direction, stats in record["pairing"].items():
        if not stats["paired_share"] > PAIRED_SHARE_FLOOR:
            failures.append(f"{direction}: paired share {stats['paired_share']:.4f} is not above {PAIRED_SHARE_FLOOR}")
    if not record["cka_web"] >= CKA_WARNING:
        warnings.append(f"CKA {record['cka_web']:.3f} is below {CKA_WARNING}")
    if record.get("sweep_is_stale"):
        warnings.append("the sweep on record was run with other settings; rerun `lir sweep`")
    return failures, warnings


# --------------------------------------------------------------------------- the command


def run(cfg: Config, echo: Callable[[str], None] = print, device: str | None = None) -> dict[str, Any]:
    started = time.time()
    path = cfg.run_dir / "corpus.parquet"
    if not path.is_file():
        raise ProbeError(f"{path} does not exist. Run `lir corpus` first.")
    frame = pq.read_table(path, filters=[("class", "=", "web")]).to_pandas()
    validation = frame[frame["split"] == "validation"]["text"].tolist()
    pairing_texts = frame[frame["split"].isin(["fit", "validation"])]["text"].tolist()
    if len(validation) < START_RULE_DOCS:
        raise ProbeError(f"the probe needs {START_RULE_DOCS} web validation documents and found {len(validation)}")
    max_tokens = cfg["corpus"]["max_tokens"]

    record: dict[str, Any] = {key: {} for key in (
        "start_rule", "start_rule_choice", "layer", "patch_identity", "participation_ratio", "outsized_states",
        "nonfinite_states",
    )}
    models: dict[str, dict[str, Any]] = {}
    states: dict[str, list] = {}
    spans_for_pairing: dict[str, list] = {}
    for role in ("A", "B"):
        tick = time.time()
        lm = load_lm(cfg["models"][role], role, device)
        frozen = frozen_settings(cfg, blocks={role: lm.n_blocks})
        layer = frozen["layers"][role]
        record["layers_from"], record["sweep_is_stale"] = frozen["from"], frozen["stale"]
        echo(
            f"model {role}: {lm.hf} on {lm.device} in {lm.dtype}, {lm.n_blocks} blocks, width {lm.width}, "
            f"reading block {layer} (from the {frozen['from']})"
        )

        if cfg["start_rule"] == "probe":
            has_start_token = lm.tokenizer.bos_token_id is not None
            losses = start_rule_losses(lm, validation[:START_RULE_DOCS], max_tokens) if has_start_token else {}
            choice = choose_start_rule(losses, has_start_token)
            rule = choice["rule"]
            if has_start_token:
                echo(
                    f"  start rule: newline {choice['loss_newline']:.4f} nats, start token {lm.tokenizer.bos_token!r} "
                    f"{choice['loss_tokenizer']:.4f} nats, gap {choice['gap']:+.4f} +- {choice['gap_standard_error']:.4f}"
                )
            echo(f"  start rule: {rule}, because {choice['reason']}")
        else:
            rule = cfg["start_rule"]
            choice = {"rule": rule, "reason": "set in the config"}
            echo(f"  start rule: {rule}, set in the config")

        identity = patch_identity(lm, layer, validation[:IDENTITY_DOCS], rule, max_tokens)
        echo(
            f"  patch identity: own states change logits by at most {identity['self_patch_max_abs_diff']:.2e}; "
            f"shifted states change them by at least {identity['control_min_abs_diff']:.2f}"
        )

        states[role] = collect_states(lm, layer, validation, rule, max_tokens)
        stacked = np.concatenate([s[1:] for s, _ in states[role]])
        nonfinite = int((~np.isfinite(stacked)).sum())
        ratio = participation_ratio(stacked) if nonfinite == 0 else float("nan")
        outsized = outsized_states(stacked) if nonfinite == 0 else -1
        echo(
            f"  participation ratio {ratio:.1f} over {len(stacked)} states; "
            f"{outsized} outsized states; {nonfinite} non-finite values"
        )

        spans_for_pairing[role] = [encode(lm.tokenizer, text, rule, max_tokens)[1] for text in pairing_texts]
        record["start_rule"][role] = rule
        record["start_rule_choice"][role] = choice
        record["outsized_states"][role] = outsized
        record["layer"][role] = layer
        record["patch_identity"][role] = identity
        record["participation_ratio"][role] = ratio
        record["nonfinite_states"][role] = nonfinite
        models[role] = {
            "hf": lm.hf, "commit": lm.commit, "pinned": cfg["models"][role].get("revision") is not None,
            "blocks": lm.n_blocks, "width": lm.width, "start_rule": rule,
        }
        record["device"], record["dtype"] = lm.device, lm.dtype
        unload(lm)
        echo(f"  done in {time.time() - tick:.0f}s")

    # Pairing on web fit and validation documents, in both directions.
    record["pairing"] = {}
    for direction, (src, rcv) in DIRECTIONS.items():
        pairs = [pair_document(a, b) for a, b in zip(spans_for_pairing[src], spans_for_pairing[rcv])]
        eligible = sum(p.n_rcv for p in pairs)
        paired = sum(len(p.pos_rcv) for p in pairs)
        exact = sum(int(p.exact.sum()) for p in pairs)
        record["pairing"][direction] = {
            "documents": len(pairs), "positions": eligible, "paired_share": paired / eligible, "exact_rate": exact / paired,
        }
        echo(f"pairing {direction}: {paired / eligible:.4f} of {eligible} receiver positions paired, {exact / paired:.4f} of them exact")

    # CKA between the two models on paired web positions.
    rows_a, rows_b = [], []
    for (states_a, spans_a), (states_b, spans_b) in zip(states["A"], states["B"]):
        pairing = pair_document(spans_a, spans_b)
        rows_a.append(states_a[pairing.pos_src])
        rows_b.append(states_b[pairing.pos_rcv])
    x, y = np.concatenate(rows_a), np.concatenate(rows_b)
    record["cka_web"] = linear_cka(x, y) if np.isfinite(x).all() and np.isfinite(y).all() else float("nan")
    echo(f"linear CKA between the two models on web: {record['cka_web']:.3f} over {len(x)} paired positions")

    failures, warnings = assess(record)
    record["failures"], record["warnings"] = failures, warnings

    update_manifest(cfg, "probe", models=models, extra=record)
    echo(f"probe finished in {time.time() - started:.0f}s; results are in {cfg.run_dir / 'manifest.json'}")
    return record
