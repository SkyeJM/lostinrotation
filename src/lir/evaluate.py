"""GPU stage: patched forward passes, one batch row per condition, scored per token.

Milestone M5. Spec: Method steps 3, 4 and 6, Metrics. Stage command:
``lir evaluate --direction A2B|B2A``. Writes ``results/tokens.parquet``,
``tokens_isolated.parquet`` and ``gallery_preds.parquet``.

Built so far (M3): the scoring core, which the layer sweep needs. The stage, the
other metrics and the isolated swap come in M5.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from lir.models import LM, forward, patch


def scored_positions(pos_rcv: np.ndarray, n_tokens: int) -> np.ndarray:
    """The paired receiver positions that have a next token. These are the evaluated tokens."""
    pos_rcv = np.asarray(pos_rcv)
    return pos_rcv[pos_rcv < n_tokens - 1]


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
    import torch

    n_tokens = len(ids)
    pos_rcv = np.asarray(pos_rcv, dtype=np.int64)
    scored = scored_positions(pos_rcv, n_tokens)
    states = torch.zeros((len(rows), n_tokens, lm.width), dtype=torch.float32)
    mask = torch.zeros((len(rows), n_tokens), dtype=torch.bool)
    index = torch.from_numpy(pos_rcv)
    for k, row in enumerate(rows):
        if row is None:
            continue
        if len(row) != len(pos_rcv):
            raise ValueError(f"condition {k} has {len(row)} states for {len(pos_rcv)} paired positions")
        states[k, index] = torch.from_numpy(np.asarray(row, dtype=np.float32))
        mask[k, index] = True
    batch = torch.tensor([list(ids)] * len(rows), dtype=torch.long)
    with patch(lm.model, layer, states, mask):
        logits = forward(lm, batch)
    at = torch.from_numpy(scored).to(logits.device)
    targets = torch.tensor(list(ids), dtype=torch.long, device=logits.device)[at + 1]
    log_probs = torch.log_softmax(logits[:, at], dim=-1)
    losses = -log_probs.gather(2, targets[None, :, None].expand(len(rows), -1, 1))[..., 0]
    return losses.cpu().numpy()


def recovery(loss_mean: float, loss_condition: float, loss_native: float) -> float:
    """The share of the gap between the floor and the ceiling that a condition closes."""
    return (loss_mean - loss_condition) / (loss_mean - loss_native)
