"""Load a model, tokenize with offsets, capture a block output, patch a block output.

Milestone M2. Spec: Setup > Models, Method step 3.

Conventions, all from the spec:

- A layer is a 0-based index into the model's list of decoder blocks. A state is
  that block's output.
- Position 0 holds the start prefix, the start token or the first token of the
  document. It is never fit, patched or scored.
- No gradients anywhere, and the key-value cache is off in every forward pass.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

# The default start rule: no special tokens, one newline before every document.
START_PREFIX = "\n"
# "newline": the default above. "tokenizer": the tokenizer's own start token, or none if it has none.
START_RULES = ("newline", "tokenizer")
BLOCK_PATHS = ("model.layers", "model.language_model.layers", "transformer.h", "gpt_neox.layers")


# --------------------------------------------------------------------------- tokenizers


def resolve_revision(hf: str, revision: str | None) -> str:
    """The commit hash a model id points to: the pinned one, or the latest when unpinned."""
    from huggingface_hub import HfApi

    return HfApi().model_info(hf, revision=revision).sha


def load_tokenizer(hf: str, revision: str) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(hf, revision=revision)
    if not tokenizer.is_fast:
        raise RuntimeError(f"{hf}: character offsets need a fast tokenizer, and this one is not")
    return tokenizer


def has_start_position(tokenizer: Any, start_rule: str) -> bool:
    """Whether position 0 holds a start prefix or token, as opposed to the document's first token."""
    return start_rule == "newline" or tokenizer.bos_token_id is not None


def encode(
    tokenizer: Any, text: str, start_rule: str = "newline", max_tokens: int | None = None
) -> tuple[list[int], list[tuple[int, int]]]:
    """Token ids and character spans of a document under a start rule.

    Spans index into ``text``. A start prefix or start token has the span (0, 0).
    """
    if start_rule == "newline":
        enc = tokenizer(START_PREFIX + text, add_special_tokens=False, return_offsets_mapping=True)
        shift = len(START_PREFIX)
        ids = list(enc["input_ids"])
        spans = [(max(a - shift, 0), max(b - shift, 0)) for a, b in enc["offset_mapping"]]
    elif start_rule == "tokenizer":
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, spans = list(enc["input_ids"]), [tuple(span) for span in enc["offset_mapping"]]
        if tokenizer.bos_token_id is not None:
            ids, spans = [tokenizer.bos_token_id] + ids, [(0, 0)] + spans
    else:
        raise ValueError(f"unknown start rule {start_rule!r}; expected one of {START_RULES}")
    if max_tokens is not None:
        ids, spans = ids[:max_tokens], spans[:max_tokens]
    return ids, spans


def encode_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """``encode`` under the default start rule. The corpus stage counts tokens with this."""
    return encode(tokenizer, text, "newline")


# --------------------------------------------------------------------------- models


def pick_device(override: str | None = None) -> str:
    """CUDA, then MPS, then CPU. ``override`` or the LIR_DEVICE variable forces one."""
    import torch

    forced = override or os.environ.get("LIR_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def decoder_blocks(model: Any) -> Any:
    """The list of decoder blocks of a causal language model."""
    for path in BLOCK_PATHS:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        return obj
    raise ValueError(f"cannot find the decoder blocks of {type(model).__name__}")


def layer_index(n_blocks: int, depth: float) -> int:
    """The block at a relative depth: 0.5 of 28 blocks is block 14."""
    return int(n_blocks * depth + 1e-9)


@dataclass
class LM:
    role: str
    hf: str
    commit: str
    model: Any
    tokenizer: Any
    device: str
    dtype: str
    n_blocks: int
    width: int


def load_lm(entry: dict[str, Any], role: str, device: str | None = None) -> LM:
    """Load one model from its config entry, in eval mode with gradients off.

    The dtype in the config applies on a GPU. On CPU the model loads in float32.
    """
    import torch
    from transformers import AutoModelForCausalLM

    device = pick_device(device)
    dtype = "float32" if device == "cpu" else entry.get("dtype", "float16")
    commit = resolve_revision(entry["hf"], entry.get("revision"))
    tokenizer = load_tokenizer(entry["hf"], commit)
    model = AutoModelForCausalLM.from_pretrained(entry["hf"], revision=commit, dtype=getattr(torch, dtype))
    model.requires_grad_(False)
    model.eval().to(device)
    blocks = decoder_blocks(model)
    return LM(role, entry["hf"], commit, model, tokenizer, device, dtype, len(blocks), model.config.hidden_size)


def unload(lm: LM) -> None:
    """Free a model's memory before the next one loads: one model in memory at a time."""
    import gc

    import torch

    lm.model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# --------------------------------------------------------------------------- hooks


def _hidden(out: Any) -> Any:
    return out[0] if isinstance(out, tuple) else out


def _replace(out: Any, new: Any) -> Any:
    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new


@contextmanager
def capture(model: Any, layer: int) -> Iterator[dict[str, Any]]:
    """Record the output of one block. The dict's "states" entry holds the last output, (batch, seq, width)."""
    store: dict[str, Any] = {}

    def hook(module: Any, inputs: Any, out: Any) -> None:
        store["states"] = _hidden(out).detach()

    handle = decoder_blocks(model)[layer].register_forward_hook(hook)
    try:
        yield store
    finally:
        handle.remove()


@contextmanager
def patch(model: Any, layer: int, states: Any, mask: Any) -> Iterator[None]:
    """Replace the output of one block with ``states`` wherever ``mask`` is True.

    states: (batch, seq, width). mask: (batch, seq) booleans. Where the mask is
    False the model keeps its own state, which is how position 0 and unpaired
    positions are left alone.
    """
    import torch

    def hook(module: Any, inputs: Any, out: Any) -> Any:
        own = _hidden(out)
        new = torch.where(mask.to(own.device)[..., None], states.to(device=own.device, dtype=own.dtype), own)
        return _replace(out, new)

    handle = decoder_blocks(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


# --------------------------------------------------------------------------- forward passes


def forward(lm: LM, ids: Any, at: Any = None) -> Any:
    """Logits for a batch of token ids, (batch, seq, vocab) in float32. No gradients, no key-value cache.

    ``at`` lists the positions to read, giving (batch, len(at), vocab). Reading
    only the positions that will be scored keeps the logits of a wide
    vocabulary out of memory.
    """
    import torch

    ids = torch.as_tensor(ids, dtype=torch.long, device=lm.device)
    if ids.ndim == 1:
        ids = ids[None]
    with torch.inference_mode():
        logits = lm.model(input_ids=ids, use_cache=False).logits
        if at is not None:
            logits = logits[:, torch.as_tensor(at, dtype=torch.long, device=logits.device)]
        return logits.float()


def next_token_losses(logits: Any, ids: Any) -> Any:
    """Cross-entropy of each actual next token, in nats: entry i scores the prediction made at position i.

    logits: (seq, vocab) for one row. Returns (seq - 1,) on the CPU.
    """
    import torch

    targets = torch.as_tensor(ids, dtype=torch.long, device=logits.device)[1:]
    log_probs = torch.log_softmax(logits[:-1].float(), dim=-1)
    return -log_probs.gather(1, targets[:, None])[:, 0].cpu()
