"""Load a model, tokenize with offsets, capture a block output, patch a block output.

Milestone M2. Spec: Setup > Models, Method step 3. Also holds device selection
(CUDA, then MPS, then CPU) and the start-rule probe.

Built so far (M1): revision lookup and tokenizer loading, which the corpus stage
needs to cut documents to the token limit.
"""

from __future__ import annotations

from typing import Any

# The default start rule: no special tokens, one newline before every document.
# The newline sits at position 0, which is never fit, patched or scored.
START_PREFIX = "\n"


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


def encode_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Token ids and character spans for a document under the default start rule.

    Spans index into ``text``. The start prefix is position 0 and its span is (0, 0).
    """
    enc = tokenizer(START_PREFIX + text, add_special_tokens=False, return_offsets_mapping=True)
    shift = len(START_PREFIX)
    spans = [(max(a - shift, 0), max(b - shift, 0)) for a, b in enc["offset_mapping"]]
    return list(enc["input_ids"]), spans
