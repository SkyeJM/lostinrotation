"""The capture hook, the patch hook and tokenizing under a start rule (M2).

The hooks are tested on a tiny random model that needs no download. The last
tests read what ``lir probe`` measured on the real models; they skip until the
probe has run.
"""

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from lir.config import load_config
from lir.models import (
    LM,
    capture,
    decoder_blocks,
    encode,
    forward,
    has_start_position,
    layer_index,
    next_token_losses,
    patch,
)

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
BLOCKS, WIDTH, VOCAB = 4, 32, 120
IDS = [3, 17, 42, 8, 99, 5, 61, 23]
OTHER = [7, 1, 88, 30, 12, 64, 2, 51]


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=VOCAB, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=BLOCKS,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )
    model = AutoModelForCausalLM.from_config(config).eval().requires_grad_(False)
    return LM("T", "tiny-random", "none", model, None, "cpu", "float32", BLOCKS, WIDTH)


def after_position_0(states):
    mask = torch.ones(states.shape[:2], dtype=torch.bool)
    mask[:, 0] = False
    return mask


def hooks_left(model):
    return sum(len(block._forward_hooks) for block in decoder_blocks(model))


def test_layer_index_matches_the_spec():
    assert [layer_index(28, d) for d in (0.25, 0.33, 0.5)] == [7, 9, 14]
    assert [layer_index(40, d) for d in (0.25, 0.33, 0.5)] == [10, 13, 20]


def test_capture_reads_one_block_and_cleans_up(tiny):
    assert len(decoder_blocks(tiny.model)) == BLOCKS
    with capture(tiny.model, 1) as store:
        logits = forward(tiny, IDS)
    assert store["states"].shape == (1, len(IDS), WIDTH)
    assert logits.shape == (1, len(IDS), VOCAB) and logits.dtype == torch.float32
    assert hooks_left(tiny.model) == 0


@pytest.mark.parametrize("layer", range(BLOCKS))
def test_own_states_reproduce_native_logits(tiny, layer):
    with capture(tiny.model, layer) as store:
        native = forward(tiny, IDS)
    with patch(tiny.model, layer, store["states"], after_position_0(store["states"])):
        again = forward(tiny, IDS)
    assert (again - native).abs().max() <= 1e-3
    assert hooks_left(tiny.model) == 0


def test_patch_writes_the_named_block_and_no_other(tiny):
    """After the last block only the final norm and the output head remain, and they act on
    each position alone. So another document's states, written into the last block, must
    give that document's logits. One block earlier, they must not."""
    last = BLOCKS - 1
    with capture(tiny.model, last) as store:
        other = forward(tiny, OTHER)
    native = forward(tiny, IDS)
    mask = after_position_0(store["states"])

    with patch(tiny.model, last, store["states"], mask):
        patched = forward(tiny, IDS)
    assert torch.allclose(patched[0, 1:], other[0, 1:], atol=1e-5)
    assert torch.allclose(patched[0, 0], native[0, 0], atol=1e-5)  # position 0 keeps its own state

    with patch(tiny.model, last - 1, store["states"], mask):
        earlier = forward(tiny, IDS)
    assert not torch.allclose(earlier[0, 1:], other[0, 1:], atol=1e-3)


def test_one_batch_row_per_condition(tiny):
    layer = 2
    with capture(tiny.model, layer) as store:
        native = forward(tiny, IDS)
    own = store["states"]
    states = torch.cat([torch.zeros_like(own), own, torch.zeros_like(own)])
    mask = torch.cat([torch.zeros_like(after_position_0(own)), after_position_0(own), after_position_0(own)])
    with patch(tiny.model, layer, states, mask):
        rows = forward(tiny, [IDS, IDS, IDS])
    assert torch.allclose(rows[0], native[0], atol=1e-5)       # nothing written: the ceiling
    assert torch.allclose(rows[1], native[0], atol=1e-5)       # own states written back
    assert (rows[2, 1:] - native[0, 1:]).abs().max() > 1e-2    # zeros written: the model changes
    assert torch.allclose(rows[2, 0], native[0, 0], atol=1e-5)  # position 0 is causal and unpatched


def test_forward_turns_the_cache_off(tiny):
    seen = {}
    handle = tiny.model.register_forward_pre_hook(lambda module, args, kwargs: seen.update(kwargs), with_kwargs=True)
    try:
        forward(tiny, IDS)
    finally:
        handle.remove()
    assert seen["use_cache"] is False


def test_next_token_losses(tiny):
    logits = forward(tiny, IDS)[0]
    losses = next_token_losses(logits, IDS)
    assert losses.shape == (len(IDS) - 1,)
    expected = torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(IDS[1:]), reduction="none")
    assert torch.allclose(losses, expected, atol=1e-6)


# --------------------------------------------------------------------------- start rules


class Words:
    """A toy tokenizer: a newline is one token and so is every word."""

    def __init__(self, bos_token_id=None):
        self.bos_token_id = bos_token_id

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        import re

        spans = [(m.start(), m.end()) for m in re.finditer(r"\n|[^\s]+", text)]
        return {"input_ids": [10 + i for i in range(len(spans))], "offset_mapping": spans}


def test_newline_rule_puts_the_prefix_at_position_0():
    ids, spans = encode(Words(), "red green blue", "newline")
    assert len(ids) == 4
    assert spans == [(0, 0), (0, 3), (4, 9), (10, 14)]  # spans index the document, not the prefixed string
    assert has_start_position(Words(), "newline")


def test_tokenizer_rule_uses_the_start_token_when_there_is_one():
    ids, spans = encode(Words(bos_token_id=1), "red green blue", "tokenizer")
    assert ids[0] == 1 and spans == [(0, 0), (0, 3), (4, 9), (10, 14)]
    assert has_start_position(Words(bos_token_id=1), "tokenizer")

    ids, spans = encode(Words(), "red green blue", "tokenizer")
    assert spans == [(0, 3), (4, 9), (10, 14)]  # no start token: position 0 is the first word
    assert not has_start_position(Words(), "tokenizer")


def test_encode_guards_the_token_limit():
    ids, spans = encode(Words(), "red green blue", "newline", max_tokens=3)
    assert len(ids) == len(spans) == 3
    with pytest.raises(ValueError):
        encode(Words(), "red", "bos")


# --------------------------------------------------------------------------- M2 acceptance, on the real models


@pytest.fixture(scope="module")
def probed():
    cfg = load_config(REPO_CONFIG)
    path = cfg.run_dir / "manifest.json"
    stages = json.loads(path.read_text()).get("stages", {}) if path.is_file() else {}
    if "probe" not in stages:
        pytest.skip("run `lir probe` first")
    return stages["probe"]


def test_accept_self_patching_reproduces_native_logits(probed):
    for role in ("A", "B"):
        assert probed["patch_identity"][role]["self_patch_max_abs_diff"] <= 1e-3
        assert probed["patch_identity"][role]["control_min_abs_diff"] > 1e-3


def test_accept_paired_share_on_web(probed):
    for direction in ("A2B", "B2A"):
        assert probed["pairing"][direction]["paired_share"] > 0.95


def test_accept_health_check_ran_and_nothing_failed(probed):
    assert set(probed["start_rule"]) == {"A", "B"}
    assert all(value > 0 for value in probed["participation_ratio"].values())
    assert 0 <= probed["cka_web"] <= 1
    assert probed["failures"] == []
