"""Shared test helpers: a toy tokenizer, tiny random models and a small run directory.

Nothing here downloads anything. The tiny models stand in for the real ones so
that a whole stage can run on CPU in a second or two.
"""

import re
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from lir.config import load_config
from lir.corpus import SCHEMA
from lir.models import LM

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
VOCAB = 120
WORDS = [f"w{i}" for i in range(60)]


class Words:
    """A toy tokenizer: a newline is one token and so is every word. No start token unless one is given."""

    def __init__(self, bos_token_id=None):
        self.bos_token_id = bos_token_id

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        spans = [(m.start(), m.end()) for m in re.finditer(r"\n|[^\s]+", text)]
        ids = [1 if text[a:b] == "\n" else 2 + sum(map(ord, text[a:b])) % (VOCAB - 2) for a, b in spans]
        return {"input_ids": ids, "offset_mapping": spans}

    def decode(self, ids, **options):
        """Several words share an id, so an id's text is its number."""
        return "".join(f"<{int(i)}>" for i in ids)


def tiny_model(blocks=4, width=32, seed=0):
    import torch
    from transformers import AutoModelForCausalLM, Qwen2Config

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=VOCAB, hidden_size=width, intermediate_size=2 * width, num_hidden_layers=blocks,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )
    return AutoModelForCausalLM.from_config(config).eval().requires_grad_(False)


def make_lm(model, role="T"):
    """A fresh handle on a tiny model. ``unload`` empties the handle, never the model."""
    return LM(role, f"tiny-{role}", f"commit-{role}", model, Words(), "cpu", "float32",
              model.config.num_hidden_layers, model.config.hidden_size)


def write_corpus(path: Path, groups: dict[tuple[str, str], int], seed: int = 0) -> None:
    """A corpus of random words: ``groups`` maps (class, split) to a number of documents."""
    rng = np.random.default_rng(seed)
    rows = []
    for (cls, split), count in groups.items():
        for i in range(count):
            words = rng.choice(WORDS, size=int(rng.integers(20, 40)))
            rows.append({
                "class": cls, "split": split, "doc_id": f"{cls}-{split}-{i:03d}", "source": "generated for a test",
                "source_row": i, "licence": "none", "text": " ".join(words),
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)


def _toy_run(tmp_path, monkeypatch, groups):
    path = Path(shutil.copy(REPO_CONFIG, tmp_path / "config.yaml"))
    raw = yaml.safe_load(path.read_text())
    raw["start_rule"] = "newline"
    raw["layers"] = {"relative_depth": 0.5, "sweep": [0.25, 0.5]}
    raw["map"]["n_fit_positions"] = 150
    path.write_text(yaml.safe_dump(raw))
    cfg = load_config(path)
    write_corpus(cfg.run_dir / "corpus.parquet", groups)
    model = tiny_model()

    def load(entry, role, device=None):
        return make_lm(model, role)

    import lir.evaluate
    import lir.extract
    import lir.sweep

    for stage in (lir.sweep, lir.extract, lir.evaluate):
        monkeypatch.setattr(stage, "load_lm", load)
    return cfg, model


@pytest.fixture
def toy_run(tmp_path, monkeypatch):
    """A config and a small web corpus in a temporary directory, with both roles served by one tiny model.

    The same model plays A and B, so a state translated between equal layers
    must come back as itself. Returns (cfg, model).
    """
    return _toy_run(tmp_path, monkeypatch, {("web", "fit"): 8, ("web", "eval"): 3, ("web", "validation"): 3})


@pytest.fixture
def toy_run_two_classes(tmp_path, monkeypatch):
    """``toy_run`` with a second class, for the maps that pool classes or are fit on one."""
    groups = {("web", "fit"): 10, ("web", "eval"): 3, ("web", "validation"): 4, ("code", "fit"): 6, ("code", "eval"): 2}
    return _toy_run(tmp_path, monkeypatch, groups)
