"""The extract stage (M3): states to disk for positions 1 onward, with an index.

The first tests run the stage on a tiny random model. The last ones check the
files ``lir extract`` wrote for the real models; they skip until it has run.
"""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import REPO_CONFIG, Words, make_lm
from lir import extract, sweep
from lir.config import load_config
from lir.manifest import frozen_settings, read_manifest
from lir.models import capture, encode, forward, load_tokenizer

QUIET = lambda line: None  # noqa: E731


def test_capture_layers_reads_several_blocks_in_one_pass(toy_run):
    _, model = toy_run
    lm = make_lm(model)
    ids = [3, 17, 42, 8, 99]
    together = extract.capture_layers(lm, [1, 3, 1], ids)
    assert list(together) == [1, 3]
    for layer, states in together.items():
        with capture(model, layer) as store:
            forward(lm, ids)
        assert states.shape == (5, 32) and states.dtype == np.float32
        assert np.array_equal(states, store["states"][0].numpy())


def test_extract_writes_states_for_positions_1_onward(toy_run):
    cfg, model = toy_run
    record = extract.run(cfg, "A", echo=QUIET)
    corpus = pd.read_parquet(cfg.run_dir / "corpus.parquet")
    index = extract.load_index(cfg, "A")
    assert list(index.columns) == ["class", "split", "row", "doc_id", "pos", "token_id", "char_start", "char_end"]
    assert sorted(p.name for p in extract.states_dir(cfg, "A").iterdir()) == [
        "index.parquet", "web_eval.npy", "web_fit.npy", "web_validation.npy",
    ]
    assert record["layer"] == 2 and record["frozen"]["from"] == "default"       # half depth of 4 blocks, no sweep yet
    assert record["storage_dtype"] == "float16" and record["warnings"] == []

    lm = make_lm(model)
    for split in ("fit", "eval", "validation"):
        docs = corpus[corpus["split"] == split]
        states = extract.load_states(cfg, "A", "web", split)
        rows = index[index["split"] == split]
        tokens = [encode(Words(), text, "newline") for text in docs["text"]]
        assert states.shape == (sum(len(ids) - 1 for ids, _ in tokens), 32) and states.dtype == np.float16
        assert len(rows) == len(states) and rows["row"].tolist() == list(range(len(states)))
        assert record["files"][f"web_{split}.npy"]["states"] == len(states)
        assert record["files"][f"web_{split}.npy"]["tokens"] == sum(len(ids) for ids, _ in tokens)
        at = 0
        for doc_id, (ids, spans) in zip(docs["doc_id"], tokens):
            part = rows.iloc[at:at + len(ids) - 1]
            assert set(part["doc_id"]) == {doc_id}
            assert part["pos"].tolist() == list(range(1, len(ids)))                 # no position-0 row
            assert part["token_id"].tolist() == ids[1:]
            assert list(zip(part["char_start"], part["char_end"])) == spans[1:]
            expected = extract.capture_layers(lm, [2], ids)[2][1:]
            assert np.array_equal(states[at:at + len(ids) - 1], expected.astype(np.float16))
            at += len(ids) - 1
    assert read_manifest(cfg)["models"]["A"]["layer"] == 2


def test_extract_uses_the_swept_layer(toy_run):
    cfg, _ = toy_run
    chosen = sweep.run(cfg, echo=QUIET)["chosen"]
    for role in ("A", "B"):
        record = extract.run(cfg, role, echo=QUIET)
        assert record["layer"] == chosen["layers"][role]
        assert record["frozen"] == {"layers": chosen["layers"], "standardize": chosen["standardize"], "from": "sweep"}
    manifest = read_manifest(cfg)
    assert {"sweep", "extract_A", "extract_B"} <= set(manifest["stages"])


def test_extract_refuses_a_stale_sweep(toy_run):
    cfg, _ = toy_run
    sweep.run(cfg, echo=QUIET)
    raw = yaml.safe_load(cfg.path.read_text())
    raw["layers"]["sweep"] = [0.5]
    cfg.path.write_text(yaml.safe_dump(raw))
    with pytest.raises(extract.ExtractError, match="Rerun `lir sweep`"):
        extract.run(load_config(cfg.path), "A", echo=QUIET)


def test_states_that_overflow_float16_are_stored_as_float32(toy_run, monkeypatch):
    cfg, _ = toy_run
    real = extract.capture_layers

    def big(lm, layers, ids):
        out = real(lm, layers, ids)
        for states in out.values():
            states[2, 0] = 1e5          # finite in float32, infinite in float16
        return out

    monkeypatch.setattr(extract, "capture_layers", big)
    lines = []
    record = extract.run(cfg, "A", echo=lines.append)
    assert record["storage_dtype"] == "float32"
    assert any("float32" in line for line in lines)
    for split in ("fit", "eval", "validation"):
        states = extract.load_states(cfg, "A", "web", split)
        assert states.dtype == np.float32 and np.isfinite(states).all()


def test_non_finite_states_stop_the_stage(toy_run, monkeypatch):
    cfg, _ = toy_run
    real = extract.capture_layers

    def broken(lm, layers, ids):
        out = real(lm, layers, ids)
        for states in out.values():
            states[1, 3] = np.nan
        return out

    monkeypatch.setattr(extract, "capture_layers", broken)
    with pytest.raises(extract.ExtractError, match="non-finite"):
        extract.run(cfg, "A", echo=QUIET)
    assert "extract_A" not in read_manifest(cfg).get("stages", {})


def test_an_outsized_state_draws_a_warning(toy_run, monkeypatch):
    cfg, _ = toy_run
    real = extract.capture_layers
    calls = []

    def spiked(lm, layers, ids):
        out = real(lm, layers, ids)
        calls.append(1)
        if len(calls) == 1:
            for states in out.values():
                states[3] *= 200          # one state with a start-position norm
        return out

    monkeypatch.setattr(extract, "capture_layers", spiked)
    record = extract.run(cfg, "A", echo=QUIET)
    assert record["files"]["web_fit.npy"]["outsized_states"] == 1
    assert len(record["warnings"]) == 1 and "outsized" in record["warnings"][0]


# --------------------------------------------------------------------------- M3 acceptance, on the real models


@pytest.fixture(scope="module", params=["A", "B"])
def extracted(request):
    role = request.param
    cfg = load_config(REPO_CONFIG)
    path = cfg.run_dir / "manifest.json"
    manifest = json.loads(path.read_text()) if path.is_file() else {}
    if f"extract_{role}" not in manifest.get("stages", {}):
        pytest.skip(f"run `lir extract --model {role}` first")
    return cfg, role, manifest, manifest["stages"][f"extract_{role}"], extract.load_index(cfg, role)


def test_accept_shapes_match_the_token_counts(extracted):
    cfg, role, manifest, record, index = extracted
    model = manifest["models"][role]
    try:
        tokenizer = load_tokenizer(model["hf"], model["commit"])
    except Exception as err:  # the tokenizer is not in the local cache and there is no network
        pytest.skip(f"cannot load the tokenizer of model {role}: {err}")
    corpus = pd.read_parquet(cfg.run_dir / "corpus.parquet")
    counts = index.groupby("doc_id", sort=False).size()
    assert set(counts.index) == set(corpus["doc_id"])                      # every document, no other
    total = 0
    for (cls, split), docs in corpus.groupby(["class", "split"], sort=False):
        expected = 0
        for doc_id, text in zip(docs["doc_id"], docs["text"]):
            ids, _ = encode(tokenizer, text, record["start_rule"], cfg["corpus"]["max_tokens"])
            assert counts[doc_id] == len(ids) - 1, doc_id                  # one state per token after position 0
            expected += len(ids) - 1
        states = extract.load_states(cfg, role, cls, split)
        assert states.shape == (expected, model["width"]), (cls, split)
        assert states.dtype == np.dtype(record["storage_dtype"])
        assert int(((index["class"] == cls) & (index["split"] == split)).sum()) == expected
        total += expected
    assert len(index) == total == record["states"]
    assert len(list(extract.states_dir(cfg, role).glob("*.npy"))) == corpus.groupby(["class", "split"]).ngroups


def test_accept_index_rows_line_up_with_the_tokens(extracted):
    cfg, role, manifest, record, index = extracted
    model = manifest["models"][role]
    try:
        tokenizer = load_tokenizer(model["hf"], model["commit"])
    except Exception as err:
        pytest.skip(f"cannot load the tokenizer of model {role}: {err}")
    corpus = pd.read_parquet(cfg.run_dir / "corpus.parquet").set_index("doc_id")
    groups = {doc_id: part for doc_id, part in index.groupby("doc_id", sort=False)}
    for doc_id in list(groups)[::25]:                                      # every 25th document, from every class
        ids, spans = encode(tokenizer, corpus.loc[doc_id, "text"], record["start_rule"], cfg["corpus"]["max_tokens"])
        part = groups[doc_id]
        assert part["token_id"].tolist() == ids[1:]
        assert list(zip(part["char_start"], part["char_end"])) == spans[1:]


def test_accept_no_nan_or_infinity(extracted):
    cfg, role, _, record, index = extracted
    assert record["nonfinite_values"] == 0
    for name in record["files"]:
        states = np.load(extract.states_dir(cfg, role) / name, mmap_mode="r")
        for start in range(0, len(states), 20000):
            assert np.isfinite(states[start:start + 20000]).all(), name


def test_accept_no_position_0_rows(extracted):
    cfg, role, _, record, index = extracted
    assert index["pos"].min() == 1
    first = index.groupby("doc_id", sort=False)["pos"].agg(["min", "max", "size"])
    assert (first["min"] == 1).all() and (first["max"] == first["size"]).all()       # positions 1..n with no gap
    for (cls, split), part in index.groupby(["class", "split"], sort=False):
        assert part["row"].tolist() == list(range(len(part)))


def test_accept_layer_pair_and_standardize_are_in_the_manifest(extracted):
    cfg, role, manifest, record, _ = extracted
    frozen = frozen_settings(cfg)
    assert not frozen["stale"]
    assert record["layer"] == frozen["layers"][role] == manifest["models"][role]["layer"]
    assert record["frozen"]["layers"] == frozen["layers"]
    assert record["frozen"]["standardize"] == frozen["standardize"] and frozen["standardize"] in ("none", "diag")
    assert record["start_rule"] == manifest["models"][role]["start_rule"]
