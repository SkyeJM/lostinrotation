"""The layer sweep (M3): scoring by patched loss, choosing from the table, freezing the choice.

The first tests use synthetic tables and a tiny random model. The last ones
read what ``lir sweep`` wrote for the real models; they skip until it has run.
"""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import REPO_CONFIG, make_lm
from lir import sweep
from lir.config import load_config
from lir.evaluate import recovery, score_rows, scored_positions
from lir.manifest import frozen_settings, read_manifest, update_manifest
from lir.models import capture, forward, next_token_losses

IDS = [3, 17, 42, 8, 99, 5, 61, 23]


# --------------------------------------------------------------------------- scoring


def test_scored_positions_need_a_next_token():
    assert scored_positions(np.array([1, 2, 5, 7]), 8).tolist() == [1, 2, 5]


def test_score_rows_native_row_is_the_models_own_loss(toy_run):
    _, model = toy_run
    lm = make_lm(model)
    pos = np.array([1, 2, 4, 5, 7])
    with capture(model, 2) as store:
        logits = forward(lm, IDS)
    own = store["states"][0].numpy()
    losses = score_rows(lm, 2, IDS, [None, own[pos], np.zeros_like(own[pos])], pos)
    assert losses.shape == (3, 4)                                     # position 7 has no next token
    expected = next_token_losses(logits[0], IDS).numpy()[[1, 2, 4, 5]]
    assert np.allclose(losses[0], expected, atol=1e-5)                # nothing written
    assert np.allclose(losses[1], expected, atol=1e-5)                # own states written back
    assert np.abs(losses[2] - expected).max() > 1e-3                  # zeros written
    with pytest.raises(ValueError):
        score_rows(lm, 2, IDS, [own[:2]], pos)


def test_recovery():
    assert recovery(10.0, 2.0, 2.0) == 1.0 and recovery(10.0, 10.0, 2.0) == 0.0
    assert recovery(10.0, 4.0, 2.0) == 0.75


# --------------------------------------------------------------------------- choosing


def synthetic_table(global_losses, native=2.0, mean=10.0, tokonly=6.0, docs=4):
    """A sweep table with given class-mean ``global`` losses, keyed by (direction, block A, block B, setting)."""
    rng = np.random.default_rng(0)
    rows = []
    wobble = rng.normal(0, 0.05, docs)
    wobble -= wobble.mean()
    for direction, (src, rcv) in sweep.DIRECTIONS.items():
        receiver_layers = sorted({key[1 + "AB".index(rcv)] for key in global_losses if key[0] == direction})
        for layer_rcv in receiver_layers:
            for d in range(docs):
                base = {"direction": direction, "doc_id": f"doc-{d}", "layer_rcv": layer_rcv, "tokens": 10}
                for name, loss in (("native", native), ("mean", mean), ("tokonly", tokonly)):
                    rows.append({**base, "condition": name, "layer_src": -1, "standardize": "", "loss": loss + wobble[d],
                                 "cos": np.nan, "norm_ratio": np.nan})
                for (dir_, l_a, l_b, setting), loss in global_losses.items():
                    layers = {"A": l_a, "B": l_b}
                    if dir_ == direction and layers[rcv] == layer_rcv:
                        rows.append({**base, "condition": "global", "layer_src": layers[src], "standardize": setting,
                                     "loss": loss + wobble[d], "cos": 0.5, "norm_ratio": 1.0})
    return pd.DataFrame(rows)


DEPTHS = {"A": {1: 0.25, 2: 0.5}, "B": {3: 0.25, 6: 0.5}}
DEFAULT = {"A": 2, "B": 6}


def losses_with(best, best_loss=3.0, rest=4.0):
    return {
        (direction, l_a, l_b, setting): best_loss if (l_a, l_b, setting) == best else rest
        for direction in sweep.DIRECTIONS for l_a in DEPTHS["A"] for l_b in DEPTHS["B"] for setting in ("none", "diag")
    }


def test_the_highest_mean_recovery_wins():
    table = synthetic_table(losses_with((1, 6, "diag")))
    candidates = sweep.summarize(table, DEPTHS, DEFAULT)
    assert len(candidates) == 8 and candidates[0]["is_default"]
    chosen = sweep.choose(candidates)
    assert chosen["layers"] == {"A": 1, "B": 6} and chosen["standardize"] == "diag"
    assert chosen["depths"] == {"A": 0.25, "B": 0.5}
    assert abs(chosen["score"] - 0.875) < 1e-9                                   # (10 - 3) / (10 - 2) in both directions
    assert abs(chosen["directions"]["A2B"]["context_recovery"] - 0.75) < 1e-9    # (6 - 3) / (6 - 2)
    assert abs(chosen["mean_excess"] - 1.0) < 1e-9
    assert abs(sweep.score(table, chosen["layers"], "diag") - chosen["score"]) < 1e-12


def test_the_score_averages_the_directions():
    losses = losses_with(None)
    losses["A2B", 1, 3, "none"], losses["B2A", 1, 3, "none"] = 2.0, 6.0     # perfect one way, poor the other
    losses["A2B", 2, 3, "none"], losses["B2A", 2, 3, "none"] = 3.5, 3.5     # decent both ways
    chosen = sweep.choose(sweep.summarize(synthetic_table(losses), DEPTHS, DEFAULT))
    assert chosen["layers"] == {"A": 2, "B": 3}


def test_the_default_wins_an_exact_tie():
    candidates = sweep.summarize(synthetic_table(losses_with(None)), DEPTHS, DEFAULT)
    assert len({round(c["score"], 12) for c in candidates}) == 1
    chosen = sweep.choose(candidates)
    assert chosen["is_default"] and chosen["layers"] == DEFAULT and chosen["standardize"] == "none"


def test_margins_compare_the_choice_with_the_runner_up_and_the_default():
    losses = losses_with((1, 3, "none"))
    losses["A2B", 1, 6, "none"] = losses["B2A", 1, 6, "none"] = 3.5
    table = synthetic_table(losses)
    candidates = sweep.summarize(table, DEPTHS, DEFAULT)
    chosen = sweep.choose(candidates)
    margins = sweep.margins(table, candidates, chosen, seed=0)
    assert margins["runner_up"]["layers"] == {"A": 1, "B": 6}
    assert abs(margins["runner_up"]["gap"] - 0.0625) < 1e-9 and abs(margins["default"]["gap"] - 0.125) < 1e-9
    low, high = margins["default"]["interval_95"]
    assert low <= margins["default"]["gap"] <= high
    assert margins == sweep.margins(table, candidates, chosen, seed=0)           # seeded


def test_candidate_layers_and_settings():
    assert sweep.candidate_layers(28, [0.25, 0.33, 0.5]) == {7: 0.25, 9: 0.33, 14: 0.5}
    assert sweep.candidate_layers(40, [0.25, 0.33, 0.5]) == {10: 0.25, 13: 0.33, 20: 0.5}
    assert sweep.candidate_layers(4, [0.25, 0.3, 0.5]) == {1: 0.25, 2: 0.5}       # two depths, one block
    cfg = load_config(REPO_CONFIG)
    assert sweep.standardize_candidates(cfg) == ["none", "diag"]


# --------------------------------------------------------------------------- the stage, on a tiny model


def test_sweep_end_to_end_on_one_model_in_both_roles(toy_run):
    cfg, _ = toy_run
    lines = []
    record = sweep.run(cfg, echo=lines.append)

    table = pd.read_parquet(cfg.run_dir / "results" / "sweep.parquet")
    # 2 directions x 3 validation documents x 2 receiver layers x (3 baselines + 2 source layers x 2 settings)
    assert len(table) == 2 * 3 * 2 * 7
    assert set(table["doc_id"]) == {f"web-validation-{i:03d}" for i in range(3)}     # no fit or eval document is scored
    assert np.isfinite(table["loss"]).all()

    # The same model is source and receiver. Between equal layers the map is the identity, so the
    # translated states are the receiver's own and the loss is the native loss.
    maps = table[table["condition"] == "global"]
    native = table[table["condition"] == "native"].set_index(["direction", "doc_id", "layer_rcv"])["loss"]
    own = native.loc[list(zip(maps["direction"], maps["doc_id"], maps["layer_rcv"]))].to_numpy()
    same = (maps["layer_src"] == maps["layer_rcv"]).to_numpy()
    assert np.abs(maps["loss"].to_numpy() - own)[same].max() < 1e-4
    assert np.abs(maps["loss"].to_numpy() - own)[~same].max() > 1e-4
    assert np.abs(maps["cos"].to_numpy()[same] - 1).max() < 1e-4
    assert np.abs(maps["norm_ratio"].to_numpy()[same] - 1).max() < 1e-4

    # The record is the table's summary, and the manifest freezes the choice.
    candidates = sweep.summarize(table, {"A": {1: 0.25, 2: 0.5}, "B": {1: 0.25, 2: 0.5}}, {"A": 2, "B": 2})
    assert sweep.choose(candidates)["layers"] == record["chosen"]["layers"]
    assert record["chosen"]["score"] == max(c["score"] for c in record["candidates"])
    assert record["directions"]["A2B"]["fit_positions"] == 150
    frozen = frozen_settings(cfg)
    assert frozen["from"] == "sweep" and not frozen["stale"]
    assert frozen["layers"] == record["chosen"]["layers"] and frozen["standardize"] == record["chosen"]["standardize"]
    assert any("frozen" in line for line in lines)


def test_sweep_respects_a_configured_standardize(toy_run):
    cfg, _ = toy_run
    raw = yaml.safe_load(cfg.path.read_text())
    raw["map"]["standardize"] = "diag"
    cfg.path.write_text(yaml.safe_dump(raw))
    record = sweep.run(load_config(cfg.path), echo=lambda line: None)
    assert {c["standardize"] for c in record["candidates"]} == {"diag"} and record["chosen"]["standardize"] == "diag"


def test_sweep_refuses_once_eval_documents_are_scored(toy_run):
    cfg, _ = toy_run
    update_manifest(cfg, "evaluate_A2B")
    with pytest.raises(sweep.SweepError, match="frozen"):
        sweep.run(cfg, echo=lambda line: None)
    assert "sweep" not in read_manifest(cfg)["stages"]


def test_sweep_needs_a_corpus(toy_run):
    cfg, _ = toy_run
    (cfg.run_dir / "corpus.parquet").unlink()
    with pytest.raises(sweep.SweepError, match="lir corpus"):
        sweep.run(cfg, echo=lambda line: None)


# --------------------------------------------------------------------------- frozen settings


def test_without_a_sweep_the_layers_stay_at_the_configured_depth(toy_run):
    cfg, _ = toy_run
    assert frozen_settings(cfg)["layers"] == {"A": None, "B": None}               # nothing known about the models yet
    frozen = frozen_settings(cfg, blocks={"A": 28, "B": 40})
    assert frozen == {"layers": {"A": 14, "B": 20}, "standardize": "none", "from": "default", "stale": False}
    update_manifest(cfg, "probe", models={"A": {"blocks": 28}, "B": {"blocks": 40}})
    assert frozen_settings(cfg)["layers"] == {"A": 14, "B": 20}


def test_a_sweep_made_with_other_settings_is_stale(toy_run):
    cfg, _ = toy_run
    sweep.run(cfg, echo=lambda line: None)
    assert not frozen_settings(cfg)["stale"]
    raw = yaml.safe_load(cfg.path.read_text())
    raw["analysis"]["bootstrap_resamples"] = 10          # nothing the sweep depends on
    cfg.path.write_text(yaml.safe_dump(raw))
    assert not frozen_settings(load_config(cfg.path))["stale"]
    raw["layers"]["sweep"] = [0.5]
    cfg.path.write_text(yaml.safe_dump(raw))
    assert frozen_settings(load_config(cfg.path))["stale"]


def test_the_earlier_spelling_of_the_punct_setting_is_the_same_setting(toy_run):
    """A sweep recorded while the punct section named a file is current for the same ten characters only (D37)."""
    from lir.config import config_hash
    from lir.manifest import EARLIER_PUNCT_CHARACTERS, accepted_settings_hashes, manifest_path, sweep_settings

    cfg, _ = toy_run
    sweep.run(cfg, echo=lambda line: None)
    raw = yaml.safe_load(cfg.path.read_text())
    assert raw["punct"]["characters"] == EARLIER_PUNCT_CHARACTERS
    # The record as a sweep under the earlier spelling wrote it: the same settings, the section spelled the old way.
    earlier = {"alphabet_file": "data/alphabet.txt", "phrases_per_doc": raw["punct"]["phrases_per_doc"]}
    earlier_hash = config_hash({**sweep_settings(cfg), "punct": earlier})
    manifest = read_manifest(cfg)
    assert manifest["stages"]["sweep"]["settings_hash"] != earlier_hash
    manifest["stages"]["sweep"]["settings_hash"] = earlier_hash
    manifest_path(cfg).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    assert accepted_settings_hashes(cfg) == {earlier_hash, sweep.sweep_settings_hash(cfg)}
    assert not frozen_settings(cfg)["stale"]
    # Other characters are other settings: the earlier spelling never stood for them.
    raw["punct"]["characters"] = ".,!?~-:;*+"
    cfg.path.write_text(yaml.safe_dump(raw))
    changed = load_config(cfg.path)
    assert accepted_settings_hashes(changed) == {sweep.sweep_settings_hash(changed)}
    assert frozen_settings(changed)["stale"]
    # And with the ten characters back, any other setting the sweep depends on still makes the record stale.
    raw["punct"]["characters"] = EARLIER_PUNCT_CHARACTERS
    raw["punct"]["phrases_per_doc"] = [2, 3]
    cfg.path.write_text(yaml.safe_dump(raw))
    assert frozen_settings(load_config(cfg.path))["stale"]


# --------------------------------------------------------------------------- M3 acceptance, on the real models


@pytest.fixture(scope="module")
def swept():
    cfg = load_config(REPO_CONFIG)
    path = cfg.run_dir / "manifest.json"
    stages = json.loads(path.read_text()).get("stages", {}) if path.is_file() else {}
    if "sweep" not in stages or not (cfg.run_dir / "results" / "sweep.parquet").is_file():
        pytest.skip("run `lir sweep` first")
    return cfg, stages["sweep"], json.loads(path.read_text())


def test_accept_the_choice_is_in_the_manifest(swept):
    cfg, record, manifest = swept
    chosen = record["chosen"]
    assert chosen["standardize"] in ("none", "diag")
    for role in ("A", "B"):
        assert chosen["layers"][role] in sweep.candidate_layers(manifest["models"][role]["blocks"], cfg["layers"]["sweep"])
    frozen = frozen_settings(cfg)
    assert frozen["from"] == "sweep" and not frozen["stale"]
    assert frozen["layers"] == chosen["layers"] and frozen["standardize"] == chosen["standardize"]


def test_accept_the_choice_follows_from_the_table(swept):
    cfg, record, manifest = swept
    table = pd.read_parquet(cfg.run_dir / "results" / "sweep.parquet")
    depths = {role: sweep.candidate_layers(manifest["models"][role]["blocks"], cfg["layers"]["sweep"]) for role in ("A", "B")}
    default = {role: int(manifest["models"][role]["blocks"] * cfg["layers"]["relative_depth"]) for role in ("A", "B")}
    candidates = sweep.summarize(table, depths, default)
    chosen = sweep.choose(candidates)
    assert chosen["layers"] == record["chosen"]["layers"] and chosen["standardize"] == record["chosen"]["standardize"]
    assert abs(chosen["score"] - record["chosen"]["score"]) < 1e-9
    # One candidate per pair of swept depths and standardize setting: 18 under the spec's three depths.
    assert len(candidates) == len(record["candidates"]) == len(depths["A"]) * len(depths["B"]) * len(sweep.standardize_candidates(cfg))


def test_accept_the_sweep_read_only_web_validation_documents(swept):
    cfg, record, _ = swept
    table = pd.read_parquet(cfg.run_dir / "results" / "sweep.parquet")
    corpus = pd.read_parquet(cfg.run_dir / "corpus.parquet", columns=["doc_id", "class", "split"])
    scored = corpus[corpus["doc_id"].isin(set(table["doc_id"]))]
    assert set(scored["class"]) == {"web"} and set(scored["split"]) == {"validation"}
    assert len(scored) == record["documents"]["validation"] == cfg["corpus"]["web_validation_docs"]
    # Recovery is only meaningful where the floor sits well above the ceiling.
    for direction in record["baseline_losses"].values():
        for cell in direction.values():
            assert cell["mean"] - cell["native"] > 0.5
