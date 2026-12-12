"""The evaluate stage (M5): patched passes, the token table, the isolated swap and the acceptance checks.

The first tests run the stage end to end on a tiny random model that plays both
roles, so every map is the identity and each number has a known value. The last
tests check the tables ``lir evaluate`` wrote for the real models; they skip
until both directions have run.
"""

import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import REPO_CONFIG, _toy_run, make_lm
from lir import evaluate, extract, maps
from lir.config import CONDITIONS, GALLERY_CLASSES, MAPS, load_config
from lir.evaluate import (
    CONTROL_LIMIT,
    DIRECTIONS,
    ISOLATED_MAPS,
    SELFMAP_TOLERANCE,
    TOP_K,
    EvaluateError,
    assess,
    ID_COLUMNS,
    fill_src_loss,
    isolated_positions,
    read_table,
    score_document,
    score_isolated,
    summarize,
    withhold_ids,
)
from lir.manifest import read_manifest
from lir.models import encode, forward, next_token_losses, patch

QUIET = lambda line: None  # noqa: E731
GROUPS = {("web", "fit"): 10, ("web", "eval"): 3, ("web", "validation"): 4, ("wiki_en", "fit"): 6, ("wiki_en", "eval"): 3}
TEXT_FREE = {"direction", "class", "doc_id", "token_class", "condition"}      # the only string columns a result may have


@pytest.fixture
def fitted(tmp_path, monkeypatch):
    """A toy run with states and maps on disk: web, and wiki_en as a gallery class."""
    cfg, model = _toy_run(tmp_path, monkeypatch, GROUPS)
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    maps.run(cfg, echo=QUIET)
    return cfg, model


@pytest.fixture
def scored(fitted):
    cfg, model = fitted
    records = {direction: evaluate.run(cfg, direction, echo=QUIET) for direction in DIRECTIONS}
    return cfg, model, records


def eval_docs(cfg):
    corpus = pd.read_parquet(cfg.run_dir / "corpus.parquet")
    return corpus[corpus["split"] == "eval"]


# --------------------------------------------------------------------------- the stage, on a tiny model


def test_the_token_table_has_one_row_per_evaluated_token(scored):
    cfg, model, records = scored
    tokens = read_table(cfg)
    docs = eval_docs(cfg)
    lm = make_lm(model)
    lengths = {doc_id: len(encode(lm.tokenizer, text, "newline", 256)[0]) for doc_id, text in zip(docs["doc_id"], docs["text"])}
    # One tokenizer on both sides: every position after 0 pairs, and all but the last have a next token.
    assert len(tokens) == 2 * sum(n - 2 for n in lengths.values())
    assert tokens["direction"].tolist() == ["A2B"] * (len(tokens) // 2) + ["B2A"] * (len(tokens) // 2)
    assert not tokens.duplicated(["direction", "doc_id", "pos"]).any()
    for direction in DIRECTIONS:
        part = tokens[tokens["direction"] == direction]
        assert part["doc_id"].drop_duplicates().tolist() == docs["doc_id"].tolist()             # corpus order
        assert records[direction]["tokens"] == len(part) and records[direction]["documents"] == len(docs)
    for doc_id, part in tokens[tokens["direction"] == "A2B"].groupby("doc_id"):
        assert part["pos"].tolist() == list(range(1, lengths[doc_id] - 1))
    assert (tokens["pos"] == tokens["pos_src"]).all() and tokens["exact"].all()
    assert (tokens["ctx_tokens"] == tokens["pos"]).all()

    # The columns the spec lists, in its order, and nothing that holds text.
    names = list(tokens.columns)
    assert names[:11] == ["direction", "class", "doc_id", "pos", "pos_src", "char_start", "char_end", "token_id",
                          "next_token_id", "exact", "ctx_tokens"]
    for metric in ("loss", "kl", "top1"):
        assert [n for n in names if n.startswith(f"{metric}_")] == [f"{metric}_{c}" for c in CONDITIONS]
    assert [n for n in names if n.startswith("cos_")] == [f"cos_{m}" for m in MAPS]
    assert names[-6:] == ["token_class", "freq_bin", "is_word_start", "n_chars", "src_comparable", "src_loss"]
    for name in ("tokens", "isolated", "gallery"):
        table = read_table(cfg, name)
        assert {c for c in table.columns if table[c].dtype == object or str(table[c].dtype).startswith("str")} <= TEXT_FREE
    assert not tokens.drop(columns=["src_loss", *ID_COLUMNS]).isna().any().any()
    # Ids decode back into text, so only the classes whose text may be shown keep them (DECISIONS.md, D34).
    shown = tokens["class"].isin(GALLERY_CLASSES)
    assert shown.any() and (~shown).any()
    assert tokens.loc[shown, list(ID_COLUMNS)].notna().all().all() and tokens.loc[~shown, list(ID_COLUMNS)].isna().all().all()
    assert all(str(tokens[name].dtype) == "Int32" for name in ID_COLUMNS)


def test_the_scores_match_the_model_run_by_hand(scored):
    cfg, model, _ = scored
    tokens = read_table(cfg, direction="A2B")
    docs = eval_docs(cfg)
    lm = make_lm(model)
    for doc_id, text, cls in zip(docs["doc_id"], docs["text"], docs["class"]):
        ids, spans = encode(lm.tokenizer, text, "newline", 256)
        losses = next_token_losses(forward(lm, ids)[0], ids).numpy()
        part = tokens[tokens["doc_id"] == doc_id]
        assert np.allclose(part["loss_native"], losses[part["pos"]], atol=1e-5)
        if cls in GALLERY_CLASSES:
            assert part["token_id"].tolist() == [ids[p] for p in part["pos"]]
            assert part["next_token_id"].tolist() == [ids[p + 1] for p in part["pos"]]
        else:
            assert part[list(ID_COLUMNS)].isna().all().all()                                    # a web document's ids are its text
        assert list(zip(part["char_start"], part["char_end"])) == [spans[p] for p in part["pos"]]
        assert (part["n_chars"] == part["char_end"] - part["char_start"]).all()
        assert part["is_word_start"].all() and set(part["token_class"]) == {"digit"}           # every toy word is "w<number>"
    assert (tokens["kl_native"] == 0).all() and tokens["top1_native"].all()
    assert (tokens[[f"kl_{c}" for c in CONDITIONS]] >= 0).all().all()
    assert tokens["freq_bin"].between(0, 5).all() and (tokens["freq_bin"] > 0).any()


def test_one_model_in_both_roles_translates_into_itself(scored):
    cfg, _, records = scored
    tokens = read_table(cfg)
    # The states on disk are float16, so the receiver's own states come back rounded, and so do the translations.
    for name in ("selfmap", "global", "pooled", "local"):
        assert np.abs(tokens[f"loss_{name}"] - tokens["loss_native"]).max() < 2e-2, name
        assert tokens[f"kl_{name}"].max() < 1e-3 and tokens[f"top1_{name}"].mean() > 0.95, name
    for name in ("global", "pooled", "local"):
        assert tokens[f"cos_{name}"].min() > 0.999
    assert tokens["cos_flex"].min() > 0.9
    for direction, record in records.items():
        for cls, cell in record["classes"].items():
            assert abs(cell["loss"]["selfmap"] - cell["loss"]["native"]) <= SELFMAP_TOLERANCE
            assert record["checks"]["selfmap"][cls] <= SELFMAP_TOLERANCE
    # The controls write other states, and the model notices.
    for name in ("mean", "randrot", "otherdoc"):
        assert np.abs(tokens[f"loss_{name}"] - tokens["loss_native"]).mean() > 10 * np.abs(tokens["loss_global"] - tokens["loss_native"]).mean()
        assert tokens[f"kl_{name}"].mean() > 100 * tokens["kl_global"].mean()
    web = tokens[tokens["class"] == "web"]
    assert np.array_equal(web["loss_local"], web["loss_global"])                    # for web, local is global


def test_src_loss_is_the_other_direction_native_loss(fitted):
    cfg, _ = fitted
    first = evaluate.run(cfg, "A2B", echo=QUIET)
    tokens = read_table(cfg)
    assert set(tokens["direction"]) == {"A2B"} and tokens["src_loss"].isna().all() and first["src_loss_filled"] == 0
    assert tokens["src_comparable"].all()                                           # one tokenizer: every next token matches
    second = evaluate.run(cfg, "B2A", echo=QUIET)
    tokens = read_table(cfg)
    assert second["other_direction_kept"] and second["src_loss_filled"] == len(tokens) // 2
    assert tokens["src_loss"].notna().all()
    a2b, b2a = (tokens[tokens["direction"] == d].reset_index(drop=True) for d in DIRECTIONS)
    assert np.array_equal(a2b["src_loss"], b2a["loss_native"]) and np.array_equal(b2a["src_loss"], a2b["loss_native"])
    # A rerun replaces its own direction's rows and keeps the other's.
    evaluate.run(cfg, "A2B", echo=QUIET)
    again = read_table(cfg)
    assert len(again) == len(tokens) and again["direction"].tolist() == tokens["direction"].tolist()
    pd.testing.assert_frame_equal(again[again["direction"] == "B2A"], tokens[tokens["direction"] == "B2A"])


def test_fill_src_loss_only_where_the_next_token_is_the_same():
    tokens = pd.DataFrame({
        "direction": ["A2B"] * 3 + ["B2A"] * 2, "doc_id": ["d"] * 5, "pos": [1, 2, 3, 1, 2], "pos_src": [1, 1, 2, 1, 3],
        "src_comparable": [True, False, True, True, True], "loss_native": np.float32([1.0, 2.0, 3.0, 10.0, 20.0]),
    })
    filled = fill_src_loss(tokens)["src_loss"]
    assert filled[0] == 10.0 and np.isnan(filled[1]) and filled[2] == 20.0       # the source's loss at pos_src
    assert filled[3] == 1.0 and filled[4] == 3.0
    alone = fill_src_loss(tokens[tokens["direction"] == "A2B"])
    assert alone["src_loss"].isna().all()                                         # the other direction has not run


def test_rows_scored_from_other_maps_are_dropped(scored):
    cfg, _, _ = scored
    path = cfg.run_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["stages"]["evaluate_B2A"]["inputs"]["fit"] = "2000-01-01T00:00:00+00:00"       # as if the maps were refit since
    path.write_text(json.dumps(manifest))
    lines = []
    record = evaluate.run(cfg, "A2B", echo=lines.append)
    assert not record["other_direction_kept"] and any("will be dropped" in line for line in lines)
    for name in ("tokens", "isolated", "gallery"):
        assert set(read_table(cfg, name)["direction"]) == {"A2B"}
    assert read_table(cfg)["src_loss"].isna().all()


def test_the_isolated_swap_table(scored):
    cfg, _, records = scored
    tokens, isolated = read_table(cfg), read_table(cfg, "isolated")
    wanted = cfg["evaluate"]["isolated_positions_per_doc"]
    assert list(isolated.columns) == ["direction", "class", "doc_id", "pos", "pos_src", "loss_native"] + [
        f"{metric}_{name}" for metric in ("loss", "kl", "top1") for name in ISOLATED_MAPS]
    per_doc = tokens.groupby(["direction", "doc_id"]).size()
    counts = isolated.groupby(["direction", "doc_id"]).size()
    assert (counts == per_doc.clip(upper=wanted)).all() and (per_doc > wanted).any() and len(counts) == len(per_doc)
    joined = isolated.merge(tokens, on=["direction", "doc_id", "pos"], suffixes=("", "_all"), validate="one_to_one")
    assert len(joined) == len(isolated)                                             # every swap is an evaluated token
    assert np.array_equal(joined["loss_native"], joined["loss_native_all"])
    for name in ISOLATED_MAPS:                                                      # an identity map: one swapped state changes nothing
        assert np.abs(isolated[f"loss_{name}"] - isolated["loss_native"]).max() < 2e-2
        assert isolated[f"kl_{name}"].max() < 1e-3
    assert records["A2B"]["isolated_rows"] == int((isolated["direction"] == "A2B").sum())
    # The draw is seeded and keyed by direction, class and document.
    assert np.array_equal(isolated_positions(40, 16, 0, (0, 1, 2)), isolated_positions(40, 16, 0, (0, 1, 2)))
    assert not np.array_equal(isolated_positions(40, 16, 0, (0, 1, 2)), isolated_positions(40, 16, 0, (0, 1, 3)))
    assert isolated_positions(9, 16, 0).tolist() == list(range(9))


def test_an_isolated_swap_matches_one_patched_pass_by_hand(fitted):
    import torch

    cfg, model = fitted
    lm = make_lm(model)
    text = eval_docs(cfg)["text"].iloc[0]
    ids, _ = encode(lm.tokenizer, text, "newline", 256)
    rng = np.random.default_rng(0)
    positions = np.array([1, 4, 5, 9, 12, len(ids) - 2])                            # six positions: two passes
    states = {"global": rng.standard_normal((len(positions), lm.width)).astype(np.float32),
              "local": rng.standard_normal((len(positions), lm.width)).astype(np.float32)}
    native = torch.log_softmax(forward(lm, ids)[0], dim=-1)
    got = score_isolated(lm, 2, ids, positions, states, native[torch.from_numpy(positions)])
    for name in states:
        for j, p in enumerate(positions):
            new = torch.zeros((1, len(ids), lm.width))
            mask = torch.zeros((1, len(ids)), dtype=torch.bool)
            new[0, p], mask[0, p] = torch.from_numpy(states[name][j]), True
            with patch(lm.model, 2, new, mask):
                log_probs = torch.log_softmax(forward(lm, ids)[0], dim=-1)
            assert got[name]["loss"][j] == pytest.approx(float(-log_probs[p, ids[p + 1]]), abs=1e-5)
            kl = float((native[p].exp() * (native[p] - log_probs[p])).sum())
            assert got[name]["kl"][j] == pytest.approx(kl, abs=1e-5) and kl > 1e-4
            assert got[name]["top1"][j] == bool(log_probs[p].argmax() == native[p].argmax())
            assert torch.allclose(log_probs[:p], native[:p], atol=1e-6)             # nothing before the swap moves


def test_score_document_by_hand(fitted):
    import torch

    cfg, model = fitted
    lm = make_lm(model)
    ids, _ = encode(lm.tokenizer, eval_docs(cfg)["text"].iloc[1], "newline", 256)
    pos = np.array([1, 2, 3, 5, 6, len(ids) - 1])                                   # position 4 is unpaired; the last has no next token
    rng = np.random.default_rng(1)
    rows = [rng.standard_normal((len(pos), lm.width)).astype(np.float32), None]
    got = score_document(lm, 2, ids, rows, pos, native=1, top_k=TOP_K)
    assert got["loss"].shape == (2, 5) and got["vocab"] == 120
    native = torch.log_softmax(forward(lm, ids)[0], dim=-1)
    new = torch.zeros((1, len(ids), lm.width))
    mask = torch.zeros((1, len(ids)), dtype=torch.bool)
    new[0, pos], mask[0, pos] = torch.from_numpy(rows[0]), True
    with patch(lm.model, 2, new, mask):
        patched = torch.log_softmax(forward(lm, ids)[0], dim=-1)
    for j, p in enumerate(pos[:-1]):
        assert got["loss"][0, j] == pytest.approx(float(-patched[p, ids[p + 1]]), abs=1e-5)
        assert got["loss"][1, j] == pytest.approx(float(-native[p, ids[p + 1]]), abs=1e-5)
        assert got["kl"][0, j] == pytest.approx(float((native[p].exp() * (native[p] - patched[p])).sum()), abs=1e-5)
        assert got["top1"][0, j] == bool(patched[p].argmax() == native[p].argmax())
        assert got["top_ids"][0, j].tolist() == patched[p].topk(TOP_K).indices.tolist()
        assert np.allclose(got["top_probs"][0, j], patched[p].topk(TOP_K).values.exp().numpy(), atol=1e-6)
    assert (got["kl"][1] == 0).all() and got["top1"][1].all()
    assert torch.allclose(got["native_log_probs"], native[torch.from_numpy(pos[:-1])], atol=1e-6)
    with pytest.raises(ValueError):
        score_document(lm, 2, ids, [rows[0][:3]], pos)


def test_gallery_predictions_cover_the_first_documents_of_gallery_classes(scored):
    cfg, _, records = scored
    tokens, gallery = read_table(cfg), read_table(cfg, "gallery")
    assert set(gallery["class"]) == {"wiki_en"} and "web" not in GALLERY_CLASSES
    wiki = tokens[tokens["class"] == "wiki_en"]
    assert len(gallery) == len(wiki) * len(CONDITIONS)
    assert set(gallery["condition"]) == set(CONDITIONS)
    probs = gallery[[f"p_{k}" for k in range(1, TOP_K + 1)]].to_numpy()
    assert (np.diff(probs, axis=1) <= 0).all() and (probs > 0).all() and (probs.sum(axis=1) <= 1 + 1e-5).all()
    # The top prediction of a patched row is the native one exactly where top1 says so.
    native = gallery[gallery["condition"] == "native"].set_index(["direction", "doc_id", "pos"])["id_1"]
    for condition in ("mean", "global", "otherdoc"):
        part = gallery[gallery["condition"] == condition].set_index(["direction", "doc_id", "pos"])["id_1"]
        agree = wiki.set_index(["direction", "doc_id", "pos"])[f"top1_{condition}"]
        assert ((part == native.reindex(part.index)) == agree.reindex(part.index)).all()
    assert records["A2B"]["gallery_rows"] == int((gallery["direction"] == "A2B").sum())


def test_gallery_takes_only_the_first_documents(fitted):
    cfg, _ = fitted
    raw = yaml.safe_load(cfg.path.read_text())
    raw["evaluate"].update(gallery_docs_per_class=2, isolated_positions_per_doc=0)
    cfg.path.write_text(yaml.safe_dump(raw))
    cfg = load_config(cfg.path)
    evaluate.run(cfg, "A2B", echo=QUIET)
    gallery = read_table(cfg, "gallery")
    docs = eval_docs(cfg)
    assert gallery["doc_id"].drop_duplicates().tolist() == docs[docs["class"] == "wiki_en"]["doc_id"].tolist()[:2]
    assert len(read_table(cfg, "isolated")) == 0                                    # the isolated swap can be turned off


def test_an_interrupted_run_resumes_by_class(fitted, monkeypatch):
    cfg, _ = fitted
    whole = evaluate.run(cfg, "A2B", echo=QUIET)
    expected = {name: read_table(cfg, name) for name in ("tokens", "isolated", "gallery")}
    for file in (cfg.run_dir / "results").glob("*.parquet"):
        file.unlink()
    real, calls, failing = evaluate.evaluate_class, [], [True]

    def flaky(cfg, direction, cls, *args, **kwargs):
        calls.append(cls)
        if cls == "wiki_en" and failing:
            failing.clear()
            raise RuntimeError("the laptop went to sleep")
        return real(cfg, direction, cls, *args, **kwargs)

    monkeypatch.setattr(evaluate, "evaluate_class", flaky)
    with pytest.raises(RuntimeError):
        evaluate.run(cfg, "A2B", echo=QUIET)
    assert not (cfg.run_dir / "results" / "tokens.parquet").exists()                # nothing half-written
    lines = []
    record = evaluate.run(cfg, "A2B", echo=lines.append, resume=True)
    assert calls == ["web", "wiki_en", "wiki_en"]                                   # web was not scored again
    assert any("interrupted run" in line for line in lines)
    for name, frame in expected.items():
        pd.testing.assert_frame_equal(read_table(cfg, name), frame)
    assert record["classes"] == whole["classes"]
    assert not (cfg.run_dir / "work" / "evaluate_A2B").exists()
    # Without --resume a run starts over.
    calls.clear()
    evaluate.run(cfg, "A2B", echo=QUIET)
    assert calls == ["web", "wiki_en"]


def test_the_manifest_records_the_run(scored):
    cfg, _, records = scored
    stages = read_manifest(cfg)["stages"]
    for direction, (src, rcv) in DIRECTIONS.items():
        record = stages[f"evaluate_{direction}"]
        assert record["source"] == src and record["receiver"] == rcv and record["layers"] == {"A": 2, "B": 2}
        assert record["classes_scored"] == ["web", "wiki_en"] and record["vocab"] == 120
        assert record["inputs"]["fit"] == stages["fit"]["finished_at"]
        assert record["decision_rule"] == {"file": None, "note": "no FINDINGS.md beside the config"}
        assert record["failures"] == records[direction]["failures"]
        # The summary is the table's: averaged within documents, then across them.
        tokens = read_table(cfg, direction=direction)
        for cls, cell in record["classes"].items():
            part = tokens[tokens["class"] == cls]
            by_doc = part.groupby("doc_id")[["loss_native", "loss_mean", "loss_global", "kl_global", "kl_mean"]].mean().mean()
            assert cell["loss"]["global"] == pytest.approx(by_doc["loss_global"], rel=1e-6)
            assert cell["recovery"]["global"] == pytest.approx(
                (by_doc["loss_mean"] - by_doc["loss_global"]) / (by_doc["loss_mean"] - by_doc["loss_native"]), rel=1e-5)
            assert cell["fidelity"]["global"] == pytest.approx(1 - by_doc["kl_global"] / by_doc["kl_mean"], rel=1e-5)
            assert cell["docs"] == 3 and cell["tokens"] == len(part)


def test_rehydrate_rebuilds_token_text_outside_results(scored):
    cfg, _, _ = scored
    out = evaluate.rehydrate(cfg, echo=QUIET)
    assert out == cfg.run_dir / "rehydrated" / "tokens.parquet" and "results" not in out.parts
    table = pd.read_parquet(out)
    tokens = read_table(cfg)
    assert len(table) == len(tokens) and list(table.columns) == [*tokens.columns, "text"]
    texts = dict(zip(eval_docs(cfg)["doc_id"], eval_docs(cfg)["text"]))
    row = table.iloc[7]
    assert row["text"] == texts[row["doc_id"]].split(" ")[row["pos"] - 1]
    assert table["text"].str.fullmatch(r"w\d+").all()


# --------------------------------------------------------------------------- what the stage refuses


def test_evaluate_refuses_maps_that_do_not_match_the_run(fitted):
    cfg, _ = fitted
    manifest = read_manifest(cfg)
    stages = manifest["stages"]
    frozen = {"layers": {"A": 2, "B": 2}, "standardize": "none", "from": "default", "stale": False}
    assert evaluate.check_inputs(cfg, manifest, frozen, "A2B")["fit"] == stages["fit"]["finished_at"]
    cases = [
        ({k: v for k, v in stages.items() if k != "fit"}, frozen, "Run `lir fit` first"),
        (stages, {**frozen, "layers": {"A": 1, "B": 2}}, "Rerun `lir fit`"),
        (stages, {**frozen, "standardize": "diag"}, "Rerun `lir fit`"),
        (stages, {**frozen, "stale": True}, "other settings"),
        ({**stages, "fit": {**stages["fit"], "failures": ["a rotation departs"]}}, frozen, "failed checks"),
        ({**stages, "fit": {**stages["fit"], "directions": {"B2A": {}}}}, frozen, "no maps for A2B"),
        ({**stages, "extract_B": {**stages["extract_B"], "finished_at": "2999-01-01T00:00:00+00:00"}}, frozen, "extract --model B` ran after"),
        ({**stages, "corpus": {**stages["corpus"], "finished_at": "2999-01-01T00:00:00+00:00"}} if "corpus" in stages
         else {**stages, "corpus": {"finished_at": "2999-01-01T00:00:00+00:00"}}, frozen, "`lir corpus` ran after"),
        ({k: v for k, v in stages.items() if k != "extract_A"}, frozen, "lir extract --model A"),
    ]
    for changed, settings, message in cases:
        with pytest.raises(EvaluateError, match=message):
            evaluate.check_inputs(cfg, {**manifest, "stages": changed}, settings, "A2B")
    with pytest.raises(EvaluateError, match="unknown direction"):
        evaluate.run(cfg, "A2C", echo=QUIET)


def test_evaluate_refuses_a_document_that_tokenizes_differently(fitted, monkeypatch):
    cfg, _ = fitted
    real = evaluate.encode
    monkeypatch.setattr(evaluate, "encode", lambda tokenizer, text, rule, limit: real(tokenizer, text.replace("w1", "w2"), rule, limit))
    with pytest.raises(EvaluateError, match="does not tokenize the way it did"):
        evaluate.run(cfg, "A2B", echo=QUIET)
    assert not (cfg.run_dir / "results" / "tokens.parquet").exists()


def test_a_loss_that_is_not_a_number_stops_the_run(fitted, monkeypatch):
    cfg, _ = fitted
    real = evaluate.score_document

    def broken(*args, **kwargs):
        out = real(*args, **kwargs)
        out["loss"][3, 0] = np.nan
        return out

    monkeypatch.setattr(evaluate, "score_document", broken)
    with pytest.raises(EvaluateError, match="under global is not a number"):
        evaluate.run(cfg, "A2B", echo=QUIET)
    assert not (cfg.run_dir / "results" / "tokens.parquet").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_decision_rule_must_be_committed_before_the_eval_run(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       check=True, capture_output=True)

    assert evaluate.decision_rule_record(tmp_path) == {"file": None, "note": "no FINDINGS.md beside the config"}
    (tmp_path / "FINDINGS.md").write_text("# Findings\n\nThe rule.\n")
    assert evaluate.decision_rule_record(tmp_path)["commit"] is None                # not a git checkout: it cannot be checked
    git("init", "-q")
    with pytest.raises(EvaluateError, match="must be committed"):                   # untracked
        evaluate.decision_rule_record(tmp_path)
    git("add", "FINDINGS.md")
    git("commit", "-q", "-m", "rule")
    record = evaluate.decision_rule_record(tmp_path)
    assert len(record["commit"]) == 40 and record["head"] == record["commit"] and record["committed_at"]
    (tmp_path / "FINDINGS.md").write_text("# Findings\n\nAnother rule.\n")
    with pytest.raises(EvaluateError, match="must be committed"):                   # modified since the commit
        evaluate.decision_rule_record(tmp_path)


# --------------------------------------------------------------------------- the summary and the checks


def table_of(losses, docs=4, tokens=5, cls="web"):
    """A token table where every token of a class has the same loss under each condition."""
    rows = []
    for d in range(docs):
        for t in range(tokens + d):                                                  # documents of unequal length
            row = {"class": cls, "doc_id": f"{cls}-{d}", "pos": t + 1, "exact": t % 2 == 0}
            for name, value in losses.items():
                row[f"loss_{name}"], row[f"kl_{name}"], row[f"top1_{name}"] = value, max(value - losses["native"], 0), name == "native"
            rows.append(row)
    return pd.DataFrame(rows)


GOOD = {"native": 2.0, "mean": 12.0, "tokonly": 6.0, "global": 4.0, "pooled": 4.0, "local": 4.0, "flex": 4.0,
        "randrot": 11.0, "otherdoc": 13.0, "selfmap": 2.0}


def test_summary_averages_within_documents_first():
    tokens = table_of(GOOD)
    tokens.loc[tokens["doc_id"] == "web-3", "loss_global"] = 8.0                     # the longest document
    cell = summarize(tokens, list(GOOD))["web"]
    assert cell["loss"]["global"] == pytest.approx((4 + 4 + 4 + 8) / 4)             # not weighted by tokens
    assert cell["loss"]["global"] != pytest.approx(tokens["loss_global"].mean())
    assert cell["recovery"]["tokonly"] == pytest.approx(0.6) and cell["recovery"]["native"] == 1 and cell["recovery"]["mean"] == 0
    assert cell["fidelity"]["tokonly"] == pytest.approx(1 - 4 / 10) and cell["fidelity"]["native"] == 1
    assert cell["docs"] == 4 and cell["tokens"] == len(tokens) and cell["recovery_reported"]
    assert cell["selfmap_largest_token_gap"] == 0
    flat = summarize(table_of({**GOOD, "mean": 2.3}), list(GOOD))["web"]
    assert not flat["recovery_reported"]                                             # the floor is within 0.5 nats of the ceiling


def test_assess_names_each_failed_check():
    names = list(GOOD)
    checks, failures = assess(summarize(table_of(GOOD), names), "A2B", vocab=50000)
    assert failures == [] and checks["web"]["randrot_recovery"] == pytest.approx(0.1)
    assert checks["web"]["uniform_guess_loss"] == pytest.approx(np.log(50000))

    def failed(**changes):
        frame = pd.concat([table_of({**GOOD, **changes}), table_of(GOOD, cls="code")])
        return assess(summarize(frame, names), "B2A", vocab=50000)[1]

    assert CONTROL_LIMIT == 0.15 and SELFMAP_TOLERANCE == 1e-3
    assert failed(randrot=10.6) == []                                                # 0.14: under the limit
    (message,) = failed(randrot=10.4)                                                # 0.16
    assert "randrot recovers 0.160" in message and "limit is 0.15" in message
    assert "more than a uniform guess over the vocabulary (10.82)" in message        # the floor is worse than chance
    (message,) = failed(randrot=8.0, mean=10.0, otherdoc=11.0)                       # the floor is under chance: no such note
    assert "randrot recovers" in message and "uniform guess" not in message
    (message,) = failed(otherdoc=10.0)
    assert "otherdoc recovers 0.200" in message
    (message,) = failed(**{"global": 6.5})
    assert "does not beat token identity" in message and "Pitfalls" in message
    (message,) = failed(selfmap=2.002)
    assert "selfmap loss 2.0020 differs from native loss 2.0000" in message
    assert failed(selfmap=2.0009) == []
    _, failures = assess(summarize(table_of(GOOD, cls="code"), names), "A2B", vocab=50000)
    assert failures == ["A2B: no web documents were scored, so the control checks could not run"]


def test_ids_are_withheld_for_every_class_that_may_not_be_shown():
    classes = ["web", "wiki_en", "code", "punct"]
    frame = pd.DataFrame({"class": classes, "token_id": np.array([5, 6, 7, 8], dtype=np.int32),
                          "next_token_id": np.array([6, 7, 8, 9], dtype=np.int32), "loss_native": [0.1, 0.2, 0.3, 0.4]})
    kept = withhold_ids(frame)
    assert kept["token_id"].tolist() == [pd.NA, 6, pd.NA, 8] and kept["next_token_id"].tolist() == [pd.NA, 7, pd.NA, 9]
    assert kept["loss_native"].tolist() == frame["loss_native"].tolist() and frame["token_id"].tolist() == [5, 6, 7, 8]   # a copy
    # A table read back from disk has float ids where some are empty. A second pass changes nothing.
    floats = kept.astype({"token_id": "float64", "next_token_id": "float64"})
    again = withhold_ids(floats)
    assert again["token_id"].tolist() == kept["token_id"].tolist() and str(again["token_id"].dtype) == "Int32"


def test_the_committed_token_table_holds_no_ids_that_decode_into_withheld_text():
    """Runs in a clone: it needs only ``results/tokens.parquet``."""
    cfg = load_config(REPO_CONFIG)
    if not (cfg.run_dir / "results" / "tokens.parquet").is_file():
        pytest.skip("run `lir evaluate` first")
    tokens = read_table(cfg)[["class", *ID_COLUMNS]]
    shown = tokens["class"].isin(GALLERY_CLASSES)
    assert set(tokens.loc[~shown, "class"]) == set(cfg["corpus"]["classes"]) - set(GALLERY_CLASSES)
    assert tokens.loc[~shown, list(ID_COLUMNS)].isna().all().all()
    assert tokens.loc[shown, list(ID_COLUMNS)].notna().all().all()


# --------------------------------------------------------------------------- M5 acceptance, on the real models


@pytest.fixture(scope="module")
def real_run():
    cfg = load_config(REPO_CONFIG)
    path = cfg.run_dir / "manifest.json"
    stages = json.loads(path.read_text()).get("stages", {}) if path.is_file() else {}
    wanted = [f"evaluate_{d}" for d in cfg["evaluate"]["directions"]]
    if not all(name in stages for name in wanted) or not (cfg.run_dir / "results" / "tokens.parquet").is_file():
        pytest.skip("run `lir evaluate` for both directions first")
    return cfg, stages, read_table(cfg)


def class_means(tokens, direction, cls):
    """Each condition's loss on one class: averaged within documents, then across them."""
    part = tokens[(tokens["direction"] == direction) & (tokens["class"] == cls)]
    means = part.groupby("doc_id")[[f"loss_{c}" for c in CONDITIONS]].mean().mean()
    return {c: float(means[f"loss_{c}"]) for c in CONDITIONS}


@pytest.mark.parametrize("direction", list(DIRECTIONS))
def test_accept_selfmap_loss_equals_native_loss(real_run, direction):
    cfg, stages, tokens = real_run
    for cls in cfg["corpus"]["classes"]:
        loss = class_means(tokens, direction, cls)
        assert abs(loss["selfmap"] - loss["native"]) <= SELFMAP_TOLERANCE, cls
    part = tokens[tokens["direction"] == direction]
    assert part["top1_selfmap"].mean() > 0.99 and part["kl_selfmap"].mean() < 1e-3


# From Granite into Qwen the random rotation recovers more than the limit. The limit stands as the spec wrote it,
# and this one failure is on record with its cause (DECISIONS.md, D16): the mean floor is worse than a uniform guess.
KNOWN_FAILURE = pytest.mark.xfail(strict=True, reason="DECISIONS.md D16: Qwen's mean floor is worse than a uniform guess")


@pytest.mark.parametrize("direction, control", [
    ("A2B", "randrot"), ("A2B", "otherdoc"), pytest.param("B2A", "randrot", marks=KNOWN_FAILURE), ("B2A", "otherdoc"),
])
def test_accept_controls_recover_under_the_limit_on_web(real_run, direction, control):
    cfg, stages, tokens = real_run
    loss = class_means(tokens, direction, "web")
    assert evaluate.recovery(loss["mean"], loss[control], loss["native"]) < CONTROL_LIMIT


@pytest.mark.parametrize("direction", list(DIRECTIONS))
def test_accept_global_beats_tokonly_on_web(real_run, direction):
    cfg, stages, tokens = real_run
    loss = class_means(tokens, direction, "web")
    assert loss["global"] < loss["tokonly"]
    assert loss["native"] < loss["global"] < loss["mean"]


@pytest.mark.parametrize("direction", list(DIRECTIONS))
def test_accept_the_token_table_covers_every_evaluated_token(real_run, direction):
    cfg, stages, tokens = real_run
    src, rcv = DIRECTIONS[direction]
    part = tokens[tokens["direction"] == direction]
    pairs = maps.load_pairs(cfg, direction, split="eval")
    index = extract.load_index(cfg, rcv)
    last = index[index["split"] == "eval"].groupby("doc_id")["pos"].max()           # a document's last position has no next token
    evaluated = pairs[pairs["pos_rcv"].to_numpy() < last.reindex(pairs["doc_id"]).to_numpy()]
    assert len(part) == len(evaluated) and not part.duplicated(["doc_id", "pos"]).any()
    assert part["doc_id"].nunique() == len(cfg["corpus"]["classes"]) * cfg["corpus"]["eval_docs"]
    assert np.array_equal(part["pos"].to_numpy(), evaluated["pos_rcv"].to_numpy())
    assert np.array_equal(part["pos_src"].to_numpy(), evaluated["pos_src"].to_numpy())
    assert np.array_equal(part["exact"].to_numpy(), evaluated["exact"].to_numpy())
    assert part["pos"].min() >= 1 and (part["ctx_tokens"] == part["pos"]).all()
    scores = part[[c for c in part.columns if c.startswith(("loss_", "kl_", "cos_"))]]
    assert np.isfinite(scores.to_numpy()).all()
    assert (part[[f"kl_{c}" for c in CONDITIONS]] >= 0).all().all() and (part["kl_native"] == 0).all() and part["top1_native"].all()
    assert part[[f"cos_{m}" for m in MAPS]].abs().max().max() <= 1 + 1e-5
    assert {c for c in tokens.columns if tokens[c].dtype == object or str(tokens[c].dtype).startswith("str")} <= TEXT_FREE
    record = stages[f"evaluate_{direction}"]
    assert record["tokens"] == len(part) and record["layers"] == stages["fit"]["layers"]
    assert record["inputs"]["fit"] == stages["fit"]["finished_at"]
    for cls, cell in record["classes"].items():
        loss = class_means(tokens, direction, cls)
        assert cell["loss"]["global"] == pytest.approx(loss["global"], rel=1e-5)
        assert cell["recovery"]["global"] == pytest.approx(evaluate.recovery(loss["mean"], loss["global"], loss["native"]), rel=1e-4)


def test_accept_src_loss_is_filled_where_the_next_token_is_the_same(real_run):
    cfg, stages, tokens = real_run
    assert not tokens["src_loss"].notna()[~tokens["src_comparable"]].any()
    assert not tokens["src_comparable"][~tokens["exact"]].any()
    for direction, other in evaluate.OPPOSITE.items():
        part = tokens[(tokens["direction"] == direction) & tokens["src_loss"].notna()]
        native = tokens[tokens["direction"] == other].set_index(["doc_id", "pos"])["loss_native"]
        keys = pd.MultiIndex.from_frame(part[["doc_id", "pos_src"]])
        assert np.array_equal(part["src_loss"].to_numpy(), native.reindex(keys).to_numpy())
        share = len(part) / int((tokens["direction"] == direction).sum())
        assert 0.5 < share < 1                                                       # most tokens line up; not all


def test_accept_the_decision_rule_was_committed_before_the_eval_run(real_run):
    cfg, stages, tokens = real_run
    for direction in DIRECTIONS:
        rule = stages[f"evaluate_{direction}"]["decision_rule"]
        assert rule["file"] == "FINDINGS.md" and len(rule["commit"]) == 40
        assert rule["committed_at"] < stages[f"evaluate_{direction}"]["finished_at"]


def test_accept_isolated_and_gallery_tables(real_run):
    cfg, stages, tokens = real_run
    isolated, gallery = read_table(cfg, "isolated"), read_table(cfg, "gallery")
    wanted = cfg["evaluate"]["isolated_positions_per_doc"]
    per_doc = tokens.groupby(["direction", "doc_id"]).size()
    assert (isolated.groupby(["direction", "doc_id"]).size() == per_doc.clip(upper=wanted)).all()
    joined = isolated.merge(tokens, on=["direction", "doc_id", "pos"], suffixes=("", "_all"), validate="one_to_one")
    assert len(joined) == len(isolated) and np.array_equal(joined["loss_native"], joined["loss_native_all"])
    assert np.isfinite(isolated[[c for c in isolated.columns if c.startswith(("loss_", "kl_"))]].to_numpy()).all()
    assert (isolated[["kl_global", "kl_local"]] >= 0).all().all()
    assert set(gallery["class"]) == set(GALLERY_CLASSES) & set(cfg["corpus"]["classes"])
    assert gallery.groupby(["direction", "class"])["doc_id"].nunique().eq(cfg["evaluate"]["gallery_docs_per_class"]).all()
    assert len(gallery) == len(gallery.drop_duplicates(["direction", "doc_id", "pos", "condition"]))


# --------------------------------------------------------------------------- the fit-size check, on a tiny model


def test_the_size_check_scores_pooled_and_its_refit_on_every_eval_document(scored):
    cfg, _, _ = scored
    records = {direction: evaluate.size_check(cfg, direction, echo=QUIET) for direction in DIRECTIONS}
    table = pd.read_parquet(cfg.run_dir / "results" / evaluate.SIZE_TABLE)
    docs = eval_docs(cfg)
    assert table["direction"].tolist() == ["A2B"] * len(docs) + ["B2A"] * len(docs)
    assert table[table["direction"] == "A2B"]["doc_id"].tolist() == docs["doc_id"].tolist()
    tokens = read_table(cfg)
    for direction in DIRECTIONS:
        part = table[table["direction"] == direction].set_index("doc_id")
        own = tokens[tokens["direction"] == direction].groupby("doc_id", sort=False)
        assert part["tokens"].to_dict() == own.size().to_dict()
        # The same documents, maps and model as the eval run, so the document means agree.
        for name in ("native", "mean", "pooled"):
            np.testing.assert_allclose(part[f"loss_{name}"], own[f"loss_{name}"].mean().reindex(part.index), atol=1e-4)
        # One model plays both roles, so the refit is the identity too and loses nothing.
        np.testing.assert_allclose(part["loss_pooled_n"], part["loss_native"], atol=1e-3)
        record = read_manifest(cfg)["stages"][f"size_check_{direction}"]
        assert record == {**record, **records[direction]}
        assert record["refit"]["positions"] == cfg["map"]["n_fit_positions"] < record["refit"]["positions_available"]
        assert sum(record["refit"]["by_class"].values()) == record["refit"]["positions"]
        assert set(record["classes"]) == {"web", "wiki_en"}
        assert all(abs(cell["moved"]) < 1e-3 for cell in record["classes"].values())


def test_the_size_check_uses_every_fit_position_when_there_are_fewer_than_n(scored):
    cfg, _, _ = scored
    available = len(maps.load_pairs(cfg, "A2B", split="fit"))
    raw = yaml.safe_load(cfg.path.read_text())
    raw["map"]["n_fit_positions"] = available + 1
    _, fitted = evaluate.fit_pooled_n(load_config_from(cfg, raw), "A2B", "none")
    assert fitted["positions"] == fitted["positions_available"] == available


def load_config_from(cfg, raw):
    """A config with other settings that points at the same run directory, without touching the file on disk."""
    from lir.config import Config, config_hash

    return Config(path=cfg.path, raw=raw, hash=config_hash(raw))


def test_the_size_check_refuses_to_run_before_the_eval_run(fitted):
    cfg, _ = fitted
    with pytest.raises(EvaluateError, match="follows the eval run"):
        evaluate.size_check(cfg, "A2B", echo=QUIET)
    evaluate.run(cfg, "A2B", echo=QUIET)
    with pytest.raises(EvaluateError, match="follows the eval run"):
        evaluate.size_check(cfg, "B2A", echo=QUIET)
    evaluate.size_check(cfg, "A2B", echo=QUIET)
    assert pd.read_parquet(cfg.run_dir / "results" / evaluate.SIZE_TABLE)["direction"].unique().tolist() == ["A2B"]
