"""The analyze stage (M6): class tables, the ledger, the decision rule, the anatomy, the ladder and FINDINGS.md.

The first tests check each statistic on small tables with known answers. The
next run the stage end to end on the tiny model. The last check what
``lir analyze`` wrote for the real run; they skip until it has run.
"""

import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from conftest import REPO_CONFIG, _toy_run
from lir import analyze, evaluate, extract, maps
from lir.analyze import (
    FIGURES,
    FINDINGS,
    LEDGER,
    TABLE_FILES,
    AnalyzeError,
    anatomy_model,
    band_labels,
    cka_from_grams,
    centered_gram,
    class_table,
    class_weights,
    context_bands,
    decide,
    largest_effects,
    ledger_lines,
    ledger_table,
    neighbour_overlap,
    neighbour_sets,
    pairing_table,
    resample_weights,
    rule_block,
    source_knowledge_table,
    weighted_means,
)
from lir.config import load_config
from lir.evaluate import DIRECTIONS, read_table
from lir.manifest import read_manifest

QUIET = lambda line: None  # noqa: E731
GROUPS = {("web", "fit"): 10, ("web", "eval"): 4, ("web", "validation"): 4, ("wiki_en", "fit"): 6, ("wiki_en", "eval"): 4}
RULE = "## Decision rule\n\nWritten before the run.\n\n- **One key**: the first line.\n- **Mixed**: anything else.\n"
STUB = f"# Findings\n\n**No results yet.**\n\n{RULE}\n## Sections to come\n\n1. Later.\n"


def tokens_of(docs, cls="web", **columns):
    """A token table from per-document lists: ``docs`` maps a document to its number of tokens."""
    rows = {"class": [], "doc_id": []}
    for doc_id, n in docs.items():
        rows["class"] += [cls] * n
        rows["doc_id"] += [doc_id] * n
    frame = pd.DataFrame(rows)
    for name, values in columns.items():
        frame[name] = np.asarray(values)
    return frame


# --------------------------------------------------------------------------- the bootstrap


def test_resample_weights_draw_every_document_slot():
    weights = resample_weights(7, 50, seed=0, key=(0, 0))
    assert weights.shape == (50, 7) and (weights.sum(axis=1) == 7).all() and (weights >= 0).all()
    assert np.array_equal(weights, resample_weights(7, 50, seed=0, key=(0, 0)))
    assert not np.array_equal(weights, resample_weights(7, 50, seed=0, key=(0, 1)))


def test_class_weights_resample_each_class_on_its_own():
    classes = ["web"] * 5 + ["code"] * 3
    weights = class_weights(classes, 40, seed=0, direction="A2B")
    assert (weights[:, :5].sum(axis=1) == 5).all() and (weights[:, 5:].sum(axis=1) == 3).all()
    assert np.array_equal(weights[:, :5], class_weights(["web"] * 5, 40, seed=0, direction="A2B"))      # the same draw in every table
    assert not np.array_equal(weights[:, :5], class_weights(["web"] * 5, 40, seed=0, direction="B2A"))
    with pytest.raises(AnalyzeError, match="side by side"):
        class_weights(["web", "code", "web"], 10, seed=0, direction="A2B")


def test_weighted_means_skip_documents_without_the_value():
    values = np.array([[1.0, 10.0], [3.0, np.nan], [5.0, 30.0]])
    weights = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 0.0], [0.0, 3.0, 0.0]])
    means = weighted_means(values, weights)
    np.testing.assert_allclose(means[0], [3.0, 20.0])
    np.testing.assert_allclose(means[1], [5 / 3, 10.0])
    assert means[2, 0] == 3.0 and np.isnan(means[2, 1])


# --------------------------------------------------------------------------- class tables


def test_the_class_table_averages_within_documents_first():
    # Two documents of 1 and 3 tokens. Token-weighted and document-weighted means differ.
    tokens = tokens_of(
        {"a": 1, "b": 3},
        loss_native=[1.0, 2.0, 2.0, 2.0], loss_mean=[9.0, 6.0, 6.0, 6.0], loss_tokonly=[5.0, 4.0, 4.0, 4.0],
        loss_global=[3.0, 3.0, 3.0, 3.0], kl_native=[0.0] * 4, kl_mean=[8.0, 4.0, 4.0, 4.0], kl_tokonly=[4.0, 2.0, 2.0, 2.0],
        kl_global=[2.0, 1.0, 1.0, 1.0], top1_native=[True] * 4, top1_mean=[False] * 4, top1_tokonly=[False, True, True, True],
        top1_global=[True, True, False, False],
    )
    table = class_table(tokens, "A2B", ["native", "mean", "tokonly", "global"], resamples=200, seed=0).set_index("condition")
    g = table.loc["global"]
    assert g["docs"] == 2 and g["tokens"] == 4
    assert g["loss"] == pytest.approx(3.0) and g["excess"] == pytest.approx(3.0 - 1.5)
    assert g["recovery"] == pytest.approx((7.5 - 3.0) / (7.5 - 1.5))
    assert g["context_recovery"] == pytest.approx((4.5 - 3.0) / (4.5 - 1.5))
    assert g["fidelity"] == pytest.approx(1 - 1.5 / 6.0)
    assert g["top1"] == pytest.approx((1.0 + 1 / 3) / 2)
    assert g["recovery_lo"] <= g["recovery"] <= g["recovery_hi"]
    assert table.loc["native", "recovery"] == 1.0 and table.loc["mean", "recovery"] == 0.0
    assert table.loc["tokonly", "context_recovery"] == 0.0
    assert table["recovery_reported"].all() and table["context_reported"].all()


def test_a_recovery_is_flagged_where_its_floor_is_close_to_native():
    tokens = tokens_of(
        {"a": 2, "b": 2}, cls="punct",
        loss_native=[4.0] * 4, loss_mean=[9.0] * 4, loss_tokonly=[4.2] * 4, loss_global=[5.0] * 4,
        **{f"{m}_{c}": [0.5] * 4 for m in ("kl", "top1") for c in ("native", "mean", "tokonly", "global")},
    )
    table = class_table(tokens, "A2B", ["native", "mean", "tokonly", "global"], resamples=50, seed=0)
    assert table["recovery_reported"].all() and not table["context_reported"].any()
    assert (table["recovery_lo"] == table["recovery_hi"]).all()          # identical documents: no spread


# --------------------------------------------------------------------------- the ledger and the decision rule


def test_ledger_lines_sum_to_excess_global():
    rng = np.random.default_rng(0)
    excess = {m: rng.normal(size=1000) for m in ("global", "pooled", "local", "flex")}
    lines = ledger_lines(excess)
    assert list(lines) == list(LEDGER)
    np.testing.assert_allclose(sum(lines.values()), excess["global"], atol=1e-12)
    by_hand = ledger_lines({"global": 3.0, "pooled": 2.5, "local": 2.4, "flex": 2.6})
    assert by_hand == pytest.approx({"coverage": 0.5, "curvature": 0.1, "shape": -0.2, "residual": 2.6})


def ledger_frame(curvature):
    """A one-direction ledger holding only curvature rows: class -> (share, lo, hi), with the interval in nats."""
    return pd.DataFrame([
        {"direction": "A2B", "class": cls, "line": "curvature", "nats": share, "nats_lo": lo, "nats_hi": hi, "share": share}
        for cls, (share, lo, hi) in curvature.items()
    ])


def test_the_decision_rule():
    small, large, unsure = (0.05, 0.01, 0.09), (0.30, 0.20, 0.40), (0.30, -0.10, 0.70)
    names = [f"c{i}" for i in range(9)]
    one_key = decide(ledger_frame(dict(zip(names, [small] * 7 + [large] * 2))))
    assert one_key["verdict"] == "One key" and len(one_key["one_key_classes"]) == 7 and one_key["keyring_classes"] == ["c7", "c8"]
    keyring = decide(ledger_frame(dict(zip(names, [small] * 6 + [large] * 3))))
    assert keyring["verdict"] == "Keyring" and keyring["keyring_classes"] == ["c6", "c7", "c8"]
    # A large share whose interval includes zero does not count toward keyring.
    mixed = decide(ledger_frame(dict(zip(names, [small] * 6 + [large] * 2 + [unsure]))))
    assert mixed["verdict"] == "Mixed" and mixed["keyring_classes"] == ["c6", "c7"]
    # The boundaries are strict, and a negative curvature is under 10%.
    edge = decide(ledger_frame(dict(zip(names, [(0.10, 0.05, 0.15)] * 3 + [(-0.4, -0.5, -0.3)] * 6))))
    assert edge["one_key_classes"] == names[3:] and edge["verdict"] == "Mixed"
    exactly = decide(ledger_frame(dict(zip(names, [(0.25, 0.2, 0.3)] * 9))))
    assert exactly["keyring_classes"] == [] and exactly["verdict"] == "Mixed"


def test_the_ledger_table_on_planted_losses():
    rng = np.random.default_rng(1)
    docs = {f"d{i}": 5 for i in range(12)}
    n = 60
    native = rng.uniform(1, 2, n)
    tokens = tokens_of(docs, loss_native=native, loss_global=native + 3.0, loss_pooled=native + 2.5,
                       loss_local=native + 2.4, loss_flex=native + 2.6)
    table = ledger_table(tokens, "A2B", resamples=100, seed=0).set_index("line")
    assert table.loc["excess_global", "nats"] == pytest.approx(3.0)
    assert table.loc[list(LEDGER), "nats"].tolist() == pytest.approx([0.5, 0.1, -0.2, 2.6])
    assert table.loc[list(LEDGER), "nats"].sum() == pytest.approx(table.loc["excess_global", "nats"], abs=1e-12)
    assert table.loc["curvature", "share"] == pytest.approx(0.1 / 3.0)
    assert table.loc["curvature", "nats_lo"] == pytest.approx(0.1) and table.loc["curvature", "nats_hi"] == pytest.approx(0.1)


# --------------------------------------------------------------------------- the anatomy


def test_context_bands_follow_the_spec():
    edges = [1, 8, 32, 128]
    assert band_labels(edges) == ["1-7", "8-31", "32-127", "128+"]
    assert context_bands([1, 7, 8, 31, 32, 127, 128, 255], edges).tolist() == ["1-7", "1-7", "8-31", "8-31", "32-127", "32-127", "128+", "128+"]
    with pytest.raises(AnalyzeError, match="below the first band"):
        context_bands([0], edges)


def planted_tokens(n_docs=40, per_doc=30, seed=0):
    """Tokens whose log(1 + KL) is a sum of planted effects: inexact +1.0, the symbol class -0.5, and a little noise."""
    rng = np.random.default_rng(seed)
    n = n_docs * per_doc
    exact = rng.random(n) > 0.25
    token_class = rng.choice(["word", "symbol", "piece"], size=n, p=[0.6, 0.3, 0.1])
    target = 1.0 + 1.0 * ~exact - 0.5 * (token_class == "symbol") + rng.normal(0, 0.05, n)
    docs = {f"d{i:03d}": per_doc for i in range(n_docs)}
    return tokens_of(docs, exact=exact, token_class=token_class, freq_bin=rng.integers(1, 6, n), ctx_tokens=rng.integers(1, 200, n),
                     kl_global=np.expm1(target))


def test_the_anatomy_model_recovers_planted_effects():
    tokens = planted_tokens()
    model = anatomy_model(tokens, "A2B", [1, 8, 32, 128], resamples=200, seed=0)
    coef = model.set_index(["feature", "level"])["coefficient"]
    assert coef["exact", "inexact"] - coef["exact", "exact"] == pytest.approx(1.0, abs=0.02)
    assert coef["token_class", "symbol"] - coef["token_class", "word"] == pytest.approx(-0.5, abs=0.02)
    assert coef["token_class", "piece"] - coef["token_class", "word"] == pytest.approx(0.0, abs=0.03)
    assert abs(coef["freq_bin"]).max() < 0.03 and abs(coef["context_band"]).max() < 0.03
    # Each feature's coefficients are centered on the average token, and the intercept is the mean of the target.
    for feature, part in model[model["feature"] != "intercept"].groupby("feature"):
        assert (part["coefficient"] * part["tokens"]).sum() == pytest.approx(0.0, abs=1e-6)
    assert coef["intercept", ""] == pytest.approx(np.log1p(tokens["kl_global"]).mean(), abs=1e-3)
    assert (model["coefficient_lo"] <= model["coefficient"]).all() and (model["coefficient"] <= model["coefficient_hi"]).all()

    top = largest_effects(model, n=2)
    assert list(zip(top["feature"], top["level"])) == [("exact", "inexact"), ("token_class", "symbol")]     # exact counts once


def test_the_pairing_table_by_hand():
    tokens = tokens_of(
        {"a": 4, "b": 2}, exact=[True, True, True, False, True, True],
        loss_native=[1.0] * 6, loss_global=[2.0, 2.0, 2.0, 9.0, 3.0, 3.0], loss_flex=[1.5, 1.5, 1.5, 9.0, 1.0, 1.0],
    )
    row = pairing_table(tokens, "A2B", resamples=50, seed=0).iloc[0]
    assert row["exact_rate"] == pytest.approx(1 - (0.25 + 0.0) / 2)
    assert row["excess_global_exact"] == pytest.approx((1.0 + 2.0) / 2)
    assert row["excess_global_inexact"] == pytest.approx(8.0)                      # only document a has such a token
    # Document a: excess 1, 1, 1, 8, of which 8 is on the inexact token. Document b: 2, 2 and none.
    assert row["inexact_share_of_excess_global"] == pytest.approx((8.0 / 4 + 0.0) / 2 / ((11.0 / 4 + 2.0) / 2))
    assert row["inexact_share_of_excess_flex"] == pytest.approx((8.0 / 4) / 2 / ((9.5 / 4 + 0.0) / 2))


def test_the_source_knowledge_table_by_hand():
    tokens = tokens_of(
        {"a": 4, "b": 2}, loss_native=[1.0, 1.0, 1.0, 1.0, 2.0, 2.0], loss_flex=[1.5, 3.0, 1.0, 9.0, 2.5, 4.0],
        src_loss=[1.2, 2.5, np.nan, np.nan, 2.0, 3.5],
    )
    row = source_knowledge_table(tokens, "A2B", resamples=50, seed=0).iloc[0]
    assert row["comparable_share"] == pytest.approx(4 / 6)
    # Comparable tokens: a has excess 0.5 and 2.0, the second flagged (source 1.5 nats behind); b has 0.5 and 2.0, the second flagged.
    assert row["flagged_token_share"] == pytest.approx(0.5)
    assert row["excess_flex"] == pytest.approx(1.25)
    assert row["flagged_excess_share"] == pytest.approx(1.0 / 1.25)
    assert source_knowledge_table(tokens.assign(src_loss=np.nan), "A2B", 10, 0).empty


# --------------------------------------------------------------------------- the ladder


def test_the_ladder_statistics_on_a_rotation_and_on_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 12))
    rotation, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    y = 2.0 * (x @ rotation) + 5.0                       # the same geometry: rotated, scaled, shifted
    noise = rng.normal(size=(300, 12))
    same, other = neighbour_sets(x), neighbour_sets(noise)
    assert same.sum(axis=1).tolist() == [10] * 300 and not same.diagonal().any()
    assert neighbour_overlap(same, neighbour_sets(y)) == pytest.approx(1.0)
    assert neighbour_overlap(same, other) < 0.15
    assert cka_from_grams(centered_gram(x), centered_gram(y)) == pytest.approx(1.0)
    assert cka_from_grams(centered_gram(x), centered_gram(noise)) < 0.2


def test_ladder_scores_separate_a_fitted_rotation_from_a_random_one():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 16))
    rotation, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    y = x @ rotation + rng.normal(0, 0.05, size=(400, 16))
    local = maps.fit_rotation(x, y)
    randoms = [maps.random_rotation(16, 16, seed=0, key=(0, 500 + k)) for k in range(5)]
    rows = {row["rung"]: row for row in analyze.ladder_scores(x, y, local, y.mean(axis=0), randoms, np.random.default_rng(2))}
    assert list(rows) == ["local", "global", "metric"]
    for rung, row in rows.items():
        assert row["positions"] == 400 and row["nulls"] == 5
        assert row["minus_null"] == pytest.approx(row["raw"] - row["null_mean"])
        assert row["raw"] > 0.9 and abs(row["null_mean"]) < 0.3, rung


# --------------------------------------------------------------------------- FINDINGS.md


def test_the_rule_block_is_the_decision_rule_section_only():
    assert rule_block(STUB) == RULE
    assert rule_block(f"# Findings\n\n{RULE}") == RULE                      # the last section of the file
    assert rule_block(f"# Findings\n\n{RULE}\n\n\n## Next\n") == RULE       # blank lines after it do not count
    with pytest.raises(AnalyzeError, match="exactly one"):
        rule_block("# Findings\n\nNo rule here.\n")
    with pytest.raises(AnalyzeError, match="exactly one"):
        rule_block(STUB + "\n" + RULE)


# --------------------------------------------------------------------------- the stage, on a tiny model


@pytest.fixture
def analyzed(tmp_path, monkeypatch):
    """A toy run through evaluate and the size check, with a stub FINDINGS.md beside the config."""
    cfg, _ = _toy_run(tmp_path, monkeypatch, GROUPS)
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    maps.run(cfg, echo=QUIET)
    (tmp_path / FINDINGS).write_text(STUB)
    for direction in DIRECTIONS:
        evaluate.run(cfg, direction, echo=QUIET)
        evaluate.size_check(cfg, direction, echo=QUIET)
    record = analyze.run(cfg, echo=QUIET)
    return cfg, record


def snapshot(cfg):
    results = cfg.run_dir / "results"
    files = [cfg.root / FINDINGS, results / "manifest.json", *sorted((results / "tables").glob("*.csv")),
             *sorted((results / "figures").glob("*.png"))]
    return {str(path.relative_to(cfg.root)): path.read_bytes() for path in files}


def test_analyze_writes_every_table_and_figure(analyzed):
    cfg, record = analyzed
    results = cfg.run_dir / "results"
    assert sorted(p.stem for p in (results / "tables").glob("*.csv")) == sorted(TABLE_FILES)
    assert sorted(p.stem for p in (results / "figures").glob("*.png")) == sorted(FIGURES)
    assert record["directions"] == list(DIRECTIONS) and record["classes"] == ["web", "wiki_en"]
    assert record["findings_written"] and record["ledger_sum_error"] <= 1e-6
    assert record["size_check"] == list(DIRECTIONS) and record["ladder"] == "computed from the stored states"
    assert read_manifest(cfg)["stages"]["analyze"]["verdicts"] == record["verdicts"]

    classes = pd.read_csv(results / "tables" / "classes.csv")
    assert len(classes) == 2 * 2 * len(cfg["evaluate"]["conditions"])
    # One model plays both roles, so every rotation is the identity and recovers everything. The ridge map shrinks a little.
    for name in ("global", "pooled", "local", "selfmap"):
        assert classes[classes["condition"] == name]["recovery"].tolist() == pytest.approx([1.0] * 4, abs=1e-3)
    assert (classes[classes["condition"] == "flex"]["recovery"] > 0.8).all()
    ledger = pd.read_csv(results / "tables" / "ledger.csv")
    lines = ledger[ledger["line"].isin(LEDGER)].groupby(["direction", "class"])["nats"].sum()
    whole = ledger[ledger["line"] == "excess_global"].set_index(["direction", "class"])["nats"]
    assert (lines - whole).abs().max() <= 1e-6
    ladder = pd.read_csv(results / "tables" / "ladder.csv")
    assert len(ladder) == 2 * 2 * 3 and (ladder[ladder["rung"] == "metric"]["raw"] > 0.999).all()
    assert (ladder["nulls"] == cfg["analysis"]["ladder_nulls"]).all()
    anatomy = pd.read_csv(results / "tables" / "anatomy.csv")
    assert set(anatomy["feature"]) == set(analyze.ANATOMY_FEATURES)
    tokens = read_table(cfg, direction="A2B")
    by_class = anatomy[(anatomy["direction"] == "A2B") & (anatomy["feature"] == "class") & (anatomy["measure"] == "kl")]
    assert by_class["tokens"].sum() == len(tokens)
    # No result file holds text.
    for path in (results / "tables").glob("*.csv"):
        assert "lorem" not in path.read_text().lower()


def test_analyze_keeps_the_decision_rule_and_replaces_the_rest(analyzed):
    cfg, _ = analyzed
    text = (cfg.root / FINDINGS).read_text()
    assert rule_block(text) == RULE
    assert "No results yet" not in text and "Sections to come" not in text
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == ["## The question", "## Decision rule", "## What the data supports",
                        "## Recovery and fidelity by class and map", "## The ledger", "## The anatomy", "## Limits", "## Reproduction"]
    released = json.loads((cfg.run_dir / "results" / "manifest.json").read_text())
    assert "analyze" not in released["stages"] and "evaluate_A2B" in released["stages"]


def test_a_rerun_writes_the_same_bytes(analyzed):
    cfg, _ = analyzed
    before = snapshot(cfg)
    analyze.run(cfg, echo=QUIET)
    after = snapshot(cfg)
    assert list(after) == list(before)
    assert [name for name in before if before[name] != after[name]] == []


def test_a_clone_with_only_the_results_rebuilds_everything(analyzed, tmp_path):
    cfg, _ = analyzed
    before = snapshot(cfg)
    clone = tmp_path / "clone"
    shutil.copytree(cfg.run_dir / "results", clone / "runs" / cfg.run_id / "results")
    shutil.copy(cfg.path, clone / "config.yaml")
    shutil.copy(cfg.root / FINDINGS, clone / FINDINGS)
    cloned = load_config(clone / "config.yaml")
    lines = []
    record = analyze.run(cloned, echo=lines.append)
    assert record["ladder"].startswith("reused") and any("ladder: reused" in line for line in lines)
    assert not (cloned.run_dir / "manifest.json").exists()                 # nothing pretends the stages ran here
    after = snapshot(cloned)
    assert [name for name in before if before[name] != after[name]] == []


def test_findings_say_when_the_config_has_changed_since_the_eval_run(analyzed):
    """The hash printed under Reproduction is the eval run's. A config edited since then is named beside it."""
    import copy

    from lir.config import Config, config_hash

    cfg, _ = analyzed
    text = (cfg.root / FINDINGS).read_text()
    assert f"Config hash `{cfg.hash[:12]}`" in text and "has changed since that run" not in text
    raw = copy.deepcopy(cfg.raw)
    raw["punct"]["phrases_per_doc"] = [41, 61]                             # a setting no result depends on once the corpus exists
    edited = Config(path=cfg.path, raw=raw, hash=config_hash(raw))
    assert edited.hash != cfg.hash
    analyze.run(edited, echo=QUIET)
    text = (cfg.root / FINDINGS).read_text()
    assert f"Config hash `{cfg.hash[:12]}`" in text                        # still the hash the eval run recorded
    assert f"`config.yaml` has changed since that run and now hashes to `{edited.hash[:12]}`" in text


def test_analyze_refuses_without_an_eval_run(tmp_path):
    shutil.copy(REPO_CONFIG, tmp_path / "config.yaml")
    cfg = load_config(tmp_path / "config.yaml")
    with pytest.raises(AnalyzeError, match="Run `lir evaluate` first"):
        analyze.run(cfg, echo=QUIET)


def test_analyze_without_a_size_check_says_so(tmp_path, monkeypatch):
    cfg, _ = _toy_run(tmp_path, monkeypatch, GROUPS)
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    maps.run(cfg, echo=QUIET)
    (tmp_path / FINDINGS).write_text(STUB)
    evaluate.run(cfg, "A2B", echo=QUIET)
    record = analyze.run(cfg, echo=QUIET)
    assert record["directions"] == ["A2B"] and record["size_check"] == []
    assert not (cfg.run_dir / "results" / "tables" / "size_check.csv").exists()
    assert "The size check has not run" in (tmp_path / FINDINGS).read_text()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_analyze_refuses_a_decision_rule_that_changed_since_the_eval_run(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       check=True, capture_output=True)

    cfg, _ = _toy_run(tmp_path, monkeypatch, GROUPS)
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    maps.run(cfg, echo=QUIET)
    (tmp_path / FINDINGS).write_text(STUB)
    git("init", "-q")
    git("add", FINDINGS)
    git("commit", "-q", "-m", "rule")
    evaluate.run(cfg, "A2B", echo=QUIET)
    analyze.run(cfg, echo=QUIET)                                              # the rule as committed: accepted
    assert rule_block((tmp_path / FINDINGS).read_text()) == RULE
    edited = (tmp_path / FINDINGS).read_text().replace("the first line", "a kinder line")
    (tmp_path / FINDINGS).write_text(edited)
    with pytest.raises(AnalyzeError, match="differs from the one committed before the eval run"):
        analyze.run(cfg, echo=QUIET)
    assert (tmp_path / FINDINGS).read_text() == edited                        # nothing was written over it


# --------------------------------------------------------------------------- acceptance: the real run (spec, M6)


@pytest.fixture(scope="module")
def real_run():
    cfg = load_config(REPO_CONFIG)
    results = cfg.run_dir / "results"
    if not (results / "tables" / "ledger.csv").is_file() or not (results / "manifest.json").is_file():
        pytest.skip("`lir analyze` has not run for the real models")
    return cfg, results


def test_accept_ledger_lines_sum_to_excess_global(real_run):
    cfg, results = real_run
    resamples = cfg["analysis"]["bootstrap_resamples"]
    for direction in DIRECTIONS:
        table = ledger_table(read_table(cfg, direction=direction).reset_index(drop=True), direction, resamples, cfg.seed)
        lines = table[table["line"].isin(LEDGER)].groupby("class", sort=False)["nats"].sum()
        whole = table[table["line"] == "excess_global"].set_index("class")["nats"]
        assert len(whole) == len(cfg["corpus"]["classes"])
        assert (lines - whole).abs().max() <= 1e-6
        written = pd.read_csv(results / "tables" / "ledger.csv")
        written = written[written["direction"] == direction]
        np.testing.assert_allclose(written["nats"], table["nats"], rtol=1e-7, atol=1e-9)        # the file holds what the code computes
    # The stage's own record of the same sum. It lives in the run's manifest, which a clone does not hold:
    # results/manifest.json leaves the analyze record out, so that a rerun writes the same bytes.
    own = read_manifest(cfg).get("stages", {}).get("analyze")
    if own is not None:
        assert own["ledger_sum_error"] <= 1e-6


def test_accept_every_number_in_findings_is_written_by_code_from_the_results(real_run, tmp_path):
    """A clone that holds only ``results/`` rewrites FINDINGS.md, every table and every figure, byte for byte."""
    cfg, results = real_run
    clone = tmp_path / "clone"
    shutil.copytree(results, clone / "runs" / cfg.run_id / "results")
    shutil.copy(cfg.path, clone / "config.yaml")
    shutil.copy(cfg.root / FINDINGS, clone / FINDINGS)
    cloned = load_config(clone / "config.yaml")
    analyze.run(cloned, echo=QUIET)
    before, after = snapshot(cfg), snapshot(cloned)
    assert list(after) == list(before)
    assert [name for name in before if before[name] != after[name]] == []
    text = (cfg.root / FINDINGS).read_text()
    assert "No results yet" not in text
    for direction in DIRECTIONS:
        verdict = pd.read_csv(results / "tables" / "decision.csv").set_index("direction").loc[direction, "verdict"]
        assert f"{DIRECTIONS[direction][0]} into {DIRECTIONS[direction][1]}: {verdict}." in text


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_accept_the_decision_rule_predates_the_eval_run_and_is_unchanged(real_run):
    cfg, results = real_run
    released = json.loads((results / "manifest.json").read_text())
    current = rule_block((cfg.root / FINDINGS).read_text())
    for direction in DIRECTIONS:
        stage = released["stages"][f"evaluate_{direction}"]
        rule = stage["decision_rule"]
        committed = analyze.committed_rule(cfg.root, rule["commit"])
        assert committed is not None, "the commit that holds the decision rule is not in this checkout"
        assert committed == current
        started = pd.Timestamp(stage["finished_at"]) - pd.Timedelta(seconds=stage["seconds"])
        assert pd.Timestamp(rule["committed_at"]) < started
    for line in ("- **One key**", "- **Keyring**", "- **Mixed**"):
        assert line in current


def test_accept_the_analysis_covers_every_class_and_direction(real_run):
    cfg, results = real_run
    classes = list(cfg["corpus"]["classes"])
    for name in ("classes", "ledger", "anatomy", "pairing", "source_knowledge", "isolated", "size_check", "ladder"):
        table = pd.read_csv(results / "tables" / f"{name}.csv")
        assert set(table["direction"]) == set(DIRECTIONS), name
        if "class" in table.columns:
            for direction in DIRECTIONS:
                assert list(dict.fromkeys(table[table["direction"] == direction]["class"])) == classes, name
    assert sorted(p.stem for p in (results / "figures").glob("*.png")) == sorted(FIGURES)
    decision = pd.read_csv(results / "tables" / "decision.csv")
    assert set(decision["verdict"]) <= {"One key", "Keyring", "Mixed"} and len(decision) == 2
    ladder = pd.read_csv(results / "tables" / "ladder.csv")
    assert (ladder["positions"] == cfg["analysis"]["ladder_sample"]).all() and (ladder["nulls"] == cfg["analysis"]["ladder_nulls"]).all()
