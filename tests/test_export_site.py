"""The export-site stage (M7): the explorer's JSON.

The first tests check the pieces on small inputs. The next run the stage on the
tiny model. The last check the files under ``site/public/data`` for the real
run; they skip until ``lir export-site`` has written them.
"""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from conftest import REPO_CONFIG, _toy_run
from lir import analyze, evaluate, export_site, extract, maps
from lir.cli import app
from lir.config import GALLERY_CLASSES, load_config
from lir.evaluate import DIRECTIONS, read_table
from lir.export_site import (
    MAX_FILE_BYTES,
    ExportError,
    StringTable,
    credit,
    credit_fields,
    dumps,
    encode_direction,
    fetch_credit_fields,
    fill_passages,
    licence_label,
    nats,
    number,
    passages_body,
    table_json,
)
from lir.features import TOKEN_CLASSES

QUIET = lambda line: None  # noqa: E731
GROUPS = {("web", "fit"): 10, ("web", "eval"): 4, ("web", "validation"): 4, ("wiki_en", "fit"): 6, ("wiki_en", "eval"): 4}
SITE_DATA = REPO_CONFIG.parent / "site" / "public" / "data"


class ToyDecoder:
    """Stands in for a tokenizer: the text of a token id is the id in angle brackets."""

    def decode(self, ids, **options):
        return "".join(f"<{i}>" for i in ids)


def toy_scores(n=3, conditions=("native", "global")):
    return {
        "pos": np.arange(1, n + 1), "start": np.arange(n) * 3, "end": np.arange(n) * 3 + 3,
        "token_class": ["word", "piece", "symbol"][:n], "freq_bin": np.array([5, 0, 2][:n]),
        "exact": np.array([True, False, True][:n]), "word_start": np.array([True, False, False][:n]),
        "target": ["b", "c", "b"][:n],
        "loss": {c: np.array([1.234, 0.006, 2.0][:n]) for c in conditions},
        "kl": {c: np.array([0.0, 0.126, 3.999][:n]) for c in conditions},
        "top_text": {c: [("b", "x", "y")] * n for c in conditions},
        "top_prob": {c: np.tile([0.906, 0.05, 0.004], (n, 1)) for c in conditions},
    }


# --------------------------------------------------------------------------- the pieces


def test_numbers_and_tables_become_plain_json():
    assert number(np.float32(1.23456789)) == 1.23457 and number(np.int64(7)) == 7 and number(np.bool_(True)) is True
    assert number(float("nan")) is None and number(None) is None and number("web") == "web"
    frame = pd.DataFrame({"class": ["web", "code"], "value": [0.5, np.nan], "ok": [True, False], "n": [3, 4]})
    table = table_json(frame)
    assert table == {"columns": ["class", "value", "ok", "n"], "rows": [["web", 0.5, True, 3], ["code", None, False, 4]]}
    assert json.loads(dumps(table)) == table
    with pytest.raises(ValueError):
        dumps({"value": float("nan")})                         # the site cannot read NaN, so it never reaches a file


def test_nats_are_rounded_and_refuse_what_is_not_a_number():
    assert nats([1.234, 0.005001, -0.0, 12.0]) == [1.23, 0.01, 0.0, 12.0]
    assert "-0.0" not in dumps(nats([-0.001]))
    with pytest.raises(ExportError, match="not a number"):
        nats([1.0, float("inf")])


def test_the_string_table_keeps_indexes_and_can_forget_a_tail():
    table = StringTable()
    assert [table.index(t) for t in ("a", "b", "a", "c")] == [0, 1, 0, 2]
    table.truncate(1)
    assert table.items == ["a"] and table.index("c") == 1 and table.index("a") == 0


def test_encode_direction_is_columnar():
    strings = StringTable()
    out = encode_direction(toy_scores(), ("native", "global"), strings)
    assert out["pos"] == [1, 2, 3] and out["start"] == [0, 3, 6] and out["end"] == [3, 6, 9]
    assert [TOKEN_CLASSES[k] for k in out["token_class"]] == ["word", "piece", "symbol"]
    assert out["exact"] == [1, 0, 1] and out["word_start"] == [1, 0, 0] and out["freq_bin"] == [5, 0, 2]
    assert [strings.items[k] for k in out["target"]] == ["b", "c", "b"]
    assert out["loss"]["global"] == [1.23, 0.01, 2.0] and out["kl"]["native"] == [0.0, 0.13, 4.0]
    top = out["top"]["global"]
    assert len(top) == 3 * 6
    assert [strings.items[k] for k in top[0:6:2]] == ["b", "x", "y"] and top[1:6:2] == [91, 5, 0]
    bad = toy_scores()
    bad["top_text"]["global"] = bad["top_text"]["global"][:2]
    with pytest.raises(ExportError, match="predictions for 2 tokens"):
        encode_direction(bad, ("native", "global"), StringTable())


def test_passages_are_added_in_order_until_the_file_is_full():
    def maker(k):
        return lambda strings: {"doc_id": f"d{k}", "text": "x" * 200, "s": strings.index(f"only-{k}")}

    body, strings = passages_body("wiki_en", ["native"], available=5)
    empty = len(dumps(body).encode())
    size = fill_passages(body, strings, (maker(k) for k in range(5)), limit=empty + 600)
    assert [p["doc_id"] for p in body["passages"]] == ["d0", "d1"]
    assert strings.items == ["only-0", "only-1"]                  # the passage that did not fit left nothing behind
    assert size == len(dumps(body).encode()) < empty + 600
    body, strings = passages_body("wiki_en", ["native"], available=5)
    fill_passages(body, strings, (maker(k) for k in range(5)))
    assert len(body["passages"]) == 5 and body["available"] == 5


def test_licence_labels_and_credits():
    assert licence_label("cc-by-sa-3.0, gfdl") == "CC BY-SA 3.0, GFDL"
    assert licence_label("a licence nobody listed") == "a licence nobody listed"
    doc = {"source": "wikimedia/wikipedia:20231101.en", "source_row": 3151, "licence": "cc-by-sa-3.0, gfdl"}
    wiki = credit(doc, {"title": "Athletics", "url": "https://en.wikipedia.org/wiki/Athletics"})
    assert wiki == {"label": "English Wikipedia, dump of 1 November 2023", "source": doc["source"], "row": 3151,
                    "licence": "CC BY-SA 3.0, GFDL", "title": "Athletics", "url": "https://en.wikipedia.org/wiki/Athletics"}
    poem = credit({"source": "biglam/gutenberg-poetry-corpus", "source_row": 9, "licence": "cc0-1.0"}, {"gutenberg_id": 1855})
    assert poem["title"] == "Project Gutenberg ebook 1855" and poem["url"] == "https://www.gutenberg.org/ebooks/1855"
    plain = credit({"source": "made up", "source_row": 0, "licence": "none"}, None, note="A note.")
    assert plain == {"label": "made up", "source": "made up", "row": 0, "licence": "none", "note": "A note."}
    assert export_site.class_note("dialogue") == "SODA dialogues are machine-generated." and export_site.class_note("punct") == ""
    # A generated class has one source name, whatever an earlier corpus stage called it.
    assert export_site.source_name("generated") == export_site.source_name("generated (an earlier name)") == "generated by lir corpus"
    assert export_site.source_name("allenai/soda") == "allenai/soda"


def test_credit_fields_are_read_once_and_then_kept(tmp_path, monkeypatch):
    shutil.copy(REPO_CONFIG, tmp_path / "config.yaml")
    cfg = load_config(tmp_path / "config.yaml")
    cfg.run_dir.mkdir(parents=True)
    docs = pd.DataFrame({
        "class": ["wiki_en", "wiki_en", "poetry", "math"], "doc_id": ["w1", "w2", "p1", "m1"],
        "source_row": [2, 4, 3, 0], "source": ["s"] * 4, "licence": ["l"] * 4,
    })
    calls = []

    def resolve(source, revision):
        calls.append((source.repo, revision))
        return type("Resolved", (), {"files": (source.name,)})()

    def rows(files, columns):
        for index in range(6):
            yield index, {"title": f"T{index}", "url": f"https://example.invalid/{index}", "gutenberg_id": 100 + index}

    monkeypatch.setattr("lir.corpus.resolve_source", resolve)
    monkeypatch.setattr("lir.corpus.iter_rows", rows)
    fields = fetch_credit_fields(cfg, docs)
    assert fields == {"w1": {"title": "T2", "url": "https://example.invalid/2"}, "w2": {"title": "T4", "url": "https://example.invalid/4"},
                      "p1": {"gutenberg_id": 103}}
    assert [repo for repo, _ in calls] == ["wikimedia/wikipedia", "biglam/gutenberg-poetry-corpus"]        # math needs none
    assert all(revision == cfg["corpus"]["revisions"][repo] for repo, revision in calls)                    # the pinned commits

    calls.clear()
    assert credit_fields(cfg, docs, QUIET) == fields and len(calls) == 2
    assert credit_fields(cfg, docs, QUIET) == fields and len(calls) == 2                                   # the second time from disk

    def short(files, columns):
        yield 0, {"title": "T0", "url": "u", "gutenberg_id": 1}

    monkeypatch.setattr("lir.corpus.iter_rows", short)
    with pytest.raises(ExportError, match="has no row for"):
        fetch_credit_fields(cfg, docs)


# --------------------------------------------------------------------------- the stage, on a tiny model


def toy_credits(cfg, docs):
    """Stands in for the read of titles and links from the pinned Wikipedia dump, so that no test needs the network."""
    return {doc_id: {"title": f"Toy article {row}", "url": f"https://en.wikipedia.org/wiki/Toy_{row}"}
            for doc_id, row, cls in zip(docs["doc_id"], docs["source_row"], docs["class"]) if cls == "wiki_en"}


@pytest.fixture
def exported(tmp_path, monkeypatch):
    cfg, _ = _toy_run(tmp_path, monkeypatch, GROUPS)
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    maps.run(cfg, echo=QUIET)
    for direction in DIRECTIONS:
        evaluate.run(cfg, direction, echo=QUIET)
    analyze.run(cfg, echo=QUIET)
    monkeypatch.setattr("lir.models.load_tokenizer", lambda hf, revision: ToyDecoder())
    monkeypatch.setattr("lir.export_site.fetch_credit_fields", toy_credits)
    out = tmp_path / "data"
    record = export_site.run(cfg, out=out, echo=QUIET)
    return cfg, out, record


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_export_writes_a_summary_and_only_gallery_passages(exported):
    cfg, out, record = exported
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.json")) == ["passages/wiki_en.json", "summary.json"]
    assert record["classes"] == ["wiki_en"] and record["passages"] == {"wiki_en": 4}
    summary = read(out / "summary.json")
    assert [d["id"] for d in summary["directions"]] == list(DIRECTIONS)
    assert [(c["id"], c["gallery"]) for c in summary["classes"]] == [("web", False), ("wiki_en", True)]
    assert summary["passages"]["wiki_en"]["passages"] == 4 and summary["passages"]["wiki_en"]["available"] == 4
    assert summary["conditions"] == list(cfg["evaluate"]["conditions"])
    # No word of a class outside the gallery reaches the site.
    corpus = pd.read_parquet(cfg.run_dir / "corpus.parquet")
    everything = "".join(p.read_text(encoding="utf-8") for p in out.rglob("*.json"))
    for text in corpus[corpus["class"] == "web"]["text"]:
        assert text not in everything
    for text in corpus[(corpus["class"] == "wiki_en") & (corpus["split"] == "eval")]["text"]:
        assert text in everything
    for passage in read(out / "passages" / "wiki_en.json")["passages"]:
        row = passage["credit"]["row"]
        assert passage["credit"]["title"] == f"Toy article {row}" and passage["credit"]["url"].endswith(f"/Toy_{row}")


def test_the_summary_tables_are_the_analysis_tables(exported):
    cfg, out, _ = exported
    summary = read(out / "summary.json")
    for name in export_site.SUMMARY_TABLES:
        table = summary["tables"][name]
        frame = pd.read_csv(cfg.run_dir / "results" / "tables" / f"{name}.csv")
        assert table["columns"] == list(frame.columns) and len(table["rows"]) == len(frame)
        for column in frame.columns:
            got = [row[table["columns"].index(column)] for row in table["rows"]]
            want = frame[column].tolist()
            if frame[column].dtype.kind == "f":
                np.testing.assert_allclose([np.nan if v is None else v for v in got], want, rtol=1e-5, atol=1e-12, equal_nan=True)
            else:
                assert got == want
    decision = pd.read_csv(cfg.run_dir / "results" / "tables" / "decision.csv").set_index("direction")
    for d in summary["directions"]:
        assert d["verdict"] == decision.loc[d["id"], "verdict"]
        assert len(d["one_key_classes"]) == decision.loc[d["id"], "one_key_count"]
    assert summary["rule"]["one_key_share"] == analyze.ONE_KEY_SHARE and summary["rule"]["keyring_classes"] == analyze.KEYRING_CLASSES


def test_every_passage_token_matches_the_token_table(exported):
    cfg, out, _ = exported
    body = read(out / "passages" / "wiki_en.json")
    strings, conditions = body["strings"], body["conditions"]
    assert conditions == list(cfg["evaluate"]["conditions"]) and body["token_classes"] == list(TOKEN_CLASSES)
    for passage in body["passages"]:
        assert passage["credit"]["label"] and passage["credit"]["licence"]
        assert sorted(passage["directions"]) == sorted(DIRECTIONS)
        for direction, part in passage["directions"].items():
            rows = read_table(cfg, direction=direction)
            rows = rows[rows["doc_id"] == passage["doc_id"]].sort_values("pos")
            preds = read_table(cfg, "gallery", direction=direction)
            preds = preds[preds["doc_id"] == passage["doc_id"]]
            n = len(rows)
            assert n > 0 and part["pos"] == rows["pos"].tolist()
            assert part["start"] == rows["char_start"].tolist() and part["end"] == rows["char_end"].tolist()
            assert [TOKEN_CLASSES[k] for k in part["token_class"]] == rows["token_class"].tolist()
            assert part["exact"] == rows["exact"].astype(int).tolist() and part["freq_bin"] == rows["freq_bin"].tolist()
            assert [strings[k] for k in part["target"]] == [f"<{i}>" for i in rows["next_token_id"]]
            for a, b in zip(part["start"], part["end"]):
                assert passage["text"][a:b].strip()                              # a token's text is the passage at its span
            for name in conditions:
                np.testing.assert_allclose(part["loss"][name], rows[f"loss_{name}"], atol=0.0051)
                np.testing.assert_allclose(part["kl"][name], rows[f"kl_{name}"], atol=0.0051)
                top = part["top"][name]
                own = preds[preds["condition"] == name].sort_values("pos")
                assert len(top) == 6 * n
                assert [strings[k] for k in top[0::6]] == [f"<{i}>" for i in own["id_1"]]
                np.testing.assert_allclose(top[1::6], 100 * own["p_1"], atol=0.51)


def test_a_rerun_writes_the_same_bytes_and_clears_stale_files(exported, monkeypatch):
    cfg, out, _ = exported
    before = {p.name: p.read_bytes() for p in out.rglob("*.json")}
    (out / "passages" / "web.json").write_text("{}")
    export_site.run(cfg, out=out, echo=QUIET)
    assert {p.name: p.read_bytes() for p in out.rglob("*.json")} == before
    assert "export_site" in json.loads((cfg.run_dir / "manifest.json").read_text())["stages"]
    # The released copy of the manifest does not change when the export reruns.
    released = (cfg.run_dir / "results" / "manifest.json").read_bytes()
    analyze.run(cfg, echo=QUIET)
    assert (cfg.run_dir / "results" / "manifest.json").read_bytes() == released


def test_export_refuses_a_gallery_table_with_a_class_that_may_not_be_shown(exported):
    cfg, out, _ = exported
    path = cfg.run_dir / "results" / evaluate.TABLES["gallery"]
    table = pd.read_parquet(path)
    table.loc[table.index[:10], "class"] = "web"
    table.to_parquet(path)
    with pytest.raises(ExportError, match="may not be shown"):
        export_site.run(cfg, out=out, echo=QUIET)


def test_export_fails_cleanly_before_the_analysis(tmp_path):
    cfg_path = shutil.copy(REPO_CONFIG, tmp_path / "config.yaml")
    result = CliRunner().invoke(app, ["export-site", "--config", str(cfg_path), "--out", str(tmp_path / "data")])
    assert result.exit_code == 1
    assert "export-site failed" in result.output and "lir analyze" in result.output
    assert not (tmp_path / "data").exists() and not (tmp_path / "runs").exists()


# --------------------------------------------------------------------------- the real run


@pytest.fixture(scope="module")
def site_data():
    if not (SITE_DATA / "summary.json").is_file():
        pytest.skip("`lir export-site` has not run for the real models")
    return read(SITE_DATA / "summary.json")


def test_site_every_file_is_under_the_limit(site_data):
    files = sorted(SITE_DATA.rglob("*.json"))
    assert [p.relative_to(SITE_DATA).as_posix() for p in files] == sorted(
        ["summary.json", *(entry["file"] for entry in site_data["passages"].values())])
    for path in files:
        assert path.stat().st_size < MAX_FILE_BYTES, path.name


def test_site_shows_gallery_classes_only_each_passage_with_a_credit(site_data):
    cfg = load_config(REPO_CONFIG)
    assert list(site_data["passages"]) == [c for c in cfg["corpus"]["classes"] if c in GALLERY_CLASSES]
    for cls, entry in site_data["passages"].items():
        body = read(SITE_DATA / entry["file"])
        assert body["class"] == cls and len(body["passages"]) == entry["passages"] >= 1
        assert entry["passages"] <= entry["available"] <= cfg["evaluate"]["gallery_docs_per_class"]
        for passage in body["passages"]:
            credit_ = passage["credit"]
            assert passage["doc_id"].startswith(f"{cls}-")
            assert credit_["label"] and credit_["licence"] and credit_["source"]
            if cls in ("wiki_en", "french"):
                assert credit_["title"] and credit_["url"].startswith(("https://en.wikipedia.org/", "https://fr.wikipedia.org/"))
            if cls == "poetry":
                assert credit_["url"].startswith("https://www.gutenberg.org/ebooks/")
            if cls == "dialogue":
                assert "machine-generated" in credit_["note"]
            assert sorted(passage["directions"]) == sorted(d["id"] for d in site_data["directions"])


def test_site_summary_is_the_analysis_as_committed(site_data):
    cfg = load_config(REPO_CONFIG)
    tables = cfg.run_dir / "results" / "tables"
    ledger = pd.read_csv(tables / "ledger.csv")
    got = site_data["tables"]["ledger"]
    assert got["columns"] == list(ledger.columns) and len(got["rows"]) == len(ledger)
    np.testing.assert_allclose([row[got["columns"].index("nats")] for row in got["rows"]], ledger["nats"], rtol=1e-5, atol=1e-9)
    decision = pd.read_csv(tables / "decision.csv").set_index("direction")
    assert {d["id"]: d["verdict"] for d in site_data["directions"]} == decision["verdict"].to_dict()
    assert analyze.rule_block((REPO_CONFIG.parent / analyze.FINDINGS).read_text()) == site_data["rule"]["text"]
