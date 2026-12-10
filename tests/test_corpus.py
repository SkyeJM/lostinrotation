"""The corpus stage (M1).

The first part tests the rules on synthetic rows and toy tokenizers, with no
network. The last part is the M1 acceptance check on the corpus that
``lir corpus`` wrote; it skips when that file does not exist yet.
"""

import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from lir import corpus as C
from lir.config import load_config

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


class WordTokenizer:
    """One token for the start prefix, then one per word."""

    pattern = r"\S+"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        spans = [(0, 1)] + [(m.start(), m.end()) for m in re.compile(self.pattern).finditer(text, 1)]
        return {"input_ids": list(range(len(spans))), "offset_mapping": spans}


class CharTokenizer(WordTokenizer):
    """One token for the start prefix, then one per visible character."""

    pattern = r"\S"


LIMITS = C.Limits(min_chars=20, max_chars=60, max_tokens=256)
WORDS = " ".join(f"word{i:02d}" for i in range(40))  # 40 words of 6 characters


# --------------------------------------------------------------------------- length rules


@pytest.mark.parametrize(
    "text, limit, boundary, expected",
    [
        ("alpha beta", 20, None, "alpha beta"),          # short enough: unchanged
        ("alpha beta gamma", 10, None, "alpha beta"),    # the limit falls on whitespace
        ("alpha beta gamma", 8, None, "alpha"),          # the limit falls inside a word
        ("alpha   beta", 7, None, "alpha"),              # a run of whitespace goes with the cut
        ("alphabetagamma", 8, None, None),               # no place to cut
        ("a b|c d|e", 6, "|", "a b"),                    # only the given boundary counts
        ("a b|c d|e", 7, "|", "a b|c d"),
    ],
)
def test_cut_at_boundary(text, limit, boundary, expected):
    assert C.cut_at_boundary(text, limit, boundary) == expected


def test_prepare_skips_short_documents():
    assert C.prepare("  too short  ", LIMITS, [WordTokenizer()]) == (None, "short")


def test_prepare_cuts_characters_at_a_word_end():
    text, note = C.prepare("\n\n" + WORDS + "\n", LIMITS, [WordTokenizer()])
    assert note == "ok"
    assert len(text) <= LIMITS.max_chars
    assert WORDS.startswith(text) and WORDS[len(text)] == " "
    assert text == " ".join(f"word{i:02d}" for i in range(8))  # 8 words and 7 spaces: 55 characters


def test_prepare_counts_the_start_position_in_the_token_limit():
    limits = C.Limits(min_chars=20, max_chars=1200, max_tokens=11)
    text, note = C.prepare(WORDS, limits, [WordTokenizer()])
    assert note == "token_cut"
    assert len(text.split()) == 10  # ten words plus the start position make eleven tokens


def test_prepare_obeys_the_stricter_tokenizer():
    limits = C.Limits(min_chars=20, max_chars=1200, max_tokens=31)
    for order in ([WordTokenizer(), CharTokenizer()], [CharTokenizer(), WordTokenizer()]):
        text, note = C.prepare(WORDS, limits, order)
        assert note == "token_cut"
        assert text == " ".join(f"word{i:02d}" for i in range(5))  # 30 visible characters
        assert len(CharTokenizer()("\n" + text)["input_ids"]) <= limits.max_tokens


def test_prepare_skips_what_the_token_cut_leaves_too_short():
    limits = C.Limits(min_chars=40, max_chars=1200, max_tokens=4)
    assert C.prepare(WORDS, limits, [WordTokenizer()]) == (None, "short_after_token_cut")


# --------------------------------------------------------------------------- punct


def test_punct_documents_are_seeded_and_independent():
    args = (C.PLACEHOLDER_ALPHABET, 0)
    first = C.punct_document(*args, 5, (40, 60))
    assert first == C.punct_document(*args, 5, (40, 60))
    assert first != C.punct_document(*args, 6, (40, 60))
    assert first != C.punct_document(C.PLACEHOLDER_ALPHABET, 1, 5, (40, 60))


def test_punct_phrases_follow_the_three_families():
    alphabet = C.PLACEHOLDER_ALPHABET
    families = Counter()
    for index in range(200):
        phrases = C.punct_document(alphabet, 0, index, (40, 60)).split(" ")
        assert 40 <= len(phrases) <= 60
        for phrase in phrases:
            assert set(phrase) <= set(alphabet)
            kinds = set(phrase)
            is_run = len(kinds) == 1 and 2 <= len(phrase) <= 8
            is_alternation = (
                len(kinds) == 2 and 4 <= len(phrase) <= 12 and all(phrase[k] == phrase[k % 2] for k in range(len(phrase)))
            )
            is_walk = 3 <= len(phrase) <= 12
            assert is_run or is_alternation or is_walk
            families["run" if is_run else "alternation" if is_alternation else "walk"] += 1
    total = sum(families.values())
    # Each family is drawn a third of the time. A walk can pass for a run or an alternation, but rarely.
    assert all(0.28 < families[name] / total < 0.39 for name in ("run", "alternation", "walk")), families


def test_punct_uses_newlines_when_the_alphabet_holds_a_space():
    alphabet = " .,!?~-:;*"
    assert C.punct_separator(alphabet) == "\n"
    document = C.punct_document(alphabet, 0, 0, (40, 60))
    assert 40 <= len(document.split("\n")) <= 60
    assert C.punct_separator(C.PLACEHOLDER_ALPHABET) == " "


def test_read_alphabet(tmp_path):
    path = tmp_path / "alphabet.txt"
    assert C.read_alphabet(path) == (C.PLACEHOLDER_ALPHABET, True)
    path.write_text("abcdefghij\n")
    assert C.read_alphabet(path) == ("abcdefghij", False)
    path.write_text("a b c d e f g h i j\n")  # the spaced form the spec uses to print the placeholder
    assert C.read_alphabet(path) == ("abcdefghij", False)
    path.write_text(" bcdefghij")  # a space may be one of the ten
    assert C.read_alphabet(path) == (" bcdefghij", False)
    for bad in ("abcdefghi\n", "abcdefghijk\n", "aacdefghij\n", "abcde\nfghij\n"):
        path.write_text(bad)
        with pytest.raises(C.CorpusError):
            C.read_alphabet(path)


# --------------------------------------------------------------------------- candidates and renderers


def _rows(records, start=0):
    return ((start + i, record) for i, record in enumerate(records))


def test_structured_documents_alternate_json_lines_and_csv():
    records = [("Ada, Countess", "P19", "London"), ("Hohenwestedt", "P17", "Germany")]
    as_json = C.render_structured(records, 0)
    assert [json.loads(line) for line in as_json.split("\n")] == [
        {"subject": "Ada, Countess", "relation": "P19", "object": "London"},
        {"subject": "Hohenwestedt", "relation": "P17", "object": "Germany"},
    ]
    as_csv = C.render_structured(records, 1)
    assert list(csv.reader(io.StringIO(as_csv))) == [["subject", "relation", "object"], *map(list, records)]
    assert C.render_structured(records, 2) == as_json


def test_structured_candidates_take_eight_records_after_the_offset():
    records = [
        {"requested_rewrite": {"subject": f"s{i}", "relation_id": f"P{i}", "target_true": {"str": f"o{i}"}, "target_new": {"str": "x"}}}
        for i in range(30)
    ]
    candidates = list(C.structured_candidates(_rows(records), offset=5))
    assert [c.row for c in candidates] == [5, 13, 21]
    assert candidates[0].payload[0] == ("s5", "P5", "o5")
    assert all(len(c.payload) == C.RECORDS_PER_DOC for c in candidates)


def test_poetry_candidates_stay_inside_one_book():
    lines = [{"line": f"a{i}", "gutenberg_id": 1} for i in range(40)]
    lines += [{"line": f"b{i}", "gutenberg_id": 2} for i in range(50)]
    lines += [{"line": f"c{i}", "gutenberg_id": 3} for i in range(10)]

    plain = list(C.poetry_candidates(_rows(lines), offset=4, lead=0))
    assert [(c.row, c.work, len(c.payload)) for c in plain] == [(4, 1, 16), (20, 1, 16), (40, 2, 16), (56, 2, 16), (72, 2, 16)]
    assert plain[0].payload[0] == "a4" and plain[2].payload[0] == "b0"

    led = list(C.poetry_candidates(_rows(lines), offset=4, lead=20))
    assert [(c.row, c.work) for c in led] == [(20, 1), (60, 2)]  # book 3 is shorter than the lead


def test_dialogue_and_plain_candidates():
    record = {"speakers": ["Ada", "Bo"], "dialogue": ["Hello.", "Hi there."]}
    assert C.render_dialogue(record) == "Ada: Hello.\nBo: Hi there."
    rows = [{"repository_name": "r", "func_code_string": f"def f{i}(): pass"} for i in range(5)]
    got = list(C.class_candidates("code", _rows(rows), offset=3, one_per_work=True))
    assert [(c.row, c.work, c.payload) for c in got] == [(3, "r", "def f3(): pass"), (4, "r", "def f4(): pass")]


# --------------------------------------------------------------------------- one class


def _candidates(n, work=lambda i: None, text=lambda i: f"document number {i:04d} " + "x" * 10):
    return [C.Candidate(100 + i, work(i), text(i)) for i in range(n)]


def _build(candidates, quotas, **kwargs):
    return C.build_class("web", candidates, quotas, LIMITS, [WordTokenizer()], source="src", licence="lic", **kwargs)


def test_build_class_fills_splits_in_order():
    docs, stats = _build(_candidates(20), {"fit": 3, "eval": 3, "validation": 2})
    assert [d.split for d in docs] == ["fit"] * 3 + ["eval"] * 3 + ["validation"] * 2
    assert [d.source_row for d in docs] == list(range(100, 108))
    assert docs[0].doc_id == "web-0000100" and docs[0].source == "src" and docs[0].licence == "lic"
    assert stats["candidates"] == 8  # it stops reading once the last split is full


def test_build_class_skips_short_and_repeated_documents():
    texts = ["tiny", "a" * 30 + " first", "a" * 30 + " first", "b" * 30 + " second"]
    docs, stats = _build(_candidates(4, text=lambda i: texts[i]), {"fit": 1, "eval": 1})
    assert [d.source_row for d in docs] == [101, 103]
    assert stats["skipped_short"] == 1 and stats["skipped_duplicate"] == 1


def test_build_class_caps_documents_per_work():
    candidates = _candidates(12, work=lambda i: i // 4)  # three works, four candidates each
    docs, stats = _build(candidates, {"fit": 2, "eval": 1}, max_per_work=1)
    assert [d.source_row for d in docs] == [100, 104, 108]
    assert stats["works"] == 3 and stats["skipped_work_full"] == 6
    uncapped, _ = _build(candidates, {"fit": 2, "eval": 1})
    assert [d.source_row for d in uncapped] == [100, 101, 102]


def test_build_class_passes_over_a_second_edition():
    # Work 1 opens with the passage already taken from work 0, so all of work 1 is passed over.
    texts = ["shared passage " + "x" * 20, "only in work 0 " + "x" * 20, "shared passage " + "x" * 20,
             "only in work 1 " + "x" * 20, "only in work 2 " + "x" * 20]
    candidates = [C.Candidate(100 + i, work, texts[i]) for i, work in enumerate([0, 0, 1, 1, 2])]
    docs, stats = _build(candidates, {"fit": 1, "eval": 1}, max_per_work=1)
    assert [d.source_row for d in docs] == [100, 104]
    assert stats["skipped_duplicate"] == 1 and stats["works"] == 2


def test_build_class_stops_when_the_source_runs_out():
    with pytest.raises(C.CorpusError, match="ran out after 4 of 6"):
        _build(_candidates(4), {"fit": 3, "eval": 3})


def test_write_corpus_gives_the_same_bytes_twice(tmp_path):
    docs, _ = _build(_candidates(10), {"fit": 4, "eval": 4})
    first = C.write_corpus(docs, tmp_path / "a" / "corpus.parquet")
    second = C.write_corpus(docs, tmp_path / "b" / "corpus.parquet")
    assert first == second
    table = pq.read_table(tmp_path / "a" / "corpus.parquet")
    assert table.column_names == ["class", "split", "doc_id", "source", "source_row", "licence", "text"]
    assert table.num_rows == 8


def test_check_corpus_catches_a_wrong_split_size():
    docs, _ = _build(_candidates(10), {"fit": 4, "eval": 4})
    C.check_corpus(docs, {"web": {"fit": 4, "eval": 4}}, LIMITS, [WordTokenizer()])
    with pytest.raises(C.CorpusError, match="split sizes"):
        C.check_corpus(docs, {"web": {"fit": 5, "eval": 3}}, LIMITS)
    with pytest.raises(C.CorpusError, match="ids repeat"):
        C.check_corpus(docs + docs[:1], {"web": {"fit": 4, "eval": 4}}, LIMITS)


# --------------------------------------------------------------------------- M1 acceptance, on the real corpus


@pytest.fixture(scope="module")
def built():
    cfg = load_config(REPO_CONFIG)
    path = cfg.run_dir / "corpus.parquet"
    if not path.is_file():
        pytest.skip("run `lir corpus` first")
    manifest = json.loads((cfg.run_dir / "manifest.json").read_text())
    return cfg, path, pq.read_table(path).to_pandas(), manifest


def test_accept_split_sizes(built):
    cfg, _, frame, _ = built
    settings = cfg["corpus"]
    counts = frame.groupby(["class", "split"]).size().to_dict()
    expected = {}
    for cls in settings["classes"]:
        expected[(cls, "fit")] = settings["fit_docs"]
        expected[(cls, "eval")] = settings["eval_docs"]
    expected[("web", "validation")] = settings["web_validation_docs"]
    assert counts == expected


def test_accept_no_document_in_two_splits(built):
    _, _, frame, _ = built
    assert frame["doc_id"].is_unique
    assert not frame.duplicated(["class", "text"]).any()
    assert not frame.duplicated(["class", "source_row"]).any()


def test_accept_length_rules(built):
    cfg, _, frame, _ = built
    lengths = frame["text"].str.len()
    assert lengths.min() >= cfg["corpus"]["min_chars"]
    assert lengths.max() <= cfg["corpus"]["max_chars"]
    assert (frame["text"] == frame["text"].str.strip()).all()


def test_accept_manifest_matches_the_file(built):
    _, path, frame, manifest = built
    stage = manifest["stages"]["corpus"]
    assert stage["corpus_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert stage["documents"] == len(frame)


def test_accept_every_source_has_a_licence(built):
    _, _, frame, manifest = built
    licences = manifest["licences"]
    for source, licence in frame.groupby("source")["licence"].first().items():
        assert licences.get(source) == licence, source
        assert licence and licence != C.LICENCE_MISSING, f"{source}: {licence}"
