"""Live mode (M7): ``lir serve`` scores a text the way the eval run scores a document, for this machine only.

The translator runs on the tiny random model that plays both roles. The server
is started on a free local port and spoken to over a real socket.
"""

import http.client
import json
import threading

import numpy as np
import pandas as pd
import pytest

from conftest import _toy_run, make_lm
from lir import evaluate, export_site, extract, maps, serve
from lir.evaluate import DIRECTIONS, TOP_K, read_table
from lir.serve import LIVE_LABEL, MAX_BODY_BYTES, RequestError, ServeError, Translator, is_local_name, is_local_origin

QUIET = lambda line: None  # noqa: E731
GROUPS = {("web", "fit"): 10, ("web", "eval"): 3, ("web", "validation"): 4, ("wiki_en", "fit"): 6, ("wiki_en", "eval"): 3}
LOCAL_ORIGIN = "http://localhost:5173"


@pytest.fixture
def live(tmp_path, monkeypatch):
    """A toy run that has been scored, and a translator loaded from it."""
    cfg, model = _toy_run(tmp_path, monkeypatch, GROUPS)
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    maps.run(cfg, echo=QUIET)
    for direction in DIRECTIONS:
        evaluate.run(cfg, direction, echo=QUIET)
    monkeypatch.setattr(serve, "load_lm", lambda entry, role, device=None: make_lm(model, role))
    translator = Translator(cfg, echo=QUIET)
    yield cfg, translator
    translator.close()


def eval_doc(cfg, cls):
    corpus = pd.read_parquet(cfg.run_dir / "corpus.parquet")
    row = corpus[(corpus["class"] == cls) & (corpus["split"] == "eval")].iloc[0]
    return row["doc_id"], row["text"]


# --------------------------------------------------------------------------- the translator


def test_a_live_passage_has_the_gallery_shape(live):
    cfg, translator = live
    _, text = eval_doc(cfg, "wiki_en")
    body = translator.translate(text, cls="wiki_en")
    blank, _ = export_site.passages_body("wiki_en", translator.conditions, 1)
    assert set(body) == set(blank)
    assert body["class"] == "wiki_en" and body["available"] == 1 and len(body["passages"]) == 1
    assert "otherdoc" not in body["conditions"] and body["conditions"][0] == "native"
    assert set(body["conditions"]) == set(cfg["evaluate"]["conditions"]) - {"otherdoc"}
    passage = body["passages"][0]
    assert set(passage) == {"doc_id", "text", "credit", "directions"}
    assert passage["text"] == text and passage["credit"]["label"] == LIVE_LABEL
    assert list(passage["directions"]) == list(DIRECTIONS)
    for columns in passage["directions"].values():
        n = len(columns["pos"])
        assert n > 0
        for name in ("start", "end", "token_class", "freq_bin", "exact", "word_start", "target"):
            assert len(columns[name]) == n
        for name in body["conditions"]:
            assert len(columns["loss"][name]) == len(columns["kl"][name]) == n
            assert len(columns["top"][name]) == n * TOP_K * 2
            assert max(columns["top"][name]) < max(len(body["strings"]), 101)
        assert columns["kl"]["native"] == [0.0] * n
    json.loads(export_site.dumps(body))      # no value the site cannot parse


def test_a_live_passage_equals_the_eval_run_for_the_same_document(live):
    cfg, translator = live
    tokens = read_table(cfg)
    for cls in ("web", "wiki_en"):
        doc_id, text = eval_doc(cfg, cls)
        passage = translator.translate(text, cls=cls)["passages"][0]
        for direction in DIRECTIONS:
            rows = tokens[(tokens["direction"] == direction) & (tokens["doc_id"] == doc_id)].sort_values("pos")
            columns = passage["directions"][direction]
            assert columns["pos"] == rows["pos"].tolist()
            assert columns["start"] == rows["char_start"].tolist() and columns["end"] == rows["char_end"].tolist()
            assert columns["exact"] == rows["exact"].astype(int).tolist()
            assert columns["freq_bin"] == rows["freq_bin"].tolist()
            for name in translator.conditions:
                # The file keeps two decimals, so a value can differ from the table's by a rounding step.
                np.testing.assert_allclose(columns["loss"][name], rows[f"loss_{name}"], atol=0.011)
                np.testing.assert_allclose(columns["kl"][name], rows[f"kl_{name}"], atol=0.011)


def test_one_direction_can_be_asked_for(live):
    cfg, translator = live
    _, text = eval_doc(cfg, "web")
    passage = translator.translate(text, directions=["B2A"])["passages"][0]
    assert list(passage["directions"]) == ["B2A"]


def test_text_that_cannot_be_scored_is_refused(live):
    cfg, translator = live
    for text, cls, directions, status in [
        ("", None, None, 422),
        ("   \n ", None, None, 422),
        ("w1", None, None, 422),
        ("w1 w2 w3 w4", "poetry", None, 400),
        ("w1 w2 w3 w4", None, ["A2C"], 400),
    ]:
        with pytest.raises(RequestError) as caught:
            translator.translate(text, cls=cls, directions=directions)
        assert caught.value.status == status


def test_long_text_is_scored_up_to_the_run_token_limit(live):
    cfg, translator = live
    limit = translator.max_tokens["B"]
    text = " ".join(f"w{k % 60}" for k in range(limit + 40))
    passage = translator.translate(text, directions=["A2B"])["passages"][0]
    columns = passage["directions"]["A2B"]
    assert passage["text"] == text
    assert columns["pos"][-1] == limit - 2      # the last token read has no next token inside the limit


def test_the_translator_needs_a_fitted_run(tmp_path, monkeypatch):
    cfg, model = _toy_run(tmp_path, monkeypatch, GROUPS)
    monkeypatch.setattr(serve, "load_lm", lambda entry, role, device=None: pytest.fail("a model was loaded before the maps were checked"))
    with pytest.raises(ServeError, match="lir fit"):
        Translator(cfg, echo=QUIET)


def test_a_model_at_another_commit_is_refused(tmp_path, monkeypatch):
    cfg, model = _toy_run(tmp_path, monkeypatch, GROUPS)
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    maps.run(cfg, echo=QUIET)

    def other(entry, role, device=None):
        lm = make_lm(model, role)
        lm.commit = "another"
        return lm

    monkeypatch.setattr(serve, "load_lm", other)
    with pytest.raises(ServeError, match="commit"):
        Translator(cfg, echo=QUIET)


# --------------------------------------------------------------------------- the server


def test_only_local_names_and_origins_count_as_local():
    for host in ("127.0.0.1:8765", "localhost:8765", "localhost", "[::1]:8765"):
        assert is_local_name(host)
    for host in (None, "", "example.com", "example.com:8765", "127.0.0.1.example.com", "localhost.example.com:80"):
        assert not is_local_name(host)
    for origin in ("http://localhost:5173", "http://127.0.0.1:4173", "http://[::1]:5173", "https://localhost"):
        assert is_local_origin(origin)
    for origin in (None, "", "null", "https://example.com", "http://localhost.example.com", "file://", "http://127.0.0.1.example.com:80"):
        assert not is_local_origin(origin)


class Recorder:
    """Stands in for the translator: it counts the calls that reach it."""

    def __init__(self, translator):
        self.translator, self.calls = translator, []

    def translate(self, text, cls=None, directions=None):
        self.calls.append((text, cls, directions))
        return self.translator.translate(text, cls=cls, directions=directions)

    def describe(self):
        return self.translator.describe()


@pytest.fixture
def server(live):
    cfg, translator = live
    recorder = Recorder(translator)
    lines = []
    httpd = serve.make_server(recorder, port=0, echo=lines.append)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield cfg, recorder, httpd.server_address[1], lines
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def ask(port, method, path, body=None, headers=None):
    """One request over a real socket. Returns the status, the headers and the parsed JSON body."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        raw = response.read()
        return response.status, dict(response.getheaders()), json.loads(raw) if raw else None
    finally:
        connection.close()


def test_post_translate_answers_with_a_passage(server):
    cfg, recorder, port, lines = server
    _, text = eval_doc(cfg, "wiki_en")
    status, headers, body = ask(
        port, "POST", "/translate?class=wiki_en", text.encode("utf-8"),
        {"Content-Type": "text/plain; charset=utf-8", "Origin": LOCAL_ORIGIN},
    )
    assert status == 200
    assert headers["Content-Type"].startswith("application/json")
    assert headers["Access-Control-Allow-Origin"] == LOCAL_ORIGIN and headers["Cache-Control"] == "no-store"
    assert body["passages"][0]["text"] == text and list(body["passages"][0]["directions"]) == list(DIRECTIONS)
    assert recorder.calls == [(text, "wiki_en", None)]
    # The spec's call: a text body and nothing else.
    status, headers, bare = ask(port, "POST", "/translate", text.encode("utf-8"))
    assert status == 200 and bare["class"] == "web" and "Access-Control-Allow-Origin" not in headers
    status, _, one = ask(port, "POST", "/translate?direction=B2A", text.encode("utf-8"))
    assert status == 200 and list(one["passages"][0]["directions"]) == ["B2A"]
    # The log names the request and never the text.
    assert lines and all(text[:20] not in line for line in lines)


def test_requests_from_elsewhere_are_refused_before_any_work(server):
    cfg, recorder, port, lines = server
    text = b"w1 w2 w3 w4 w5"
    status, headers, body = ask(port, "POST", "/translate", text, {"Origin": "https://example.com"})
    assert status == 403 and "error" in body and "Access-Control-Allow-Origin" not in headers
    status, _, _ = ask(port, "POST", "/translate", text, {"Host": "example.com"})
    assert status == 403
    status, headers, _ = ask(port, "OPTIONS", "/translate", headers={"Origin": "https://example.com"})
    assert status == 403 and "Access-Control-Allow-Origin" not in headers
    assert recorder.calls == []


def test_bad_requests_get_a_status_and_a_reason(server):
    cfg, recorder, port, lines = server
    status, _, body = ask(port, "POST", "/translate", b"x" * (MAX_BODY_BYTES + 1))
    assert status == 413 and str(MAX_BODY_BYTES) in body["error"]
    status, _, body = ask(port, "POST", "/translate", b"\xff\xfe\xfa")
    assert status == 400 and "UTF-8" in body["error"]
    status, _, body = ask(port, "POST", "/elsewhere", b"w1 w2 w3")
    assert status == 404
    status, _, body = ask(port, "GET", "/translate")
    assert status == 404
    assert recorder.calls == []
    status, _, body = ask(port, "POST", "/translate", b"")
    assert status == 422 and "empty" in body["error"]
    status, _, body = ask(port, "POST", "/translate?class=poetry", b"w1 w2 w3 w4")
    assert status == 400 and "poetry" in body["error"]


def test_health_and_preflight(server):
    cfg, recorder, port, lines = server
    status, _, body = ask(port, "GET", "/health")
    assert status == 200 and body["ok"] is True
    assert body["directions"] == list(DIRECTIONS) and body["classes"] == ["web", "wiki_en"]
    assert "otherdoc" not in body["conditions"]
    status, headers, body = ask(port, "OPTIONS", "/translate", headers={"Origin": LOCAL_ORIGIN})
    assert status == 204 and body is None
    assert headers["Access-Control-Allow-Origin"] == LOCAL_ORIGIN and "POST" in headers["Access-Control-Allow-Methods"]


def test_an_unexpected_error_does_not_stop_the_server(server):
    cfg, recorder, port, lines = server

    def broken(text, cls=None, directions=None):
        raise RuntimeError("secret detail")

    working = recorder.translate
    recorder.translate = broken
    status, _, body = ask(port, "POST", "/translate", b"w1 w2 w3 w4")
    assert status == 500 and "RuntimeError" in body["error"] and "secret detail" not in body["error"]
    recorder.translate = working
    status, _, _ = ask(port, "POST", "/translate", b"w1 w2 w3 w4 w5 w6")
    assert status == 200
