"""Auxiliary command: live mode for the explorer, on this machine only.

Milestone M7. Spec: Explorer, "Live mode, local only". Command: ``lir serve``.

``POST /translate`` takes a text body and answers with one passage in the
gallery's JSON shape: a passage file as ``lir export-site`` writes it, holding
that one passage. The text is tokenized by both models, paired, translated by
the run's fitted maps and scored the way ``lir evaluate`` scores an eval
document, with the same functions. Two query parameters are optional:
``class`` picks whose ``local`` and ``flex`` maps are used (the first class by
default) and ``direction`` limits the answer to one direction (every direction
by default). ``otherdoc`` is left out: one text has no next document.

The server listens on 127.0.0.1 only and answers a browser only when the page
that asks was itself served from this machine. It stores nothing: no text is
written to disk or to the log, and the manifest is not touched. Both models
stay in memory while it runs, the one place where that rule is set aside.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Sequence
from urllib.parse import parse_qs, urlsplit

import numpy as np

from lir.config import MODEL_ROLES, Config
from lir.models import encode, load_lm, unload

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_BODY_BYTES = 20_000
LOCAL_NAMES = ("127.0.0.1", "localhost", "::1")
SKIPPED = ("otherdoc",)          # needs a next document, and live mode has one text
LIVE_ID = "live"
LIVE_LABEL = "Text sent to live mode"
LIVE_LICENCE = "not part of the corpus; nothing is stored"


class ServeError(RuntimeError):
    """The server cannot start: an earlier stage has not run, or a model is not the one the maps were fit on."""


class RequestError(ValueError):
    """A request that cannot be answered. ``status`` is the HTTP status to answer with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------- translation


class Translator:
    """Both models, the fitted maps and the controls of one run, ready to score a text."""

    def __init__(self, cfg: Config, device: str | None = None, echo: Callable[[str], None] = print) -> None:
        from lir.evaluate import DIRECTIONS, EvaluateError, check_inputs
        from lir.export_site import make_decoder
        from lir.extract import load_index
        from lir.features import frequency_bins
        from lir.manifest import frozen_settings, read_manifest
        from lir.maps import load_controls, load_map

        manifest = read_manifest(cfg)
        frozen = frozen_settings(cfg)
        stages = manifest.get("stages", {})
        self.cfg = cfg
        self.directions = [d for d in cfg["evaluate"]["directions"] if d in DIRECTIONS]
        if not self.directions:
            raise ServeError("evaluate.directions names no direction")
        try:
            for direction in self.directions:
                check_inputs(cfg, manifest, frozen, direction)
        except EvaluateError as err:
            raise ServeError(str(err)) from err
        self.conditions = [name for name in cfg["evaluate"]["conditions"] if name not in SKIPPED]
        if "native" not in self.conditions:
            raise ServeError("evaluate.conditions must include native: the KL is measured against it")
        fitted = [set(stages["fit"]["directions"][d]["classes"]) for d in self.directions]
        self.classes = [cls for cls in cfg["corpus"]["classes"] if all(cls in part for part in fitted)]
        if not self.classes:
            raise ServeError("no class has maps in every direction. Rerun `lir fit`.")
        self.roles = [role for role in MODEL_ROLES if any(role in DIRECTIONS[d] for d in self.directions)]
        self.layers = {role: int(frozen["layers"][role]) for role in self.roles}
        self.rules = {role: stages[f"extract_{role}"]["start_rule"] for role in self.roles}
        self.storage = {role: stages[f"extract_{role}"]["storage_dtype"] for role in self.roles}
        self.max_tokens = {role: int(stages[f"extract_{role}"]["max_tokens"]) for role in self.roles}
        self.bins = {}
        for role in {DIRECTIONS[d][1] for d in self.directions}:
            index = load_index(cfg, role)
            web_fit = index[(index["class"] == "web") & (index["split"] == "fit")]
            self.bins[role] = frequency_bins(web_fit["token_id"].to_numpy())
        self.controls = {d: load_controls(cfg, d) for d in self.directions}
        self.shared = {d: {name: load_map(cfg, d, name) for name in ("global", "pooled")} for d in self.directions}
        self._class_maps: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = threading.Lock()

        self.lms: dict[str, Any] = {}
        try:
            for role in self.roles:
                lm = load_lm(cfg["models"][role], role, device)
                self.lms[role] = lm
                recorded = manifest.get("models", {}).get(role, {})
                if recorded.get("commit") != lm.commit:
                    raise ServeError(f"model {role} is at commit {lm.commit}, and its states were stored from {recorded.get('commit')}")
                echo(f"  model {role}: {lm.hf} on {lm.device} in {lm.dtype}, block {self.layers[role]} of {lm.n_blocks}")
        except Exception:
            self.close()
            raise
        self.decoders = {role: make_decoder(self.lms[role].tokenizer) for role in self.roles}

    def close(self) -> None:
        for lm in self.lms.values():
            unload(lm)
        self.lms = {}

    def describe(self) -> dict[str, Any]:
        return {
            "ok": True, "run": self.cfg.run_id, "directions": list(self.directions), "classes": list(self.classes),
            "conditions": list(self.conditions), "max_body_bytes": MAX_BODY_BYTES,
            "max_tokens": {role: self.max_tokens[role] for role in self.roles},
        }

    def _maps(self, direction: str, cls: str) -> dict[str, Any]:
        from lir.maps import load_map

        key = (direction, cls)
        if key not in self._class_maps:
            self._class_maps[key] = {name: load_map(self.cfg, direction, name, cls) for name in ("local", "flex")}
        return {**self.shared[direction], **self._class_maps[key]}

    def translate(self, text: str, cls: str | None = None, directions: Sequence[str] | None = None) -> dict[str, Any]:
        """One text as a passage file with one passage, scored in the wanted directions."""
        from lir.export_site import encode_direction, passages_body
        from lir.extract import capture_layers

        cls = cls or self.classes[0]
        if cls not in self.classes:
            raise RequestError(400, f"unknown class {cls!r}; this run has maps for {', '.join(self.classes)}")
        wanted = list(directions) if directions else list(self.directions)
        for direction in wanted:
            if direction not in self.directions:
                raise RequestError(400, f"unknown direction {direction!r}; this run has {', '.join(self.directions)}")
        if not text.strip():
            raise RequestError(422, "the text is empty")
        with self._lock:
            encoded, states = {}, {}
            for role in self.roles:
                ids, spans = encode(self.lms[role].tokenizer, text, self.rules[role], self.max_tokens[role])
                encoded[role] = (ids, spans)
                layer = self.layers[role]
                own = capture_layers(self.lms[role], [layer], ids)[layer]
                if not np.isfinite(own).all():
                    raise RequestError(500, f"model {role} produced a state that is not a number")
                # The run's maps were fit on stored states, so a live state takes the same round trip.
                with np.errstate(over="ignore"):
                    stored = own.astype(self.storage[role])
                if not np.isfinite(stored).all():
                    raise RequestError(500, f"a state of model {role} does not fit in {self.storage[role]}")
                states[role] = stored.astype(np.float32)
            body, strings = passages_body(cls, self.conditions, 1)
            entry: dict[str, Any] = {
                "doc_id": LIVE_ID, "text": text,
                "credit": {"label": LIVE_LABEL, "source": LIVE_LABEL, "row": 0, "licence": LIVE_LICENCE},
                "directions": {},
            }
            for direction in wanted:
                scores = self._score(direction, cls, text, encoded, states)
                entry["directions"][direction] = encode_direction(scores, self.conditions, strings)
            body["passages"].append(entry)
        return body

    def _score(self, direction: str, cls: str, text: str, encoded: dict[str, Any], states: dict[str, np.ndarray]) -> dict[str, Any]:
        """One direction's evaluated tokens, in the form ``export_site.encode_direction`` reads."""
        from lir.evaluate import DIRECTIONS, TOP_K, condition_states, score_document
        from lir.features import token_features
        from lir.pairing import pair_document

        src, rcv = DIRECTIONS[direction]
        ids, spans = encoded[rcv]
        if len(ids) < 2 or len(encoded[src][0]) < 2:
            raise RequestError(422, "the text is too short to score: it needs at least two tokens")
        pairing = pair_document(encoded[src][1], spans)
        pos_rcv, pos_src = pairing.pos_rcv, pairing.pos_src
        has_next = pos_rcv < len(ids) - 1
        if not has_next.any():
            raise RequestError(422, "the text is too short to score: no paired token has a next token")
        x, own = states[src][pos_src], states[rcv][pos_rcv]
        ids_at = np.asarray(ids, dtype=np.int64)
        rows = condition_states(self.conditions, x, own, ids_at[pos_rcv], None, self.controls[direction], self._maps(direction, cls))
        scores = score_document(
            self.lms[rcv], self.layers[rcv], ids, rows, pos_rcv, native=self.conditions.index("native"), top_k=TOP_K,
        )
        for name in ("loss", "kl"):
            if not np.isfinite(scores[name]).all():
                raise RequestError(500, f"the {name} of a patched pass is not a number")
        pos = pos_rcv[has_next]
        starts = np.array([spans[p][0] for p in pos], dtype=np.int64)
        ends = np.array([spans[p][1] for p in pos], dtype=np.int64)
        features = token_features(text, starts, ends)
        decode = self.decoders[rcv]
        out: dict[str, Any] = {
            "pos": pos, "start": starts, "end": ends, "token_class": features["token_class"].tolist(),
            "freq_bin": self.bins[rcv].lookup(ids_at[pos]), "exact": pairing.exact[has_next],
            "word_start": features["is_word_start"], "target": decode(ids_at[pos + 1]),
            "loss": {}, "kl": {}, "top_text": {}, "top_prob": {},
        }
        for k, name in enumerate(self.conditions):
            out["loss"][name] = scores["loss"][k]
            out["kl"][name] = scores["kl"][k]
            columns = [decode(scores["top_ids"][k, :, rank]) for rank in range(TOP_K)]
            out["top_text"][name] = list(zip(*columns))
            out["top_prob"][name] = scores["top_probs"][k]
        return out


# --------------------------------------------------------------------------- the server


def is_local_name(host: str | None) -> bool:
    """Whether a Host header names this machine. A port may follow the name."""
    if not host:
        return False
    return urlsplit(f"//{host}").hostname in LOCAL_NAMES


def is_local_origin(origin: str | None) -> bool:
    """Whether a page's origin is this machine, as a dev server's or a preview's is."""
    if not origin:
        return False
    parts = urlsplit(origin)
    return parts.scheme in ("http", "https") and parts.hostname in LOCAL_NAMES


def make_handler(translator: Any, echo: Callable[[str], None] = print) -> type[BaseHTTPRequestHandler]:
    """A request handler bound to one translator. It logs the method, the path and the status, never the text."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "lir-serve"
        protocol_version = "HTTP/1.1"
        timeout = 30      # seconds a connection may sit idle before its thread lets go

        def log_message(self, format: str, *args: Any) -> None:      # noqa: A002 - the base class's name
            return

        def _answer(self, status: int, payload: dict[str, Any] | None = None) -> None:
            from lir.export_site import dumps

            body = dumps(payload).encode("utf-8") if payload is not None else b""
            self.send_response(status)
            origin = self.headers.get("Origin")
            if is_local_origin(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")
            self.send_header("Cache-Control", "no-store")
            if payload is not None:
                self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            echo(f"  {self.command} {urlsplit(self.path).path} -> {status}")

        def _refuse(self, status: int, message: str) -> None:
            self.close_connection = True      # the body, if any, was not read
            self._answer(status, {"error": message})

        def _allowed(self) -> bool:
            """Refuse a request that did not come from this machine's own pages before any work is done."""
            if not is_local_name(self.headers.get("Host")):
                self._refuse(403, "this server answers requests addressed to this machine only")
                return False
            origin = self.headers.get("Origin")
            if origin is not None and not is_local_origin(origin):
                self._refuse(403, "this server answers pages served from this machine only")
                return False
            return True

        def do_OPTIONS(self) -> None:      # noqa: N802 - the base class's naming
            if self._allowed():
                self._answer(204)

        def do_GET(self) -> None:          # noqa: N802
            if not self._allowed():
                return
            if urlsplit(self.path).path != "/health":
                self._refuse(404, "there is GET /health and POST /translate")
                return
            self._answer(200, translator.describe())

        def do_POST(self) -> None:         # noqa: N802
            if not self._allowed():
                return
            parts = urlsplit(self.path)
            if parts.path != "/translate":
                self._refuse(404, "there is GET /health and POST /translate")
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._refuse(411, "send the text as the body, with its Content-Length")
                return
            if length < 0 or length > MAX_BODY_BYTES:
                self._refuse(413, f"the text is over the limit of {MAX_BODY_BYTES} bytes")
                return
            raw = self.rfile.read(length)
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                self._answer(400, {"error": "the body is not UTF-8 text"})
                return
            query = parse_qs(parts.query)
            direction = query.get("direction", [None])[0]
            try:
                body = translator.translate(text, cls=query.get("class", [None])[0], directions=[direction] if direction else None)
            except RequestError as err:
                self._answer(err.status, {"error": str(err)})
                return
            except Exception as err:      # the server stays up, and the page is told what kind of error it was
                echo(f"  translate failed: {type(err).__name__}: {err}")
                self._answer(500, {"error": f"the translation failed with a {type(err).__name__}; see the server's output"})
                return
            self._answer(200, body)

    return Handler


def make_server(translator: Any, port: int = DEFAULT_PORT, echo: Callable[[str], None] = print) -> ThreadingHTTPServer:
    """A server on 127.0.0.1. Port 0 takes any free port.

    Each connection has its own thread, so a browser that keeps one open does
    not hold up the next request. The translator scores one text at a time.
    """
    server = ThreadingHTTPServer((HOST, port), make_handler(translator, echo))
    server.daemon_threads = True
    return server


def run(cfg: Config, port: int = DEFAULT_PORT, echo: Callable[[str], None] = print, device: str | None = None) -> None:
    """Load the run and serve until interrupted."""
    echo(f"serve: loading run {cfg.run_id}")
    translator = Translator(cfg, device=device, echo=echo)
    try:
        try:
            server = make_server(translator, port, echo)
        except OSError as err:
            raise ServeError(f"cannot listen on {HOST}:{port}: {err}") from err
        address = f"http://{HOST}:{server.server_address[1]}"
        echo(f"serve: listening on {address}, for this machine only. Nothing is stored.")
        echo(f"  start the site against it from site/: VITE_LIR_API={address} npm run dev")
        echo("  stop with Ctrl-C")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            echo("serve: stopped")
        finally:
            server.server_close()
    finally:
        translator.close()
