"""Write the explorer's JSON: ``summary.json`` and one ``passages/<class>.json`` per gallery class.

Milestone M7. Spec: Explorer > Data contract. Stage command: ``lir export-site`` (CPU).

The summary is built from the tables ``lir analyze`` wrote, so the site shows
the numbers in FINDINGS.md and no others. A passages file holds whole eval
documents of one gallery class, in corpus order, with every evaluated token's
scores and top predictions under every condition, in both directions. Only
gallery classes are exported: the text of the others may not be shown.

A passages file is columnar, to stay under the spec's 1 MB::

    {"schema": 1, "class": "wiki_en", "conditions": [...], "token_classes": [...],
     "available": 30,              # gallery documents the eval run kept predictions for
     "strings": ["the", ...],      # every prediction and target text, referred to by index
     "passages": [{
        "doc_id": "...", "text": "...", "credit": {...},
        "directions": {"A2B": {
            "pos": [...], "start": [...], "end": [...],             # one entry per evaluated token
            "token_class": [...], "freq_bin": [...], "exact": [...], "word_start": [...],
            "target": [...],                                         # the actual next token, as a string index
            "loss": {"native": [...], ...}, "kl": {...},             # nats, two decimals
            "top": {"native": [s1, p1, s2, p2, s3, p3, ...], ...}    # string index and percent, three per token
        }}}]}

A token's text is the passage text between its ``start`` and ``end``. A token is
the receiver's, and its scores describe the prediction made after reading it.
``lir serve`` answers in the same shape, with one passage.
"""

from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from lir.config import GALLERY_CLASSES, MAPS, Config
from lir.features import TOKEN_CLASSES

SCHEMA_VERSION = 1
MAX_FILE_BYTES = 1_000_000      # spec: keep each file under 1 MB
TOP_K = 3
OUT = ("site", "public", "data")
CREDIT_CACHE = "gallery_credits.json"
SUMMARY_TABLES = ("classes", "ledger", "anatomy", "pairing")
# Columns read again from a source for a passage's credit: the corpus keeps only the row number.
CREDIT_COLUMNS = {"wikimedia/wikipedia": ("title", "url"), "biglam/gutenberg-poetry-corpus": ("gutenberg_id",)}
SOURCE_LABELS = {
    "HuggingFaceFW/fineweb-edu:sample-10BT": "FineWeb-Edu",
    "wikimedia/wikipedia:20231101.en": "English Wikipedia, dump of 1 November 2023",
    "wikimedia/wikipedia:20231101.fr": "French Wikipedia, dump of 1 November 2023",
    "code-search-net/code_search_net:python": "CodeSearchNet, Python",
    "openai/gsm8k:main": "GSM8K",
    "allenai/soda": "SODA",
    "azhx/counterfact": "CounterFact",
    "biglam/gutenberg-poetry-corpus": "Gutenberg Poetry Corpus",
}
LICENCE_LABELS = {
    "cc-by-sa-3.0": "CC BY-SA 3.0", "gfdl": "GFDL", "cc-by-4.0": "CC BY 4.0", "cc0-1.0": "CC0 1.0", "mit": "MIT",
    "odc-by": "ODC-By", "other": "other (see the dataset card)",
}
# Spec, Data > Redistribution: say that SODA is machine-generated wherever dialogue results appear.
CLASS_NOTES = {"dialogue": "SODA dialogues are machine-generated."}
PROVISIONAL_NOTE = "Generated from a placeholder alphabet, so every punct number is provisional."


class ExportError(RuntimeError):
    """The explorer's data cannot be written from what is on disk."""


# --------------------------------------------------------------------------- JSON


def dumps(obj: Any) -> str:
    """Compact JSON, the same bytes on every run. NaN and infinity are refused: the site cannot read them."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"


def write_json(path: Path, obj: Any) -> int:
    data = dumps(obj).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return len(data)


def number(value: Any, digits: int = 6) -> Any:
    """A table cell as JSON: a float at ``digits`` significant digits, None for a missing value."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.{digits}g}") if np.isfinite(value) else None
    return str(value)


def table_json(frame: Any) -> dict[str, Any]:
    """A table as its column names and its rows, with missing values as null."""
    frame = frame.astype(object).where(frame.notna(), None)
    return {"columns": list(frame.columns), "rows": [[number(v) for v in row] for row in frame.itertuples(index=False)]}


def nats(values: Any) -> list[float]:
    """Losses or divergences at two decimals."""
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ExportError("a loss or a KL in the result tables is not a number")
    return [0.0 if v == 0 else v for v in np.round(values, 2).tolist()]


class StringTable:
    """Texts referred to by index. An index never changes once given."""

    def __init__(self) -> None:
        self.items: list[str] = []
        self._index: dict[str, int] = {}

    def index(self, text: str) -> int:
        at = self._index.get(text)
        if at is None:
            at = self._index[text] = len(self.items)
            self.items.append(text)
        return at

    def truncate(self, length: int) -> None:
        """Forget every text added after the table had ``length`` items."""
        for text in self.items[length:]:
            del self._index[text]
        del self.items[length:]


# --------------------------------------------------------------------------- passages


def encode_direction(scores: dict[str, Any], conditions: Sequence[str], strings: StringTable) -> dict[str, Any]:
    """One direction of a passage in the file's columnar form.

    ``scores`` holds one entry per evaluated token, in position order: ``pos``,
    ``start``, ``end``, ``token_class`` (names), ``freq_bin``, ``exact``,
    ``word_start``, ``target`` (the next token's text), and per condition
    ``loss``, ``kl``, ``top_text`` (three texts per token) and ``top_prob``.
    """
    n = len(scores["pos"])
    classes = {name: k for k, name in enumerate(TOKEN_CLASSES)}
    out: dict[str, Any] = {
        "pos": [int(v) for v in scores["pos"]],
        "start": [int(v) for v in scores["start"]],
        "end": [int(v) for v in scores["end"]],
        "token_class": [classes[name] for name in scores["token_class"]],
        "freq_bin": [int(v) for v in scores["freq_bin"]],
        "exact": [int(bool(v)) for v in scores["exact"]],
        "word_start": [int(bool(v)) for v in scores["word_start"]],
        "target": [strings.index(text) for text in scores["target"]],
        "loss": {}, "kl": {}, "top": {},
    }
    for name in conditions:
        texts, probs = scores["top_text"][name], np.asarray(scores["top_prob"][name], dtype=np.float64)
        if len(texts) != n or probs.shape != (n, TOP_K):
            raise ExportError(f"{name} has predictions for {len(texts)} tokens, and the passage has {n}")
        out["loss"][name] = nats(scores["loss"][name])
        out["kl"][name] = nats(scores["kl"][name])
        flat: list[int] = []
        for row, row_probs in zip(texts, probs):
            for text, p in zip(row, row_probs):
                flat += [strings.index(text), int(round(100 * float(p)))]
        out["top"][name] = flat
    return out


def passages_body(cls: str, conditions: Sequence[str], available: int) -> tuple[dict[str, Any], StringTable]:
    strings = StringTable()
    body = {
        "schema": SCHEMA_VERSION, "class": cls, "conditions": list(conditions), "token_classes": list(TOKEN_CLASSES),
        "available": int(available), "strings": strings.items, "passages": [],
    }
    return body, strings


def fill_passages(
    body: dict[str, Any], strings: StringTable, makers: Iterable[Callable[[StringTable], dict[str, Any]]],
    limit: int = MAX_FILE_BYTES,
) -> int:
    """Add passages in order until the next one would take the file to ``limit`` bytes. Returns the file's size."""
    size = len(dumps(body).encode("utf-8"))
    for make in makers:
        mark = len(strings.items)
        body["passages"].append(make(strings))
        grown = len(dumps(body).encode("utf-8"))
        if grown >= limit:
            body["passages"].pop()
            strings.truncate(mark)
            break
        size = grown
    return size


# --------------------------------------------------------------------------- credits


def licence_label(licence: str) -> str:
    """A card's licence string in its usual spelling. A string this module does not know is shown as written."""
    parts = [part.strip() for part in str(licence).split(",")]
    return ", ".join(LICENCE_LABELS.get(part, part) for part in parts)


def fetch_credit_fields(cfg: Config, docs: Any) -> dict[str, dict[str, Any]]:
    """Read the credit columns of the given corpus rows from their sources, at the pinned commits.

    ``docs`` is a corpus frame. Returns ``{doc_id: {column: value}}`` for the
    documents whose source has credit columns. Needs the network.
    """
    from lir.corpus import SOURCES, CorpusError, iter_rows, resolve_source

    pinned = cfg["corpus"].get("revisions") or {}
    fields: dict[str, dict[str, Any]] = {}
    for cls, part in docs.groupby("class", sort=False):
        source = SOURCES.get(cls)
        if source is None or source.repo not in CREDIT_COLUMNS:
            continue
        columns = CREDIT_COLUMNS[source.repo]
        wanted = {int(row): doc_id for doc_id, row in zip(part["doc_id"], part["source_row"])}
        last = max(wanted)
        try:
            resolved = resolve_source(source, pinned.get(source.repo))
            with closing(iter_rows(resolved.files, columns)) as rows:
                for index, record in rows:
                    if index in wanted:
                        fields[wanted[index]] = {name: record.get(name) for name in columns}
                    if index >= last:
                        break
        except CorpusError as err:
            raise ExportError(f"the credits for {cls} could not be read from {source.name}: {err}") from err
        missing = [doc_id for doc_id in wanted.values() if doc_id not in fields]
        if missing:
            raise ExportError(f"{source.name} has no row for {missing[0]}")
    return fields


def credit_fields(cfg: Config, docs: Any, echo: Callable[[str], None]) -> dict[str, dict[str, Any]]:
    """``fetch_credit_fields``, kept in the run directory so that a rerun needs no network."""
    from lir.corpus import SOURCES

    needs = [doc_id for doc_id, cls in zip(docs["doc_id"], docs["class"])
             if cls in SOURCES and SOURCES[cls].repo in CREDIT_COLUMNS]
    cache = cfg.run_dir / CREDIT_CACHE
    known: dict[str, dict[str, Any]] = {}
    if cache.is_file():
        known = json.loads(cache.read_text(encoding="utf-8"))
    if all(doc_id in known for doc_id in needs):
        return {doc_id: known[doc_id] for doc_id in needs}
    echo(f"  reading titles and book numbers for {len(needs)} passages from their sources")
    known.update(fetch_credit_fields(cfg, docs))
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(known, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, cache)
    return {doc_id: known[doc_id] for doc_id in needs}


def credit(doc: Any, fields: dict[str, Any] | None, note: str = "") -> dict[str, Any]:
    """A passage's source credit: where the text comes from, under which licence, and a link where there is one."""
    source = str(doc["source"])
    out: dict[str, Any] = {
        "label": SOURCE_LABELS.get(source, source), "source": source, "row": int(doc["source_row"]),
        "licence": licence_label(doc["licence"]),
    }
    fields = fields or {}
    if fields.get("title"):
        out["title"] = str(fields["title"])
    if fields.get("url"):
        out["url"] = str(fields["url"])
    if fields.get("gutenberg_id") is not None:
        out["title"] = f"Project Gutenberg ebook {int(fields['gutenberg_id'])}"
        out["url"] = f"https://www.gutenberg.org/ebooks/{int(fields['gutenberg_id'])}"
    if note:
        out["note"] = note
    return out


def class_note(cls: str, provisional: bool) -> str:
    notes = [CLASS_NOTES[cls]] if cls in CLASS_NOTES else []
    if cls == "punct" and provisional:
        notes.append(PROVISIONAL_NOTE)
    return " ".join(notes)


# --------------------------------------------------------------------------- reading the result tables


def make_decoder(tokenizer: Any) -> Callable[[Iterable[int]], list[str]]:
    """Token ids to their texts, one token at a time, remembered."""
    seen: dict[int, str] = {}

    def decode(ids: Iterable[int]) -> list[str]:
        out = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id not in seen:
                seen[token_id] = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
            out.append(seen[token_id])
        return out

    return decode


def table_scores(tokens: Any, preds: Any, conditions: Sequence[str], decode: Callable[[Iterable[int]], list[str]]) -> dict[str, Any]:
    """One document's rows of the token table and of the gallery table, as ``encode_direction`` reads them."""
    tokens = tokens.sort_values("pos")
    pos = tokens["pos"].to_numpy()
    scores: dict[str, Any] = {
        "pos": pos, "start": tokens["char_start"].to_numpy(), "end": tokens["char_end"].to_numpy(),
        "token_class": tokens["token_class"].tolist(), "freq_bin": tokens["freq_bin"].to_numpy(),
        "exact": tokens["exact"].to_numpy(), "word_start": tokens["is_word_start"].to_numpy(),
        "target": decode(tokens["next_token_id"]), "loss": {}, "kl": {}, "top_text": {}, "top_prob": {},
    }
    doc_id = tokens["doc_id"].iloc[0]
    by_condition = {name: part.sort_values("pos") for name, part in preds.groupby("condition", sort=False)}
    for name in conditions:
        part = by_condition.get(name)
        if part is None or not np.array_equal(part["pos"].to_numpy(), pos):
            raise ExportError(f"{doc_id}: the stored predictions under {name} do not match its evaluated tokens. Rerun `lir evaluate`.")
        scores["loss"][name] = tokens[f"loss_{name}"].to_numpy()
        scores["kl"][name] = tokens[f"kl_{name}"].to_numpy()
        columns = [decode(part[f"id_{k + 1}"]) for k in range(TOP_K)]
        scores["top_text"][name] = list(zip(*columns))
        scores["top_prob"][name] = np.stack([part[f"p_{k + 1}"].to_numpy() for k in range(TOP_K)], axis=1)
    return scores


def check_spans(doc_id: str, text: str, scores: dict[str, Any]) -> None:
    start, end = np.asarray(scores["start"]), np.asarray(scores["end"])
    if len(start) and (start.min() < 0 or end.max() > len(text) or (end < start).any()):
        raise ExportError(f"{doc_id}: a token's character span lies outside the document. Rerun `lir corpus` and the stages after it.")


# --------------------------------------------------------------------------- the summary


def summary_json(
    cfg: Config, manifest: dict[str, Any], tables: dict[str, Any], rule: str | None, passages: dict[str, dict[str, Any]],
    shown_licence: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Everything the site shows besides passages, from the analysis tables and the manifest.

    ``shown_licence`` is the licence printed under a class's passages. It fills in
    for a class whose source has none on record, so the two never disagree.
    """
    from lir.analyze import KEYRING_CLASSES, KEYRING_SHARE, LEDGER, ONE_KEY_CLASSES, ONE_KEY_SHARE
    from lir.evaluate import CONTROL_LIMIT, DIRECTIONS, RECOVERY_MIN_GAP

    stages = manifest["stages"]
    decision = tables["decision"]
    directions = [d for d in DIRECTIONS if (decision["direction"] == d).any()]
    first = stages[f"evaluate_{directions[0]}"]
    models = {role: manifest.get("models", {}).get(role, {}).get("hf", cfg["models"][role]["hf"]) for role in ("A", "B")}
    short = {role: models[role].split("/")[-1] for role in models}
    classes_table = tables["classes"]
    class_list = list(dict.fromkeys(classes_table["class"]))
    provisional = bool(stages.get("corpus", {}).get("punct_provisional"))
    recorded = stages.get("corpus", {}).get("classes")
    sources = recorded if isinstance(recorded, dict) else {}

    def split(value: Any) -> list[str]:
        return [] if value is None or value != value else str(value).split()

    direction_rows = []
    for d in directions:
        src, rcv = DIRECTIONS[d]
        row = decision[decision["direction"] == d].iloc[0]
        stage = stages[f"evaluate_{d}"]
        native = classes_table[(classes_table["direction"] == d) & (classes_table["condition"] == "native")]
        pairing = tables["pairing"][tables["pairing"]["direction"] == d]
        exact = float((pairing["exact_rate"] * pairing["tokens"]).sum() / pairing["tokens"].sum()) if len(pairing) else None
        direction_rows.append({
            "id": d, "source": src, "receiver": rcv, "label": f"{short[src]} into {short[rcv]}",
            "verdict": str(row["verdict"]), "one_key_classes": split(row["one_key_classes"]),
            "keyring_classes": split(row["keyring_classes"]), "docs": int(native["docs"].sum()),
            "tokens": int(native["tokens"].sum()), "exact_rate": number(exact), "vocab": stage.get("vocab"),
            "failures": list(stage.get("failures", [])),
        })
    class_rows = []
    for cls in class_list:
        source, licence = sources.get(cls, {}).get("source"), sources.get(cls, {}).get("licence")
        class_rows.append({
            "id": cls, "gallery": cls in passages,
            "source": source, "source_label": SOURCE_LABELS.get(source, source) if source else None,
            "licence": licence_label(licence) if licence else (shown_licence or {}).get(cls),
            "note": class_note(cls, provisional),
        })
    rule_record = first.get("decision_rule") or {}
    return {
        "schema": SCHEMA_VERSION,
        "run": {"id": cfg.run_id, "config_hash": first["config_hash"][:12], "seed": first["seed"]},
        "models": {role: {"hf": models[role], "name": short[role], "layer": first["layers"][role]} for role in ("A", "B")},
        "directions": direction_rows,
        "classes": class_rows,
        "conditions": list(first["conditions"]), "maps": list(MAPS), "ledger_lines": list(LEDGER),
        "token_classes": list(TOKEN_CLASSES),
        "rule": {
            "text": rule, "commit": (rule_record.get("commit") or "")[:7] or None, "date": (rule_record.get("committed_at") or "")[:10] or None,
            "one_key_share": ONE_KEY_SHARE, "one_key_classes": ONE_KEY_CLASSES,
            "keyring_share": KEYRING_SHARE, "keyring_classes": KEYRING_CLASSES,
        },
        "limits": {"control_recovery": CONTROL_LIMIT, "recovery_min_gap": RECOVERY_MIN_GAP},
        "passages": passages,
        "tables": {name: table_json(tables[name]) for name in SUMMARY_TABLES},
    }


# --------------------------------------------------------------------------- the stage


def run(cfg: Config, out: Path | None = None, echo: Callable[[str], None] = print) -> dict[str, Any]:
    import pandas as pd
    import pyarrow.parquet as pq

    from lir.analyze import FINDINGS, AnalyzeError, rule_block, run_facts
    from lir.corpus import read_corpus
    from lir.evaluate import DIRECTIONS, TABLES
    from lir.manifest import update_manifest
    from lir.models import load_tokenizer

    out = Path(out) if out is not None else cfg.root.joinpath(*OUT)
    results = cfg.run_dir / "results"
    tables = {}
    for name in (*SUMMARY_TABLES, "decision"):
        path = results / "tables" / f"{name}.csv"
        if not path.is_file():
            raise ExportError(f"{path} does not exist. Run `lir analyze` first.")
        tables[name] = pd.read_csv(path)
    for name in ("tokens", "gallery"):
        if not (results / TABLES[name]).is_file():
            raise ExportError(f"{results / TABLES[name]} does not exist. Run `lir evaluate` first.")
    try:
        manifest, own_manifest = run_facts(cfg)
    except AnalyzeError as err:
        raise ExportError(str(err)) from err
    try:
        corpus = read_corpus(cfg)
    except RuntimeError as err:
        raise ExportError(str(err)) from err

    stages = manifest["stages"]
    directions = [d for d in DIRECTIONS if (tables["decision"]["direction"] == d).any()]
    conditions = list(stages[f"evaluate_{directions[0]}"]["conditions"])
    provisional = bool(stages.get("corpus", {}).get("punct_provisional"))
    gallery = pq.read_table(results / TABLES["gallery"]).to_pandas()
    gallery = gallery[gallery["direction"].isin(directions)]
    shown = [cls for cls in GALLERY_CLASSES if (gallery["class"] == cls).any()]
    hidden = sorted(set(gallery["class"]) - set(GALLERY_CLASSES))
    if hidden:
        raise ExportError(f"the gallery table holds {', '.join(hidden)}, whose text may not be shown. Rerun `lir evaluate`.")
    tokens = pq.read_table(results / TABLES["tokens"], filters=[("doc_id", "in", sorted(set(gallery["doc_id"])))]).to_pandas()
    corpus = corpus[corpus["doc_id"].isin(set(gallery["doc_id"]))]
    missing = sorted(set(gallery["doc_id"]) - set(corpus["doc_id"]))
    if missing:
        raise ExportError(f"{len(missing)} gallery documents are not in the corpus, for example {missing[0]}. Rerun `lir corpus`.")
    docs = {row["doc_id"]: row for _, row in corpus.iterrows()}
    fields = credit_fields(cfg, corpus, echo)
    decoders = {}
    for d in directions:
        role = DIRECTIONS[d][1]
        entry = cfg["models"][role]
        commit = manifest.get("models", {}).get(role, {}).get("commit") or entry.get("revision")
        decoders[d] = make_decoder(load_tokenizer(entry["hf"], commit))

    tokens_by = {key: part for key, part in tokens.groupby(["direction", "doc_id"], sort=False)}
    preds_by = {key: part for key, part in gallery.groupby(["direction", "doc_id"], sort=False)}
    listing: dict[str, dict[str, Any]] = {}
    shown_licence: dict[str, str] = {}
    written: list[Path] = []
    for cls in shown:
        order = [doc_id for doc_id in corpus[corpus["class"] == cls]["doc_id"] if any((d, doc_id) in preds_by for d in directions)]
        note = class_note(cls, provisional)

        def maker(doc_id: str) -> Callable[[StringTable], dict[str, Any]]:
            def make(strings: StringTable) -> dict[str, Any]:
                doc = docs[doc_id]
                entry = {"doc_id": doc_id, "text": doc["text"], "credit": credit(doc, fields.get(doc_id), note), "directions": {}}
                for d in directions:
                    if (d, doc_id) not in preds_by:
                        continue
                    scores = table_scores(tokens_by[(d, doc_id)], preds_by[(d, doc_id)], conditions, decoders[d])
                    check_spans(doc_id, doc["text"], scores)
                    entry["directions"][d] = encode_direction(scores, conditions, strings)
                return entry
            return make

        body, strings = passages_body(cls, conditions, len(order))
        size = fill_passages(body, strings, (maker(doc_id) for doc_id in order))
        if not body["passages"]:
            raise ExportError(f"{cls}: its first passage alone is over {MAX_FILE_BYTES} bytes")
        path = out / "passages" / f"{cls}.json"
        write_json(path, body)
        written.append(path)
        listing[cls] = {"file": f"passages/{cls}.json", "passages": len(body["passages"]), "available": len(order), "bytes": size}
        licences = sorted({entry["credit"]["licence"] for entry in body["passages"]})
        if len(licences) == 1:
            shown_licence[cls] = licences[0]
        echo(f"  {cls}: {len(body['passages'])} of {len(order)} passages, {size:,} bytes")
    for stale in sorted((out / "passages").glob("*.json")) if (out / "passages").is_dir() else []:
        if stale not in written:
            stale.unlink()

    findings = cfg.root / FINDINGS
    rule = rule_block(findings.read_text(encoding="utf-8")) if findings.is_file() else None
    summary = summary_json(cfg, manifest, tables, rule, listing, shown_licence)
    summary_bytes = write_json(out / "summary.json", summary)
    if summary_bytes >= MAX_FILE_BYTES:
        raise ExportError(f"summary.json is {summary_bytes} bytes, over the limit of {MAX_FILE_BYTES}")
    record = {
        "directions": directions, "classes": shown, "passages": {cls: entry["passages"] for cls, entry in listing.items()},
        "bytes": {"summary.json": summary_bytes, **{entry["file"]: entry["bytes"] for entry in listing.values()}},
        "max_file_bytes": MAX_FILE_BYTES,
    }
    if own_manifest:
        update_manifest(cfg, "export_site", extra=record)
    echo(f"export-site wrote summary.json ({summary_bytes:,} bytes) and {len(shown)} passage files to {out}")
    return record
