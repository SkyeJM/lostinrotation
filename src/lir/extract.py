"""GPU stage: run one model over the corpus and write its states at the frozen layer.

Milestone M3. Spec: Setup > Outputs, Method step 5, Pitfalls. Stage command:
``lir extract --model A|B``.

Writes under ``runs/<run_id>/states/<model>/``:

- ``<class>_<split>.npy``: one row per state, for positions 1 onward of every
  document of that class and split, in corpus order. ``float16``, or ``float32``
  for a model whose states overflow ``float16``.
- ``index.parquet``: one row per state, in the same order, with ``doc_id``,
  ``pos``, ``token_id``, ``char_start`` and ``char_end``. It also carries
  ``class``, ``split`` and ``row``, the state's row in its ``.npy`` file.

Position 0 is never written. The layer comes from the sweep's record when
``lir sweep`` has run, and from ``layers.relative_depth`` otherwise.
"""

from __future__ import annotations

import os
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lir.config import Config
from lir.corpus import SPLIT_ORDER, read_corpus
from lir.manifest import frozen_settings, update_manifest
from lir.models import LM, capture, encode, forward, load_lm, unload
from lir.probe import OUTSIZED, start_rule_for

STORAGE = ("float16", "float32")
INDEX_SCHEMA = pa.schema(
    [
        ("class", pa.string()),
        ("split", pa.string()),
        ("row", pa.int32()),
        ("doc_id", pa.string()),
        ("pos", pa.int16()),
        ("token_id", pa.int32()),
        ("char_start", pa.int32()),
        ("char_end", pa.int32()),
    ]
)


class ExtractError(RuntimeError):
    """The stage cannot run, or the model produced states that must not be stored."""


class _Overflow(Exception):
    """A state that is finite in float32 does not fit in float16."""


def capture_layers(lm: LM, layers: Sequence[int], ids: Sequence[int]) -> dict[int, np.ndarray]:
    """One document's states at several blocks from one forward pass: float32, (tokens, width) each."""
    with ExitStack() as stack:
        stores = {layer: stack.enter_context(capture(lm.model, layer)) for layer in dict.fromkeys(layers)}
        forward(lm, ids)
    return {layer: store["states"][0].float().cpu().numpy() for layer, store in stores.items()}


def states_dir(cfg: Config, role: str) -> Path:
    return cfg.run_dir / "states" / role


def file_groups(corpus: Any, classes: Sequence[str]) -> list[tuple[str, str, Any]]:
    """The (class, split, documents) groups, one per output file, in corpus order."""
    groups = []
    for cls in classes:
        for split in SPLIT_ORDER:
            docs = corpus[(corpus["class"] == cls) & (corpus["split"] == split)]
            if len(docs):
                groups.append((cls, split, docs))
    return groups


def _save(path: Path, array: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, array)
    os.replace(tmp, path)


def write_group(
    lm: LM, layer: int, rule: str, max_tokens: int, cls: str, split: str, docs: Any, storage: str, out_dir: Path
) -> tuple[dict[str, Any], dict[str, list]]:
    """Run one class and split through the model and write its ``.npy`` file.

    Returns the file's record for the manifest and its index columns.
    """
    arrays: list[np.ndarray] = []
    norms: list[np.ndarray] = []
    columns: dict[str, list] = {name: [] for name in INDEX_SCHEMA.names}
    tokens = cut = row = 0
    for doc_id, text in zip(docs["doc_id"], docs["text"]):
        full_ids, _ = encode(lm.tokenizer, text, rule)
        ids, spans = encode(lm.tokenizer, text, rule, max_tokens)
        cut += len(full_ids) > len(ids)
        tokens += len(ids)
        states = capture_layers(lm, [layer], ids)[layer][1:]      # position 0 is never stored
        if not np.isfinite(states).all():
            raise ExtractError(
                f"model {lm.role} produced non-finite states in {doc_id} at block {layer} while running in {lm.dtype}. "
                f"Nothing more was written. Set models.{lm.role}.dtype to float32 in the config and rerun."
            )
        with np.errstate(over="ignore"):      # an overflow is caught on the next line, not warned about
            stored = states.astype(storage)
        if storage == "float16" and not np.isfinite(stored).all():
            raise _Overflow(doc_id)
        arrays.append(stored)
        norms.append(np.linalg.norm(states.astype(np.float64), axis=1))
        n = len(stored)
        columns["class"] += [cls] * n
        columns["split"] += [split] * n
        columns["row"] += range(row, row + n)
        columns["doc_id"] += [doc_id] * n
        columns["pos"] += range(1, n + 1)
        columns["token_id"] += ids[1:]
        columns["char_start"] += [a for a, _ in spans[1:]]
        columns["char_end"] += [b for _, b in spans[1:]]
        row += n
    stacked = np.concatenate(arrays)
    name = f"{cls}_{split}.npy"
    _save(out_dir / name, stacked)
    all_norms = np.concatenate(norms)
    median = float(np.median(all_norms))
    record = {
        "docs": int(len(docs)),
        "tokens": int(tokens),
        "states": int(len(stacked)),
        "width": int(stacked.shape[1]),
        "cut_docs": int(cut),
        "median_norm": median,
        "max_norm": float(all_norms.max()),
        "outsized_states": int((all_norms > OUTSIZED * median).sum()),
    }
    return {name: record}, columns


def run(cfg: Config, role: str, echo: Callable[[str], None] = print, device: str | None = None) -> dict[str, Any]:
    started = time.time()
    try:
        corpus = read_corpus(cfg)
    except RuntimeError as err:
        raise ExtractError(str(err)) from err
    groups = file_groups(corpus, cfg["corpus"]["classes"])
    web_validation = corpus[(corpus["class"] == "web") & (corpus["split"] == "validation")]["text"].tolist()
    max_tokens = cfg["corpus"]["max_tokens"]

    lm = load_lm(cfg["models"][role], role, device)
    try:
        frozen = frozen_settings(cfg, blocks={role: lm.n_blocks})
        if frozen["stale"]:
            raise ExtractError(
                "the sweep on record was run with other settings. Rerun `lir sweep` so the layers match this config."
            )
        layer = frozen["layers"][role]
        rule = start_rule_for(cfg, lm, web_validation, echo)
        echo(
            f"model {role}: {lm.hf} on {lm.device} in {lm.dtype}, block {layer} of {lm.n_blocks} "
            f"(from the {frozen['from']}), start rule {rule}"
        )
        out_dir = states_dir(cfg, role)
        out_dir.mkdir(parents=True, exist_ok=True)
        for storage in STORAGE:
            files: dict[str, Any] = {}
            index: dict[str, list] = {name: [] for name in INDEX_SCHEMA.names}
            try:
                for cls, split, docs in groups:
                    tick = time.time()
                    record, columns = write_group(lm, layer, rule, max_tokens, cls, split, docs, storage, out_dir)
                    files.update(record)
                    for name in index:
                        index[name] += columns[name]
                    (name, stats), = record.items()
                    echo(
                        f"  {name}: {stats['docs']} documents, {stats['states']} states, "
                        f"largest norm {stats['max_norm'] / stats['median_norm']:.1f} times the median, "
                        f"{time.time() - tick:.0f}s"
                    )
            except _Overflow as err:
                echo(f"  a state in {err} overflows float16; starting again and storing float32")
                continue
            break
        else:  # float32 never raises _Overflow, so this cannot be reached
            raise ExtractError("no storage type could hold the states")
    finally:
        device_used, dtype_used = lm.device, lm.dtype
        commit, n_blocks, width, hf = lm.commit, lm.n_blocks, lm.width, lm.hf
        unload(lm)

    index_path = out_dir / "index.parquet"
    tmp = index_path.with_suffix(".tmp")
    pq.write_table(pa.table(index, schema=INDEX_SCHEMA), tmp, compression="zstd")
    os.replace(tmp, index_path)
    wanted = {name for name in files} | {"index.parquet"}
    for stale in out_dir.glob("*.npy"):
        if stale.name not in wanted:     # states from an earlier run of this stage with other classes
            stale.unlink()

    warnings = [
        f"model {role}: {stats['outsized_states']} outsized states in {name} "
        f"(norm over {OUTSIZED:.0f} times the median {stats['median_norm']:.1f})"
        for name, stats in files.items() if stats["outsized_states"]
    ]
    cut_docs = sum(stats["cut_docs"] for stats in files.values())
    if cut_docs:
        warnings.append(f"model {role}: {cut_docs} documents were cut at {max_tokens} tokens")
    record = {
        "model": role,
        "layer": layer,
        "frozen": {"layers": frozen["layers"], "standardize": frozen["standardize"], "from": frozen["from"]},
        "start_rule": rule,
        "storage_dtype": storage,
        "device": device_used,
        "dtype": dtype_used,
        "max_tokens": max_tokens,
        "files": files,
        "states": sum(stats["states"] for stats in files.values()),
        "nonfinite_values": 0,
        "warnings": warnings,
    }
    models = {role: {
        "hf": hf, "commit": commit, "pinned": cfg["models"][role].get("revision") is not None,
        "blocks": n_blocks, "width": width, "start_rule": rule, "layer": layer, "storage_dtype": storage,
    }}
    update_manifest(cfg, f"extract_{role}", models=models, extra=record)
    echo(
        f"extract {role} finished in {time.time() - started:.0f}s: {record['states']} states in {len(files)} files "
        f"as {storage}, under {out_dir}"
    )
    return record


def load_states(cfg: Config, role: str, cls: str, split: str, mmap: bool = True) -> np.ndarray:
    """One stored file of states, memory-mapped unless ``mmap`` is False."""
    return np.load(states_dir(cfg, role) / f"{cls}_{split}.npy", mmap_mode="r" if mmap else None)


def load_index(cfg: Config, role: str):
    """The index of every stored state of one model, as a data frame in file order."""
    return pq.read_table(states_dir(cfg, role) / "index.parquet").to_pandas()
