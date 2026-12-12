"""Load and validate ``config.yaml``.

Every stage reads its settings and its seed from here. The config hash goes into
``manifest.json`` so a result can be traced to the exact settings that produced it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CLASSES = ("web", "wiki_en", "code", "math", "dialogue", "french", "structured", "poetry", "punct")
GALLERY_CLASSES = ("wiki_en", "math", "dialogue", "french", "structured", "poetry", "punct")
MAPS = ("global", "pooled", "local", "flex")
CONTROLS = ("native", "mean", "tokonly", "randrot", "otherdoc", "selfmap")
CONDITIONS = CONTROLS[:3] + MAPS + CONTROLS[3:]
DIRECTIONS = ("A2B", "B2A")
MODEL_ROLES = ("A", "B")
START_RULES = ("probe", "newline", "tokenizer")
STANDARDIZE = ("sweep", "none", "diag")

_REQUIRED = {
    "run_id": (),
    "seed": (),
    "models": MODEL_ROLES,
    "start_rule": (),
    "layers": ("relative_depth", "sweep"),
    "map": ("standardize", "n_fit_positions", "ridge_lambdas"),
    "corpus": (
        "classes",
        "fit_docs",
        "eval_docs",
        "web_validation_docs",
        "row_offset",
        "min_chars",
        "max_chars",
        "max_tokens",
    ),
    "punct": ("characters", "phrases_per_doc"),
    "evaluate": ("directions", "conditions", "isolated_positions_per_doc", "gallery_docs_per_class"),
    "analysis": ("bootstrap_resamples", "context_band_edges", "ladder_sample", "ladder_nulls"),
}
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class ConfigError(ValueError):
    """The config file is missing a setting or holds a value the pipeline does not know."""


def config_hash(raw: dict[str, Any]) -> str:
    """SHA-256 of the parsed config, so comments and formatting do not change it."""
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Config:
    path: Path
    raw: dict[str, Any]
    hash: str

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def run_id(self) -> str:
        return self.raw["run_id"]

    @property
    def seed(self) -> int:
        return self.raw["seed"]

    @property
    def root(self) -> Path:
        """The repo root: the directory that holds the config file."""
        return self.path.parent

    @property
    def run_dir(self) -> Path:
        """Everything a stage writes goes under ``runs/<run_id>/``."""
        return self.root / "runs" / self.run_id


def _one_of(name: str, value: Any, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ConfigError(f"{name}: {value!r} is not one of {', '.join(allowed)}")


def _subset(name: str, values: Any, allowed: tuple[str, ...]) -> None:
    if not isinstance(values, list) or not values:
        raise ConfigError(f"{name}: expected a non-empty list")
    unknown = [v for v in values if v not in allowed]
    if unknown:
        raise ConfigError(f"{name}: unknown entries {unknown}; allowed are {', '.join(allowed)}")
    if len(set(values)) != len(values):
        raise ConfigError(f"{name}: entries repeat")


def validate(raw: Any) -> None:
    if not isinstance(raw, dict):
        raise ConfigError("the config file must hold a mapping at the top level")
    for section, keys in _REQUIRED.items():
        if section not in raw:
            raise ConfigError(f"missing setting: {section}")
        if keys and not isinstance(raw[section], dict):
            raise ConfigError(f"{section}: expected a mapping")
        for key in keys:
            if key not in raw[section]:
                raise ConfigError(f"missing setting: {section}.{key}")

    if not isinstance(raw["run_id"], str) or not _RUN_ID.match(raw["run_id"]):
        raise ConfigError("run_id: use letters, digits, '.', '_' and '-' only")
    if not isinstance(raw["seed"], int) or isinstance(raw["seed"], bool):
        raise ConfigError("seed: expected an integer")

    for role in MODEL_ROLES:
        model = raw["models"][role]
        if not isinstance(model, dict) or not isinstance(model.get("hf"), str):
            raise ConfigError(f"models.{role}: expected a mapping with an 'hf' model id")
        _one_of(f"models.{role}.dtype", model.get("dtype", "float16"), ("float16", "float32"))

    _one_of("start_rule", raw["start_rule"], START_RULES)
    _one_of("map.standardize", raw["map"]["standardize"], STANDARDIZE)
    _subset("corpus.classes", raw["corpus"]["classes"], CLASSES)
    _subset("evaluate.directions", raw["evaluate"]["directions"], DIRECTIONS)
    _subset("evaluate.conditions", raw["evaluate"]["conditions"], CONDITIONS)

    depths = [raw["layers"]["relative_depth"], *raw["layers"]["sweep"]]
    if not all(isinstance(d, (int, float)) and 0 < d < 1 for d in depths):
        raise ConfigError("layers: every relative depth must lie strictly between 0 and 1")
    if raw["corpus"]["min_chars"] >= raw["corpus"]["max_chars"]:
        raise ConfigError("corpus: min_chars must be below max_chars")
    cap = raw["corpus"].get("max_docs_per_work")
    if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 1):
        raise ConfigError("corpus.max_docs_per_work: expected a whole number of at least 1, or null")
    revisions = raw["corpus"].get("revisions") or {}
    if not isinstance(revisions, dict) or not all(v is None or isinstance(v, str) for v in revisions.values()):
        raise ConfigError("corpus.revisions: expected a mapping from dataset id to commit hash")
    declared = raw["corpus"].get("declared_licences") or {}
    if not isinstance(declared, dict) or not all(isinstance(v, str) and v.strip() for v in declared.values()):
        raise ConfigError("corpus.declared_licences: expected a mapping from dataset id to a licence string")
    characters = raw["punct"]["characters"]
    if not isinstance(characters, str) or len(characters) < 2 or len(set(characters)) != len(characters):
        raise ConfigError("punct.characters: expected a string of at least two different characters")
    low, high = raw["punct"]["phrases_per_doc"]
    if not 0 < low <= high:
        raise ConfigError("punct.phrases_per_doc: expected [low, high] with 0 < low <= high")


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigError(f"no config file at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    validate(raw)
    return Config(path=path, raw=raw, hash=config_hash(raw))
