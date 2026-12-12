"""Write ``runs/<run_id>/manifest.json``.

Every stage records the config hash and package versions it ran with. Stages that
touch a model or a dataset also record model commit hashes and licence strings.
"""

from __future__ import annotations

import json
import os
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from lir import __version__
from lir.config import MODEL_ROLES, Config, config_hash
from lir.models import layer_index

PACKAGES = (
    "torch",
    "transformers",
    "datasets",
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "pyyaml",
    "typer",
    "matplotlib",
    "pytest",
)


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def manifest_path(cfg: Config) -> Path:
    return cfg.run_dir / "manifest.json"


def read_manifest(cfg: Config) -> dict[str, Any]:
    path = manifest_path(cfg)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def update_manifest(
    cfg: Config,
    stage: str,
    *,
    models: dict[str, dict[str, Any]] | None = None,
    licences: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Record one finished stage, keeping what earlier stages wrote.

    ``models`` maps a role (A or B) to its Hugging Face id and commit hash.
    ``licences`` maps a data source to the licence string on its dataset card.
    ``extra`` holds whatever else the stage must leave on record, such as the
    chosen layer pair.
    """
    manifest = read_manifest(cfg)
    manifest["run_id"] = cfg.run_id
    manifest["config_hash"] = cfg.hash
    manifest["config"] = cfg.raw
    for role, entry in (models or {}).items():
        manifest.setdefault("models", {}).setdefault(role, {}).update(entry)
    manifest.setdefault("models", {})
    manifest.setdefault("licences", {}).update(licences or {})
    manifest.setdefault("stages", {})[stage] = {
        "config_hash": cfg.hash,
        "seed": cfg.seed,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lir_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions(),
        **(extra or {}),
    }

    path = manifest_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def frozen_settings(cfg: Config, blocks: dict[str, int] | None = None) -> dict[str, Any]:
    """The layer pair and the standardize setting every later stage must use.

    They come from the sweep's record when ``lir sweep`` has run. Otherwise the
    layers stay at the config's relative depth and the map is the plain rotation.
    A ``standardize`` of none or diag in the config always wins. ``blocks`` gives
    the block count of any model the manifest does not know yet.
    """
    manifest = read_manifest(cfg)
    sweep = manifest.get("stages", {}).get("sweep")
    configured = cfg["map"]["standardize"]
    if sweep:
        layers = {role: int(sweep["chosen"]["layers"][role]) for role in MODEL_ROLES}
        standardize = sweep["chosen"]["standardize"] if configured == "sweep" else configured
        return {
            "layers": layers,
            "standardize": standardize,
            "from": "sweep",
            "stale": sweep.get("settings_hash") not in accepted_settings_hashes(cfg),
        }
    known = {role: entry.get("blocks") for role, entry in manifest.get("models", {}).items()}
    known.update(blocks or {})
    depth = cfg["layers"]["relative_depth"]
    layers = {role: layer_index(known[role], depth) if known.get(role) else None for role in MODEL_ROLES}
    return {
        "layers": layers,
        "standardize": "none" if configured == "sweep" else configured,
        "from": "default",
        "stale": False,
    }


def sweep_settings(cfg: Config) -> dict[str, Any]:
    """Every setting a sweep's result depends on."""
    return {
        "seed": cfg.seed,
        "models": cfg["models"],
        "start_rule": cfg["start_rule"],
        "layers": cfg["layers"],
        "standardize": cfg["map"]["standardize"],
        "n_fit_positions": cfg["map"]["n_fit_positions"],
        "corpus": cfg["corpus"],
        "punct": cfg["punct"],
        "directions": cfg["evaluate"]["directions"],
    }


def sweep_settings_hash(cfg: Config) -> str:
    """The hash of every setting a sweep's result depends on. A change in any of them makes the result stale."""
    return config_hash(sweep_settings(cfg))


# One setting has been spelled two ways. Until 2026-12-12 the `punct` section named a file for its characters,
# and with no such file the corpus stage used the ten below. Since then the section holds the characters
# themselves (DECISIONS.md, D37). A sweep recorded under the first spelling was made with the same settings
# as a config that holds exactly these ten, and with no other.
EARLIER_PUNCT_SPELLING = {"alphabet_file": "data/alphabet.txt"}
EARLIER_PUNCT_CHARACTERS = ".,!?~-:;*/"


def accepted_settings_hashes(cfg: Config) -> set[str]:
    """The hashes that stand for this config's sweep settings: its own, and the earlier spelling of the same settings.

    The earlier spelling counts only while `punct.characters` is the ten characters that spelling stood for.
    Any change to them, or to any other setting, leaves a recorded sweep stale as before.
    """
    hashes = {sweep_settings_hash(cfg)}
    punct = cfg["punct"]
    if punct.get("characters") == EARLIER_PUNCT_CHARACTERS:
        earlier = {**{k: v for k, v in punct.items() if k != "characters"}, **EARLIER_PUNCT_SPELLING}
        hashes.add(config_hash({**sweep_settings(cfg), "punct": earlier}))
    return hashes
