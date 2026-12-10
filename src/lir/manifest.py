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
from lir.config import Config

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
    manifest.setdefault("models", {}).update(models or {})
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
