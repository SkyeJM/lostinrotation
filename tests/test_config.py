"""The scaffold: config loading, the config hash, the manifest and the CLI surface."""

import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from lir.cli import app
from lir.config import CLASSES, CONDITIONS, ConfigError, load_config
from lir.manifest import read_manifest, update_manifest

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
STAGES = ["corpus", "sweep", "extract", "fit", "evaluate", "analyze", "export-site"]
AUXILIARY = ["probe", "rehydrate", "serve"]


@pytest.fixture
def cfg_path(tmp_path):
    return Path(shutil.copy(REPO_CONFIG, tmp_path / "config.yaml"))


def _rewrite(path, edit):
    raw = yaml.safe_load(path.read_text())
    edit(raw)
    path.write_text(yaml.safe_dump(raw))


def test_repo_config_holds_the_spec_defaults():
    cfg = load_config(REPO_CONFIG)
    assert cfg.run_id == "default" and cfg.seed == 0
    assert cfg["models"]["A"]["hf"] == "Qwen/Qwen2.5-1.5B"
    assert cfg["models"]["B"]["hf"] == "ibm-granite/granite-3.1-2b-base"
    assert tuple(cfg["corpus"]["classes"]) == CLASSES
    assert tuple(cfg["evaluate"]["conditions"]) == CONDITIONS
    assert cfg["map"]["n_fit_positions"] == 30000
    assert cfg["punct"]["characters"] == ".,!?~-:;*/" and cfg["punct"]["phrases_per_doc"] == [40, 60]
    assert cfg.run_dir == REPO_CONFIG.parent / "runs" / "default"
    assert len(cfg.hash) == 64


def test_hash_ignores_formatting_and_tracks_values(cfg_path):
    before = load_config(cfg_path).hash
    assert before == load_config(REPO_CONFIG).hash
    _rewrite(cfg_path, lambda raw: None)  # comments gone, layout changed, values the same
    assert load_config(cfg_path).hash == before
    _rewrite(cfg_path, lambda raw: raw.update(seed=1))
    assert load_config(cfg_path).hash != before


@pytest.mark.parametrize(
    "edit",
    [
        lambda raw: raw.update(start_rule="bos"),
        lambda raw: raw["map"].update(standardize="whiten"),
        lambda raw: raw["corpus"]["classes"].append("tweets"),
        lambda raw: raw["evaluate"].update(conditions=["native", "native"]),
        lambda raw: raw.pop("seed"),
        lambda raw: raw["corpus"].pop("row_offset"),
        lambda raw: raw.update(run_id="../elsewhere"),
        lambda raw: raw["corpus"].update(declared_licences={"some/dataset": ""}),
        lambda raw: raw["corpus"].update(max_docs_per_work=0),
        lambda raw: raw["punct"].update(characters="..,"),          # a repeated character
        lambda raw: raw["punct"].update(characters="."),            # an alternation needs two
        lambda raw: raw["punct"].pop("characters"),
    ],
)
def test_bad_config_is_refused(cfg_path, edit):
    _rewrite(cfg_path, edit)
    with pytest.raises(ConfigError):
        load_config(cfg_path)


def test_manifest_keeps_earlier_stages(cfg_path):
    cfg = load_config(cfg_path)
    update_manifest(cfg, "corpus", licences={"allenai/soda": "CC BY 4.0"})
    path = update_manifest(
        cfg, "extract", models={"A": {"hf": "Qwen/Qwen2.5-1.5B", "commit": "abc123"}}, extra={"layer": 14}
    )
    assert path == cfg.run_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    assert manifest == read_manifest(cfg)
    assert manifest["config_hash"] == cfg.hash
    assert set(manifest["stages"]) == {"corpus", "extract"}
    assert manifest["stages"]["extract"]["layer"] == 14
    assert manifest["stages"]["corpus"]["packages"]["numpy"]
    assert manifest["licences"] == {"allenai/soda": "CC BY 4.0"}
    assert manifest["models"]["A"]["commit"] == "abc123"


def test_cli_lists_every_stage():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in STAGES + AUXILIARY:
        assert command in result.output


def test_every_command_is_built():
    """No command is a placeholder any more: each one's help describes what it does."""
    for command in STAGES + AUXILIARY:
        result = CliRunner().invoke(app, [command, "--help"])
        assert result.exit_code == 0, command
        assert "not built" not in result.output


def test_serve_fails_cleanly_without_maps(cfg_path):
    result = CliRunner().invoke(app, ["serve", "--config", str(cfg_path)])
    assert result.exit_code == 1
    assert "serve failed" in result.output and "lir fit" in result.output
    assert not (cfg_path.parent / "runs").exists()


def test_analyze_fails_cleanly_without_an_eval_run(cfg_path):
    result = CliRunner().invoke(app, ["analyze", "--config", str(cfg_path)])
    assert result.exit_code == 1
    assert "analyze failed" in result.output and "lir evaluate" in result.output
    assert not (cfg_path.parent / "runs").exists()
    result = CliRunner().invoke(app, ["evaluate", "--direction", "A2B", "--size-check", "--config", str(cfg_path)])
    assert result.exit_code == 1 and "evaluate failed" in result.output
    assert not (cfg_path.parent / "runs").exists()


def test_evaluate_fails_cleanly_without_maps(cfg_path):
    result = CliRunner().invoke(app, ["evaluate", "--direction", "A2B", "--config", str(cfg_path)])
    assert result.exit_code == 1
    assert "evaluate failed" in result.output and "lir fit" in result.output
    assert not (cfg_path.parent / "runs").exists()
    result = CliRunner().invoke(app, ["evaluate", "--config", str(cfg_path)])
    assert result.exit_code == 2 and "--direction" in result.output


def test_rehydrate_fails_cleanly_without_a_token_table(cfg_path):
    result = CliRunner().invoke(app, ["rehydrate", "--config", str(cfg_path)])
    assert result.exit_code == 1
    assert "rehydrate failed" in result.output and "lir evaluate" in result.output
    assert not (cfg_path.parent / "runs").exists()


@pytest.mark.parametrize("command", [["sweep"], ["extract", "--model", "A"]])
def test_model_stages_fail_cleanly_without_a_corpus(cfg_path, command):
    result = CliRunner().invoke(app, [*command, "--config", str(cfg_path)])
    assert result.exit_code == 1
    assert "failed" in result.output and "lir corpus" in result.output
    assert not (cfg_path.parent / "runs").exists()


def test_fit_fails_cleanly_without_states(cfg_path):
    result = CliRunner().invoke(app, ["fit", "--config", str(cfg_path)])
    assert result.exit_code == 1
    assert "fit failed" in result.output and "lir extract" in result.output
    assert not (cfg_path.parent / "runs").exists()


def test_extract_needs_a_model():
    result = CliRunner().invoke(app, ["extract"])
    assert result.exit_code == 2 and "--model" in result.output
