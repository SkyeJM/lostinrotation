"""The README states two results in words. They have to be the ones in the result tables.

Every number of the write-up is in FINDINGS.md, which `lir analyze` writes. The README is written by hand,
so it quotes no number: only each direction's verdict and the largest line of its ledger, and this test
reads both from `results/tables/`. A rerun that changes either fails here until the README is corrected.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from lir.analyze import LEDGER

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "runs" / "default" / "results" / "tables"
SHORT = {"A2B": ("Qwen", "Granite"), "B2A": ("Granite", "Qwen")}


def found_paragraph() -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    paragraphs = [p for p in readme.split("\n\n") if p.startswith("**What it found.**")]
    assert len(paragraphs) == 1, "the README needs exactly one paragraph that starts with **What it found.**"
    return paragraphs[0]


def test_the_readme_states_the_verdicts_that_the_decision_table_holds():
    decision = pd.read_csv(TABLES / "decision.csv").set_index("direction")["verdict"]
    assert sorted(decision.index) == sorted(SHORT)
    text = found_paragraph()
    for direction, (source, receiver) in SHORT.items():
        assert f"**{decision[direction]}** from {source} into {receiver}" in text, (direction, decision[direction])
    # No verdict is named in bold that the table does not hold for that direction.
    stated = re.findall(r"\*\*(One key|Keyring|Mixed)\*\* from (\w+) into (\w+)", text)
    assert sorted(stated) == sorted((decision[d], s, r) for d, (s, r) in SHORT.items())


def test_the_readme_names_the_largest_ledger_line_of_each_direction():
    ledger = pd.read_csv(TABLES / "ledger.csv")
    text = found_paragraph()
    for direction, (_, receiver) in SHORT.items():
        part = ledger[ledger["direction"] == direction]
        # The class average that FINDINGS.md prints under "Headline numbers".
        mean_line = {line: float(part[part["line"] == line]["nats"].mean()) for line in LEDGER}
        largest = max(mean_line, key=mean_line.get)
        assert f"**{largest}** into {receiver}" in text, (direction, mean_line)
    stated = re.findall(r"\*\*(" + "|".join(LEDGER) + r")\*\* into (\w+)", text)
    assert len(stated) == len(SHORT)


def test_the_readme_names_the_largest_anatomy_effect():
    """The prior-work section calls inexact pairing the largest effect in the anatomy. It has to be, in each direction."""
    from lir.analyze import largest_effects

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "exact and inexact pairing, which is the largest effect in the anatomy here" in readme
    model = pd.read_csv(TABLES / "anatomy_model.csv")
    for direction in SHORT:
        top = largest_effects(model[model["direction"] == direction], n=1).iloc[0]
        assert (top["feature"], top["level"]) == ("exact", "inexact"), (direction, top["feature"], top["level"])


def test_the_readme_quotes_no_result_number():
    """The paragraph of findings holds no digit, so no figure in it can go stale."""
    assert not re.search(r"\d", found_paragraph())


def test_every_file_the_readme_points_at_exists():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = [t for t in re.findall(r"\]\(([^)#\s]+)\)", readme) if not t.startswith(("http://", "https://"))]
    assert targets, "the README links to no file of the repo"
    for target in targets:
        assert (ROOT / target).is_file(), target
