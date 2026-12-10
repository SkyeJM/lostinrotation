# Decisions

Every departure from `Lost in Rotation build spec.md`, with the reason. Readings of lines the spec leaves open are listed separately. Newest entries go at the bottom of each list.

## Departures

**D1. The repo root is `lostinrotation/`, not `lost-in-rotation/`.** (M0, 2026-12-10)
The spec was handed over in this directory. The distribution is still named `lost-in-rotation` and the package `lir`. Renaming the directory is Skye's call.

**D2. Two modules beyond the spec's layout: `src/lir/config.py` and `src/lir/manifest.py`.** (M0, 2026-12-10)
Every stage loads the config and writes the manifest. The layout names no home for either, and putting them in `cli.py` would make the stage modules import the CLI.

**D3. One test file beyond the layout: `tests/test_config.py`.** (M0, 2026-12-10)
It covers the config loader, the config hash, the manifest and the CLI surface, which are all M0 has to test besides the toy.

**D4. `tests/test_toy_keyring.py` has a table printer after the Appendix A code.** (M0, 2026-12-10)
The appendix code is unchanged. `python tests/test_toy_keyring.py` prints the appendix table so the port can be compared with the spec cell by cell.

**D5. Three layout items are placeholders until their milestones.** (M0, 2026-12-10)
`notebooks/colab_gpu_stages.ipynb` waits for M3: it runs GPU stages that do not exist yet and clones a repo URL that has not been chosen. The `site/` scaffold waits for M7. `tests/test_pairing.py`, `tests/test_maps.py` and `tests/test_patch_identity.py` exist but skip with a reason until M2 and M4. Empty directories hold a `.gitkeep`.

**D6. `pytest` is a normal dependency, not a development extra.** (M0, 2026-12-10)
The spec lists it with the other packages, and one install command then covers a fresh clone and Colab.

## Readings

**R1. `manifest.json` is one file per run that every stage updates.** (M0, 2026-12-10)
The spec says every stage "writes a `manifest.json`" and the Outputs table lists a single file. Each stage adds its own record under `stages`, with the config hash and package versions it ran with, and keeps the records of earlier stages. Model commits and licence strings sit at the top level.

**R2. The config hash is the SHA-256 of the parsed config as canonical JSON.** (M0, 2026-12-10)
Comments and formatting do not change it. Any change of value does.

**R3. `FINDINGS.md` carries the decision rule from M0.** (M0, 2026-12-10)
The spec asks for it before `lir evaluate` runs. Writing it at M0 leaves the longest possible gap in the git history. The rule's three lines are copied from the spec word for word.

**R4. A stage that is not built exits with status 2 and writes nothing.** (M0, 2026-12-10)
A script or notebook that calls it then fails loudly and cannot mistake a stub for a run.
