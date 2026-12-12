# Lost in Rotation

This repo is built from `Lost in Rotation build spec.md` (the spec). The spec is the source of truth. It is about 670 lines, so read the sections for the current milestone, not the whole file.

## Start of a session

1. Read `PROGRESS.md`: the current milestone, what is done, what is waiting on Skye.
2. Read the spec sections for that milestone (map below).
3. Read `DECISIONS.md` before changing anything it covers.

## Working rules (spec, Milestones)

- Work one milestone at a time and stop for review after each.
- Record any departure from the spec in `DECISIONS.md`, with the reason.
- Never hard-code a result. Every reported number is computed from files under `runs/`.
- When a check fails, fix the cause. Do not loosen the check.
- Ask before any step that needs paid compute, a gated model or a new data source.
- If a dataset id or config fails to load, stop and report it. Never substitute a source silently.
- Before believing a low number, check the spec's Pitfalls table.

## Context files

| File | Holds | Update when |
| --- | --- | --- |
| `PROGRESS.md` | milestone status, acceptance evidence, next steps, open decisions | a milestone check passes or a blocker appears |
| `DECISIONS.md` | departures from the spec and readings of ambiguous lines | any time the build differs from the spec |
| `README.md` | the public face: one figure, the toy test, the commands, the repo map, the credits and licences, the dated prior-work search | a source, a licence, a command or the layout changes |
| `FINDINGS.md` | the decision rule (frozen) and the results | never by hand: `lir analyze` writes all of it except the decision rule, which it carries over unchanged |

Add a file under `notes/` when a milestone needs working notes too long for `PROGRESS.md`, and link it from there. `notes/` also holds `randrot_floor_check.py`, the rerunnable evidence for `DECISIONS.md` D16. A script there is not a stage: it writes nothing under `runs/` and is not run by `pytest`, so rerun it by hand after any change to the layers, the maps or the controls, and update its docstring and D16 if the figures move.

## Spec map

Line numbers hold while the spec file is unedited; they were last set on 2026-12-12, after the edit that `DECISIONS.md` D37 records. Headings are the stable reference.

| Section | Lines |
| --- | --- |
| Scope, defaults, decisions for Skye | 44-76 |
| Setup: environment, models, stages, outputs | 78-129 |
| Default `config.yaml`, repo layout | 131-199 |
| Data | 201-241 |
| Method (1 pair, 2 fit, 3 patch, 4 controls, 5 layers, 6 isolated swap) | 243-304 |
| Metrics and the token table | 306-347 |
| Analysis: anatomy, ledger, decision rule, ladder | 349-391 |
| Milestones and acceptance checks | 393-433 |
| Explorer | 435-457 |
| Write-up | 459-482 |
| Pitfalls | 484-498 |
| Stretch goals | 500-510 |
| Appendix A (toy), Appendix B (sources) | 512-665 |

| Milestone | Read |
| --- | --- |
| M1 corpus | Data; Outputs table; `corpus` and `punct` config |
| M2 models and pairing | Setup > Models; Method 1 and 3; Pitfalls |
| M3 sweep and extract | Outputs table; Method 2 (`standardize`) and 5; Pitfalls |
| M4 fit | Method 2 and 4 |
| M5 evaluate | Method 3, 4 and 6; Metrics; Explorer > Data contract; Pitfalls |
| M6 analyze | Analysis; Metrics > Per class; Write-up |
| M7 explorer | Explorer; Data (gallery classes, credits) |
| M8 write-up | Write-up; Appendix B |

## Commands

```bash
source .venv/bin/activate            # Python 3.12, made with: uv venv --python 3.12 .venv
uv pip install -e .                  # exact pins live in pyproject.toml
pytest                               # all tests
pytest tests/test_toy_keyring.py     # the M0 acceptance check
python tests/test_toy_keyring.py     # print the Appendix A table
lir --help                           # one command per stage
lir corpus                           # about 25 s, needs network; rerun gives the same bytes
lir probe                            # about 30 s on MPS; start rule, patch identity, pairing, health
lir sweep                            # about 2 min on MPS at one depth; freezes the layer pair and standardize in the manifest
lir extract --model A                # about 4 min on MPS, 1.4 GB; then --model B, about 6 min, 2.2 GB
lir fit                              # about 40 s on CPU, 750 MB; pairs, four maps, controls, the M4 checks
caffeinate -i lir evaluate --direction A2B   # about 60 min on MPS; then --direction B2A, about 35 min. --resume keeps finished classes
caffeinate -i lir evaluate --direction A2B --size-check   # about 9 min on MPS; then --direction B2A, about 5 min. Run after both eval runs
lir analyze                          # about 35 s on CPU; rewrites FINDINGS.md and results/tables, results/figures, results/manifest.json
lir export-site                      # about 5 s on CPU; rewrites site/public/data. The first run needs the network for the passage credits
(cd site && npm install)             # once; built with Node 24 and npm 11
(cd site && npm test)                # about 2 s; Vitest and jsdom, reads site/public/data
(cd site && npm run build)           # type-checks, then writes site/dist (not committed)
(cd site && npm run preview)         # serves site/dist on this machine
(cd site && LIR_SITE_BASE=/projects/lostinrotation/ npm run build)   # the build for the explorer's address (DECISIONS.md, D38)
lir serve                            # live mode on 127.0.0.1:8765; loads both models and runs until Ctrl-C
(cd site && VITE_LIR_API=http://127.0.0.1:8765 npm run dev)   # the site with the live form, against a running lir serve
lir rehydrate                        # token text for local use, written outside results/
python notes/randrot_floor_check.py  # under 1 min on MPS; reads web validation documents, writes nothing; the evidence behind DECISIONS.md D16
```

## Conventions

- Code lives in `src/lir/`, one module per stage as in the spec's layout. `config.py` and `manifest.py` are shared by every stage.
- A stage loads settings with `lir.config.load_config`, takes its seed from `cfg.seed`, writes under `cfg.run_dir`, and ends with `lir.manifest.update_manifest`.
- Every command is built. `lir serve` and `lir probe` write nothing under `results/`, and `lir serve` does not touch the manifest.
- States are row vectors. A layer is a 0-based index into the decoder blocks. Position 0 is never fit, patched or scored.
- Result files keep `doc_id` and character offsets, never text. A document's token ids decode back into its text, so `tokens.parquet` keeps `token_id` and `next_token_id` only for `lir.config.GALLERY_CLASSES` (`DECISIONS.md`, D34). `lir.evaluate.withhold_ids` empties the rest when the table is written, and `read_table` returns both columns as nullable integers.
- Read a Hugging Face dataset with `lir.corpus.iter_rows`, never with `load_dataset(streaming=True)`: that iterator can hang the process at exit (`DECISIONS.md`, D8).
- Tokenize a document with `lir.models.encode`, so the start rule is handled in one place. Both models use the `newline` rule; the record is `stages.probe.start_rule` in the manifest.
- Load a model with `lir.models.load_lm`, run it with `forward` (cache off), read a block with `capture` and write one with `patch`. One model in memory at a time: call `unload` before the next.
- A forward hook that returns anything replaces the block's output. Return None from a hook that only reads.
- Take the layer pair and `standardize` from `lir.manifest.frozen_settings`, never from the config. It returns the swept choice when `lir sweep` has run and half depth otherwise, and it flags a sweep made under other settings as stale.
- Read stored states with `lir.extract.load_states` (memory-mapped) and `load_index`. Row `i` of `<class>_<split>.npy` is the index row with that class, split and `row`. Position 0 is not stored.
- Fit a rotation with `lir.maps.fit_rotation` and draw fit positions with `select_positions`, keyed by direction and class. Score patched rows with `lir.evaluate.score_rows`: one batch row per condition, None for the native row.
- Read fitted maps with `lir.maps.load_map(cfg, direction, name, cls)`, the controls with `load_controls` and the paired positions with `load_pairs`. `pairs.parquet` carries `row_src` and `row_rcv`, the rows of the two states in their `.npy` files. Every map has `apply(states)`, which returns `float32`.
- Fits go through `lir.maps.Moments`, sums that add across chunks and classes. Do not stack all nine classes in memory.
- The manifest is written with sorted keys. Read class order from a stage's `classes` list or the config, not from the order of a mapping in the manifest.
- Read the result tables with `lir.evaluate.read_table(cfg, name, direction)`, where `name` is `tokens`, `isolated` or `gallery`. `tokens.parquet` is 60 MB: keep it under GitHub's 100 MB file limit. Class numbers come from `lir.evaluate.summarize`: average within each document, then across documents.
- `lir evaluate` scores one direction per run and keeps the other direction's rows. `src_loss` is the other direction's `loss_native`, so it is empty until both have run.
- To change a number, a table, a figure or a sentence in `FINDINGS.md`, change `src/lir/analyze.py` and rerun `lir analyze`. The text is built in `render_findings` and must hold for any data: no result is written into it.
- `lir analyze` reads only files under `results/`, plus the stored states for the ladder. In a clone without states it reuses `results/tables/ladder.csv`, and it reads `results/manifest.json` in place of the run's manifest.
- Every interval in the analysis uses `lir.analyze.class_weights`: documents resampled within their class, the same draw in every table. Take a class number as the mean over documents of each document's mean.
- The decision rule is applied by `lir.analyze.decide`. Its thresholds are constants there and mirror the rule's text; do not change either.
- `lir export-site` reads `results/tables/*.csv`, the token and gallery tables, the corpus and each receiver's tokenizer. Rerun it after `lir analyze`, then `npm test` in `site/`. It writes text only for `lir.config.GALLERY_CLASSES` and refuses anything else. Keep each file under `export_site.MAX_FILE_BYTES`.
- The site's data contract is the docstrings of `src/lir/export_site.py` and the types in `site/src/data.ts`. Change both together, and `export_site.SCHEMA_VERSION` with them.
- The site shows no number of its own: every figure on it comes from `summary.json` or a passage file. Its colours are custom properties at the top of `site/src/styles.css`, one block per theme. The look is a placeholder until Skye sets it (`DECISIONS.md`, D33).
- Live mode scores a text with the eval stage's functions (`evaluate.condition_states`, `score_document`) and encodes it with `export_site.encode_direction`. Change the passage shape in one place and `lir serve` follows.
- A figure goes through `lir.analyze._frame`, which places the title, the legend and the source note in bands set in inches. Look at every PNG after changing a figure: no test checks layout.
- Token classes and frequency bins come from `lir.features`. They read the corpus text at a token's character span and need no tokenizer.
- A stage that loads a model reads the corpus first, so a missing corpus fails before any download.
- Tests that need a model use the `toy_run` fixture in `tests/conftest.py`: a tiny random model in both roles, a toy tokenizer and a small corpus in a temporary directory.
- GPU stages run on this Mac's MPS device in `float16`. `LIR_DEVICE=cpu` or `--device cpu` forces CPU and `float32`.
- `timeout` is not installed on this Mac. Bound a network script from inside Python.

## Things that are easy to get wrong

- The spec's sources (TransLatent, Plato's Key, iKey and others) date from November and December 2026. Fetch them when a milestone needs them; do not write their code or numbers from memory. `lir.pairing.pair_positions` is ported from github.com/poloclub/TransLatent at commit `3ce7836`; clone it again to read more of it, and do not import its package.
- Position 0 has a norm about 200 times the others in both models. One such state among thousands of ordinary ones collapses a fitted map. Check for outsized states wherever states are stored or fit (`lir.probe.outsized_states`).
- The `punct` characters are `punct.characters` in the config. The run was not repeated when that key replaced a file, so the stage records in the manifest still say `punct_provisional` and `generated (placeholder alphabet)` (`DECISIONS.md`, D37). Do not read them as a caveat on the numbers, and do not rerun `lir corpus` to tidy them: that makes every GPU stage stale.
- The decision rule in `FINDINGS.md` must be committed to git before `lir evaluate` first runs (M6 acceptance). `lir evaluate` refuses to run while `FINDINGS.md` is untracked or modified, which includes the time between a run of `lir analyze` and the commit of what it wrote. The size check has no such guard.
- `lir analyze` refuses to write `FINDINGS.md` when its decision-rule section differs from the one in the commit the eval run recorded. Do not work around it.
- Most of the loss into Granite falls on inexactly paired tokens (`results/tables/pairing.csv`). Before reading a difference between the two directions as a property of the models, check it on exactly paired tokens.
- The layer pair is final: block 14 of Qwen and block 20 of Granite (`DECISIONS.md`, D15). Eval documents have been scored, so `lir sweep` refuses to run again in this run.
- `lir evaluate --direction B2A` exits with status 1 because one M5 check fails: `randrot` recovers more than 0.15 on `web`. The failure is on record with its cause (`DECISIONS.md`, D16) and its test is a strict expected failure. Do not loosen the limit or drop the test.
- Qwen's `mean` floor is worse than a uniform guess, so recovery into Qwen reads high. Compare the two directions in nats (excess loss), not in recovery (D16).
- `float16` on MPS is not bit-identical between batch shapes. Compare losses with a tolerance, never with `==`.
- A long GPU stage dies if the Mac sleeps. Start it under `caffeinate -i`.
- `site/public/data/` is committed and holds gallery text (D27). Never write `web` or `code` text there, or anywhere under `results/`.
- Publishing the site is Skye's call. Do not deploy it or link the repo to a host without being asked. Its address is to be `skyejackelmarken.com/projects/lostinrotation` (D38); the personal site is another project, outside this repo, and is not to be changed from here without being asked.
- A build made with `VITE_LIR_API` set shows the live form. Build for publishing without it.
- `notebooks/colab_gpu_stages.ipynb` has never been run (D39). Keep its first cell saying so until it has.
- Commit only when Skye asks.
- The repo is public on GitHub since 2026-12-12. Everything committed is published on the next push, so check a new file for third-party text, token ids of `web` or `code`, machine names and paths before it is committed.
- The history was rewritten once before publication (`DECISIONS.md`, D35). The original history held the ids that D34 removes: never push it, a bundle of it or an old ref, and never force-push `main`.
- Commits use the name and the GitHub no-reply address in this repo's git config. Do not commit under a machine-derived address.
- No test may need the network or a downloaded model. `pytest` has to pass in a fresh clone with the Hugging Face hub switched off; tests that need the run's states or maps skip there.
