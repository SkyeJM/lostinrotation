# Progress

Last updated: 2026-12-10, end of M0.

**Current state: M0 is built and its check passes. Waiting for Skye's review before M1.**

## Milestones

- [x] **M0. Scaffold and toy test.** Awaiting review.
- [ ] **M1. Corpus.** Next.
- [ ] **M2. Models and pairing.**
- [ ] **M3. Sweep and extract.**
- [ ] **M4. Fit.**
- [ ] **M5. Evaluate.**
- [ ] **M6. Analyze.**
- [ ] **M7. Explorer.**
- [ ] **M8. Write-up.**

## M0 evidence (2026-12-10)

Accept: the four toy assertions pass on CPU in under two minutes.

- `pytest tests/test_toy_keyring.py`: 1 passed in 1.5 s on CPU (Apple M4 Max, Python 3.12.15, numpy 2.5.5).
- `python tests/test_toy_keyring.py` prints a table that matches the spec's Appendix A in all 20 cells.
- `pytest`: 13 passed, 3 skipped. The three skips are the placeholder tests for M2 and M4.
- `lir --help` lists the seven stages and the two auxiliary commands. Each one validates `config.yaml`, reports that it is not built, and exits with status 2.

What exists: the layout, `config.yaml` (the spec's defaults, unchanged), `pyproject.toml` with exact pins, `lir.config`, `lir.manifest`, `lir.cli`, docstring-only stubs for the stage modules, and `FINDINGS.md` holding the decision rule.

What does not exist yet: any stage, the Colab notebook, the site, a licence file, and any result.

## Waiting on Skye

From the spec's "Decisions for Skye":

- [ ] Put the ten-character alphabet in `data/alphabet.txt` on one line. Needed by M1 for final `punct` results. Until then M1 uses the placeholder and labels `punct` provisional.
- [ ] Choose where the GPU stages run: Colab (default) or a local machine. Needed by M2, which loads both models. This machine is an M4 Max with 48 GB of memory, so local runs on MPS are possible.
- [ ] Choose the explorer's name and URL. Needed by M7.
- [ ] Decide whether the replication pair is worth a paid GPU session. Stretch goal only.

From the build:

- [ ] Git: the repo is initialised on `main` with nothing committed. Say when to commit. The decision rule in `FINDINGS.md` has to be in a commit before `lir evaluate` first runs.
- [ ] Repo name and remote. The directory is `lostinrotation/` (see `DECISIONS.md` D1). The Colab notebook in M3 needs a URL to clone.

## Next: M1 corpus

Accept: 150 fit and 150 eval documents per class; no document in two splits; a rerun gives identical bytes; every source has a licence string in the manifest.

Plan:

1. Load each of the eight dataset sources once, streamed, and confirm the id, config and text field. If one fails, stop and report it.
2. Build the document rules: row offset 3,000, 200 to 1,200 characters cut at the last whitespace, dataset order, no sampling.
3. Build the `structured` records and the seeded `punct` generator.
4. Write `corpus.parquet` with a fixed row order and fixed writer settings, then check that two runs give the same bytes.
5. Copy each source's licence string from its dataset card into the manifest.

Open point for M1: the spec says to truncate to 256 tokens in either tokenizer. That needs both tokenizers at corpus time, which is a download of tokenizer files only, on CPU. Confirm the reading at the start of M1.

## Watch list

- The pins in `pyproject.toml` come from a macOS arm64 install. On Colab the same pins resolve to Linux CUDA wheels. This is unverified until the notebook first runs in M3.
- `runs/<run_id>/manifest.json` sits outside `results/`, so `.gitignore` leaves it uncommitted, as the spec's "only `results/` is committed" requires. M8 needs the manifest in the release. Settle at M6 whether `lir analyze` copies it into `results/`.
- The licence file (MIT) and the TransLatent notice beside `pair_positions` are due at M2 and M8.
