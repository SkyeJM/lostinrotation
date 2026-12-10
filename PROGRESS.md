# Progress

Last updated: 2026-12-11, end of M3.

**Current state: M3 is built and its acceptance checks pass. Waiting for Skye's review before M4. M3 is not committed.**

## Milestones

- [x] **M0. Scaffold and toy test.** Committed as `d3e1c4d`.
- [x] **M1. Corpus.** Committed as `c033439`.
- [x] **M2. Models and pairing.** Committed as `c8d7589`.
- [ ] **M3. Sweep and extract.** Built, awaiting review, not committed.
- [ ] **M4. Fit.** Next.
- [ ] **M5. Evaluate.**
- [ ] **M6. Analyze.**
- [ ] **M7. Explorer.**
- [ ] **M8. Write-up.**

## M3 evidence (2026-12-11)

All of it ran on this Mac's GPU (MPS, `float16`): `lir sweep` in 6 minutes, `lir extract` in 4 minutes for Qwen and 6 for Granite.

| Check | Result |
| --- | --- |
| Array shapes match the token counts | Pass. A test tokenizes all 2,750 documents again with each model's tokenizer and compares. Qwen: 497,942 tokens, 495,192 states. Granite: 570,294 tokens, 567,544 states. The difference is one position 0 per document. |
| No NaN or infinity | Pass, in all 38 files. Both models are stored as `float16`; nothing overflowed. |
| No position-0 rows | Pass. In each index, every document's positions run from 1 to its last token with no gap. |
| The chosen layer pair and `standardize` setting are in the manifest | Pass. Block 7 of Qwen, block 10 of Granite, `standardize: none`, under `stages.sweep.chosen`. Both extract records carry the same values. |

Tests: 126 passed, 1 skipped (the TransLatent agreement test; the package is not installed).

Other checks made along the way:

- **The states on disk reproduce the sweep.** A scratch script fit the `global` map from the stored `web` fit states and patched Granite on the validation documents. It drew the same 30,000 of 37,369 positions and got an A2B recovery of 0.6894. The sweep's figure for that candidate is 0.6894.
- **No outsized states in any class.** The largest norm in any file is 2.4 times the file's median for Qwen and 1.9 times for Granite. This closes the M2 watch item for all nine classes.
- **No document was cut by the 256-token guard.**
- **The probe passes at the frozen layers.** Self-patching changes logits by 0.0 in both models. Participation ratios are 185.0 (Qwen, block 7) and 144.3 (Granite, block 10), and the CKA on `web` is 0.628.

### What the sweep found

`global` recovery on the 50 `web` validation documents, by patched loss. The full table of 18 candidates is in `stages.sweep.candidates`, and the per-document losses are in `results/sweep.parquet`.

| Qwen block | Granite block | `standardize` | A2B | B2A | Mean | |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | 10 | none | 0.689 | 0.947 | 0.818 | chosen |
| 14 | 10 | none | 0.695 | 0.930 | 0.813 | runner-up; best for A2B alone |
| 9 | 10 | none | 0.694 | 0.926 | 0.810 | lowest excess loss |
| 14 | 20 | none | 0.612 | 0.938 | 0.775 | half depth, the default |

- The chosen pair leads the runner-up by 0.0056, with a 95% bootstrap interval over documents of 0.0041 to 0.0071. It leads the default by 0.043.
- `standardize: diag` is worse than `none` for every one of the nine pairs, by 0.01 to 0.02.
- **The two directions differ a lot.** Across the 18 candidates, Granite's states translated into Qwen recover 0.90 to 0.95. Qwen's states translated into Granite recover 0.56 to 0.70.
- **The width difference is not the cause.** Qwen's 1,536 dimensions cannot fill Granite's 2,048. But Granite's own states, with everything outside the map's 1,536-dimensional reach set to the mean, still recover 0.9994.
- **The numbers are in the range TransLatent reports for this kind of map.** Its per-pair rotation with one scale (`rot_doc` in its appendix results, commit `3ce7836`) recovers from 0.29 to 0.95 across its model pairs, with gaps between the two directions of a pair as large as ours. None of its pairs is this pair.
- **Token identity is a strong baseline at the chosen layers.** A table of Granite's mean state per token, built on `web` fit documents alone, recovers 0.639 at block 10. `global` recovers 0.689 there. In the other direction the figures are 0.636 and 0.947. At half depth token identity recovers 0.527 and 0.519.

## Waiting on Skye

Raised by M3:

- [ ] **The layer choice.** The spec's rule picks blocks 7 and 10, the shallowest pair in the sweep. Two things about that pick are worth a look before M5 scores any eval document; after that it is frozen.
  - Recovery divides by the gap between the `mean` floor and the ceiling, and that gap differs by layer. Qwen's block 7 and block 9 give nearly the same patched loss as receivers (2.783 and 2.781 nats). Block 7 wins because writing the mean state there costs more (12.04 against 9.26 nats). Ranked by excess loss the pick would be blocks 9 and 10.
  - M5 requires `global` to beat `tokonly` on `web`. From Qwen into Granite the margin at block 10 is 0.05, and M5's token table will be built from all nine classes, which can only help `tokonly`. At half depth the margin is 0.085.
  - The options are to keep the spec's rule (blocks 7 and 10), to stay at half depth (blocks 14 and 20, where TransLatent's numbers apply), or to rank by excess loss (blocks 9 and 10). Changing means a line in `config.yaml` or a change to the rule, then ten minutes to extract again.
- [ ] **One pair for both directions, scored by the mean recovery** (`DECISIONS.md` R15). The spec does not say how to choose one pair when the directions disagree.
- [ ] **`results/sweep.parquet`**, a new committed output (`DECISIONS.md` D13), and the new `src/lir/sweep.py` (D12).
- [ ] **Commit M3.**

Still open from earlier:

- [ ] **Start-rule rulings** (`DECISIONS.md` R11 and D11) and **the `lir probe` command** (D10). Raised at the M2 review and not objected to, so they stand as built.
- [ ] **One document per book and per repository** (D7) and **relation as a property id** (R6). Raised at the M1 review and not objected to, so they stand as built.
- [ ] **A remote for the repo.** The Colab notebook clones from a URL. It is now planned for M5, when all five stages it runs exist (`DECISIONS.md` D5).
- [ ] **Git identity.** No `user.name` or `user.email` is set, so commits carry a machine-derived address. Set them and rewrite the authors before the first push.
- [ ] Put the ten-character alphabet in `data/alphabet.txt` on one line. `punct` is provisional until then. Afterwards rerun `lir corpus` and both extracts; the sweep reads only `web` and stays valid.
- [ ] Choose the explorer's name and URL. Needed by M7.
- [ ] Decide whether the replication pair is worth a paid GPU session. Stretch goal only.

## Next: M4 fit

Accept: `R R^T` or `R^T R` equals the identity within 1e-5; on held-out `web` positions the `global` cosine beats the shuffled-pairing null, with both numbers logged; the `flex` penalty is logged for each class.

Plan:

1. `lir fit` reads the stored states and indexes, pairs positions for both directions, and writes `maps/<direction>/`: the position pairs, then means, rotations, scales, ridge weights and control tables.
2. The four maps: `global` (the sweep's draw of 30,000 `web` fit positions), `pooled` (every fit position of all nine classes), `local` (up to 30,000 per class) and `flex` (ridge on the `local` positions, penalty chosen on a held-out fifth of the class's fit documents, output rescaled to the receiver's mean centered norm).
3. The controls that need fitting: the `mean` state, the `tokonly` table with its shrinkage, and the random orthogonal matrix for `randrot`.
4. `fit_rotation`, `select_positions` and `fit_token_table` exist already in `maps.py`. Read TransLatent's rescaled ridge baseline again before writing `flex`.

## Watch list

- M5's run time. The sweep's patched passes took 1.1 seconds per document for Granite and 0.7 for Qwen, at nine rows a batch. M5 has 1,350 eval documents per direction at ten rows, so about 45 minutes for the main path on this Mac. The isolated swap adds 32 more rows per document.
- The pins in `pyproject.toml` come from a macOS arm64 install. On Colab the same pins resolve to Linux CUDA wheels. Unverified until the notebook first runs.
- `runs/<run_id>/manifest.json` sits outside `results/`, so it is not committed. M8 needs it in the release. Settle at M6 whether `lir analyze` copies it into `results/`.
- `corpus.parquet` and `states/` are not committed. A fresh clone rebuilds them with `lir corpus` and `lir extract`. The states take 3.6 GB.
- The exact pairing rate is 0.833 when Granite receives. Report both rates by class and keep `exact` as a covariate, as the Pitfalls table says.
- A sweep on another machine could pick another pair where candidates are close. Here the lead over the runner-up is several times its bootstrap spread, and two runs on this Mac gave identical figures.
- The repo's own licence file (MIT) is due at M8. The TransLatent notice sits in `src/lir/pairing.py`.
- Hugging Face requests are unauthenticated. Setting `HF_TOKEN` raises the rate limits.
