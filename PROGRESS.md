# Progress

Last updated: 2026-12-11, end of M4.

**Current state: M4 is built and its acceptance checks pass. Waiting for Skye's review before M5. M4 is not committed. The review has one decision that M5 cannot start without: see "Before M5" below.**

## Milestones

- [x] **M0. Scaffold and toy test.** Committed as `d3e1c4d`.
- [x] **M1. Corpus.** Committed as `c033439`.
- [x] **M2. Models and pairing.** Committed as `c8d7589`.
- [x] **M3. Sweep and extract.** Committed as `ae3cc17`. Layers frozen at block 7 of Qwen and block 10 of Granite, `standardize: none`.
- [ ] **M4. Fit.** Built, awaiting review, not committed.
- [ ] **M5. Evaluate.** Next.
- [ ] **M6. Analyze.**
- [ ] **M7. Explorer.**
- [ ] **M8. Write-up.**

## M4 evidence (2026-12-11)

`lir fit` runs on the CPU in 38 seconds and writes 750 MB under `runs/default/maps/`: for each direction the position pairs, the `global` and `pooled` maps, nine `local` and nine `flex` maps, and the controls.

| Check | Result |
| --- | --- |
| `R R^T` or `R^T R` equals the identity within 1e-5 | Pass for all 24 rotations: `global`, `pooled`, nine `local` and `randrot` in each direction. The largest departure is 5e-15 as fitted. A test repeats the check on the `float32` arrays as stored. |
| On held-out `web` positions the `global` cosine beats the shuffled-pairing null, with both logged | Pass. Qwen into Granite: 0.609 against 0.030. Granite into Qwen: 0.710 against 0.038. The held-out positions are those of the 50 `web` validation documents. |
| The `flex` penalty is logged for each class | Pass. It is 0.1 for every class except `punct`, in both directions. For `punct` it is 0.01, the smallest value in the spec's grid, so the best penalty for `punct` may lie below the grid. |

Tests: 154 passed, 1 skipped (the TransLatent agreement test; the package is not installed).

What the stage fit, from the manifest:

| | Qwen into Granite | Granite into Qwen |
| --- | --- | --- |
| Paired positions, all documents | 567,222 | 495,078 |
| `global`: positions drawn from `web` fit | 30,000 of 37,369 | 30,000 of 31,740 |
| `pooled`: every fit position | 278,046 | 242,685 |
| `local`: classes that needed a draw | `web`, `wiki_en`, `french`, `punct` | `web`, `punct` |
| Token ids in the `tokonly` table | 14,092 | 22,295 |
| `flex` held-out R² at the chosen penalty | 0.46 to 0.70 by class | 0.55 to 0.76 by class |
| Lowest paired share in any class and split | 0.9987 | 0.9994 |
| Exact pairing rate by class | 0.77 (`french`) to 0.91 (`math`) | 0.88 (`code`, `punct`) to 0.99 (`math`) |

The stored `global` map reproduces the sweep. Patched into Granite on the validation documents it gives a loss of 4.4101 nats, the sweep's figure for the frozen pair.

## Before M5: the two acceptance checks at risk

M5 must pass three checks on `web`: `selfmap` equals `native`, `randrot` and `otherdoc` recover under 0.15, and `global` beats `tokonly`. With the maps fit, these can be previewed on the 50 `web` validation documents without reading any eval document. I ran that preview at the frozen layers, and again at half depth in a scratch run outside the repo.

Recovery on `web` validation, with the M4 maps and controls:

| Condition | Blocks 7 and 10 (frozen) | | Blocks 14 and 20 (half depth) | |
| --- | --- | --- | --- | --- |
| | Qwen into Granite | Granite into Qwen | Qwen into Granite | Granite into Qwen |
| `tokonly` | 0.682 | 0.680 | 0.537 | 0.699 |
| `global` | 0.681 | 0.943 | 0.577 | 0.952 |
| `pooled` | 0.677 | 0.941 | 0.575 | 0.951 |
| `flex` (for `web`) | 0.673 | 0.936 | 0.568 | 0.960 |
| `randrot` | 0.111 | 0.217 | -0.123 | 0.395 |
| `otherdoc` | -0.350 | -0.303 | -0.610 | 0.036 |
| `selfmap` | 1.000 | 1.000 | 1.000 | 1.000 |

- **`global` against `tokonly`, from Qwen into Granite.** At the frozen layers it is a tie that leans the wrong way: 4.410 nats against 4.401. At half depth `global` leads by 0.04. The gap closed since the M3 review because the token table is now built from all nine classes, as M5's will be.
- **`randrot`, from Granite into Qwen.** It recovers 0.22 at the frozen layers and 0.39 at half depth, over the 0.15 limit at both. The cause is the floor, not the control. Gaussian noise of the same norm, which knows nothing about the document, scores the same as `randrot` (9.30 against 9.36 nats at block 7). The constant `mean` state costs Qwen 11.3 nats at block 7 and 14.8 at block 14, and a uniform guess over its vocabulary costs 11.9. So for Qwen the floor sits at or below chance, and anything that varies by position clears it.
- **`flex` is below `local` on `web`** in three of the four cells. The Pitfalls table names two causes, and both fixes are in place: the penalty is chosen on held-out fit documents and the output is rescaled. The ridge prediction without the rescaling scores about the same, so the rescaling is not what costs.

These are validation documents. The eval documents may differ, but there are three times as many of them and nothing suggests they will.

The preview came from two scratch scripts that are not in the repo, `maps_check.py` and `floor_check.py`, run against `runs/default/` and against a half-depth copy of the run in the session's scratch directory. M5 computes the same quantities on eval documents and supersedes them.

## Waiting on Skye

Raised by M4:

- [ ] **The layers, once more.** At blocks 7 and 10, M5's `global` beats `tokonly` check is a coin flip from Qwen into Granite. At half depth it has a 0.04 margin. A failed check after the eval run cannot be fixed by changing layers, because the pair is frozen once eval documents are scored. Switching to half depth now costs about 10 minutes of extraction and fitting. It needs a decision on how: a new `run_id` with no sweep, or a config setting that overrides the sweep.
- [ ] **The `randrot` limit of 0.15.** It will fail from Granite into Qwen at either depth, for the reason above. The working rules say not to loosen a check, so this one is Skye's: keep it and record the failure as a finding about the floor, or restate it.
- [ ] **Readings R20 to R27** in `DECISIONS.md`. The ones with consequences: `mean` and `tokonly` come from all nine classes (R20), and the shuffled-pairing null is a map fit on shuffled pairs (R23).
- [ ] **Commit M4.**

Still open from earlier:

- [ ] **One pair for both directions, scored by the mean recovery** (R15), **`results/sweep.parquet`** (D13) and **`src/lir/sweep.py`** (D12). Raised at the M3 review and not objected to, so they stand as built.
- [ ] **Start-rule rulings** (R11 and D11), **the `lir probe` command** (D10), **one document per book and per repository** (D7) and **relation as a property id** (R6). Raised at earlier reviews and not objected to.
- [ ] **A remote for the repo.** The Colab notebook clones from a URL. It is planned for M5, when all five stages it runs exist (D5).
- [ ] **Git identity.** No `user.name` or `user.email` is set, so commits carry a machine-derived address. Set them and rewrite the authors before the first push.
- [ ] Put the ten-character alphabet in `data/alphabet.txt` on one line. `punct` is provisional until then. Afterwards rerun `lir corpus`, both extracts and `lir fit`; the sweep reads only `web` and stays valid.
- [ ] Choose the explorer's name and URL. Needed by M7.
- [ ] Decide whether the replication pair is worth a paid GPU session. Stretch goal only.

## Next: M5 evaluate

Accept: `selfmap` loss equals `native` loss. On `web`, `randrot` and `otherdoc` recover under 0.15 and `global` beats `tokonly`. If that last check fails, work through Pitfalls before treating it as a result.

Plan:

1. `lir evaluate --direction A2B|B2A`: for each eval document, one forward pass of the receiver with one batch row per condition, and `tokens.parquet` with the loss, KL, top-1 agreement and cosine of every evaluated token. `score_rows` in `evaluate.py` already does the batched pass for the loss.
2. `features.py`: `token_class`, `freq_bin`, `is_word_start`, `n_chars`, `ctx_tokens`, and `src_loss` where the pairing is exact.
3. The isolated swap, 16 positions a document, to `tokens_isolated.parquet`.
4. `gallery_preds.parquet`, `lir rehydrate`, and the explorer's data contract.
5. The Colab notebook, if the repo has a remote by then.
6. Before the first run, confirm that the decision rule in `FINDINGS.md` is committed. It has been since M0.

## Watch list

- M5's run time. The sweep's patched passes took 1.1 seconds per document for Granite and 0.7 for Qwen, at nine rows a batch. M5 has 1,350 eval documents per direction at ten rows, so about 45 minutes for the main path on this Mac. The isolated swap adds 32 more rows per document.
- The `flex` penalty for `punct` sits at the lower edge of the grid in both directions.
- The pins in `pyproject.toml` come from a macOS arm64 install. On Colab the same pins resolve to Linux CUDA wheels. Unverified until the notebook first runs.
- `runs/<run_id>/manifest.json` sits outside `results/`, so it is not committed. M8 needs it in the release. Settle at M6 whether `lir analyze` copies it into `results/`.
- `corpus.parquet`, `states/` and `maps/` are not committed. A fresh clone rebuilds them with `lir corpus`, `lir extract` and `lir fit`. Together they take 4.4 GB.
- The exact pairing rate is 0.77 to 0.91 when Granite receives. Report both rates by class and keep `exact` as a covariate, as the Pitfalls table says.
- A sweep on another machine could pick another pair where candidates are close. Here the lead over the runner-up is several times its bootstrap spread, and two runs on this Mac gave identical figures.
- The repo's own licence file (MIT) is due at M8. The TransLatent notice sits in `src/lir/pairing.py`.
- Hugging Face requests are unauthenticated. Setting `HF_TOKEN` raises the rate limits.
