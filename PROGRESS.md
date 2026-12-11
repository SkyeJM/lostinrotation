# Progress

Last updated: 2026-12-11, end of M5.

**Current state: M5 is built and both directions have run on the eval documents. Every acceptance check passes except one: `randrot` recovers 0.404 on `web` when Qwen receives, over the limit of 0.15. That failure was expected, the limit is kept as written, and its cause is recorded (`DECISIONS.md`, D16). Skye reviewed M5 on 2026-12-11 and it is committed with this file. M6 is next.**

## Milestones

- [x] **M0. Scaffold and toy test.** Committed as `d3e1c4d`.
- [x] **M1. Corpus.** Committed as `c033439`.
- [x] **M2. Models and pairing.** Committed as `c8d7589`.
- [x] **M3. Sweep and extract.** Committed as `ae3cc17`. It froze blocks 7 and 10; the pair was changed to half depth before M5 (D15).
- [x] **M4. Fit.** Committed as `ec0d702`, at blocks 7 and 10. The maps were refit at blocks 14 and 20 for M5.
- [x] **M5. Evaluate.** Reviewed on 2026-12-11 and committed. One check fails on record (D16).
- [ ] **M6. Analyze.** Next.
- [ ] **M7. Explorer.**
- [ ] **M8. Write-up.**

## The layer switch (2026-12-11)

`layers.sweep` in `config.yaml` is `[0.5]`, so the pair is block 14 of Qwen and block 20 of Granite (D15). Everything downstream was rerun on this Mac before any eval document was read.

| Stage | Time | Result |
| --- | --- | --- |
| `lir sweep` | 100 s | Two candidates, `standardize` `none` and `diag`. It kept `none`: `global` recovery 0.612 into Granite and 0.938 into Qwen on `web` validation, mean 0.775, against 0.755 for `diag`. |
| `lir extract` | 201 s and 324 s | 495,192 states for Qwen and 567,544 for Granite, the same counts as at the old layers. |
| `lir fit` | 39 s | Held-out `web` cosine for `global`: 0.620 against a shuffled-pairing null of 0.042 into Granite, and 0.709 against 0.053 into Qwen. The `flex` penalty is 0.1 for every class except `punct`, where it is 0.01. The largest departure from orthonormality is 4.8e-15. |

The M3 sweep over three depths is kept as `runs/default/results/sweep_three_depths.parquet`. Eval documents are now scored, so the pair is final and `lir sweep` refuses to run again in this run.

## M5 evidence (2026-12-11)

`lir evaluate` ran once per direction on MPS in `float16`: 3,579 seconds with Granite receiving and 2,083 with Qwen receiving. Both stage records in the manifest carry the same inputs (maps, states, seed, conditions) and the same decision-rule commit, `d3e1c4d`, made on 2026-12-10.

| File under `runs/default/results/` | Rows | Size |
| --- | --- | --- |
| `tokens.parquet` | 515,903: 275,315 into Granite and 240,588 into Qwen, from 1,350 documents each | 60 MB |
| `tokens_isolated.parquet` | 43,200: 16 positions in every document, both directions | 1.3 MB |
| `gallery_preds.parquet` | 806,250: the first 30 documents of the 7 gallery classes, 10 conditions | 12 MB |

Acceptance, all figures on `web` eval documents:

| Check | Qwen into Granite | Granite into Qwen |
| --- | --- | --- |
| `selfmap` loss equals `native` loss | Pass. The largest class gap is 0.00009 nats (`poetry`). | Pass. The largest class gap is 0.00001 nats (`code`); seven classes match exactly. |
| `randrot` recovers under 0.15 | Pass: -0.108 | **Fail: 0.404.** Recorded with its cause in D16. |
| `otherdoc` recovers under 0.15 | Pass: -0.608 | Pass: 0.039 |
| `global` beats `tokonly` | Pass: 0.608 against 0.537. The loss gap is 0.47 nats, 95% interval 0.35 to 0.60. | Pass: 0.952 against 0.696. The loss gap is 3.21 nats, interval 3.07 to 3.37. |

Tests: 193 passed, 1 skipped (the TransLatent agreement test; the package is not installed), 1 expected failure (the `randrot` check above, marked strict). `lir rehydrate` wrote all 515,903 rows with their text to `runs/default/rehydrated/`, which git ignores.

Recovery by class, from the stage's report. Losses are in nats.

Qwen into Granite:

| Class | native | mean | tokonly | global | pooled | local | flex | randrot | otherdoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `web` | 1.934 | 8.564 | 0.537 | 0.608 | 0.607 | 0.608 | 0.599 | -0.108 | -0.608 |
| `wiki_en` | 1.706 | 8.665 | 0.571 | 0.568 | 0.577 | 0.578 | 0.564 | -0.193 | -0.514 |
| `code` | 1.520 | 10.147 | 0.607 | 0.665 | 0.768 | 0.795 | 0.799 | -0.166 | -0.108 |
| `math` | 0.634 | 8.536 | 0.716 | 0.715 | 0.776 | 0.777 | 0.773 | -0.147 | -0.272 |
| `dialogue` | 1.160 | 7.618 | 0.660 | 0.709 | 0.763 | 0.766 | 0.763 | -0.156 | -0.582 |
| `french` | 1.624 | 9.707 | 0.627 | 0.534 | 0.626 | 0.632 | 0.626 | -0.271 | -0.281 |
| `structured` | 1.916 | 9.974 | 0.799 | 0.653 | 0.778 | 0.778 | 0.803 | -0.275 | -0.106 |
| `poetry` | 2.836 | 8.184 | 0.535 | 0.532 | 0.563 | 0.575 | 0.574 | -0.217 | -0.489 |
| `punct` | 3.940 | 9.701 | 0.972 | 0.677 | 0.914 | 0.928 | 0.941 | -0.440 | 0.568 |

Granite into Qwen:

| Class | native | mean | tokonly | global | pooled | local | flex | randrot | otherdoc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `web` | 2.337 | 14.873 | 0.696 | 0.952 | 0.951 | 0.952 | 0.961 | 0.404 | 0.039 |
| `wiki_en` | 2.229 | 14.278 | 0.731 | 0.933 | 0.946 | 0.947 | 0.957 | 0.251 | 0.007 |
| `code` | 1.650 | 14.462 | 0.683 | 0.824 | 0.905 | 0.929 | 0.935 | 0.166 | 0.100 |
| `math` | 0.508 | 12.768 | 0.796 | 0.884 | 0.924 | 0.928 | 0.942 | 0.184 | 0.039 |
| `dialogue` | 1.406 | 15.212 | 0.850 | 0.960 | 0.969 | 0.975 | 0.984 | 0.437 | 0.127 |
| `french` | 2.195 | 15.603 | 0.774 | 0.669 | 0.934 | 0.935 | 0.944 | 0.133 | 0.085 |
| `structured` | 2.540 | 13.742 | 0.886 | 0.841 | 0.935 | 0.949 | 0.963 | 0.018 | 0.015 |
| `poetry` | 3.882 | 15.449 | 0.803 | 0.955 | 0.961 | 0.965 | 0.976 | 0.437 | 0.284 |
| `punct` | 4.041 | 14.585 | 0.984 | 0.841 | 0.962 | 0.971 | 0.986 | 0.319 | 0.759 |

`selfmap` recovers 1.000 in every cell. On `web`, `local` equals `global` by construction. The `mean` floor is more than 0.5 nats above `native` in every class, so recovery is reportable everywhere. Fidelity is within 0.04 of recovery for every condition and class.

## Pitfalls checked

| Symptom in the spec's table | What the run shows |
| --- | --- |
| Recovery near zero in every class | No. `global` recovers 0.53 to 0.96. |
| Patched loss far above the `mean` floor | Only the two controls, into Granite, and not from scale. On `web` eval positions the translated states have the native norm: 14.43 against 14.41 into Granite and 57.2 against 58.5 into Qwen. `otherdoc` sits above the floor because confident states from the wrong document mislead more than a constant does. |
| `selfmap` differs from `native` | No, see the acceptance table. |
| NaN or infinity | None. The stage stops on one. |
| Paired share or `exact` rate low | `exact` is 0.84 overall when Granite receives (0.78 in `french` to 0.91 in `math`) and 0.96 when Qwen receives. It is a column in the table for M6. |
| `flex` worse than `local` | Yes, into Granite, in five classes: by 0.02 to 0.10 nats in `web`, `wiki_en`, `math`, `dialogue` and `french`, each with an interval that excludes zero. `flex` is ahead in `code`, `structured` and `punct`, and in every class into Qwen. Both of the spec's fixes are already in place (penalty chosen on held-out fit documents, output rescaled to the receiver's norm), so this stands as a result. The ledger's shape line will be negative for those five. |
| Numbers change between runs | Model and dataset commits are pinned and every seed comes from the config. `float16` on MPS differs in the last digits between batch shapes. |

## Things the review should know

- **Recovery is not comparable between the two directions.** Qwen's `mean` floor costs 14.87 nats on `web`, 2.9 more than a uniform guess. Granite's costs 8.56, 2.2 less than one. In nats the gap between directions is still large: `global` leaves an excess of 2.60 nats a token into Granite and 0.61 into Qwen. M6's ledger works in nats, so it is not affected. D16 has the detail.
- **`global` loses to `tokonly` outside `web` in several classes.** Into Granite: `french`, `structured` and `punct` clearly, and `wiki_en`, `math` and `poetry` are ties. Into Qwen: `french`, `structured` and `punct`. The M5 check is on `web` only and passes. In `punct` the next token depends almost only on the current one, so `tokonly` recovers 0.97 to 0.98 and context recovery divides by nearly zero (-10 and -9). M6 should not report context recovery for `punct`.
- **`otherdoc` recovers 0.57 and 0.76 in `punct`.** Any `punct` document predicts another's tokens well. The check is on `web` only.
- **One swapped state costs most of what swapping every state costs.** On `web`, at the isolated positions, the mean KL is 2.55 nats for one swapped state against 2.78 with every state swapped into Granite, and 0.39 against 0.66 into Qwen.
- **`src_loss` is filled for 69% of rows into Granite and 79% into Qwen.** The manifest record for the first direction says `src_loss_filled: 0` because it ran before the other direction existed. The table is filled for both, and a test checks it.
- **`tokens.parquet` is 60 MB.** GitHub accepts it and warns above 50 MB. It must stay under 100 MB.
- **The Colab notebook is still a placeholder** (D5). All five GPU stages now exist, so it can be written once the repo has a remote.

## Waiting on Skye

Raised by M5:

- [x] **D15 to D19 and R28 to R37** in `DECISIONS.md`. Raised at the M5 review and not objected to, so they stand as built. The ones with consequences: `otherdoc` uses the next document in the class, wrapped (R28); `src_loss` needs the same next-token characters, not only an exact pairing (R31, D17); the isolated swap scores each position alone in passes of four (R33).
- [x] **`notes/randrot_floor_check.py`.** Kept at the M5 review (D19). It reruns the noise comparison behind D16 in under a minute.

Still open from earlier:

- [ ] **Readings R20 to R27** from M4, and the earlier rulings (R6, R11, R15, D7, D10 to D13). Raised at earlier reviews and not objected to, so they stand as built.
- [ ] **A remote for the repo.** Needed for the Colab notebook and for M8's fresh-clone check.
- [ ] **Git identity.** No `user.name` or `user.email` is set, so commits carry a machine-derived address. Set them and rewrite the authors before the first push.
- [ ] Put the ten-character alphabet in `data/alphabet.txt` on one line. `punct` is provisional until then. Afterwards rerun `lir corpus`, both extracts, `lir fit` and both directions of `lir evaluate`, about two hours in all. The sweep reads only `web` and stays valid.
- [ ] Choose the explorer's name and URL. Needed by M7.
- [ ] Decide whether the replication pair is worth a paid GPU session. Stretch goal only.

## Next: M6 analyze

Accept: ledger lines sum to `excess_global` within 1e-6; every number in `FINDINGS.md` is written by code from `tokens.parquet`; the decision-rule lines predate the eval run in the git history.

Plan:

1. `lir analyze` reads `tokens.parquet` only, through `lir.evaluate.read_table` and `summarize`.
2. The class tables: recovery, context recovery, fidelity and excess for every condition, with 95% bootstrap intervals over documents (1,000 resamples).
3. The ledger per class and direction: coverage, curvature, shape, residual. Then the decision rule, applied to each direction separately.
4. The anatomy: `excess_global` and `kl_global` by class, `token_class`, `freq_bin`, `exact` and context band, and the ridge model of `log(1 + kl_global)`.
5. The structure ladder on 2,000 paired eval positions per class, from the stored states.
6. The source-knowledge check from `src_loss`.
7. The size check: refit `pooled` on N positions and rescore it. This needs a GPU pass over the eval documents for one more condition, under half an hour a direction.
8. Five figures, and the results section of `FINDINGS.md`, written by code. The decision-rule lines are not touched.

## Watch list

- The third M6 check is already on record: both `evaluate` stage records name the commit that holds the decision rule and its date.
- `runs/<run_id>/manifest.json` sits outside `results/`, so it is not committed. M8 needs it in the release. Settle in M6 whether `lir analyze` copies it into `results/`.
- The `flex` penalty for `punct` sits at the lower edge of the grid in both directions.
- `punct` uses the placeholder alphabet. Every `punct` figure is provisional (`stages.corpus.punct_provisional` in the manifest).
- The pins in `pyproject.toml` come from a macOS arm64 install. On Colab the same pins resolve to Linux CUDA wheels. Unverified until the notebook first runs.
- `corpus.parquet`, `states/` and `maps/` are not committed. A fresh clone rebuilds them with `lir corpus`, `lir extract` and `lir fit`. Together they take 4.4 GB.
- The spec's estimate of one to two hours of T4 time is unverified. On this Mac the whole pipeline takes about 1 hour 45 minutes, of which `lir evaluate` is 1 hour 34 minutes.
- The repo's own licence file (MIT) is due at M8. The TransLatent notice sits in `src/lir/pairing.py`.
- Hugging Face requests are unauthenticated. Setting `HF_TOKEN` raises the rate limits.
