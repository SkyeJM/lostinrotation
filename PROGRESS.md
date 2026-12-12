# Progress

Last updated: 2026-12-11, end of M7.

**Current state: M7 is built and waits for Skye's review. `lir export-site` wrote the site's data, the explorer builds and its three acceptance checks pass, and `lir serve` answers live requests on this machine. Nothing from M7 is committed and the site is not deployed. M8 is next.**

## Milestones

- [x] **M0. Scaffold and toy test.** Committed as `d3e1c4d`.
- [x] **M1. Corpus.** Committed as `c033439`.
- [x] **M2. Models and pairing.** Committed as `c8d7589`.
- [x] **M3. Sweep and extract.** Committed as `ae3cc17`. It froze blocks 7 and 10; the pair was changed to half depth before M5 (D15).
- [x] **M4. Fit.** Committed as `ec0d702`, at blocks 7 and 10. The maps were refit at blocks 14 and 20 for M5.
- [x] **M5. Evaluate.** Committed as `3a52f11`. One check fails on record (D16).
- [x] **M6. Analyze.** Committed as `704b039`.
- [ ] **M7. Explorer.** Built; waiting for review. Not committed, not deployed.
- [ ] **M8. Write-up.** Next.

## M7 evidence (2026-12-11)

What was built:

- `lir export-site` (`src/lir/export_site.py`) writes `site/public/data/summary.json` and one passage file for each of the seven gallery classes.
- `site/`: Vite, React and TypeScript, with no backend and no dependency beyond React. Four views (Ledger, Passage, Anatomy, Method), a direction toggle, light and dark themes, and hash addresses that keep the view, class, passage and map.
- `lir serve` (`src/lir/serve.py`): `POST /translate` on 127.0.0.1, and a live form in the site when it is built with `VITE_LIR_API` set.

What ran, all on this Mac:

| Step | Time | Result |
| --- | --- | --- |
| `lir export-site` | 17 s the first time, with the credit lookup; 4 s after | `summary.json`, 104,835 bytes, and seven passage files of 907,629 to 989,738 bytes. They hold 7 to 10 passages each, 57 in all (D24). |
| `npm run build` in `site/` | under 1 s | Type check, then `dist/`: a 0.6 kB page, 11 kB of CSS and 252 kB of script (79 kB compressed), plus the data. |
| `npm test` in `site/` | about 2 s | 40 tests pass. |
| `pytest` | 100 s | 253 passed, 1 skipped (the TransLatent agreement test; the package is not installed), 1 expected failure (`randrot`, D16). |
| `lir serve`, real models on MPS | 2.4 to 3.4 s per request | See below. |

Acceptance:

| Check | Result |
| --- | --- |
| `npm run build` succeeds | Pass. |
| The built site works with no network | Pass, as read in R47. The build was served from a subfolder by a plain static server and opened in Chrome. Its requests were the page, its two assets, `summary.json` and the passage files of the classes opened, all from its own address. The build's only addresses of other sites are the 13 source links, the passage credits, and strings inside React that are never fetched. A site test also fails if the app asks for anything but its own data files. |
| Every gallery passage shows its source credit | Pass. A site test renders every passage of every exported file in both directions, 114 renders, and checks the credit's source, licence, title, link and note. A Python test checks the same fields in the files. Wikipedia passages link to their article, poetry to its Gutenberg ebook, and `dialogue` says SODA is machine-generated. |

The spec's requirements for the site:

| Requirement | How it is met |
| --- | --- |
| The colour scale has a legend | Seven steps with their ranges in nats, above the passage (R48). |
| Each value is available without colour | Every token's label for screen readers carries its KL. The panel gives loss, KL and top-3 for the native run and each map. Every chart has its numbers in a table below it, and each bar carries its numbers as a label and on focus. |
| Keyboard navigable | Tab reaches every control. Arrow keys, Home and End move over the tokens and over each switch. Hover, focus and tap show the same panel (R51). |
| Readable on a phone | Checked at 390 px and at 606 px: no sideways scroll, the token panel stays at the bottom of the screen. |
| Light and dark themes | Follows the system setting, with a switch that is remembered. Checked in both. |

Live mode, checked with the real models: the text of three gallery passages (`math`, `french`, `punct`) was sent to `lir serve`, and each answer equals the exported passage at every token, in both directions and under all nine conditions it scores, to the two decimals the files keep. A page from another site's origin is refused with status 403. The site, started with `VITE_LIR_API` set, sent a typed sentence and showed its tokens.

## Things the M7 review should know

- **The gallery shows 7 to 10 passages per class, not 30** (D24). Thirty do not fit under 1 MB with every condition's predictions. Three other ways to spend the megabyte are listed in D24.
- **The look and the name are placeholders** (D33). The spec leaves the design to Skye. Every colour is a custom property at the top of `site/src/styles.css`.
- **The site is not deployed.** The spec says to deploy the build to Vercel. That publishes the passages and the results, so it waits for Skye. The settings it needs: root directory `site`, build command `npm run build`, output directory `dist`, no environment variable.
- **`site/public/data/` holds text and would be committed** (D27): the gallery passages of the seven classes cleared for display, 6.5 MB. `web` and `code` text is refused by the export and checked by a test.
- **`FINDINGS.md` changed and is uncommitted** (D31): two sentences saying that `dialogue` is machine-generated, which the spec asks for and M6 missed. No number moved. `lir evaluate` refuses to run until it is committed.
- **`lir serve` keeps both models in memory** (D30), and answers a passage file with both directions, not a bare passage.
- **`punct` is still provisional**, and the site says so under the charts, in the passage credit and on the Method page.
- **The first export needs the network** to read titles and links for the credits from the pinned datasets (D26). It also needs the corpus, so it does not run in a bare clone. The site builds in a clone from the committed data.
- **What the passages show at a glance.** In the passages looked at during the checks, the darkest tokens when Granite receives were mostly the inexactly paired ones, which carry a dotted underline. That is what `pairing.csv` leads one to expect; the site adds no number of its own to it.

## M6 evidence (2026-12-11)

What ran, all on this Mac:

| Step | Time | Wrote |
| --- | --- | --- |
| `lir evaluate --direction A2B --size-check` | 519 s on MPS | `results/size_check.parquet`, 1,350 documents |
| `lir evaluate --direction B2A --size-check` | 310 s on MPS | the same file, 1,350 more |
| `lir analyze` | 35 s on CPU | `FINDINGS.md`; ten CSV tables in `results/tables/`; five PNG figures in `results/figures/`; `results/manifest.json` |

Acceptance:

| Check | Result |
| --- | --- |
| Ledger lines sum to `excess_global` within 1e-6 | Pass. The largest gap over 18 class and direction cells is 0.0 (`stages.analyze.ledger_sum_error`). A test recomputes the ledger from `tokens.parquet` and compares it with `ledger.csv`. |
| Every number in `FINDINGS.md` is written by code from `tokens.parquet` | Pass, with three sources besides the token table, recorded in D22: run facts from the manifest, the size check and the structure ladder. A test copies `results/`, the config and `FINDINGS.md` to an empty directory, reruns `lir analyze` there, and gets the same bytes for `FINDINGS.md`, every table and every figure. |
| The decision-rule lines predate the eval run in the git history | Pass. The rule was committed in `d3e1c4d` on 2026-12-10 and both eval runs started on 2026-12-11. The rule section of `FINDINGS.md` equals the committed one byte for byte, and `lir analyze` refuses to write if it does not. |

Tests: 223 passed, 1 skipped (the TransLatent agreement test; the package is not installed), 1 expected failure (`randrot`, D16).

The results, as `FINDINGS.md` has them:

| | Qwen into Granite | Granite into Qwen |
| --- | --- | --- |
| Verdict | **One key** | **Mixed** |
| Classes with curvature under 10% of `excess_global` (one key needs 7) | 9 of 9 | 6 of 9. Over: `code` 13.5%, `dialogue` 13.3%, `poetry` 10.3%. |
| Classes with curvature over 25% (keyring needs 3) | 0 | 0 |
| `excess_global`, mean over classes | 2.616 nats | 1.562 nats |
| Of that: coverage, curvature, shape, residual | 21%, 2%, 0%, 76% | 55%, 6%, 8%, 31% |
| Inexactly paired tokens: share of tokens, share of that excess | 16%, 60% | 4%, 21% |
| Size check: largest move in recovery (limit 0.02) | -0.007, `code` | -0.003, `wiki_en` |

## Things the review should know

- **The Mixed verdict is narrow.** `poetry` is at 10.3% against a line of 10%. Its curvature is 0.053 nats, with an interval of 0.036 to 0.073. One more class under the line would read One key. No class in either direction is near 25%. In nats, curvature is small everywhere: the largest is 0.31 nats, for `code` into Qwen.
- **Most of the loss into Granite sits where the tokenizers disagree.** A receiver position pairs with the last source token that ends at or before it. Where the two do not end together, the source state was computed before the source had read all of the receiver's token. On `web`, `global` leaves 0.56 nats on exactly paired tokens into Granite and 0.47 into Qwen, and 12.7 and 10.3 on the others. That is worse than the `mean` floor. Granite's tokens split where Qwen's do not for 16% of its eval tokens; the reverse holds for 4%. So the gap between the two directions that M5 showed is mostly a pairing effect, and so is most of the residual into Granite (65% to 82% of it in eight classes). The spec asks for `exact` as an anatomy group. The table `pairing.csv` and the section "Where the pairing is inexact" go further and were not asked for (D23).
- **Shape is negative in five classes into Granite**, because `flex` scores worse than `local` there (see Pitfalls). The ledger reports it as measured.
- **The size check is a GPU pass**, not part of `lir analyze` (D20). It passes in both directions, and the rule reads the same with the refit in `pooled`'s place.
- **Context recovery is not reported for `punct`** (R38). Its `tokonly` floor is within 0.2 nats of `native`.
- **The source-knowledge share is 0.02 to 0.60 by class**, and is left out for `punct`, where `flex` beats `native` on the comparable tokens (R45).
- **The ladder keeps all three rungs in every class.** The lowest scores above their nulls are 0.35 (10-NN overlap, `poetry` into Granite), 0.59 (CKA) and 0.42 (cosine after `local`, `punct` into Granite). No class points to shape or to residual by the spec's reading.
- **The limits in `FINDINGS.md` quote no figure from another work yet** (R46). The comparison with Plato's Imprint comes with the write-up in M8, when the sources are fetched.
- **`FINDINGS.md` is now a generated file.** `lir analyze` rewrites all of it except the decision-rule section. `lir evaluate` refuses to run while `FINDINGS.md` has uncommitted changes, so commit what `lir analyze` wrote before any rerun of the eval.

## The layer switch (2026-12-11)

`layers.sweep` in `config.yaml` is `[0.5]`, so the pair is block 14 of Qwen and block 20 of Granite (D15). Everything downstream was rerun on this Mac before any eval document was read.

| Stage | Time | Result |
| --- | --- | --- |
| `lir sweep` | 100 s | Two candidates, `standardize` `none` and `diag`. It kept `none`: `global` recovery 0.612 into Granite and 0.938 into Qwen on `web` validation, mean 0.775, against 0.755 for `diag`. |
| `lir extract` | 201 s and 324 s | 495,192 states for Qwen and 567,544 for Granite, the same counts as at the old layers. |
| `lir fit` | 39 s | Held-out `web` cosine for `global`: 0.620 against a shuffled-pairing null of 0.042 into Granite, and 0.709 against 0.053 into Qwen. The `flex` penalty is 0.1 for every class except `punct`, where it is 0.01. The largest departure from orthonormality is 4.8e-15. |

The M3 sweep over three depths is kept as `runs/default/results/sweep_three_depths.parquet`. Eval documents are now scored, so the pair is final and `lir sweep` refuses to run again in this run.

## M5 evidence (2026-12-11)

`lir evaluate` ran once per direction on MPS in `float16`: 3,579 seconds with Granite receiving and 2,083 with Qwen receiving. Both stage records carry the same inputs and the same decision-rule commit, `d3e1c4d`. `tokens.parquet` has 515,903 rows (60 MB), `tokens_isolated.parquet` 43,200 and `gallery_preds.parquet` 806,250. The per-class recovery tables are now in `FINDINGS.md`.

Acceptance, all figures on `web` eval documents:

| Check | Qwen into Granite | Granite into Qwen |
| --- | --- | --- |
| `selfmap` loss equals `native` loss | Pass. The largest class gap is 0.00009 nats (`poetry`). | Pass. The largest class gap is 0.00001 nats (`code`). |
| `randrot` recovers under 0.15 | Pass: -0.108 | **Fail: 0.404.** Recorded with its cause in D16. |
| `otherdoc` recovers under 0.15 | Pass: -0.608 | Pass: 0.039 |
| `global` beats `tokonly` | Pass: 0.608 against 0.537 | Pass: 0.952 against 0.696 |

Still true from the M5 review: recovery is not comparable between the two directions, because Qwen's `mean` floor is worse than a uniform guess (D16); `global` loses to `tokonly` outside `web` in `french`, `structured` and `punct`; one swapped state costs most of what swapping every state costs.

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

## Waiting on Skye

Raised by M7:

- [ ] **Review M7**, then say whether to commit it.
- [ ] **D24 to D33 and R47 to R52** in `DECISIONS.md`. The ones with consequences: the gallery's size (D24), committed text (D27), what `lir serve` adds (D30), the reading of "no network" (R47).
- [ ] **Whether to deploy the site**, and under which name and address.
- [ ] **The visual design** (D33).

Raised by M6:

- [x] **D20 to D23 and R38 to R46** in `DECISIONS.md`. Raised at the M6 review and not objected to, so they stand as built. The ones with consequences: the size check is a flag on `lir evaluate` and writes its own table (D20); `results/` now holds tables, figures and a copy of the manifest (D21); three kinds of number in `FINDINGS.md` do not come from `tokens.parquet` (D22); the curvature share is signed and the keyring interval is the one in nats (R39).

Still open from earlier:

- [ ] **Readings and rulings from M0 to M5.** Raised at earlier reviews and not objected to, so they stand as built.
- [ ] **A remote for the repo.** Needed for the Colab notebook and for M8's fresh-clone check.
- [ ] **Git identity.** No `user.name` or `user.email` is set, so commits carry a machine-derived address. Set them and rewrite the authors before the first push.
- [ ] Put the ten-character alphabet in `data/alphabet.txt` on one line. `punct` is provisional until then. Afterwards rerun `lir corpus`, both extracts, `lir fit`, both directions of `lir evaluate`, both size checks and `lir analyze`, about two hours in all. The sweep reads only `web` and stays valid.
- [ ] **Choose the explorer's name and URL, and its visual design.** M7 was built with placeholders (D33).
- [ ] Decide whether the replication pair is worth a paid GPU session. Stretch goal only.

## Next: M8 write-up

Accept: a fresh clone passes the toy test, and one command rebuilds every table and figure from the released `tokens.parquet`.

Plan:

1. Read the spec's Write-up section and Appendix B. Fetch the sources whose figures the write-up quotes (R46); do not write them from memory.
2. `README.md` in full, with the headline figure from `results/figures/`.
3. `FINDINGS.md`: any change to its text goes through `render_findings` and a rerun of `lir analyze`.
4. The repo's own licence file (MIT).
5. The fresh-clone check needs a remote, or a local clone if there is none yet. The one command is `lir analyze`.

## Watch list

- After `lir analyze` changes a table, rerun `lir export-site`, then `npm test` and `npm run build` in `site/`. The site's summary is a copy of four tables.
- `FINDINGS.md` has an uncommitted change from M7 (D31). Commit it before any rerun of `lir evaluate`.
- If the alphabet arrives and the pipeline is rerun, the gallery passages of `punct` change with it. Rerun the export.
- A build of the site made with `VITE_LIR_API` set shows the live form. Build for publishing without it.
- Node 24 and npm 11 built the site. `site/package-lock.json` pins every package.
- After M6 is committed, a rerun of `lir evaluate` records the M6 commit as the one that holds the decision rule, because it is the last commit to touch `FINDINGS.md`. The rule's text has not changed since `d3e1c4d`. If the eval is rerun, for the alphabet for instance, say so beside the record.
- `results/manifest.json` is the copy of the run's manifest that a clone reads (D21). `lir analyze` rewrites it. Rerun `lir analyze` after any stage that changes the manifest.
- The ladder needs the stored states. A clone reuses `results/tables/ladder.csv`.
- `tokens.parquet` is 60 MB. GitHub accepts it and warns above 50 MB. It must stay under 100 MB.
- The Colab notebook is still a placeholder (D5). All GPU stages exist, so it can be written once the repo has a remote.
- The `flex` penalty for `punct` sits at the lower edge of the grid in both directions.
- `punct` uses the placeholder alphabet. Every `punct` figure is provisional (`stages.corpus.punct_provisional` in the manifest).
- The pins in `pyproject.toml` come from a macOS arm64 install. On Colab the same pins resolve to Linux CUDA wheels. Unverified until the notebook first runs.
- `corpus.parquet`, `states/` and `maps/` are not committed. A fresh clone rebuilds them with `lir corpus`, `lir extract` and `lir fit`. Together they take 4.4 GB.
- The spec's estimate of one to two hours of T4 time is unverified. On this Mac the whole pipeline takes about 2 hours, of which `lir evaluate` and its size checks are 1 hour 48 minutes.
- The repo's own licence file (MIT) is due at M8. The TransLatent notice sits in `src/lir/pairing.py`.
- Hugging Face requests are unauthenticated. Setting `HF_TOKEN` raises the rate limits.
