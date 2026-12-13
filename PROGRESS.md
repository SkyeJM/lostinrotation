# Progress

Last updated: 2026-12-13. M8 was built on 2026-12-12 and committed and pushed on 2026-12-13.

**Current state: all eight milestones are built and committed. M8 is the commit after `f9e6974`, made and pushed at Skye's request on 2026-12-13. What it holds, all built on 2026-12-12: the file-supplied `punct` characters were taken out of the spec, the config and the code (D37); the README was written in full and `FINDINGS.md` got its limits and the figures quoted from other work (D40, R54); the Colab notebook was written and is untested (D39); and the site can be built for its address, `skyejackelmarken.com/projects/lostinrotation` (D38). The site is not deployed, and on 2026-12-13 Skye put its deployment on hold.**

## Milestones

- [x] **M0. Scaffold and toy test.** Committed as `d3e1c4d`.
- [x] **M1. Corpus.** Committed as `c033439`.
- [x] **M2. Models and pairing.** Committed as `c8d7589`.
- [x] **M3. Sweep and extract.** Committed as `ae3cc17`. It froze blocks 7 and 10; the pair was changed to half depth before M5 (D15).
- [x] **M4. Fit.** Committed as `ec0d702`, at blocks 7 and 10. The maps were refit at blocks 14 and 20 for M5.
- [x] **M5. Evaluate.** Committed as `3a52f11`. One check fails on record (D16).
- [x] **M6. Analyze.** Committed as `704b039`.
- [x] **M7. Explorer.** Committed as `a60c38c`. Not deployed.
- [x] **M8. Write-up.** Committed on 2026-12-13 as the commit after `f9e6974`.

## M8 evidence (2026-12-12)

Accept: a fresh clone passes the toy test, and one command rebuilds every table and figure from the released `tokens.parquet`.

What was built:

- `README.md` in full: the ledger figure, what was found in three tested sentences (D40), the toy test, the one-command rebuild, the full run with its times, the explorer, the repo map, the method sources, the prior-work search dated 2026-12-12, and the licences and credits.
- `FINDINGS.md`, through `render_findings`: the limits now quote Plato's Imprint and TransLatent with what each figure measures, say that both are outside peer review, and point to the README's prior-work search (R54). The Reproduction section names a config that has changed since the eval run.
- `tests/test_readme.py`: the README's result sentences against `decision.csv`, `ledger.csv` and `anatomy_model.csv`, and every file the README links to.
- `notebooks/colab_gpu_stages.ipynb`: the full run on Colab. Never run (D39).
- `site/vite.config.ts`: `LIR_SITE_BASE` sets the base of a build for a fixed address (D38).

Before M8, at Skye's request: the ten `punct` characters moved from a file Skye was to supply into `punct.characters`, and every "provisional" label went with it (D37). `data/README.md` is deleted.

What ran, all on this Mac:

| Check | Result |
| --- | --- |
| Fresh clone of the working tree, with an empty model cache and the Hugging Face hub switched off | The toy test passes. `pytest`: 223 passed, 43 skipped, none failed. `lir analyze` takes 3 seconds and changes no file. The site's 40 tests pass and it builds. The working tree was copied into a scratch repo and committed there only, then cloned. |
| `pytest` on this machine | 264 passed, 1 skipped, 1 expected failure (D16). |
| Site | 40 tests pass. The default build and the build for the address both succeed. A base without its slashes is refused. |
| The build for the address, served on this machine at `/projects/lostinrotation` with no trailing slash | The page, its data and a passage address loaded. |
| The stages still accept the run under the edited config | `lir fit` accepts the stored states and `lir evaluate` accepts the maps, with inputs equal to the ones each eval run recorded. |
| Figures quoted from other work | Each found in its source as saved on 2026-12-12. The nine preprints' titles, authors and dates match arXiv's records (R54). |
| `lir analyze`, then `lir export-site` | `FINDINGS.md` changes only in Limits and in one sentence of Reproduction. No table and no figure changes. The site's data changes only in the `punct` source name and note. |

## Things the M8 review should know

- **M8 was committed and pushed on 2026-12-13**, at Skye's request, before these points were settled. They stay open below.
- **The run was not repeated for the `punct` change** (D37). The numbers are the same ones: the ten characters did not change. But the stage records in `results/manifest.json` keep the labels of their day (`punct_provisional`, `generated (placeholder alphabet)`, a warning about a missing file), and versions of the spec before today in the git history keep the removed lines. A full rerun, about two hours on this Mac, would bring the records into line; Skye decided against it on 2026-12-13. Taking the lines out of the history would need a second rewrite and a force-push, which D35 rules out.
- **The config change made the sweep's record read as stale**, which blocked every later stage and live mode. The same ten characters in the earlier spelling now count as the same settings, and nothing else does (D37). This keeps the earlier key and path named in `src/lir/manifest.py` and in one test. A full rerun would let them go.
- **The README names the explorer's address and says it is not live.** On 2026-12-12 the address did not serve the explorer. How the build joins the personal site is not decided, and nothing outside this repo was changed. See "Waiting on Skye".
- **The Colab notebook has never been run** (D39). Its first cell and the README say so.
- **The README states three results in words** and a test holds each to the tables (D40). It quotes no number of ours.
- **Two readings differ from the spec's wording** (R54): the limit on Plato's Imprint says what its figure measures, and the limit on alignment and convergence is not attributed to the essay, whose text does not say it in those words.
- **The prior-work search found no work that does what this one does**, and two that report part of a breakdown: TransLatent's table of four evaluation texts, and a paper on tokenizer twins whose agree and disagree positions match this repo's exact and inexact pairing. The README's table of eight further works rests on the subagent's reading: two read in full and six by their abstracts, and a column says which.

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
- **`FINDINGS.md` changed** (D31): two sentences saying that `dialogue` is machine-generated, which the spec asks for and M6 missed. No number moved. The change is in the M7 commit, so the guard in `lir evaluate` no longer blocks a rerun.
- **`lir serve` keeps both models in memory** (D30), and answers a passage file with both directions, not a bare passage.
- **`punct` was labelled provisional at M7.** The label was withdrawn on 2026-12-12 (D37), and the site no longer shows it.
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

## Publication, 2026-12-12

Skye asked for the repo to be public. What was checked first, and what it found:

| Check | Result |
| --- | --- |
| No secret, home path, machine name or personal address in any file | Pass. Every version of every file in the history was scanned, 181 in all, with the commit headers and messages. |
| No text of `web` or `code` can be rebuilt from the results | Failed at first: decoded with the receivers' tokenizers, the token ids in `tokens.parquet` gave back all 150 `web` and all 150 `code` eval documents word for word. Fixed (D34): the two id columns are empty on those 115,618 rows and kept on the other 400,285. |
| The table is otherwise the same | Pass. The other 49 columns compared equal, and `lir analyze` and `lir export-site` wrote the same bytes as before. |
| The rewritten history differs from the original only as D35 says | Pass. Each commit was compared with its original; dates and messages are equal; the old table is not reachable from `main`. |
| Licences of the published text | The gallery sources' cards and licence files were read on 2026-12-12. The README lists each source, its licence and its credit (D36, R53). The TransLatent notice was already in place. |
| A fresh clone works, with an empty model cache and the Hugging Face hub switched off | Pass after two test fixes (D36). The toy test passes; `pytest` gives 214 passed, 43 skipped and none failed; `lir analyze` takes 3 seconds and changes no file; the site's 40 tests pass and it builds. The skips need files a clone does not hold: the corpus, the states, the maps, the probe and sweep records, the run's own manifest, and TransLatent's package. |
| On this machine | `pytest`: 255 passed, 1 skipped, 1 expected failure (D16). Site: 40 tests pass and the build succeeds. |

The first fresh clone found two tests that passed only here: the toy export read article titles from the network, and the ledger test read the run's uncommitted manifest.

## Waiting on Skye

Raised by M8:

- [x] **Review M8**, then say whether to commit and push it. Committed and pushed at Skye's request on 2026-12-13.
- [ ] **D37 to D40 and R54** in `DECISIONS.md`. D37 and D38 follow Skye's requests of 2026-12-12; the rest are mine to be checked.
- [x] **Whether to repeat the run** so that its records carry no label of the withdrawn `punct` file (D37). Skye decided on 2026-12-13 not to: the run on record stands. About two hours on this Mac. The eval guard needs `FINDINGS.md` committed first, and `lir sweep` refuses to run again in a run whose eval documents are scored, so a repeat means a new run directory.
- [ ] **How the explorer joins the personal site.** On hold at Skye's word, 2026-12-13. The address is chosen (D38) and the build for it works. Two ways to serve it: copy `site/dist` into the personal site's `public/projects/lostinrotation/` and add a rewrite from the bare path to its `index.html`; or deploy `site/` as its own project and have the personal site rewrite the path to it. The first keeps one deployment and needs a copy after every export. A project page of the same name in the personal site would claim the same address, so the two must not both exist. The personal site has to be live before either.
- [ ] **Run the Colab notebook once** (D39), or say that it should be dropped.

Raised by the publication:

- [ ] **D34 to D36 and R53** in `DECISIONS.md`. D34 and D35 are Skye's choices of 2026-12-12; D36 and R53 are mine to be checked.
- [ ] **Delete the private repo `SkyeJM/lostinrotation-pre-public`.** It holds the original history, with the token ids that D34 removes and the machine-derived author addresses. It was kept as a backup of the rewrite and must stay private for as long as it exists.
- [ ] **The Wikipedia credit line** (R53): whether it should name CC BY-SA 4.0 beside the dataset card's 3.0. Settle it before the site is deployed.
- [ ] **The repo's description and topics on GitHub**, if any are wanted beyond the one-line description.

Raised by M7:

- [x] **Review M7**, then say whether to commit it. Committed at Skye's request on 2026-12-12.
- [ ] **D24 to D33 and R47 to R52** in `DECISIONS.md`. The ones with consequences: the gallery's size (D24), committed text (D27), what `lir serve` adds (D30), the reading of "no network" (R47).
- [ ] **Whether to deploy the site.** The address is chosen (D38); the name is still the placeholder.
- [ ] **The visual design** (D33).

Raised by M6:

- [x] **D20 to D23 and R38 to R46** in `DECISIONS.md`. Raised at the M6 review and not objected to, so they stand as built. The ones with consequences: the size check is a flag on `lir evaluate` and writes its own table (D20); `results/` now holds tables, figures and a copy of the manifest (D21); three kinds of number in `FINDINGS.md` do not come from `tokens.parquet` (D22); the curvature share is signed and the keyring interval is the one in nats (R39).

Still open from earlier:

- [ ] **Readings and rulings from M0 to M5.** Raised at earlier reviews and not objected to, so they stand as built.
- [x] **A remote for the repo.** `origin` is `github.com/SkyeJM/lostinrotation`, public since 2026-12-12. `tokens.parquet` (57 MB) draws GitHub's warning for files over 50 MB and is under the 100 MB limit.
- [x] **Whether the repo becomes public.** Skye chose on 2026-12-12 to publish it once the checks passed, with the README still marked as under construction.
- [x] **Git identity.** This repo's git config holds Skye's name and the GitHub account's no-reply address, and every commit carries them (D35). The setting is local to this repo: other repos on this machine still have no identity.
- [x] **The `punct` characters.** Skye withdrew the file-supplied set on 2026-12-12; the ten characters are in the config (D37).
- [ ] **Choose the explorer's name and its visual design.** M7 was built with placeholders (D33). The URL is chosen (D38).
- [ ] Decide whether the replication pair is worth a paid GPU session. Stretch goal only.

## Next

M8 is the last milestone. What is left:

1. M8 is committed and pushed.
2. Deploy the explorer, when Skye takes it off hold and has chosen how it joins the personal site. Settle R53 first. Build without `VITE_LIR_API` and with `LIR_SITE_BASE=/projects/lostinrotation/`.
3. Repeat the prior-work search on the day the write-up is announced, and change the date in the README.
4. The stretch goals in the spec, none of which is started. The replication pair needs a paid GPU session and Skye's word.

## Watch list

- The repo is public. Before a commit, check new files for third-party text, token ids of `web` or `code`, machine names and paths. Never push the original history or force-push `main` (D35).
- `lir evaluate` now writes the token table without the ids of `web` and `code` (D34). The other direction's rows that a run keeps from disk go through the same step.
- After `lir analyze` changes a table, rerun `lir export-site`, then `npm test` and `npm run build` in `site/`. The site's summary is a copy of four tables.
- A build of the site made with `VITE_LIR_API` set shows the live form. Build for publishing without it.
- Node 24 and npm 11 built the site. `site/package-lock.json` pins every package.
- A rerun of `lir evaluate` records the M8 commit as the one that holds the decision rule, because it is the last commit to touch `FINDINGS.md`. The rule's text has not changed since `d3e1c4d`. If the eval is rerun, say so beside the record.
- `results/manifest.json` is the copy of the run's manifest that a clone reads (D21). `lir analyze` rewrites it. Rerun `lir analyze` after any stage that changes the manifest.
- The ladder needs the stored states. A clone reuses `results/tables/ladder.csv`.
- `tokens.parquet` is 60 MB. GitHub accepts it and warns above 50 MB. It must stay under 100 MB.
- The Colab notebook is written and has never been run (D39). Keep its first cell saying so until it has.
- The `flex` penalty for `punct` sits at the lower edge of the grid in both directions.
- The manifest's stage records still say `punct_provisional` and `generated (placeholder alphabet)`. They describe the same ten characters as `punct.characters` (D37). Rerunning `lir corpus` to tidy them makes every GPU stage stale.
- `config.yaml` no longer hashes to the value the eval run recorded. `FINDINGS.md` prints both. Any further edit to the config changes the second hash, and an edit to a setting the sweep depends on makes the run stale.
- The README's three result sentences are tested against the tables (`tests/test_readme.py`). After a rerun that changes a verdict, the test fails until the README is corrected.
- The figures quoted from other work are constants in `src/lir/analyze.py`, read on 2026-12-12. TransLatent was at its third version that day; check the table again if a figure is quoted anew.
- The pins in `pyproject.toml` come from a macOS arm64 install. On Colab the same pins resolve to Linux CUDA wheels. Unverified until the notebook first runs.
- `corpus.parquet`, `states/` and `maps/` are not committed. A fresh clone rebuilds them with `lir corpus`, `lir extract` and `lir fit`. Together they take 4.4 GB.
- The spec's estimate of one to two hours of T4 time is unverified. On this Mac the whole pipeline takes about 2 hours, of which `lir evaluate` and its size checks are 1 hour 48 minutes.
- The TransLatent notice sits in `src/lir/pairing.py`. The licences of the gallery sources are in the README; update it when a source changes.
- Hugging Face requests are unauthenticated. Setting `HF_TOKEN` raises the rate limits.
