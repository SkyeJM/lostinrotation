# Decisions

Every departure from `Lost in Rotation build spec.md`, with the reason. Readings of lines the spec leaves open are listed separately. Newest entries go at the bottom of each list.

## Departures

**D1. The repo root is `lostinrotation/`, not `lost-in-rotation/`.** (M0, 2026-12-10)
The spec was handed over in this directory. The distribution is still named `lost-in-rotation` and the package `lir`. Renaming the directory is Skye's call.

**D2. Two modules beyond the spec's layout: `src/lir/config.py` and `src/lir/manifest.py`.** (M0, 2026-12-10)
Every stage loads the config and writes the manifest. The layout names no home for either, and putting them in `cli.py` would make the stage modules import the CLI.

**D3. Test files beyond the layout: `tests/test_config.py`, `tests/test_corpus.py`, `tests/test_probe.py`, `tests/test_sweep.py`, `tests/test_extract.py`, `tests/test_features.py`, `tests/test_evaluate.py`, `tests/test_analyze.py` and `tests/conftest.py`.** (M0 to M6, 2026-12-11)
The first covers the config loader, the config hash, the manifest and the CLI surface. The second covers the corpus rules on synthetic rows, with no network, and then runs the M1 acceptance checks on the corpus that `lir corpus` wrote. The third covers the setup probe's statistics and decisions on synthetic data. The sweep and extract files run each stage end to end on a tiny random model, then run the M3 acceptance checks on the files the real stages wrote. `conftest.py` holds the toy tokenizer, the tiny model and the small run directory they share. In M5, `test_features.py` covers the token classes and frequency bins, and `test_evaluate.py` runs `lir evaluate` end to end on the tiny model and then runs the M5 acceptance checks on the real tables. In M6, `test_analyze.py` checks each statistic on small tables with known answers, runs `lir analyze` end to end on the tiny model, and then runs the M6 acceptance checks on the real results.

**D4. `tests/test_toy_keyring.py` has a table printer after the Appendix A code.** (M0, 2026-12-10)
The appendix code is unchanged. `python tests/test_toy_keyring.py` prints the appendix table so the port can be compared with the spec cell by cell.

**D5. Three layout items are placeholders until their milestones.** (M0, 2026-12-10)
`notebooks/colab_gpu_stages.ipynb` waits for M5 and for a remote. It runs stages 1 to 5 in one session, and the last of them lands in M5. It also clones a repo URL, and this repo has no remote yet. The GPU stages run on this Mac in the meantime, as Skye chose at the M2 review. The `site/` scaffold waits for M7. `tests/test_pairing.py`, `tests/test_maps.py` and `tests/test_patch_identity.py` exist but skip with a reason until M2 and M4. Empty directories hold a `.gitkeep`.

**D6. `pytest` is a normal dependency, not a development extra.** (M0, 2026-12-10)
The spec lists it with the other packages, and one install command then covers a fresh clone and Colab.

**D7. At most one document per book in `poetry` and per repository in `code`.** (M1, 2026-12-10)
The spec takes rows in dataset order after the offset. Both sources store the parts of one work side by side, so that rule gave:

- `poetry`: 300 documents from two books. All 150 fit documents came from Gutenberg book 19 and all 150 eval documents from book 20.
- `code`: fit documents from 15 repositories, 42 of them from one. Eval documents from 5 repositories, 73 of the 150 from one. Two repositories fell in both splits.

A `local` map fit on one book and scored on another is not local to anything, and a bootstrap over 150 documents from one repository understates the spread. The new setting `corpus.max_docs_per_work: 1` takes the first qualifying document of each work, still in dataset order and still without sampling. The result is 300 books and 300 repositories, none in two splits. Setting it to `null` restores the spec's rule.

Two details follow from the cap. In `poetry` the first 160 lines of each book are passed over, which keeps title pages and contents lists out (`POETRY_LEAD_LINES` in `corpus.py`). A book whose passage repeats one already taken is a second edition and is passed over whole; this happened 6 times. Editions that differ in spelling are separate books in the source and can both appear.

**D8. Sources are read with `pyarrow` directly, on one thread, not through the streaming iterator in `datasets`.** (M1, 2026-12-10)
With `datasets` 5.2.0 and `pyarrow` 26.0.1, leaving a streamed dataset partway hung the interpreter at exit in 9 of 12 runs. The main thread waits in Arrow's thread-pool shutdown for workers that no longer exist. `datasets` carries a workaround for this, but only for `pyarrow` up to 24.0.0. `datasets` still resolves each dataset id and config to its files, so a bad id or config stops the stage as the spec requires. The read is still streamed: nothing is downloaded whole.

The reader also turns off Parquet pre-buffering. With it on, reading the first 4,000 rows of the dialogue source asked for 455 MB in one request, and dropped connections stretched one build to 36 minutes. With it off the same read is 12.6 MB and the whole stage takes about 25 seconds.

**D9. Dataset commits are pinned in `config.yaml` under `corpus.revisions`.** (M1, 2026-12-10)
The spec pins model commits only. The corpus must give identical bytes on a rerun, and it cannot if a dataset changes upstream. The two model revisions are pinned too, as the comment in the spec's config asks. An unpinned source still works: the stage prints the commit to pin.

**D10. A third auxiliary command, `lir probe`, with its module `src/lir/probe.py`.** (M2, 2026-12-10)
The spec lists seven stages and two auxiliary commands. M2's checks need both models and somewhere to run before `lir extract` exists: the start-rule probe, patch identity, the paired share and the health check. `lir probe` runs them in about 30 seconds on this Mac, loads one model at a time, reads only `web` documents outside the eval split, and records the result in the manifest. Later stages take each model's start rule from that record.

**D11. The tokenizer's start token replaces the newline prefix only if it lowers the loss by more than noise.** (M2, 2026-12-10)
The spec keeps "the rule with the lower native loss". For Granite the start token `<|endoftext|>` lowered the loss by 0.0008 nats over the 20 probe documents, with a standard error of 0.0035 on the paired difference. On CPU in float32 the gap was 0.0009. A gap that size could change sign between machines, and the start rule would then differ between two reproductions of the same run. The probe now needs the gap to exceed two standard errors before it leaves the default. Both rules are equally healthy for Granite: participation ratio 126 against 127, and CKA with Qwen 0.660 against 0.657. A start token that breaks a model still loses, which is what the probe is for.

**D12. A module beyond the layout, `src/lir/sweep.py`, and two modules started early.** (M3, 2026-12-10)
The layout names no home for the sweep stage. It uses the models, a map and a patched forward pass, so it gets its own module. The sweep needs the rotation fit and patched-loss scoring one and two milestones before the layout's `maps.py` and `evaluate.py` are due. So `maps.py` already holds `fit_rotation`, `select_positions` and the token table, and `evaluate.py` holds `score_rows`. M4 and M5 build the rest on them. `lir sweep` and `lir extract` take the same `--device` option as `lir probe`.

**D13. An output beyond the Outputs table: `results/sweep.parquet`.** (M3, 2026-12-10)
It holds the mean loss of every `web` validation document under every sweep condition, with `doc_id` and no text. The layer choice in the manifest is computed from this table and a test recomputes it, which keeps the rule that every reported number comes from a file under `runs/`.

**D14. `index.parquet` has three columns beyond the spec's five: `class`, `split` and `row`.** (M3, 2026-12-10)
They say which `.npy` file a state is in and at which row, so a reader never depends on row order to find a state.

**D15. The layer pair is half depth, block 14 of Qwen and block 20 of Granite, set by restricting the sweep to depth 0.5.** (M5, 2026-12-11)
The spec sweeps depths 0.25, 0.33 and 0.5 and keeps the pair with the highest `global` recovery. That sweep ran at M3 and chose block 7 of Qwen and block 10 of Granite: a mean recovery of 0.818, against 0.775 at half depth. At the M4 review a preview on the 50 `web` validation documents, with the M4 maps and the token table built from all nine classes, showed what that choice would cost. From Qwen into Granite at blocks 7 and 10, `tokonly` recovered 0.682 and `global` 0.681, so the translation added nothing to token identity. At half depth `global` led, 0.577 to 0.537. Skye chose half depth at that review, before any eval document was read. The choice still rests on patched loss alone.

`layers.sweep` is now `[0.5]`. `lir sweep` still runs, still chooses `standardize` (it kept `none`) and still freezes the pair in the manifest. The M3 sweep's table is kept as `results/sweep_three_depths.parquet`. The preview came from scratch scripts that are not in the repo, and M5's results on eval documents replace it.

**D16. One M5 acceptance check fails and stays failed: `randrot` recovers 0.404 on `web` when Qwen receives, over the limit of 0.15.** (M5, 2026-12-11)
The limit is kept as the spec wrote it, as Skye asked. `lir evaluate --direction B2A` prints the failure and exits with status 1, the manifest lists it under `stages.evaluate_B2A.failures`, and its test is a strict expected failure, so a run in which the check passed would be flagged too. The other three control checks on `web` pass: `randrot` recovers -0.108 when Granite receives, and `otherdoc` recovers -0.608 into Granite and 0.039 into Qwen.

The cause is the floor, not the control. Recovery is measured up from the loss under the constant `mean` state, and for Qwen at block 14 that state is not a neutral input.

- Under `mean`, Qwen loses 14.87 nats a token on the `web` eval documents. A uniform guess over its 151,936 tokens would lose 11.93. Its top prediction matches the native one at 0.1% of positions. Under the same control Granite loses 8.56 nats, against 10.80 for a uniform guess, and matches at 4.3%.
- Under `randrot`, Qwen loses 9.81 nats and matches at 3.1%. That is the level of a generic guess, about where Granite's `mean` state sits. It counts as a recovery of 0.404 only because the floor is 5 nats higher.
- Noise does the same. On the 50 `web` validation documents, Gaussian noise placed at each position's distance from Qwen's mean recovers 0.428, and `randrot` recovers 0.395. The noise carries nothing about the document. Into Granite the two recover -0.037 and -0.123. `notes/randrot_floor_check.py` reruns this in under a minute (D19).

So in this direction any state other than the mean itself clears the limit, and the check cannot tell a control that leaks from one that does not. Measuring from a uniform guess instead would not change the verdict: `randrot` would still recover 0.22, because a generic guess beats a uniform one.

Two things follow for later milestones. Recovery into Qwen is measured from a floor 3 nats worse than chance, so the two directions should be compared in nats, as the ledger does, not in recovery. And `otherdoc` is the control that still tests something in this direction: real translated states from the wrong document recover 0.039.

The figures on eval documents come from the manifest and `tokens.parquet`.

**D17. `tokens.parquet` has one column beyond the spec's: `src_comparable`.** (M5, 2026-12-11)
It is true where the pairing is exact and both tokenizers produce the same next token. That is the spec's condition for filling `src_loss`. Keeping it as a column lets `src_loss` be filled from the table alone (R31).

**D18. `lir evaluate` has three safeguards the spec does not ask for.** (M5, 2026-12-11)
- It refuses to run while `FINDINGS.md` is untracked or modified in git, and it records the commit that holds the decision rule. This makes the M6 check, that the rule predates the eval run, something the manifest can show.
- It stops with an error if any loss or KL is not a number, and it refuses maps that were fit at other layers or before the states on record.
- `--resume` keeps the classes an interrupted run finished. A direction takes 35 to 60 minutes on this Mac. Finished classes wait under `runs/<run_id>/work/`, which is removed when the tables are written.

**D19. A directory beyond the layout, `notes/`, with one script: `notes/randrot_floor_check.py`.** (M5, 2026-12-11)
The cause given in D16 rests on a comparison the pipeline does not make: `randrot` against noise that carries nothing about the document. The script makes that comparison on the `web` validation documents, so the cause can be checked again instead of taken from this file. It is not a stage. It reads the corpus, the stored states and the controls, loads each model once, prints one table and writes nothing. The test suite does not run it, because it needs both models. Its docstring holds what it needs, what it reads and the output of the run recorded in D16. Skye kept it at the M5 review.

**D20. The ledger's size check is a GPU pass: `lir evaluate --direction <d> --size-check`.** (M6, 2026-12-11)
The spec lists the size check under Analysis, and `lir analyze` is a CPU stage that must rebuild from the released results. The check needs a refit and a patched pass over the eval documents, so it cannot live there. It runs after the eval run, refits `pooled` on N positions from the stored states, scores `native`, `mean`, `pooled` and the refit in one pass, and writes one row per document to `results/size_check.parquet`, an output beyond the Outputs table. It records a stage `size_check_<direction>` in the manifest. It does not write the maps directory or `tokens.parquet`. `lir analyze` reads the table when it is there and says so when it is not.

**D21. `lir analyze` writes under `results/`: `tables/*.csv`, `figures/*.png` and a copy of the manifest.** (M6, 2026-12-11)
The Outputs table says "`results/` tables and `figures/`". Only `results/` is committed, and the README needs a figure, so the figures go in `results/figures/`. The tables are CSV so they can be read on GitHub. `results/manifest.json` is the run's manifest without the `analyze` stage, whose timestamp would change the file on every rerun. A clone has no `runs/<run_id>/manifest.json`, so this copy is what `lir analyze` reads there. It holds no path and no name.

**D22. `FINDINGS.md` is written whole by `lir analyze`, and three kinds of number in it do not come from `tokens.parquet`.** (M6, 2026-12-11)
M6 asks that every number in `FINDINGS.md` be written by code from `tokens.parquet`. Every number is written by code. The exceptions to the source are: run facts from the manifest (models, layers, document counts, vocabulary sizes, failed checks, run time, the decision-rule commit); the size check, from `size_check.parquet`; and the structure ladder, from the stored states. The ladder cannot be rebuilt in a clone, so its table is kept as `results/tables/ladder.csv` and reused when the states are not on disk. The decision-rule section is never generated: it is carried over byte for byte, and `lir analyze` refuses to write if it differs from the section in the commit that the eval run recorded. The sentence about a failed control check is also generated: it compares the `web` controls in the token table with the limit in `lir.evaluate`, and does not copy the eval run's message.

**D23. Two tables beyond the spec's analysis: `pairing.csv` and `isolated.csv`.** (M6, 2026-12-11)
The spec asks for `exact` as an anatomy group. `pairing.csv` goes one step further and gives, per class, the excess loss on exactly and inexactly paired tokens and the share of `excess_global` and of the residual that falls on the inexact ones. It was added because that share turned out to be most of the loss in one direction. `isolated.csv` sets the isolated swap beside the full swap at the same positions; the spec stores the isolated rows and names no summary.

**D24. A passage file holds the passages that fit under 1 MB, which is 7 to 10 of the 30.** (M7, 2026-12-11)
The spec asks for up to 30 passages per gallery class, each token with its `kl`, `loss` and top-3 predictions under every condition, and for every file under 1 MB. The two do not fit together. In the most compact form tried, a token costs about 300 bytes over two directions and ten conditions, and 30 passages come to 2.9 to 4.4 MB per class. The size limit was kept. A file holds whole documents, both directions and every condition, and takes documents in corpus order until the next one would reach 1,000,000 bytes: 7 for `wiki_en` and `french`, 8 for `math`, `poetry` and `punct`, 9 for `dialogue`, 10 for `structured`. `summary.json` records how many of the 30 each file holds, and the site says so under the passage. Three other ways to spend the megabyte, for Skye to choose between: cut each passage to its first tokens and show more of them; write one file per class and direction, which about doubles the count and the number of files; or leave the controls out of the passage files.

**D25. The passage files are columnar and do not store a token's text.** (M7, 2026-12-11)
The data contract says each token carries its text. A passage carries its text once, and a token's text is the passage text at the token's character span, which the site slices out. Predictions refer to one table of strings per file, probabilities are whole percents, and `loss` and `kl` keep two decimals. All of it is for size (D24). A token's scores describe the prediction made after reading it (R50). `summary.json` holds four of the analysis tables as they are in `results/tables/`: `classes`, `ledger`, `anatomy` and `pairing`.

**D26. `lir export-site` reads a title and a link for each passage from the corpus sources.** (M7, 2026-12-11)
M7 asks that every gallery passage show its source credit. The corpus keeps each document's dataset, row and licence, and no title. The export reads the `title` and `url` columns of the Wikipedia rows and the `gutenberg_id` of the poetry rows, from the same datasets at the same pinned commits, and keeps them in `runs/<run_id>/gallery_credits.json`, which is not committed. No new source is involved. The first export needs the network; later ones read the cache. The export also needs `corpus.parquet`, so it runs where the corpus has been built, not in a bare clone.

**D27. `site/public/data/` is committed, and it holds text.** (M7, 2026-12-11)
Result files keep no text, and under `runs/` only `results/` is committed. The site's data is the one place where text is published: the gallery passages, from the seven classes whose licences the spec cleared for display. A host builds the site from the repo, so the data has to be in it. `lir export-site` refuses a gallery table that holds any other class, so `web` and `code` text cannot reach these files, and a test checks the files on disk. The files are 6.5 MB together. `site/dist/` and `site/node_modules/` are not committed.

**D28. `lir export-site` has an `--out` option, and its manifest record stays out of the released manifest.** (M7, 2026-12-11)
`--out` writes the files somewhere other than `site/public/data/`, which the tests use. The stage records itself in the run's manifest. `results/manifest.json`, the copy a clone reads (D21), leaves it out for the same reason it leaves out `analyze`: its timestamp would change a committed file on every export.

**D29. Three things in the explorer that the spec does not ask for.** (M7, 2026-12-11)
The Anatomy view has a third chart, excess loss by pairing, because most of the loss into Granite falls on inexactly paired tokens (D23), and its switch offers `tokonly` beside the four maps. The Passage view offers the controls in a second picker beside the map switch, since the file holds them. It also marks an inexactly paired token with a dotted underline, and prints the passage's mean KL under the selected map. The views, the switch through `global`, `pooled`, `local` and `flex`, and the hover contents are as the spec has them.

**D30. `lir serve`: what it adds to the spec's one line.** (M7, 2026-12-11)
The spec asks for `POST /translate` with a text body, answering one passage in the gallery's JSON shape. As built:

- The module is `src/lir/serve.py`, beyond the layout. It uses the standard library's HTTP server and adds no dependency.
- The answer is a passage file with one passage, because a passage's predictions cannot be read without the file's string table. It holds both directions. Its credit says the text was sent to live mode and is not stored.
- Two optional query parameters: `class` picks whose `local` and `flex` maps are used (the first class by default), and `direction` limits the answer to one. The bare call of the spec works.
- `otherdoc` is left out. One text has no next document.
- The text is scored by the eval stage's own functions, and a live state goes through the stored states' number type first, as the states the maps were fit on did. For three gallery passages the live answer equals the exported one at every token, in both directions and under every condition.
- Both models stay in memory, against the rule of one model at a time. A gallery passage then takes 2 to 4 seconds on this Mac. Loading a model for each request would add its load time to every one.
- "Local only" is enforced: the server listens on 127.0.0.1 with no option to change that, and refuses a request whose `Host` is not this machine or whose `Origin` is a page served from elsewhere, before any model runs. A body over 20,000 bytes is refused. Nothing is written to disk, the log names the request and never the text, and the manifest is not touched.
- `GET /health` lists the run's directions, classes and conditions.

The site shows the live form only in a build made with `VITE_LIR_API` set. A deployed build has no such variable and no form.

**D31. `FINDINGS.md` now says that `dialogue` text is machine-generated.** (M7, 2026-12-11)
The spec's Data section asks for this wherever `dialogue` results appear, and the M6 findings left it out. `render_findings` now writes it in the opening paragraph and in the limits, when the run has the class. `lir analyze` was rerun: `FINDINGS.md` changed by those two sentences, and no table, figure or number moved. The decision-rule section is unchanged. The site says it in the passage credit, under the ledger and anatomy charts and on the Method page.

**D32. Files beyond the layout, and one helper removed.** (M7, 2026-12-11)
`tests/test_export_site.py` checks the encoders on small inputs, runs the export end to end on the tiny model, and then checks the files under `site/public/data/` against the committed analysis. `tests/test_serve.py` runs the translator on the tiny model, compares a live passage with the eval run's rows for the same document, and speaks to the server over a real socket. The site has its own tests in `site/src/*.test.ts` and `*.test.tsx`, run by `npm test` with Vitest and jsdom; `site/src/testdata.ts` reads the exported files for them. `cli._not_built` and its test are gone, because every command is built; a test now checks that.

**D33. The explorer's look and name are placeholders.** (M7, 2026-12-11)
The spec leaves the visual design to Skye, and no design or name has been given. The site is titled "Lost in Rotation", uses the system's fonts and a neutral palette (four series colours, which pass a colour-blind separation check on the light and the dark surface, and one blue ramp), and keeps every colour as a custom property at the top of `site/src/styles.css`, set once for each theme. Changing the look means changing that block. The site is not deployed: publishing it is Skye's call.

**D34. `tokens.parquet` holds no token id for `web` and `code`.** (before publication, 2026-12-12)
The spec's token table lists `token_id` and `next_token_id` for every row. Its Redistribution rule says that result files keep `doc_id` and character offsets, not text, because the `web` and `code` sources contain third-party text. The two collide: decoded with the receiver's tokenizer, the ids of all 150 `web` and all 150 `code` eval documents gave back each document word for word, 99% of its characters or more, in both directions. So the two id columns are empty for the classes outside `lir.config.GALLERY_CLASSES` and stay for the seven gallery classes, whose text is shown anyway and whose `next_token_id` the export decodes. `lir.evaluate.withhold_ids` does it when the table is written. No number reads an id: `freq_bin` and `src_comparable` are worked out while scoring. The table already committed was written back once through the stage's own writer, with no rerun of the eval. Every other column compared equal, and `lir analyze` and `lir export-site` then wrote the same bytes as before. A test checks the committed table. Skye chose this on 2026-12-12.

**D35. The history was rewritten once, before the repo went public.** (before publication, 2026-12-12)
Two things in the first eight commits could not be published. Three of them held the token table with the ids of D34. And no git identity was set while they were made, so their author was an address made from the machine's local name. Skye chose on 2026-12-12 to replace both. In the rewritten commits:

- the author and committer are Skye's name with the GitHub account's no-reply address; both dates and every message are kept;
- `tokens.parquet` is the table of D34 in the three commits that hold it (M5, M6, M7);
- wherever a file records the id of an earlier commit, it records the rewritten id: `PROGRESS.md`, `FINDINGS.md`, `results/manifest.json` and the site's `summary.json`;
- the note on the missing git identity in `PROGRESS.md` no longer names the machine.

Nothing else differs: each rewritten commit was compared with its original, file by file. The run's own manifest, which is not committed, had the same two ids replaced (the commit that holds the decision rule, and the head at the eval run). After that `lir analyze` and `lir export-site` wrote `FINDINGS.md`, `results/manifest.json` and `summary.json` byte for byte as the rewritten M7 holds them, and the rule check of `lir analyze` reads the rule from the rewritten M0. The original history is not in the public repo. Its ids, for anyone who holds a copy:

| Commit | Before | Now |
| --- | --- | --- |
| M0 | `0fa2ce0` | `d3e1c4d` |
| M1 | `70e21a6` | `c033439` |
| M2 | `f2a8f97` | `c8d7589` |
| M3 | `9dadb8e` | `ae3cc17` |
| M4 | `d6c0e9f` | `ec0d702` |
| M5 | `ef58ddb` | `3a52f11` |
| M6 | `836799e` | `704b039` |
| M7 | `c5d426d` | `a60c38c` |

**D36. The licence file and the text credits were written before M8.** (before publication, 2026-12-12)
The spec puts the licences and the source credits in the README of M8. The repo went public before M8, and a public repo needs them from its first day. So `LICENSE` (MIT, as the spec says; a file beyond the spec's layout) and the README's "Licences and credits" section exist now. The copyright lines of GSM8K and of the ROME repository were read from their licence files on 2026-12-12, and their permission text compared equal to `LICENSE`. The rest of the README is still M8's, and so is the prior-work search that the spec asks for on the day of publication: the README says the write-up is not built. Two tests also changed so that a clone passes them: the toy export no longer reads titles from the network, and the ledger test reads the stage's own record only where the run's manifest holds one.

**D37. The `punct` characters are set in the config, and the run on record was not rerun.** (before M8, 2026-12-12)
The spec used to take the ten `punct` characters from a file that Skye would supply, with a stand-in set until then and every `punct` number labelled provisional. Skye withdrew that on 2026-12-12 as not pertinent to this project. The spec now names the ten characters, `. , ! ? ~ - : ; * /`, and the config holds them as `punct.characters`. They are the ten the run already used, so no `punct` document and no number changed. The label is gone from the code, from `FINDINGS.md` and from the site, and `data/README.md`, which described the file, is deleted.

The run was not repeated. A rerun of `lir corpus` makes every later stage stale, about two hours of work on this Mac, for a change of labels. So the records of the stages that ran keep the wording of their day: in `results/manifest.json` the corpus record still carries `punct_provisional`, the source name `generated (placeholder alphabet)` and a warning about a missing file. All three describe the same ten characters. `lir export-site` prints the source as "generated by lir corpus" whichever name the record holds. `config.yaml` changed with this, so its hash is no longer the one the eval run recorded, and `FINDINGS.md` prints both. Versions of the spec in the git history before this date keep the earlier lines. A full rerun would bring the records into line. Skye decided against one on 2026-12-13: no number depends on it, and a repeat would date the decision rule by a later commit and could move the last digits of the losses.

One check had to learn the new spelling. The sweep's record holds a hash of the settings it depends on, and the `punct` section is among them. The same settings spelled the new way hash differently, so `lir extract`, `lir fit`, `lir evaluate` and `lir serve` all refused the run as stale, and `lir sweep` cannot run again once eval documents are scored. `lir.manifest.accepted_settings_hashes` now counts the earlier spelling as the same settings while `punct.characters` is exactly these ten characters, and for no other value: other characters, or any other change, leave the record stale as before, and a test holds both. The hash on record equals the hash of today's config in its earlier spelling, bit for bit, which is the evidence that nothing but the spelling changed. For that reason the earlier key and path are still named in two places: `src/lir/manifest.py` and its test in `tests/test_sweep.py`. Only a run under a new `run_id` would let both go, since the sweep cannot run again in this one.

**D38. The explorer's address is a path on Skye's own site, and a build for it takes its base from `LIR_SITE_BASE`.** (M8, 2026-12-12)
The spec deploys the build to Vercel and leaves the name and the URL to Skye. On 2026-12-12 Skye chose `skyejackelmarken.com/projects/lostinrotation`. The default build has a relative base, which runs from any folder but not at an address served without a trailing slash, where `./assets/` resolves one level too high. So `LIR_SITE_BASE=/projects/lostinrotation/ npm run build` writes addresses under that path, and the default is unchanged. That build was served on this machine at the bare path, and the page, its data and a passage address all loaded. Nothing is deployed: how the build joins the personal site, and when, is Skye's call, and the README names the address as not yet live.

**D39. The Colab notebook is written and has not been run.** (M8, 2026-12-12)
The spec runs the GPU stages from `notebooks/colab_gpu_stages.ipynb` on a T4. The run on record was made on this Mac, and the notebook was a placeholder until the repo had a public address (D5). It now clones the repo, installs it, runs the toy test and every stage in order, lists what differs from the release and zips the run. Running it needs a Google account and a Colab session, which are Skye's, so it is untested: how the pins in `pyproject.toml` resolve on Colab is unknown. Its first cell says so, and so does the README.

**D40. The README states three results in words, and tests hold them to the tables.** (M8, 2026-12-12)
The spec gives the README one figure and no results, and the working rules forbid a hard-coded result. A README with no finding at all tells a visitor nothing, and it is written by hand. So it quotes no result number, and it states three things: each direction's verdict, the largest line of each direction's ledger, and that inexact pairing is the largest effect in the anatomy. `tests/test_readme.py` reads all three from `decision.csv`, `ledger.csv` and `anatomy_model.csv`, fails when the README and the tables disagree, and checks that the paragraph of findings holds no digit. The figure is `results/figures/ledger.png`, as `lir analyze` draws it. The run times in the README's command list are those of the run on record, rounded.

## Readings

**R1. `manifest.json` is one file per run that every stage updates.** (M0, 2026-12-10)
The spec says every stage "writes a `manifest.json`" and the Outputs table lists a single file. Each stage adds its own record under `stages`, with the config hash and package versions it ran with, and keeps the records of earlier stages. Model commits and licence strings sit at the top level.

**R2. The config hash is the SHA-256 of the parsed config as canonical JSON.** (M0, 2026-12-10)
Comments and formatting do not change it. Any change of value does.

**R3. `FINDINGS.md` carries the decision rule from M0.** (M0, 2026-12-10)
The spec asks for it before `lir evaluate` runs. Writing it at M0 leaves the longest possible gap in the git history. The rule's three lines are copied from the spec word for word.

**R4. A stage that is not built exits with status 2 and writes nothing.** (M0, 2026-12-10)
A script or notebook that calls it then fails loudly and cannot mistake a stub for a run.

**R5. The 256-token limit is applied to the text, when the corpus is built.** (M1, 2026-12-10)
The spec says to truncate to 256 tokens in either tokenizer. Each document is cut at whitespace until the start prefix plus the text is at most 256 tokens in both tokenizers, so both models read the same characters and `corpus.parquet` holds exactly what they read. The limit counts the start position. Granite's tokenizer is the tighter one. 1,082 of the 2,750 documents were cut this way, most of them in `web`, `wiki_en` and `french`. A document left under 200 characters by any cut is skipped.

**R6. In `structured`, the relation is the Wikidata property id.** (M1, 2026-12-10)
The spec keeps "subject, relation and the true object". The source has a `relation_id` such as `P19` and a prompt template such as `{} originates from`. The id is the field named relation, and it is used. Documents alternate by their order in the class: even ones are JSON lines and odd ones CSV, 75 of each in each split.

**R7. Splits fill in order, and a document id is its class plus its first source row.** (M1, 2026-12-10)
The first 150 accepted documents of a class are fit, the next 150 eval, and for `web` the next 50 validation. An id reads `poetry-0003000`. A text that repeats an earlier one in its class is skipped.

**R8. The `punct` generator.** (M1, 2026-12-10)
Each document has its own random stream, keyed by the seed and the document's index. The three phrase families are equally likely, and an alternation uses two different characters. The ten characters are `punct.characters` in the config (D37). If one of them is a space, phrases are separated by newlines.

**R9. A licence string is the `license` field of the dataset card, copied as written.** (M1, 2026-12-10)
`code-search-net/code_search_net` says `other`. `azhx/counterfact` states none, and the stage does not guess one. Skye decided on 2026-12-10 to record the licence of its upstream, the ROME repository at github.com/kmeng01/rome, which is MIT. The line sits in `config.yaml` under `corpus.declared_licences`. A declared licence is used only where the card states none, and the manifest marks it `licence_from: config`.

**R10. The smallest FineWeb-Edu sample config is `sample-10BT`.** (M1, 2026-12-10)
The other two are `sample-100BT` and `sample-350BT`.

**R11. A tokenizer with no start token keeps the newline prefix.** (M2, 2026-12-10)
The spec's probe compares the newline prefix "with the tokenizer's own start token". Qwen's tokenizer has none, so there is nothing to compare and the default stays. This matters. Run with no prefix at all, Qwen's loss was 0.021 nats lower (standard error 0.005 over 50 documents), so a comparison on loss alone would have dropped the prefix. But without it, one state out of 10,408 after position 0 took a start-position norm: 11,638 against a median of 58, on an ordinary token. That one state moved Qwen's participation ratio from 145 to 1.4 and the CKA between the models from 0.66 to 0.013. This is the first row of the spec's Pitfalls table. With the prefix there are no such states.

**R12. The block at a relative depth is the whole part of depth times the number of blocks.** (M2, 2026-12-10)
Half depth is block 14 of 28 and block 20 of 40, as the spec says and as TransLatent computes it. The sweep depths 0.25 and 0.33 give blocks 7 and 9 in Qwen and 10 and 13 in Granite.

**R13. Which documents the probe reads.** (M2, 2026-12-10)
The spec gives only the count for the start-rule probe, 20. The probe uses the first 20 `web` validation documents for the start rule, the first 5 for patch identity, all 50 for the participation ratios and the CKA, and the 200 `web` fit and validation documents for the paired share. No eval document is read.

**R14. Patch identity is checked on both models.** (M2, 2026-12-10)
The spec names model B. Each model is the receiver in one direction, so both are checked. The probe also writes shifted states as a control and requires the logits to change, which shows the hook is writing.

**R15. One layer pair serves both directions, and a candidate's score is its recovery averaged over the two.** (M3, 2026-12-10)
The spec says to keep "the pair with the highest `global` recovery" and to run both directions. `lir extract` stores one layer per model, so one pair has to serve both, and the two directions do not agree on the best pair. The sweep scores each candidate by the mean of its A2B and B2A recovery. The per-direction numbers are in the manifest and in `results/sweep.parquet`.

**R16. The layer pair and `standardize` are chosen together.** (M3, 2026-12-10)
The spec sweeps nine layer pairs, and separately says to choose `standardize` "once on `web` validation". The sweep scores all nine pairs under both settings, 18 candidates, and keeps the best. With `map.standardize` set to `none` or `diag` in the config it scores the nine pairs under that setting only.

**R17. The sweep's `global` map, floor and token baseline.** (M3, 2026-12-10)
The map is fit on a seeded draw of `n_fit_positions` from the paired positions of the 150 `web` fit documents. The draw is keyed by direction, so `lir fit` can draw the same positions in M4. The `mean` floor writes the receiver's mean over those fit positions. Each validation document's loss is the mean over its evaluated tokens, and a condition's loss is the mean over documents, as in the Metrics section. The sweep also scores token identity alone, from a token table built on the `web` fit documents. That number is logged for the review and plays no part in the choice.

**R18. An exact tie goes to the default, and a sweep is frozen.** (M3, 2026-12-10)
The default candidate, half depth in both models with `standardize: none`, is listed first and wins an exact tie. `lir sweep` refuses to run once any `evaluate` stage is in the manifest, because the spec freezes the pair before any eval document is read. The sweep's record carries a hash of the settings it depends on. If those change, `lir extract` refuses the stale record and asks for a new sweep.

**R19. States that overflow `float16` send the whole model to `float32`.** (M3, 2026-12-10)
The Pitfalls table says to store such a model's states as `float32`. `lir extract` checks every document. At the first state that is finite in `float32` and not in `float16`, it starts that model again and writes every file as `float32`. A state that is already non-finite as the model computed it stops the stage, with advice to load the model in `float32`. Neither case arose: both models are stored as `float16`.

**R20. `mean` and `tokonly` come from every fit document of all nine classes.** (M4, 2026-12-11)
The spec says "B's mean state" and "B's mean state for the current token id, from fit documents". Both are computed for the receiver over every position after 0 of every fit document, whatever its class, and whether or not the position pairs. The `mean` state is the overall mean that the token table shrinks toward. TransLatent defines both the same way, over its fit documents. The sweep used the `web` fit mean as its floor (R17), so its recoveries differ a little from M5's on `web`.

**R21. The `flex` penalty search.** (M4, 2026-12-11)
The held-out fifth is every fifth fit document of the class in corpus order: the fifth, the tenth and so on, 30 of 150. The ridge map is fit on the class's other `local` positions for each penalty and scored by squared error on the held-out ones, before any rescaling. The best penalty is then refit on all the `local` positions. TransLatent's ridge baseline works the same way, with a fourth held out. The search's record says when the best penalty is at an edge of the grid.

**R22. The `flex` rescaling.** (M4, 2026-12-11)
Each output is moved along its own direction from the receiver's mean until its distance from that mean equals the receiver's mean centered norm over the map's fit positions. This is TransLatent's `rescale` for its rescaled ridge baseline. Every `flex` state therefore has the same centered norm.

**R23. The shuffled-pairing null.** (M4, 2026-12-11)
The held-out `web` positions are the paired positions of the 50 `web` validation documents. The cosine is taken after subtracting the receiver's `mean` state, as in the Metrics section. The null is a `global` map fit on the same positions with the receiver's rows shuffled, scored on the same held-out pairs. TransLatent's shuffled control is built the same way. The stage also logs the true map scored against shuffled held-out targets, and the check requires the `global` cosine to beat both.

**R24. `randrot` uses a corner of a uniformly random rotation.** (M4, 2026-12-11)
A seeded orthogonal matrix of the larger width is drawn, and its first rows or columns give a matrix of the map's shape with orthonormal rows or columns. The means and the scale are the `global` map's.

**R25. Maps are stored as `float32`.** (M4, 2026-12-11)
Every sum, SVD and solve is in `float64`, as the spec requires for the SVD. The stored arrays are `float32`, which halves `maps/` to 750 MB. The orthonormality check runs on the arrays as stored.

**R26. With `standardize: diag`, `flex` would run ridge on standardized coordinates.** (M4, 2026-12-11)
The spec describes `flex` as ridge "in place of the rotation", so it takes the rotation's place inside the same standardization. This run froze `standardize: none`, so the path is covered by tests only.

**R27. `lir fit` refuses stale states.** (M4, 2026-12-11)
It stops if a model's states are from another block than the frozen one, or if `lir corpus` or `lir sweep` finished after the states were written.

**R28. `otherdoc` writes the next eval document's `global` translation.** (M5, 2026-12-11)
The next document is the next eval document of the same class in corpus order, and the last wraps to the first. Its translated states are written in order and repeated from the start when the current document is longer. TransLatent builds its other-document control the same way.

**R29. `freq_bin` is a quintile over the tokens of the text, not over the distinct ids.** (M5, 2026-12-11)
Each token of the `web` fit split is one observation whose value is the count of its id. An id's bin is the fifth of those observations its count falls in, so each bin holds about a fifth of the text. Ids with equal counts share a bin. Counting each id once would put most ids at a count of 1 and most tokens in the top bin, which would make the anatomy's frequency groups useless.

**R30. Token classes are read from the document's text at the token's span.** (M5, 2026-12-11)
Both tokenizers put a leading space inside the token's span, so a token's first character is the first one after any leading whitespace. A token starts a word when that character is a letter or digit and the character before it is not. `piece` is a token whose first character is a letter that follows a letter or digit. `other` takes what is left: a token that starts with a symbol and goes on with letters, such as `'s`, a word start in a script without case, and a token with an empty span.

**R31. `src_loss` is the other direction's `loss_native`.** (M5, 2026-12-11)
The spec fills it with the source model's own loss at the paired position, and also says each direction needs only its receiver on the GPU. The source's loss at a position is what the other direction measures as `loss_native` there. So each run of `lir evaluate` fills the column for every row whose source position the other direction has scored, and it stays empty until both directions have run. "The same next-token text" is read as: the two models' next tokens cover the same characters.

**R32. `selfmap` equals `native` when each class's mean loss differs by at most 0.001 nats.** (M5, 2026-12-11)
The spec gives no tolerance. M2's is 0.001 on the logits. The stored states are the model's own `float16` values, but `float16` arithmetic on MPS does not give the same last bit for a document run alone, as in `lir extract`, and as one row of ten. On `web` validation documents Qwen's two losses were identical and Granite's class mean differed by 0.0001 nats. The manifest also records the largest gap at any single token.

**R33. The isolated swap.** (M5, 2026-12-11)
The 16 positions are a seeded draw from the document's evaluated tokens, or all of them if there are fewer. Each is patched alone and only its own prediction is scored, against the native prediction from the main pass. Because nothing before the patched position changes, each pass stops at the last position it reads, and four positions share a pass, which saves compute without changing what is measured.

**R34. KL, top-1 and the native columns.** (M5, 2026-12-11)
`kl_c` is the sum over the vocabulary of `p_native * (log p_native - log p_c)`. `top1_c` is true when the two top predictions are the same token. The table has `kl_native` and `top1_native` because the spec lists the three scores for every condition. They are 0 and true in every row.

**R35. `ctx_tokens` equals `pos`.** (M5, 2026-12-11)
It counts every receiver token before the position, the start prefix included. Its lowest value is then 1, the lower edge of the spec's first context band.

**R36. `gallery_preds.parquet` holds token ids and probabilities.** (M5, 2026-12-11)
It has one row per evaluated token and condition for the first 30 eval documents of each gallery class, in corpus order, with the three most likely next tokens as ids. `lir export-site` will turn the ids into text in M7.

**R37. One run of `lir evaluate` scores one direction, and the tables hold both.** (M5, 2026-12-11)
A run replaces its own direction's rows and keeps the other's. If the other direction's rows were scored from other maps or settings, it drops them and says so. `lir rehydrate` writes the token table with a `text` column to `runs/<run_id>/rehydrated/`, outside the committed `results/`.

**R38. Context recovery is reported only where the `tokonly` floor is more than 0.5 nats above `native`.** (M6, 2026-12-11)
The spec gives this rule for recovery and the `mean` floor. In `punct`, `tokonly` is within 0.2 nats of `native`, and context recovery there divides by almost nothing (-10 and -9). The same rule is read across. The value is still in `classes.csv`, with a flag.

**R39. How the decision rule is applied.** (M6, 2026-12-11)
The curvature share is signed, so a negative curvature counts as under 10%. The thresholds are strict and use the point estimate. "An interval that excludes zero" is the interval of the curvature in nats. `web` counts as a class although its `local` map equals `global`. These readings are in the code (`analyze.decide`), not in the rule's text, which is untouched.

**R40. One bootstrap for every statistic.** (M6, 2026-12-11)
Documents are resampled within their class, 1,000 times. The draw depends only on the seed, the direction and the class, so every table uses the same resamples and a ratio moves with its parts. Intervals are the 2.5th and 97.5th percentiles.

**R41. An anatomy group's number averages within documents first.** (M6, 2026-12-11)
For a token class, frequency bin, pairing or context band, the number is the mean, over the documents that have such tokens, of each document's own mean. All nine classes are pooled, and each has the same number of documents.

**R42. The anatomy model.** (M6, 2026-12-11)
Every token counts once. The intercept is not penalized and the ridge penalty is 1 token, which is enough to make the one-hot design solvable and too small to shrink anything. Each feature's coefficients are reported as distances from their token-weighted mean, which changes no fitted value and keeps a rare level from moving the others. "The three largest effects" are the three coefficients furthest from zero whose intervals exclude zero, and a two-level feature counts once.

**R43. The structure ladder.** (M6, 2026-12-11)
It is computed per direction, on a seeded sample of that direction's paired eval positions. Neighbours are by cosine after subtracting the sample mean. CKA is linear, on centered states. The metric rung is the cosine after the class's `local` map, with the receiver's overall mean subtracted, as `cos_local` in the token table. The first two nulls shuffle the pairing; the third puts a random rotation in the `local` map. Each direction draws 20 random rotations and uses them for all its classes. Rung names (`local`, `global`, `metric`) are the spec's; the first two are not the maps of the same names.

**R44. The size check.** (M6, 2026-12-11)
"N positions in total" is one seeded draw of `map.n_fit_positions` from every class's fit pairs at once, so each class keeps about its share of `pooled`. A class "moves" by the refit's recovery minus `pooled`'s, both from the same pass. The findings also show what the rule would read with the refit in `pooled`'s place.

**R45. The source-knowledge check.** (M6, 2026-12-11)
It is computed on tokens where `src_loss` is filled. The share is of `excess_flex` on those tokens, not of all `excess_flex`. `FINDINGS.md` leaves the share out for a class where the interval of that `excess_flex` does not lie above zero, because there is then no excess to split. That happens in `punct`, where `flex` beats `native` on the comparable tokens. The value stays in `source_knowledge.csv`.

**R46. The limits in `FINDINGS.md` quote no figure from another work yet.** (M6, 2026-12-11)
The spec's limits cite numbers from Plato's Imprint. The working rules say not to write a source's numbers from memory, and the sources are fetched in M8, so the comparison is added with the write-up. Done in M8: R54.

**R47. "The built site works with no network."** (M7, 2026-12-11)
Read as: once the built files are served, the site asks nothing of any other host. It loads no font, script, style or image from elsewhere, and its only requests are for its own page, its two assets and the JSON under `data/`. Addresses of other sites appear only as links the reader may follow: the sources on the Method page and the passage credits. This was checked in the build output and in a browser's request log, with the build served from a subfolder by a plain static server. It is not read as opening `index.html` from disk: browsers refuse module scripts and `fetch` on `file:` pages.

**R48. The colour scale.** (M7, 2026-12-11)
The spec says tokens are shaded by `kl` and that the scale has a legend. The scale has seven steps with edges at 0.1, 0.5, 1, 2, 4 and 8 nats, in one hue. It is the same for every passage, map and direction, so a shade means the same thing everywhere. A token's value is in its label for screen readers and in the panel, to two decimals.

**R49. Which passages are shown.** (M7, 2026-12-11)
The first eval documents of each gallery class in corpus order, as many as fit (D24). The eval run stored predictions for the first 30, also in corpus order. None is chosen by hand, and the site says so.

**R50. A token's scores are those of the prediction made after it.** (M7, 2026-12-11)
`kl` and `loss` in the token table belong to a position: the receiver's state there was replaced, and its prediction of the next token was scored. The Passage view shades the token at that position, and its panel names the actual next token beside the top-3 predictions. Text before the first scored token and after the last one is shown without shading.

**R51. "Hovering a token."** (M7, 2026-12-11)
Hovering, moving to a token with the arrow keys and tapping it all fill the same panel, so nothing is shown on hover alone. The panel sits beside the passage on a wide screen and stays at the bottom of the screen on a narrow one. The view, the direction, the class, the passage and the map are kept in the address, so a link reopens the same token view.

**R52. The ledger bars.** (M7, 2026-12-11)
A negative line is drawn left of zero, and the number at the end of a bar is `excess_global`, the sum of the four lines. The verdict above the chart is built from the summary's numbers and the rule's thresholds, and the rule's own text is shown as written.

**R53. Wikipedia's licence is stated twice.** (before publication, 2026-12-12)
The manifest and the passage credits keep the string of the dataset card, "CC BY-SA 3.0, GFDL", as R9 says. Wikipedia's own copyright page, read on 2026-12-12, states CC BY-SA 4.0 and GFDL for its text and accepts a link to the article as attribution. The README gives both statements. Whether the credit line on the site should name 4.0 as well is open, and is worth settling before the site is deployed.

**R54. What the write-up quotes from other work, and how each figure was checked.** (M8, 2026-12-12)
Every source below was opened on 2026-12-12 and the quoted words were found in the page as saved.

- *Plato's Imprint.* The post reads "climb from 49% at 0.5B to 86% at 32B on unseen relations". The spec's limit quotes the two figures as "transfer into a receiver". They count fact swaps that succeed, from Mistral-7B into six sizes of Qwen2.5, on single-token facts from CounterFact. `FINDINGS.md` says so beside the figures, because read alone they pass for a loss.
- *TransLatent.* The spec's Background gives 0.89 on web text and 0.75 on Python. The paper's Table A23 gives 0.888 and 0.748: the mean over the 30 directed pairs of its six core models (7B to 12B parameters), from one source model, in a frame fit on web text. `FINDINGS.md` quotes the table and sets this run's `global` on `web` and `code` beside it, with the reasons the two are not like for like. The spec asks for no such comparison; M6 promised one (R46).
- *The essay.* The spec's limit says the essay "treats the two as separate questions", alignment in a pair and convergence across models. The essay's text was searched and does not say this in so many words, so `FINDINGS.md` keeps the limit and leaves the attribution out. The essay names three levels of shared structure and calls them a hierarchy; "rungs" is the spec's word, and the README says "levels" when it credits the essay.
- *Where the figures live.* The quoted figures are constants at the top of `src/lir/analyze.py`, with the date they were read. They are a fourth kind of number in `FINDINGS.md` that no file under `results/` holds (D22 lists the other three).
- *The prior-work search.* A research subagent ran it on 2026-12-12: 24 web searches, 22 queries to the arXiv API over submissions from 2026-11-15 to 2026-12-12, and 12 GitHub repository searches. Its queries carried no name of Skye or of this repo. Google Scholar was not searched and the Semantic Scholar API refused the queries. The README lists the ten nearest works. The titles, authors and dates of the nine preprints among them were then checked against arXiv's own records, and the two papers quoted with figures were checked in their saved text. The rows marked "abstract" rest on the abstract alone.
