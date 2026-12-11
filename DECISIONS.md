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
Each document has its own random stream, keyed by the seed and the document's index. The three phrase families are equally likely, and an alternation uses two different characters. `data/alphabet.txt` may hold the ten characters with or without single spaces between them. If it holds exactly ten characters and one is a space, the space is part of the alphabet.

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
The spec's limits cite numbers from Plato's Imprint. The working rules say not to write a source's numbers from memory, and the sources are fetched in M8, so the comparison is added with the write-up.
