# Decisions

Every departure from `Lost in Rotation build spec.md`, with the reason. Readings of lines the spec leaves open are listed separately. Newest entries go at the bottom of each list.

## Departures

**D1. The repo root is `lostinrotation/`, not `lost-in-rotation/`.** (M0, 2026-12-10)
The spec was handed over in this directory. The distribution is still named `lost-in-rotation` and the package `lir`. Renaming the directory is Skye's call.

**D2. Two modules beyond the spec's layout: `src/lir/config.py` and `src/lir/manifest.py`.** (M0, 2026-12-10)
Every stage loads the config and writes the manifest. The layout names no home for either, and putting them in `cli.py` would make the stage modules import the CLI.

**D3. Test files beyond the layout: `tests/test_config.py`, `tests/test_corpus.py` and `tests/test_probe.py`.** (M0 to M2, 2026-12-10)
The first covers the config loader, the config hash, the manifest and the CLI surface. The second covers the corpus rules on synthetic rows, with no network, and then runs the M1 acceptance checks on the corpus that `lir corpus` wrote. The third covers the setup probe's statistics and decisions on synthetic data.

**D4. `tests/test_toy_keyring.py` has a table printer after the Appendix A code.** (M0, 2026-12-10)
The appendix code is unchanged. `python tests/test_toy_keyring.py` prints the appendix table so the port can be compared with the spec cell by cell.

**D5. Three layout items are placeholders until their milestones.** (M0, 2026-12-10)
`notebooks/colab_gpu_stages.ipynb` waits for M3: it runs GPU stages that do not exist yet and clones a repo URL that has not been chosen. The `site/` scaffold waits for M7. `tests/test_pairing.py`, `tests/test_maps.py` and `tests/test_patch_identity.py` exist but skip with a reason until M2 and M4. Empty directories hold a `.gitkeep`.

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
