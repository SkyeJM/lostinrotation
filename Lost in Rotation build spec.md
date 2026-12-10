# Lost in Rotation: build spec

Dec 10, 2026 · @Skye Jackel-Marken

## Summary

Lost in Rotation measures what fails to cross when one language model's internal states are rotated into another model, and why.

Recent work shows that a closed-form rotation carries most of a model's mid-layer state into a different model. Those results are reported as aggregate scores. This project produces the breakdown: which tokens and kinds of content lose the most, and how that loss divides among competing explanations.

The build has four deliverables:

1. **Pipeline.** A Python package that translates mid-layer states between two small open models and scores every token.
2. **Loss ledger.** A per-token results table and an analysis that splits the loss into coverage, curvature, shape and residual.
3. **Explorer.** A static site where each passage shows, token by token, what survived translation.
4. **Write-up.** A README and a findings page that state the result, the controls and the limits.

The project is done when a stranger can clone the repo, run one command per stage on a single 16 GB GPU, and reproduce every number on the findings page.

This spec is written to be handed to Claude Code as is. The sections from Setup through Milestones are the build instructions. Everything load-bearing is in text, so the spec survives export to Markdown.

## Background

Every source below shows that a simple map moves most of one model's state into another, and none reports what the map loses.

| Source | What it shows | What it leaves open |
| --- | --- | --- |
| [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) | A closed-form rotation plus one scale moves factual keys between 12 models. Median transfer is 41%, against 55% for a model's own state. | Results are per-pair totals, measured on factual subject tokens only. |
| [iKey](https://github.com/kunwuz/ikey) | The rotation can be found with no paired data. For its best pair, an agent given only rotated states answers 75% of questions, against 98% from the text. | No breakdown by kind of fact. The average over 12 model pairs is 41%. |
| [neuralese-swarms](https://github.com/Ayan-Bandyopadhyay/neuralese-swarms) | Agents pass key-value vectors in place of English. On HotpotQA retrieval they score 46.5%, against 85.5% for English. | The README names rare proper nouns and exact code as weak spots and does not measure them. |
| [TransLatent](https://arxiv.org/abs/2612.09098) | One orthogonal map per model across 20 models. Translated states recover 0.89 of next-token loss on held-out web text and 0.75 on Python. | No failure analysis by token or by kind of content. |
| [Local Orthogonal Atlases](https://arxiv.org/abs/2612.09518) | For vision and 3D encoders one global rotation fails and local rotations work: 54.6% to 85.0% on its Seoul benchmark. | Token streams such as text are outside its scope. |
| [Thinking in Different Spaces](https://arxiv.org/abs/2603.20406) | Maps fit on 200 questions from one domain score a mean R² of −3.83 on another. | The test cannot tell missing coverage from different geometry. Appendix A shows why. |

The essay [Debates of the Platonic Representation Hypothesis](https://github.com/sophicle/prh-debates) (Wang, Hess, Cheung and Isola, December 8, 2026) supplies the frame. It sorts the evidence into three rungs of shared structure: local neighbourhoods, global relations, and metric geometry strong enough for an orthogonal map. It states the aim as "to understand when it does or does not appear, and why."

The essay changes this design in four ways:

- **A structure ladder.** Each content class is scored on all three rungs, so a failed rotation can be traced to the rung where sharing stops.
- **Calibrated scores.** The essay reports that alignment trends weakened once metrics were calibrated. Every similarity score here is reported against a shuffled null.
- **Input richness.** The essay notes that measured alignment depends on how much information an input carries. Context length is a covariate in every analysis.
- **Senses of similarity.** The essay argues that a model holds more than one similarity structure and that context selects among them. A stretch experiment tests whether a rotation survives a change of sense.

## Scope

The project measures one existing alignment method on one model pair. It does not propose a new method.

**In scope**

- Per-token translation loss for one pair of small open models, in both directions, across nine content classes.
- A loss ledger for each class with four lines: coverage, curvature, shape and residual.
- Controls that bound every number from below and from above.
- A static explorer and a written account of the findings.

**Out of scope**

- Training or fine-tuning any model. Every map is closed-form.
- Claims about convergence across model scale. One pair cannot show a trend.
- Hosted live inference. The public site shows precomputed passages, and live mode runs locally.

**Defaults.** Each default is one line in `config.yaml`.

| Decision | Default | Reason |
| --- | --- | --- |
| Model pair | `Qwen/Qwen2.5-1.5B` and `ibm-granite/granite-3.1-2b-base` | Both are named in the Plato's Key model list, are Apache-2.0 base models, and load as plain causal language models. |
| Layer | Half depth in each model: block 14 of 28 and block 20 of 40 | TransLatent reads every model at half depth. A small validation sweep confirms or replaces the choice. |
| Map | Centered rotation plus one scale | It is the Plato's Key map and the simplest one that works. |
| Fit text | FineWeb-Edu web documents | It is TransLatent's fitting distribution, which keeps the numbers comparable. |
| Compute | One 16 GB GPU with one model in memory at a time | The whole run fits a free Colab T4. |
| Second language | French | Skye reads French, so errors can be checked by eye. |

**Decisions for Skye**

- [ ] Put the ten-character alphabet in `data/alphabet.txt` on one line.

  Until then the pipeline uses the placeholder `. , ! ? ~ - : ; * /` and labels the `punct` results as provisional.
- [ ] Choose where the GPU stages run: Colab, which is the default, or a local machine.
- [ ] Choose the explorer's name and URL.
- [ ] Decide whether the replication pair in Stretch goals is worth a paid GPU session.

## Setup

The repo is a Python package with one command per stage, plus a separate static site.

**Environment**

- Python 3.11 or later, with `torch`, `transformers`, `datasets`, `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`, `pyyaml`, `typer`, `matplotlib` and `pytest`. Pin exact versions in `pyproject.toml` at first install.
- Device selection is automatic: CUDA, then MPS, then CPU. Models load in `float16` on a GPU and `float32` on CPU.
- The GPU stages run from `notebooks/colab_gpu_stages.ipynb`. The notebook clones the repo, runs the stage commands and zips `runs/<run_id>/` for download.
- Every stage reads `config.yaml`, takes its seed from it, and writes a `manifest.json` with the config hash, package versions and model commit hashes.

**Models**

| Role | Hugging Face id | Blocks | Width | Licence |
| --- | --- | --- | --- | --- |
| A | `Qwen/Qwen2.5-1.5B` | 28 | 1,536 | Apache-2.0 |
| B | `ibm-granite/granite-3.1-2b-base` | 40 | 2,048 | Apache-2.0 |

- Load with `AutoModelForCausalLM` in `eval()` mode. No gradients anywhere.
- Tokenize with `return_offsets_mapping=True`.
- Start rule: by default, no special tokens and a one-newline prefix on every document. A setup probe compares this with the tokenizer's own start token on 20 documents and keeps the rule with the lower native loss.
- Position 0 is never fit, patched or scored, whichever rule wins.
- A layer is a 0-based index into the model's list of decoder blocks. A state is that block's output.

**Stages**

1. `lir corpus` builds the mixed corpus. CPU.
2. `lir sweep` picks the layer pair on `web` validation. GPU. It is optional: without it the layers stay at half depth.
3. `lir extract --model A` and `lir extract --model B` write mid-layer states to disk. GPU.
4. `lir fit` pairs positions and fits every map and control. CPU.
5. `lir evaluate --direction A2B` and `lir evaluate --direction B2A` run the patched forward passes. GPU.
6. `lir analyze` writes the tables, the ledger and the figures. CPU.
7. `lir export-site` writes the explorer's JSON. CPU.

The Colab notebook runs stages 1 to 5 in one session, since `lir fit` is light enough for the Colab CPU. Stages 6 and 7 run on a laptop from the downloaded results.

Two auxiliary commands sit outside the run: `lir rehydrate`, described under Data, and `lir serve`, described under Explorer.

&#91;embedded content: pipeline · 6 stages, 2 on a GPU\]

Each box is one command. The two shaded stages, and the optional sweep, are the only ones that load a model.

**Outputs.** Everything a stage writes goes under `runs/<run_id>/`.

| File | Written by | Contents |
| --- | --- | --- |
| `corpus.parquet` | `corpus` | every document with its class, split, source and licence |
| `states/<model>/<class>_<split>.npy` and `index.parquet` | `extract` | `float16` states for positions 1 onward; one index row per state with `doc_id`, `pos`, `token_id`, `char_start`, `char_end` |
| `maps/<direction>/` | `fit` | the position pairs, then means, rotations, scales, ridge weights and control tables |
| `results/tokens.parquet` | `evaluate` | the token table described under Metrics |
| `results/` tables and `figures/` | `analyze` | every table and figure in the write-up |
| `manifest.json` | every stage | config hash, package versions, model commits, licence strings |

**Default `config.yaml`**

```yaml
run_id: default
seed: 0
models:
  A: {hf: Qwen/Qwen2.5-1.5B, revision: null, dtype: float16}
  B: {hf: ibm-granite/granite-3.1-2b-base, revision: null, dtype: float16}
  # revision: pin to the commit hash printed at first download
start_rule: probe              # probe | newline | tokenizer
layers:
  relative_depth: 0.5          # used when the sweep is skipped
  sweep: [0.25, 0.33, 0.5]
map:
  standardize: sweep           # sweep | none | diag
  n_fit_positions: 30000
  ridge_lambdas: [0.01, 0.1, 1, 10, 100]   # multiples of the mean diagonal of Z_A^T Z_A
corpus:
  classes: [web, wiki_en, code, math, dialogue, french, structured, poetry, punct]
  fit_docs: 150
  eval_docs: 150
  web_validation_docs: 50
  row_offset: 3000
  min_chars: 200
  max_chars: 1200
  max_tokens: 256
punct:
  alphabet_file: data/alphabet.txt
  phrases_per_doc: [40, 60]
evaluate:
  directions: [A2B, B2A]
  conditions: [native, mean, tokonly, global, pooled, local, flex, randrot, otherdoc, selfmap]
  isolated_positions_per_doc: 16
  gallery_docs_per_class: 30
analysis:
  bootstrap_resamples: 1000
  context_band_edges: [1, 8, 32, 128]
  ladder_sample: 2000
  ladder_nulls: 20
```

**Repo layout**

```
lost-in-rotation/
  config.yaml               every default in this spec
  pyproject.toml
  src/lir/
    cli.py                  lir <stage>
    corpus.py               build the mixed corpus
    models.py               load, tokenize, capture hook, patch hook
    pairing.py              pair positions across tokenizers
    maps.py                 rotation, ridge, controls
    extract.py              GPU stage: states to disk
    evaluate.py             GPU stage: patched forward passes
    features.py             token classes and covariates
    analyze.py              ledger, anatomy, ladder, figures
    export_site.py          JSON for the explorer
  tests/
    test_toy_keyring.py     Appendix A
    test_pairing.py
    test_maps.py
    test_patch_identity.py
  notebooks/colab_gpu_stages.ipynb
  runs/<run_id>/            outputs; only results/ is committed
  site/                     Vite, React, TypeScript explorer
  README.md
  FINDINGS.md
```

## Data

The corpus has nine content classes that run from the fitting distribution outward to text with little shared-world content.

| Class | Source | Unit | Gallery |
| --- | --- | --- | --- |
| `web` | `HuggingFaceFW/fineweb-edu`, smallest sample config, streamed | one document | no |
| `wiki_en` | `wikimedia/wikipedia`, `20231101.en` | opening of one article | yes |
| `code` | `code-search-net/code_search_net`, `python` | one function, from `func_code_string` | no |
| `math` | `openai/gsm8k`, `main` | question plus worked answer | yes |
| `dialogue` | `allenai/soda` | turns joined as `Speaker: line` | yes |
| `french` | `wikimedia/wikipedia`, `20231101.fr` | opening of one article | yes |
| `structured` | `azhx/counterfact` | eight records per document, as JSON lines or as CSV with a header | yes |
| `poetry` | `biglam/gutenberg-poetry-corpus` | 16 consecutive lines from one book | yes |
| `punct` | generated | phrases over the ten-character alphabet | yes |

`wiki_en` is a near shift from `web`. It also supplies the gallery's English prose, because `web` text cannot be shown.

- **Sizes.** 150 fit and 150 eval documents per class, disjoint. `web` adds 50 validation documents for the layer sweep.
- **Length.** Cut each document to 1,200 characters at the last whitespace, so no word is split at the cut. Skip documents under 200 characters. Truncate to 256 tokens in either tokenizer.
- **Selection.** Take rows in dataset order after a fixed offset from the config. No random sampling, so a rerun gives identical bytes.
- **Record.** `corpus.parquet` holds `class`, `split`, `doc_id`, `source`, `source_row`, `licence` and `text`.
- **Failure.** If a dataset id or config fails to load, stop and report it. Never substitute a source silently.

**The `structured` class.** Each record keeps three fields: subject, relation and the true object. Alternate JSON lines and CSV by document.

**The `punct` class.** A seeded generator builds each document from 40 to 60 phrases separated by single spaces. Each phrase comes from one of three families:

- a run: one character repeated 2 to 8 times;
- an alternation: two characters alternating for 4 to 12 characters;
- a walk: 3 to 12 characters drawn at random.

The generator reads the alphabet from `data/alphabet.txt`. If the alphabet contains the space character, phrases are separated by newlines instead.

**Redistribution.** Licences differ by source, and the `web` and `code` sources contain third-party text.

- `lir corpus` copies each source's licence string from its dataset card into the manifest.
- Result files keep `doc_id` and character offsets, not text. `lir rehydrate` rebuilds token text locally.
- The explorer shows passages only from classes marked Gallery, each with a source credit.
- Confirmed so far: FineWeb-Edu is ODC-By 1.0, SODA is CC BY 4.0, and the Gutenberg poetry corpus is CC0. Confirm the others at build time.
- SODA dialogues are machine-generated. Say so wherever `dialogue` results appear.

## Method

Each evaluation token is scored under the receiver's own state, under four nested maps and under five controls.

Model A is the source and model B the receiver. The reverse direction swaps the roles. `h_A[i]` is the output of block `l_A` at position `i` of a document.

**1. Pair positions.** Tokenize each document with both tokenizers. Pair each B position with the last A position whose token ends at or before the end of B's token. Never pair position 0 of either model. Record `exact` when both tokens end at the same character. This is the TransLatent rule: port `pair_positions` from its `align_text.py`, which is MIT-licensed, and keep its behaviour exactly.

**2. Fit maps.** Every map sends a source state to a receiver state, with states as row vectors:

```latex
\hat{h}_B = \mu_B + s\,(h_A - \mu_A)\,R
```

- `mu_A` and `mu_B` are the means over the map's fit positions. `Z_A` and `Z_B` are the centered fit states, one row per paired position.
- `R` has shape `d_A x d_B` with orthonormal rows or columns. Take the thin SVD `U S V^T` of `Z_A^T Z_B` and set `R = U V^T`.
- `s` is the ratio of Frobenius norms, `|Z_B| / |Z_A|`.
- Compute the SVD in `float64`.
- `standardize` is `none` or `diag`. With `diag`, divide each coordinate by its standard deviation before the rotation and undo that after it. Choose once on `web` validation and freeze.

The four maps are nested, and each gap has one reading:

| Map | Fit positions | What the gap to the row above measures |
| --- | --- | --- |
| `global` | N positions from `web` fit documents | the starting point |
| `pooled` | every fit position from all nine classes | coverage: this kind of content was missing from the fit |
| `local` | up to N positions from the class being evaluated | curvature: one rotation cannot serve every class |
| `flex` | the same positions as `local`, with ridge regression in place of the rotation | shape: the class differs by more than a rotation |

- N defaults to 30,000. What `flex` still loses is the residual.
- For `web`, `local` equals `global` by construction.
- `flex` solves `W = (Z_A^T Z_A + lambda I)^-1 Z_A^T Z_B`, with `lambda` chosen by squared error on a held-out fifth of the class's fit documents. Rescale each output to the receiver's mean centered norm, as TransLatent does for its rescaled ridge baseline.

**3. Patch.**

- For each eval document, run B once with one batch row per condition.
- In each row, replace the output of block `l_B` at every paired position with that condition's states. Position 0 and unpaired positions keep B's own states.
- Read the logits at every paired position that has a next token.
- Use a forward hook on the block and disable the key-value cache.

**4. Controls.** TransLatent reports that token identity alone recovers 0.50 of the loss on web text, so `tokonly` is the baseline a translation has to beat.

| Condition | States written into B | What it bounds |
| --- | --- | --- |
| `native` | none | the ceiling |
| `mean` | B's mean state at every paired position | the floor |
| `tokonly` | B's mean state for the current token id, from fit documents | what token identity alone recovers |
| `randrot` | the `global` map with a random orthogonal matrix in place of `R` | chance for a rotation |
| `otherdoc` | `global` translations of the next document's states | the right map on the wrong content |
| `selfmap` | B's own captured states | the plumbing: it must reproduce `native` |

For `tokonly`, shrink each token's mean toward the overall mean as if one extra occurrence of the overall mean had been seen. Unseen tokens get the overall mean.

**5. Layers and directions.**

- Sweep relative depths 0.25, 0.33 and 0.5 in each model on `web` validation, nine pairs in all. Keep the pair with the highest `global` recovery, and freeze it before any eval document is read.
- Choose layers by patched loss only. Plato's Key found that choosing layers by similarity cut median transfer from 41% to 4.5%.
- Run both directions, and fit the maps for each direction separately. Each direction needs only its receiver on the GPU.

**6. Isolated swap.** This is a secondary measurement, built after the main path works. For 16 random paired positions per eval document, patch that one position and leave every other position native. Score the `global` and `local` maps. The result separates a token whose own state translates badly from a token whose context did.

Write the isolated-swap rows to `tokens_isolated.parquet`.

## Metrics

The unit of analysis is one evaluated token: a paired receiver position that has a next token.

**Per token, for each condition `c`**

- `loss_c`: cross-entropy of B's actual next token, in nats.
- `kl_c`: KL divergence from B's native next-token distribution to the patched one, in nats.
- `top1_c`: whether the patched top prediction equals the native one.
- `cos_c`: cosine between the translated and the native state after subtracting B's mean. Map conditions only.

**Per class.** Average within each document first, then across documents, as TransLatent does. `L_c` is the class mean of `loss_c`.

```latex
\mathrm{recovery}_c = \frac{L_{\mathrm{mean}} - L_c}{L_{\mathrm{mean}} - L_{\mathrm{native}}}
```

```latex
\mathrm{context\ recovery}_c = \frac{L_{\mathrm{tokonly}} - L_c}{L_{\mathrm{tokonly}} - L_{\mathrm{native}}}
```

- `fidelity_c` is `1 - KL_c / KL_mean`, with the same averaging.
- `excess_c` is `L_c - L_native`, in nats per token. The ledger is built from it.
- Intervals are 95% bootstrap intervals over documents, with 1,000 resamples.

**Why two families.** Recovery is comparable with TransLatent's numbers. Fidelity stays meaningful where the next token is unpredictable, as in `punct`, because it asks whether B behaves as it would have, not whether B is right. Report recovery only where `L_mean - L_native` exceeds 0.5 nats. Report fidelity everywhere.

**The token table.** `lir evaluate` writes `tokens.parquet` with one row per evaluated token and direction.

| Column group | Columns |
| --- | --- |
| Identity | `direction`, `class`, `doc_id`, `pos`, `pos_src`, `char_start`, `char_end`, `token_id`, `next_token_id` |
| Pairing | `exact`, `ctx_tokens` |
| Scores | `loss_<c>`, `kl_<c>` and `top1_<c>` for every condition; `cos_<c>` for every map |
| Features | `token_class`, `freq_bin`, `is_word_start`, `n_chars` |
| Source | `src_loss`: A's own next-token loss at the paired position, filled only where `exact` is true and both tokenizers produce the same next-token text |

**Features**

- `token_class`, first match on the token's text: `whitespace`; `digit`, if it contains a digit; `symbol`, if it has no letter or digit; `cap_word`, if it starts a word with a capital letter; `word`, if it starts a word in lower case; `piece`, if it continues a word; `other`.
- `freq_bin`: quintile of the token id's count in the `web` fit split under the receiver's tokenizer, with 0 for unseen ids.
- `ctx_tokens`: the number of receiver tokens before this position.

## Analysis

The analysis answers two questions: where the loss falls, and what it is made of.

**Where: the anatomy.** Group eval tokens by class, `token_class`, `freq_bin`, `exact` and context band. The bands are 1 to 7, 8 to 31, 32 to 127, and 128 or more tokens of context. Report `excess_global` and `kl_global` for each group with document-bootstrap intervals. Then fit one ridge-regularized linear model of `log(1 + kl_global)` on the one-hot features, per direction, to separate overlapping effects. Report its coefficients with bootstrap intervals.

**What: the loss ledger.** For each class and direction:

| Line | Definition | Reading |
| --- | --- | --- |
| Coverage | `excess_global - excess_pooled` | recovered by showing the map this kind of content |
| Curvature | `excess_pooled - excess_local` | recovered only by a rotation of the class's own |
| Shape | `excess_local - excess_flex` | recovered only by leaving rotations |
| Residual | `excess_flex` | not recovered by any map tested |

- The four lines sum to `excess_global`.
- A line can be negative. Report it as measured.
- The split is sequential. State the order beside every ledger figure.
- Size check: refit `pooled` on N positions in total. If any class's recovery moves by more than 0.02, say that the ledger is sensitive to fit size.

**Decision rule, fixed before the eval run.** Write these three lines into `FINDINGS.md` before `lir evaluate` runs.

- *One key*: curvature is under 10% of `excess_global` in at least seven of the nine classes.
- *Keyring*: curvature is over 25% of `excess_global`, with an interval that excludes zero, in at least three classes.
- *Mixed*: anything else, reported class by class.

Apply the rule to each direction separately.

Cross-domain transfer is deliberately absent from the ledger. Appendix A shows that it cannot separate coverage from curvature.

**Structure ladder.** For each class, on 2,000 sampled paired eval positions:

| Rung | Statistic | Null |
| --- | --- | --- |
| Local | mutual 10-nearest-neighbour overlap by cosine | pairing shuffled |
| Global | linear CKA | pairing shuffled |
| Metric | mean cosine after the class's `local` rotation, on held-out positions | random rotation |

Report each score raw and minus the mean of 20 nulls. A class that keeps the first two rungs and loses the third points to shape. A class that loses all three points to residual.

**Source-knowledge check.** Where `src_loss` is filled, compare it with `loss_native`. Report the share of `excess_flex` that falls on tokens where the source's own loss is more than 1 nat above the receiver's. This estimates how much of the residual is information the source never had.

**Figures.** `lir analyze` saves five: recovery by class and map as a heatmap, the ledger as stacked bars, excess loss by token class, recovery by context band, and the ladder.

## Milestones

Build in this order. Each milestone ends with checks that must pass before the next one starts.

**Working rules for Claude Code**

- Work one milestone at a time and stop for review after each.
- Record any departure from this spec in `DECISIONS.md`, with the reason.
- Never hard-code a result. Every reported number is computed from files under `runs/`.
- When a check fails, fix the cause. Do not loosen the check.
- Ask before any step that needs paid compute, a gated model or a new data source.

* [ ] **M0. Scaffold and toy test.** Create the layout, `config.yaml` and the CLI. Port Appendix A to `tests/test_toy_keyring.py`.

  Accept: the four toy assertions pass on CPU in under two minutes.
* [ ] **M1. Corpus.** `lir corpus` writes `corpus.parquet` for all nine classes.

  Accept: 150 fit and 150 eval documents per class; no document in two splits; a rerun gives identical bytes; every source has a licence string in the manifest.
* [ ] **M2. Models and pairing.** Loading, tokenizing with offsets, the capture hook, the patch hook, the start-rule probe and `pair_positions`.

  Accept: patching B with its own captured states reproduces native logits to within 1e-3; the paired share on `web` is above 0.95; where the `translatent` package is installed, `pair_positions` agrees with its function on 20 documents. A health check prints each model's participation ratio and the CKA between the two models on `web`, and warns if the ratio is below 2 or the CKA below 0.2.
* [ ] **M3. Sweep and extract.** `lir sweep` and `lir extract` write states for both models.

  Accept: array shapes match the token counts; no NaN or infinity; no position-0 rows; the chosen layer pair and `standardize` setting are in the manifest.
* [ ] **M4. Fit.** `lir fit` writes every map and control.

  Accept: `R R^T` or `R^T R` equals the identity within 1e-5; on held-out `web` positions the `global` cosine beats the shuffled-pairing null, with both numbers logged; the `flex` penalty is logged for each class.
* [ ] **M5. Evaluate.** `lir evaluate` writes `tokens.parquet` for both directions.

  Accept: `selfmap` loss equals `native` loss. On `web`, `randrot` and `otherdoc` recover under 0.15 and `global` beats `tokonly`. If that last check fails, work through Pitfalls before treating it as a result.
* [ ] **M6. Analyze.** The ledger, the anatomy, the ladder and the figures.

  Accept: ledger lines sum to `excess_global` within 1e-6; every number in `FINDINGS.md` is written by code from `tokens.parquet`; the decision-rule lines predate the eval run in the git history.
* [ ] **M7. Explorer.** The site builds from the exported JSON.

  Accept: `npm run build` succeeds; the built site works with no network; every gallery passage shows its source credit.
* [ ] **M8. Write-up.** `README.md` and `FINDINGS.md`.

  Accept: a fresh clone passes the toy test, and one command rebuilds every table and figure from the released `tokens.parquet`.

The default configuration should need one to two hours of T4 time, most of it in M5. That figure is an estimate until M5 has run once.

## Explorer

The explorer is a static site that shows, on real passages, which tokens survived translation.

- **Stack.** Vite, React and TypeScript, with no backend. Data lives in `site/public/data/`. Deploy the build to Vercel.
- **Data contract.** `lir export-site` writes `summary.json` with the class-level tables, and one `passages/<class>.json` per gallery class with up to 30 passages. Each token carries its text, offsets and features, plus `kl`, `loss` and the top-3 predictions for every condition. Keep each file under 1 MB.

To feed the Passage view, `lir evaluate` also stores the top-3 predictions per condition for the first 30 eval documents of each gallery class, in `gallery_preds.parquet`.

**Views**

1. **Ledger.** One stacked bar per class with the four ledger lines, and a toggle for direction.
2. **Passage.** A passage with each token shaded by `kl` under the selected map. Hovering a token shows the native and patched top-3 predictions and the token's features. A switch steps through `global`, `pooled`, `local` and `flex`, so the reader watches tokens recover.
3. **Anatomy.** Excess loss by token class and by context band.
4. **Method.** The pipeline in five sentences, then the controls, the limits and the sources.

**Requirements**

- The colour scale has a legend. Each value is also available without colour, in the tooltip and to screen readers.
- The site is keyboard navigable, readable on a phone, and works in light and dark themes.
- Visual design is Skye's to set. This spec fixes the data and the interactions only.

**Live mode, local only.** `lir serve` exposes `POST /translate` with a text body and returns one passage in the gallery's JSON shape. The site calls it when `VITE_LIR_API` is set. Live mode is for demos and screen recordings, and it is not deployed.

## Write-up

`FINDINGS.md` leads with the ledger and states each claim at the strength its controls support.

**Order of `FINDINGS.md`**

1. The question in two sentences, then the headline numbers.
2. The decision rule as written before the run, and the reading the data supports.
3. Recovery and fidelity by class and map, with intervals and both floors.
4. The ledger, with its order stated.
5. The anatomy: the three largest effects.
6. Limits.
7. Reproduction: commands, hardware and run time.

**Limits to state plainly**

- The result covers one model pair and one layer pair, with both models under 3B parameters. [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint) reports that transfer into a receiver rose from 49% at 0.5B to 86% at 32B, so a small pair may overstate what larger models lose.
- The ledger is sequential and depends on fit size.
- Token positions line up only approximately across tokenizers.
- Alignment in one pair says nothing about convergence across models. The essay treats the two as separate questions.
- The comparison sources are blog posts and preprints, not peer-reviewed papers.
- The nearest prior work appeared within two weeks of this spec. Repeat the prior-work search on the day of publication and date it in the README.

**`README.md`** holds one figure, the two-minute toy test, the full-run commands, the repo map, the source credits and the licences. License the code as MIT, and keep TransLatent's notice beside the ported `pair_positions`.

## Pitfalls

Most failures in this pipeline look like a finding, so check this table before believing a low number.

| Symptom | Likely cause | Check or fix |
| --- | --- | --- |
| Recovery is near zero in every class | A start-token artifact. With no start token, the first position absorbs a huge activation and the geometry collapses. [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint) measured CKA 0.037 before a newline prefix and 0.844 after. | Keep the newline prefix, exclude position 0, and read the health check from M2. |
| A model degrades when its start token is added | An end-of-text token used as a start token can break a model. TransLatent found this for Granite 4.1, and Plato's Imprint for Qwen2.5-3B. | Trust the start-rule probe, not the tokenizer default. |
| Patched loss is far above the `mean` floor | Translated states are at the wrong scale. A [negative result on Pythia](https://arxiv.org/pdf/2606.03280) reports translated norms near 0.85 against native norms near 68.7. | Compare mean norms of translated and native states. Check `s` and the standardization undo. |
| `selfmap` differs from `native` | The hook sits on the wrong block, or the pass used cached keys and values. | A layer is the 0-based block whose output is replaced. Disable the cache. |
| Cosine is high and loss is poor | Fit quality is not usability. Plato's Key lost nine tenths of its transfer when layers were chosen by similarity. | Choose layers and settings by patched loss only. |
| NaN or infinity in stored states | One high-variance coordinate overflows `float16`. TransLatent hit this in one model. | Store that model's states as `float32`. Run every SVD in `float64`. |
| Paired share or `exact` rate is low in `code` or `french` | The two tokenizers split that text differently. | Report both rates by class and keep `exact` as a covariate. |
| `flex` is worse than `local` | The ridge map overfits, or its output is at the wrong scale. | Select the penalty on held-out fit documents and rescale to the receiver's norm. |
| Numbers change between runs | A model revision is not pinned, or a sampler is not seeded. | Pin commit hashes in the manifest and take every seed from the config. |

## Stretch goals

Each stretch goal reuses the pipeline and adds one config entry or one script. None blocks the milestones.

1. **Replication pair.** Run `Qwen/Qwen3.5-2B-Base` with `ibm-granite/granite-4.1-3b-base`, the small siblings of TransLatent's walkthrough pair. Its config reads them at blocks 12 of 24 and 20 of 40 with no start token. Qwen3.5 ships inside a vision-language wrapper, so loading needs the fallback in TransLatent's `load_lm`.
2. **Punctuation impressions.** Frame each `punct` phrase as a quoted message followed by `The sender feels`. Compare the two models' native next-token distributions over a fixed list of 40 feeling words, then measure how far translation moves the receiver toward the source. This is the probe for the ten-character instrument: it measures whether two models hear the same string the same way.
3. **Senses of similarity.** Prefix eval passages with a cue that changes the sense in play, such as sound against meaning. Test whether the `global` map still translates them, then fit a map for each cue. This takes up the essay's open question about plural similarity.
4. **Unpaired trust score.** Run iKey's `align` on unpaired states for each class and record its `.score`. The README passes 0.25 for names and calls it a guide for other content. Test whether that label-free score predicts each class's measured recovery. iKey asks for about 100,000 states per model, so this needs a larger extraction.
5. **Message-level check.** Use iKey's `experiments/agents/relay.py` with notes that each hold one name, one number, one negation and one ordering. Test whether the token-level anatomy predicts which facts a latent message drops. The script is set up for 7B models, so it needs a larger GPU.
6. **Chart-local maps.** Replace class labels with k-means clusters in state space, in the spirit of Local Orthogonal Atlases, and recompute the curvature line.
7. **Hosted live mode.** Serve `lir serve` from a GPU-backed host so that visitors can paste their own text.

## Appendix A: toy simulation

Cross-domain transfer cannot separate missing coverage from different geometry, and pooled-against-local can.

Two synthetic models embed the same latent world. In the one-key world a single rotation relates them. In the keyring world each domain rotates the shared dimensions differently, so no single linear map fits every domain. Each cell is a mean over 5 seeds and 4 domains, with 2,000 training examples per domain.

| Rotation fit on | One-key R² | One-key top-1 | Keyring R² | Keyring top-1 |
| --- | --- | --- | --- | --- |
| The same domain | 0.288 | 1.000 | 0.287 | 1.000 |
| One other domain | −2.614 | 0.966 | −4.434 | 0.002 |
| All other domains | −0.645 | 0.983 | −2.478 | 0.005 |
| All domains, same total size | 0.272 | 1.000 | −0.256 | 0.841 |
| All domains | 0.294 | 1.000 | −0.213 | 0.885 |

- R² collapses across domains in both worlds. A collapse therefore says nothing about which world the models are in.
- The pooled rotation matches the in-domain rotation only in the one-key world. That comparison is the curvature line of the ledger.
- Top-1 is cosine retrieval among 500 held-out items, so chance is 0.002.
- Exact values can shift slightly between linear-algebra libraries. The test asserts the four inequalities, not the numbers.

The data is synthetic. It checks the logic of the experiment and says nothing about real models. The code below produced the table and runs in under 15 seconds on two CPU cores.

```python
import numpy as np

# Two synthetic 'models', A and B, embed the same latent world z.
#   one-key world: B = SCALE * z @ QB + offset            one rotation relates A and B
#   keyring world: B = SCALE * (z @ G_d) @ QB + offset    G_d rotates the shared latent dims
#                                                          differently in each domain d
# Each domain varies along CORE shared dims plus SPEC dims of its own, around its own centroid.

D, CORE, SPEC = 4, 40, 20
dA, dB, PRIV, NOISE, SCALE, CENT_SD = 256, 320, 30, 0.1, 1.7, 1.0
M = CORE + D * SPEC
N_TRAIN, N_TEST, SEEDS = 2000, 500, 5


def orth_rows(m, d, rng):
    q, _ = np.linalg.qr(rng.standard_normal((d, m)))
    return q.T


def make_world(rng, keyring):
    w = dict(QA=orth_rows(M, dA, rng), QB=orth_rows(M, dB, rng),
             PA=orth_rows(PRIV, dA, rng), PB=orth_rows(PRIV, dB, rng),
             cents=rng.standard_normal((D, M)) * CENT_SD,
             offB=rng.standard_normal(dB) * 3.0, G=[])
    for d in range(D):
        g = np.eye(M)
        if keyring:
            q, _ = np.linalg.qr(rng.standard_normal((CORE, CORE)))
            g[:CORE, :CORE] = q
        w['G'].append(g)
    return w


def sample(w, d, n, rng):
    u = np.zeros((n, M))
    u[:, :CORE] = rng.standard_normal((n, CORE))
    u[:, CORE + d * SPEC: CORE + (d + 1) * SPEC] = rng.standard_normal((n, SPEC))
    z = u + w['cents'][d]
    hA = z @ w['QA'] + rng.standard_normal((n, PRIV)) @ w['PA'] + NOISE * rng.standard_normal((n, dA))
    hB = (SCALE * ((z @ w['G'][d]) @ w['QB'] + rng.standard_normal((n, PRIV)) @ w['PB'])
          + w['offB'] + NOISE * rng.standard_normal((n, dB)))
    return hA, hB


def fit_rotation(A, B):
    # centre, rotation from the SVD of the cross-covariance, one global scale
    muA, muB = A.mean(0), B.mean(0)
    At, Bt = A - muA, B - muB
    U, _, Vt = np.linalg.svd(At.T @ Bt, full_matrices=False)
    R = U @ Vt
    s = np.linalg.norm(Bt) / np.linalg.norm(At)
    return lambda X: muB + s * (X - muA) @ R


def r2(Bhat, B):
    return 1 - ((B - Bhat) ** 2).sum() / ((B - B.mean(0)) ** 2).sum()


def top1(Bhat, B):
    # cosine retrieval after removing each set's own mean
    X = Bhat - Bhat.mean(0)
    Y = B - B.mean(0)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    return float((np.argmax(X @ Y.T, axis=1) == np.arange(len(B))).mean())


def run(keyring, n=N_TRAIN):
    acc = {}
    for seed in range(SEEDS):
        rng = np.random.default_rng(1000 * seed + n + int(keyring))
        w = make_world(rng, keyring)
        tr = [sample(w, d, n, rng) for d in range(D)]
        te = [sample(w, d, N_TEST, rng) for d in range(D)]
        per_dom = [fit_rotation(*tr[d]) for d in range(D)]
        pooled = fit_rotation(np.vstack([t[0] for t in tr]), np.vstack([t[1] for t in tr]))
        k = n // D
        pooled_same_n = fit_rotation(np.vstack([t[0][:k] for t in tr]), np.vstack([t[1][:k] for t in tr]))
        for j in range(D):
            A, B = te[j]
            others = fit_rotation(np.vstack([tr[d][0] for d in range(D) if d != j]),
                                  np.vstack([tr[d][1] for d in range(D) if d != j]))
            preds = {'same_domain': per_dom[j](A), 'all_domains': pooled(A),
                     'all_domains_same_n': pooled_same_n(A), 'all_other_domains': others(A)}
            for name, Bhat in preds.items():
                acc.setdefault(name, []).append((r2(Bhat, B), top1(Bhat, B)))
            for i in range(D):
                if i != j:
                    Bhat = per_dom[i](A)
                    acc.setdefault('one_other_domain', []).append((r2(Bhat, B), top1(Bhat, B)))
    return {name: tuple(np.array(v).mean(0).round(3)) for name, v in acc.items()}


def test_toy_keyring():
    one_key, keyring = run(False), run(True)
    # 1. R2 collapses across domains in BOTH worlds, so a collapse identifies neither.
    assert one_key['one_other_domain'][0] < -1 and keyring['one_other_domain'][0] < -1
    # 2. One key: the pooled rotation matches the in-domain rotation.
    assert one_key['all_domains'][0] >= one_key['same_domain'][0] - 0.05
    # 3. Keyring: the pooled rotation falls well short of the in-domain rotation.
    assert keyring['all_domains'][0] <= keyring['same_domain'][0] - 0.3
    # 4. Retrieval across domains survives only where one key exists.
    assert keyring['one_other_domain'][1] < 0.05 < one_key['one_other_domain'][1]
```

## Appendix B: sources

Every page below was opened on December 9 or 10, 2026, except the last group.

**Method**

- [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), Hazy Research, November 25, 2026: the rotation-plus-scale map, the layer-selection warning and the controls.
- [TransLatent](https://arxiv.org/abs/2612.09098) and its [repository](https://github.com/poloclub/TransLatent): the pairing rule, the recovery protocol, the token-identity baseline and the start-token notes.
- [iKey](https://github.com/kunwuz/ikey) and its [blog post](https://yjzheng.com/ikey): unpaired alignment, the trust score and the agent relay.
- [neuralese-swarms](https://github.com/Ayan-Bandyopadhyay/neuralese-swarms): latent agent messages and their reported weak spots.
- [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint), Divergent Labs, November 30, 2026: the start-token collapse and the effect of receiver size.

**Framing and cautions**

- [Debates of the Platonic Representation Hypothesis](https://github.com/sophicle/prh-debates): the structure hierarchy, calibration, input richness and senses of similarity.
- [Local Orthogonal Atlases](https://arxiv.org/abs/2612.09518): local against global rotations in vision and 3D encoders.
- [Thinking in Different Spaces](https://arxiv.org/abs/2603.20406): the domain-specific claim that Appendix A re-examines.
- [A negative result on cross-model activation transfer](https://arxiv.org/pdf/2606.03280): norm mismatch, and fit quality against usability.
- [Master Key](https://arxiv.org/pdf/2604.06377), [Platonic Reasoning](https://arxiv.org/pdf/2611.41696) and [RePR](https://alanbaade.github.io/repr/): three sources that bear on the residual line. A transfer cannot add what the receiver lacks, a frozen encoder caps alignment, and a training objective can suppress features.

**From the essay's reading list, not yet opened for this spec**

- [Revisiting the Platonic representation hypothesis: an Aristotelian view](https://arxiv.org/abs/2602.14486), Gröger and others: calibrated alignment metrics.
- [What converges in the Platonic representation hypothesis? Structure over geometry](https://arxiv.org/abs/2609.27252), You and others: relational against metric structure.
- [Global divergence, local convergence](https://arxiv.org/abs/2609.08692), Ben-Artzy and Schwartz: local against global geometry in language models.
- [Representation alignment rests on linear structure](https://arxiv.org/abs/2605.28870), Bangachev and others.
- [Identifiable alignment of unpaired representations](https://arxiv.org/abs/2611.11460), Syrota and others.
