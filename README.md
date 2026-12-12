# Lost in Rotation

Lost in Rotation measures what fails to cross when one language model's internal states are rotated into another model, and why.

It takes two small language models, `Qwen/Qwen2.5-1.5B` and `ibm-granite/granite-3.1-2b-base`, reads the state of each at one middle block, and fits maps that turn one model's states into the other's. A translated state is then patched into the receiving model in place of its own, and the receiver's next-token loss says how much survived. Nine kinds of text are scored, token by token, in both directions.

Four maps of growing freedom split the loss that one rotation leaves behind into a ledger of four lines:

| Line | What it is | How it is measured |
| --- | --- | --- |
| coverage | the rotation never saw this kind of text | one rotation fit on web text, against one fit on all nine classes |
| curvature | this kind of text needs a rotation of its own | the rotation fit on all classes, against one fit on the class alone |
| shape | a rotation is too rigid a map | the class's rotation, against a free linear map fit by ridge regression |
| residual | no linear map tried here brings it back | what the free linear map still loses |

![The loss ledger: what one rotation loses in each class, split into coverage, curvature, shape and residual, for both directions](runs/default/results/figures/ledger.png)

Each bar is one class. Its length is the loss, in nats per token, that the web-fit rotation adds to the receiver's own loss, and the colours are the four lines in order. `lir analyze` draws the figure from `runs/default/results/tables/ledger.csv`.

**What it found.** The question was settled by a rule written down and committed before any eval document was scored: is one rotation enough ("One key"), or does each kind of text need its own ("Keyring")? Read by that rule, the verdict is **One key** from Qwen into Granite and **Mixed** from Granite into Qwen. Averaged over the classes, the largest line of the ledger is **residual** into Granite and **coverage** into Qwen. `tests/test_readme.py` compares these two sentences with the result tables.

[`FINDINGS.md`](FINDINGS.md) has the rule, every number with its interval, the controls, the anatomy of the loss by kind of token, and the limits. The main limit: this is one pair of models, both under 3B parameters, at one pair of layers. `lir analyze` writes that file from the tables, so no number in it is typed by hand.

## The two-minute toy test

The toy test checks the logic of the experiment on synthetic data, where the right answer is known. It needs only a CPU and no model.

```bash
git clone https://github.com/SkyeJM/lostinrotation.git && cd lostinrotation
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e .
pytest tests/test_toy_keyring.py        # the four assertions
python tests/test_toy_keyring.py        # print the table of the spec's Appendix A
```

Plain `python -m venv .venv` and `pip install -e .` work the same way. `pytest` alone runs every test: none needs the network or a model, and the tests that need the run's own states or maps skip in a clone.

## Rebuild the tables and figures

One command rebuilds every table, every figure and `FINDINGS.md` from the released token table, `runs/default/results/tokens.parquet`. It takes a few seconds on a CPU and needs no model.

```bash
lir analyze
git status        # nothing changes if the rebuild matches the release
```

One table cannot be rebuilt this way. The structure ladder reads the stored states, which are 3.6 GB and not in the repo, so a clone reuses `tables/ladder.csv`.

## The full run

One command per stage. Each reads `config.yaml` and writes under `runs/default/`. The times are from the run on record: an Apple M4 Max, on its GPU (`mps`) in `float16`.

```bash
lir corpus                                    # 25 s, CPU, needs the network: 2,750 documents in nine classes
lir sweep                                     # 2 min: checks the layer pair on web validation text and freezes it
lir extract --model A                         # 4 min, 1.4 GB of states
lir extract --model B                         # 6 min, 2.2 GB
lir fit                                       # 40 s, CPU: the pairs, the four maps and the controls
lir evaluate --direction A2B                  # 60 min
lir evaluate --direction B2A                  # 35 min
lir evaluate --direction A2B --size-check     # 9 min
lir evaluate --direction B2A --size-check     # 5 min
lir analyze                                   # 35 s, CPU: tables, figures and FINDINGS.md
lir export-site                               # 5 s, CPU: the explorer's data
```

Things to know before a full run:

- It downloads both models from Hugging Face, at the commits pinned in `config.yaml`. Neither is gated.
- It writes over the released results under `runs/default/results/`. `git diff` then shows what moved. Losses computed in `float16` can differ in their last digits from one GPU to another.
- `lir evaluate --direction B2A` exits with status 1. One control check fails there, on record and with its cause: `DECISIONS.md`, D16.
- `lir evaluate` refuses to run while `FINDINGS.md` has uncommitted changes, so that the decision rule in it is always one that git has dated.
- On a Mac, start the long stages under `caffeinate -i`. A sleeping machine ends them.
- [`notebooks/colab_gpu_stages.ipynb`](notebooks/colab_gpu_stages.ipynb) runs the same commands on a Colab GPU. It has not been run yet, so treat it as untested.

Three more commands are not stages: `lir probe` runs the setup checks, `lir rehydrate` rebuilds each token's text on your machine, and `lir serve` is the explorer's live mode.

## The explorer

`site/` is a static site that shows, on real passages, which tokens survived translation. It reads only the JSON under `site/public/data/`, which `lir export-site` writes and which is committed, so it builds in a fresh clone. It was built with Node 24.

```bash
cd site
npm install
npm test             # the site's tests
npm run build        # type-check, then write site/dist
npm run preview      # serve site/dist on this machine
```

Its address will be `skyejackelmarken.com/projects/lostinrotation`. It is not live there yet. The build for that address is `LIR_SITE_BASE=/projects/lostinrotation/ npm run build`.

Live mode translates text you type. It runs on your machine only, needs the run's maps and both models, and stores nothing.

```bash
lir serve                                            # in one terminal, from the repo root
cd site && VITE_LIR_API=http://127.0.0.1:8765 npm run dev   # in another
```

The passages shown are the first eval documents of seven classes whose licences allow it, each with its source credit. `dialogue` passages are from SODA and are machine-generated.

## Repo map

```text
Lost in Rotation build spec.md   the design this repo is built from
FINDINGS.md                      the decision rule and the results; written by lir analyze
DECISIONS.md                     every departure from the spec, with the reason
PROGRESS.md                      what each milestone built and the evidence that it passed
config.yaml                      every setting: models, layers, classes, maps, seeds
pyproject.toml                   the package and its pinned dependencies
src/lir/                         one module per stage
  corpus.py                      the nine classes, from pinned datasets and one generator
  models.py, probe.py            loading, hooks, the start rule, setup checks
  pairing.py                     which token of one model answers which of the other
  sweep.py, extract.py           the layer pair; the stored states
  maps.py                        the four maps and the controls
  evaluate.py                    patching and the token table
  analyze.py                     tables, figures, the decision rule, FINDINGS.md
  export_site.py, serve.py       the explorer's data; its live mode
tests/                           pytest; test_toy_keyring.py is the toy test
notes/randrot_floor_check.py     a one-minute check behind the recorded failure (D16); not a stage
notebooks/colab_gpu_stages.ipynb the full run on Colab; untested
runs/default/results/            the release
  tokens.parquet                 one row per scored token and direction
  tokens_isolated.parquet        the isolated swap: one position patched at a time
  gallery_preds.parquet          top predictions for the passages the explorer shows
  size_check.parquet             the pooled map refit on fewer positions
  sweep.parquet, sweep_three_depths.parquet   the layer sweep on record, and the earlier one at three depths
  tables/, figures/              what lir analyze writes
  manifest.json                  models, commits, settings and checks of the run
site/                            the explorer; site/public/data/ is its data
LICENSE                          MIT, for the code
```

The other outputs of a run (`corpus.parquet`, `states/`, `maps/`) are not committed. `lir corpus`, `lir extract` and `lir fit` rebuild them, 4.4 GB in all.

## Sources

The method is assembled from recent work, and each piece keeps its credit:

- [TransLatent](https://arxiv.org/abs/2612.09098) (Greenhalgh, Phute, Cho, Hull, Helbling, Peng and Chau, 5 December 2026) and its [repository](https://github.com/poloclub/TransLatent): the rule that pairs token positions across two tokenizers, the recovery measure, the token-identity baseline and the notes on start tokens. `lir.pairing.pair_positions` is ported from it.
- [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng, Liu, Yau and Ré, Hazy Research, 25 November 2026): the closed-form rotation with one scale, the warning about layer choice, and the controls.
- [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint) (Vernij, Divergent Labs, 30 November 2026): the collapse at the start token, and the effect of the receiver's size that `FINDINGS.md` quotes among its limits.
- [Debates of the Platonic Representation Hypothesis](https://github.com/sophicle/prh-debates) (Wang, Hess, Cheung and Isola, 8 December 2026): the three levels of shared structure behind the structure ladder, the calibration of every similarity score against a shuffled null, and context length as a covariate.
- [iKey](https://github.com/kunwuz/ikey) and [neuralese-swarms](https://github.com/Ayan-Bandyopadhyay/neuralese-swarms): background on alignment without paired data and on agents that pass states in place of text.
- [Thinking in Different Spaces](https://arxiv.org/abs/2603.20406) (Armstrong, Ayoobi and Mukherjee, 20 March 2026): the claim that maps are specific to a domain, which the toy test re-examines by telling missing coverage apart from different geometry.

The build spec's Appendix B has the full list.

## Prior work

**Searched on 12 December 2026**, the day of this write-up. The search asked one thing: has anyone reported what is lost when states are translated between language models, token by token or by kind of content, and split that loss into causes?

It found no work that does. Two report part of a breakdown:

- **TransLatent** gives one appendix table (A23) of recovery on four evaluation texts, held-out web text and Python code among them. `FINDINGS.md` sets its two figures beside this run's. It has no breakdown by token and no split into causes.
- **[Language Models Detokenize, But Only For Themselves](https://aclanthology.org/2026.aacl-long.123/)** (Li and Li, 2026) trains pairs of models that differ only in their tokenizer and fits a linear translator between them. Its Figure 2 gives an added loss of 0.67 nats at positions where the two tokenizers agree and 7.84 nats where they disagree. That is the split this repo calls exact and inexact pairing, which is the largest effect in the anatomy here. The models there are twins by construction, and there are no content classes.

The other works nearest to this one, and how each differs:

| Work | What it measures | How it differs from this repo | Read |
| --- | --- | --- | --- |
| [Transferring Linear Features Across Language Models With Model Stitching](https://arxiv.org/abs/2506.06609), Chen, Merullo, Stolfo and Pavlick, 2025 | affine stitches within a model family; which features and probes transfer | the breakdown is over features and probe datasets, not tokens or kinds of text | in full |
| [A Negative Result on Cross-Model Activation Transfer in a Pythia Multi-Hop Setting](https://arxiv.org/abs/2606.03280), Zhang and Xin, June 2026 | a linear translation between two sizes of one model family, with the failure traced to a mismatch of norms and a residual error of direction | one pair of the same family, scored on task accuracy | in full |
| [Thinking in Different Spaces](https://arxiv.org/abs/2603.20406), Armstrong, Ayoobi and Mukherjee, March 2026 | a linear projection between architectures, compared across task domains | two domains and answer correction, not a loss per token | abstract |
| [Train Once, Transfer Where?](https://arxiv.org/abs/2611.41870), Alpman and Altun, November 2026 | probe transfer through rotations over 30 model pairs | transfers probes; does not patch states or score next-token loss | abstract |
| [When Can One Transformer Use Another Transformer's Hidden State?](https://arxiv.org/abs/2612.00530), Bagheri, November 2026 | state transfer without a fitted map, in controlled tasks and across seeds | no fitted map on natural text and no breakdown | abstract |
| [LatentCommBench](https://arxiv.org/abs/2612.03355), Tao, Wang, Liu and Xu, December 2026 | methods of latent communication between agents, against text | scored on agent task accuracy | abstract |
| [Stress-Testing Plato's Key Across Training Corpora](https://arxiv.org/abs/2612.12233), Fung and Omidvar, December 2026 | fact swaps between models trained on different languages | swaps at one position, not running text | abstract |
| [Universal Neuralese](https://arxiv.org/abs/2612.08683), Bandyopadhyay, December 2026 | messages passed between model families as cached keys and values | scored on task accuracy; no patching of the residual state | abstract |

"Abstract" in the last column means only the abstract was read, so that row rests on what the abstract says.

What the search covered: 24 web searches, 22 queries to the arXiv API over submissions from 15 November to 12 December 2026, and 12 searches of GitHub repositories, where 18 READMEs of follow-ups to Plato's Key and TransLatent were checked for a loss on running text and none reported one. What it did not cover: Google Scholar was not searched, and the Semantic Scholar API refused the queries. Most of the sources this repo compares itself with are blog posts and preprints, and several are days old. Check again before relying on this list.

## Licences and credits

The code is under the MIT licence (`LICENSE`). `lir.pairing.pair_positions` is ported from [TransLatent](https://github.com/poloclub/TransLatent), which is MIT-licensed. Its notice is kept beside the function, in `src/lir/pairing.py`.

The MIT licence of this repo does not cover the passages under `site/public/data/`. Each passage keeps the licence of its source, and its file carries a credit for it: the source, the row, the licence and, for Wikipedia and Project Gutenberg, the title and a link. Every passage is cut to at most 1,200 characters and 256 tokens.

| Class | Source | Licence | Credit and changes |
| --- | --- | --- | --- |
| `wiki_en`, `french` | [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia), the English and French dumps of 1 November 2023 | The dataset card states CC BY-SA 3.0 and GFDL. Wikipedia's own copyright page states [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and GFDL for its text. | Wikipedia contributors. Each passage names its article and links to it. The passage is the opening of the article. |
| `math` | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) | MIT. Copyright (c) 2021 OpenAI. | Cobbe and others, "Training Verifiers to Solve Math Word Problems", 2021. A passage is one question with its worked answer. |
| `dialogue` | [`allenai/soda`](https://huggingface.co/datasets/allenai/soda) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Kim and others, "SODA: Million-scale Dialogue Distillation with Social Commonsense Contextualization", 2022. The dialogues are machine-generated. Turns are joined as `Speaker: line`. |
| `structured` | [`azhx/counterfact`](https://huggingface.co/datasets/azhx/counterfact) | The dataset card states none. Its upstream, the [ROME repository](https://github.com/kmeng01/rome), is MIT. Copyright (c) 2022 Kevin Meng. | Each record is cut to its subject, relation and true object. A passage is eight records, as JSON lines or as CSV. |
| `poetry` | [`biglam/gutenberg-poetry-corpus`](https://huggingface.co/datasets/biglam/gutenberg-poetry-corpus) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Allison Parrish's Gutenberg Poetry Corpus, drawn from Project Gutenberg books. Each passage is 16 consecutive lines and links to its ebook. |
| `punct` | generated by `lir corpus` | none: this repo generates it | No third-party text. |

The permission notice of the two MIT sources is the text of `LICENSE` below its copyright line.

The `web` documents come from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (ODC-By) and the `code` documents from [CodeSearchNet](https://huggingface.co/datasets/code-search-net/code_search_net) (its card states the licence as `other`). Both hold third-party text, so none of it is in this repo. The result tables keep each document's id, character offsets and scores. They keep token ids only for the classes in the table above, because a document's token ids decode back into its text (`DECISIONS.md`, D34). `lir corpus` reads the text again from the pinned sources, and `lir rehydrate` then rebuilds each token's text on your machine.

No model weights are in this repo. The stages download the two models from Hugging Face at the commits the manifest records.
