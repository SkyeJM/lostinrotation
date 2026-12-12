# Lost in Rotation

Lost in Rotation measures what fails to cross when one language model's internal states are rotated into another model, and why.

**Status: under construction.** Milestones M0 to M7 are built: the corpus, the model hooks, the layer sweep, the extract, fit, evaluate and analyze stages, and the explorer. Both directions are scored and analyzed. `FINDINGS.md` holds the results as `lir analyze` wrote them, with the decision rule that was fixed before the eval run. The write-up is not built. This README is a stub; the full version is written in milestone M8.

## The two-minute toy test

The toy test checks the logic of the experiment on synthetic data. It needs only a CPU.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e .
pytest tests/test_toy_keyring.py        # the four assertions
python tests/test_toy_keyring.py        # print the Appendix A table
```

Plain `python -m venv .venv` and `pip install -e .` work the same way.

## Stages

One command per stage. Each reads `config.yaml` and writes under `runs/<run_id>/`.

| Command | Runs on | Built |
| --- | --- | --- |
| `lir corpus` | CPU | yes |
| `lir sweep` (optional) | GPU | yes |
| `lir extract --model A` and `--model B` | GPU | yes |
| `lir fit` | CPU | yes |
| `lir evaluate --direction A2B` and `--direction B2A` | GPU | yes |
| `lir evaluate --direction A2B --size-check` and `--direction B2A` | GPU | yes |
| `lir analyze` | CPU | yes |
| `lir export-site` | CPU | yes |
| `lir probe` (setup checks, optional) | GPU or CPU | yes |
| `lir rehydrate` (token text for local use) | CPU | yes |
| `lir serve` (live mode for the explorer, this machine only) | GPU or CPU | yes |

## The explorer

`site/` is a static site that shows, on real passages, which tokens survived translation. It reads only the JSON under `site/public/data/`, which `lir export-site` writes and which is committed, so it builds in a fresh clone. It was built with Node 24.

```bash
cd site
npm install
npm test             # the site's tests
npm run build        # type-check, then write site/dist
npm run preview      # serve site/dist on this machine
```

Live mode translates text you type. It runs on your machine only, needs the run's maps and both models, and stores nothing.

```bash
lir serve                                            # in one terminal, from the repo root
cd site && VITE_LIR_API=http://127.0.0.1:8765 npm run dev   # in another
```

The passages shown are the first eval documents of seven classes whose licences allow it, each with its source credit. `dialogue` passages are from SODA and are machine-generated.

## Where things are

- `Lost in Rotation build spec.md`: the design this repo is built from.
- `PROGRESS.md`: which milestones are done and what comes next.
- `DECISIONS.md`: every departure from the spec, with the reason.
- `FINDINGS.md`: the decision rule, fixed before the eval run, and the results. `lir analyze` writes it; do not edit it by hand.
- `runs/default/results/`: the token table, the analysis tables (`tables/`), the figures (`figures/`) and the run's manifest.
- `site/`: the explorer. `site/public/data/` is its data; `site/src/styles.css` holds its colours.
- `notes/randrot_floor_check.py`: a one-minute check behind one recorded failure (`DECISIONS.md`, D16). It is not a stage.
- `LICENSE`: the MIT licence for the code.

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
