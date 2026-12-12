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
