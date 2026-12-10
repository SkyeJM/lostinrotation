# Lost in Rotation

Lost in Rotation measures what fails to cross when one language model's internal states are rotated into another model, and why.

**Status: under construction.** The scaffold, the toy test, the corpus stage, the model hooks, the layer sweep and the extract stage exist (milestones M0 to M3). The layer pair is chosen on validation documents and both models' states are on disk. No eval document has been scored and there are no results yet. This README is a stub; the full version is written in milestone M8.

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
| `lir fit` | CPU | no |
| `lir evaluate --direction A2B` and `--direction B2A` | GPU | no |
| `lir analyze` | CPU | no |
| `lir export-site` | CPU | no |
| `lir probe` (setup checks, optional) | GPU or CPU | yes |

A command that is not built yet says so and exits with status 2.

## Where things are

- `Lost in Rotation build spec.md`: the design this repo is built from.
- `PROGRESS.md`: which milestones are done and what comes next.
- `DECISIONS.md`: every departure from the spec, with the reason.
- `FINDINGS.md`: the decision rule, fixed before the eval run, and later the results.
