# Progress

Last updated: 2026-12-10, end of M2.

**Current state: M2 is built and its acceptance checks pass. Waiting for Skye's review before M3. M2 is not committed.**

## Milestones

- [x] **M0. Scaffold and toy test.** Committed as `d3e1c4d`.
- [x] **M1. Corpus.** Committed as `c033439`.
- [ ] **M2. Models and pairing.** Built, awaiting review, not committed.
- [ ] **M3. Sweep and extract.** Next.
- [ ] **M4. Fit.**
- [ ] **M5. Evaluate.**
- [ ] **M6. Analyze.**
- [ ] **M7. Explorer.**
- [ ] **M8. Write-up.**

## M2 evidence (2026-12-10)

`lir probe` loads each model in turn and records its findings under `stages.probe` in the manifest. It takes about 30 seconds on this Mac's GPU (MPS, `float16`) and 96 seconds on CPU (`float32`). Both gave the same figures to the digits shown.

| Check | Result |
| --- | --- |
| Patching a model with its own captured states reproduces native logits to within 1e-3 | Pass. The largest change is 0.0 for both models. As a control, shifted states change the logits by at least 22. |
| The paired share on `web` is above 0.95 | Pass. 0.9996 from A to B and 0.9997 from B to A, over 200 documents. |
| `pair_positions` agrees with TransLatent's function on 20 documents, where the package is installed | The package is not installed, so that test skips. Checked once against the upstream source file instead: 360 of 360 pairings identical, on 20 documents from each of the nine classes in both directions. |
| The health check prints each model's participation ratio and the CKA on `web`, and warns below 2 and 0.2 | Pass. Ratios 145.1 (Qwen) and 126.2 (Granite), CKA 0.660, no warnings. The warnings were seen firing for real: see the start rule below. |

Tests: 76 passed, 2 skipped. The skips are the M4 placeholder and the TransLatent agreement test.

Other facts the probe recorded:

| | Qwen2.5-1.5B (A) | Granite 3.1 2B (B) |
| --- | --- | --- |
| Blocks and width | 28 and 1,536 | 40 and 2,048 |
| Block read at half depth | 14 | 20 |
| Start token of its own | none | `<|endoftext|>` |
| Start rule kept | newline prefix | newline prefix |
| Exact pairing rate as receiver | 0.985 | 0.833 |

**The start rule needed two rulings** (`DECISIONS.md` R11 and D11). The first probe run followed the spec to the letter and chose "no prefix" for Qwen on a 0.02-nat loss gain. One state in 10,408 then took a start-position norm, Qwen's participation ratio fell to 1.4 and the CKA to 0.013, and the health check warned. The probe now keeps the newline prefix for a tokenizer with no start token, and elsewhere leaves the default only for a loss gain larger than noise.

## Waiting on Skye

Raised by M2:

- [ ] **Start-rule rulings** (`DECISIONS.md` R11 and D11). D11 departs from the spec's "lower native loss". Confirm or overrule.
- [ ] **The new `lir probe` command** (`DECISIONS.md` D10). Confirm or ask for the checks to live elsewhere.
- [ ] **Commit M2.**
- [ ] **Where M3 and M5 run.** This Mac ran the probe's 170 forward passes, with both model loads, in under 30 seconds, so the full run looks like minutes here. The spec's default is Colab, and its notebook is due in M3 whichever is chosen. The notebook needs a repo URL to clone, so the repo needs a remote first.

Still open from earlier:

- [ ] **One document per book and per repository** (`DECISIONS.md` D7) and **relation as a property id** (R6). Raised at the M1 review and not objected to, so they stand as built.
- [ ] **Git identity.** No `user.name` or `user.email` is set, so commits carry a machine-derived address. Set them and rewrite the authors before the first push.
- [ ] Put the ten-character alphabet in `data/alphabet.txt` on one line. `punct` is provisional until then; rerun `lir corpus` afterwards.
- [ ] Choose the explorer's name and URL. Needed by M7.
- [ ] Decide whether the replication pair is worth a paid GPU session. Stretch goal only.

## Next: M3 sweep and extract

Accept: array shapes match the token counts; no NaN or infinity; no position-0 rows; the chosen layer pair and `standardize` setting are in the manifest.

Plan:

1. `lir extract --model A|B`: write `states/<model>/<class>_<split>.npy` in `float16` for positions 1 onward, and `index.parquet` with `doc_id`, `pos`, `token_id`, `char_start`, `char_end`. Cut at 256 tokens as a guard. Scan every class for non-finite values and for outsized states.
2. `lir sweep`: the nine layer pairs from depths 0.25, 0.33 and 0.5 on `web` validation, and `standardize` none against diag. Keep the pair with the highest `global` recovery by patched loss, never by similarity.
3. The sweep needs two things the layout assigns to later milestones: the rotation fit (`maps.py`, M4) and a patched forward pass scored against the `native` and `mean` conditions (`evaluate.py`, M5). Build the core of each in M3 and finish them in M4 and M5.
4. `notebooks/colab_gpu_stages.ipynb`, once the repo has a remote.

## Watch list

- The pins in `pyproject.toml` come from a macOS arm64 install. On Colab the same pins resolve to Linux CUDA wheels. Unverified until the notebook first runs.
- `runs/<run_id>/manifest.json` sits outside `results/`, so it is not committed. M8 needs it in the release. Settle at M6 whether `lir analyze` copies it into `results/`.
- `corpus.parquet` holds third-party text and is not committed. A fresh clone rebuilds it with `lir corpus`; the pinned dataset commits keep the bytes the same.
- Outsized states. Position 0 is excluded everywhere, but M2 showed that a single outsized state elsewhere wrecks the geometry. `web` has none under the newline prefix. The other eight classes are unchecked until `lir extract` scans them.
- The exact pairing rate is 0.833 when Granite receives. Report both rates by class and keep `exact` as a covariate, as the Pitfalls table says.
- The two tokenizers are loaded from pinned commits. The model weights are about 8 GB in the Hugging Face cache.
- The repo's own licence file (MIT) is due at M8. The TransLatent notice sits in `src/lir/pairing.py`.
- Hugging Face requests are unauthenticated. Setting `HF_TOKEN` raises the rate limits.
