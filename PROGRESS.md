# Progress

Last updated: 2026-12-10, M1 accepted, M2 under way.

**Current state: M1 is built and all four of its acceptance checks pass. Skye reviewed it on 2026-12-10 and asked for M2 to start, on this Mac.**

## Milestones

- [x] **M0. Scaffold and toy test.** Committed as `d3e1c4d`.
- [x] **M1. Corpus.** Reviewed and committed.
- [ ] **M2. Models and pairing.** In progress.
- [ ] **M3. Sweep and extract.**
- [ ] **M4. Fit.**
- [ ] **M5. Evaluate.**
- [ ] **M6. Analyze.**
- [ ] **M7. Explorer.**
- [ ] **M8. Write-up.**

## M1 evidence (2026-12-10)

`lir corpus` writes `runs/default/corpus.parquet`: 2,750 documents, 772 KB, in about 25 seconds.

| Check | Result |
| --- | --- |
| 150 fit and 150 eval documents per class | Pass. All nine classes, plus 50 `web` validation documents. |
| No document in two splits | Pass. Ids, source rows and texts are each unique within a class. |
| A rerun gives identical bytes | Pass. Two runs in a row gave SHA-256 `2494c506…7664`. |
| Every source has a licence string in the manifest | Pass. Seven come from the dataset cards. `azhx/counterfact` states none on its card, so its upstream MIT licence is declared in `config.yaml` (Skye's decision, `DECISIONS.md` R9). |

Tests: 47 passed, 3 skipped. The three skips are the M2 and M4 placeholders.

Licences as recorded from the dataset cards:

| Class | Source | Licence on the card |
| --- | --- | --- |
| `web` | `HuggingFaceFW/fineweb-edu`, `sample-10BT` | `odc-by` |
| `wiki_en`, `french` | `wikimedia/wikipedia` | `cc-by-sa-3.0, gfdl` |
| `code` | `code-search-net/code_search_net`, `python` | `other` |
| `math` | `openai/gsm8k`, `main` | `mit` |
| `dialogue` | `allenai/soda` | `cc-by-4.0` |
| `structured` | `azhx/counterfact` | none stated; MIT declared from the upstream ROME repository |
| `poetry` | `biglam/gutenberg-poetry-corpus` | `cc0-1.0` |
| `punct` | generated | no third-party text |

What the corpus looks like:

| Class | Median characters | Cut to 256 tokens | Note |
| --- | --- | --- | --- |
| `web` | 985 | 295 of 350 | |
| `wiki_en` | 797 | 241 of 300 | 11 documents are disambiguation or list pages |
| `code` | 642 | 85 of 300 | 300 repositories |
| `math` | 488 | 69 of 300 | |
| `dialogue` | 619 | 51 of 300 | machine-generated; say so wherever results appear |
| `french` | 710 | 278 of 300 | 26 documents are disambiguation or list pages |
| `structured` | 411 | 0 of 300 | 75 JSON lines and 75 CSV documents per split |
| `poetry` | 658 | 35 of 300 | 300 books |
| `punct` | 394 | 28 of 300 | placeholder alphabet, provisional |

Granite's tokenizer is the tighter of the two: its median document in `web`, `wiki_en` and `french` sits at the 256-token limit.

## Waiting on Skye

Decisions M1 raised:

- [x] **Licence for `structured`.** Decided 2026-12-10: record the upstream MIT licence.
- [x] **Where M2 runs.** Decided 2026-12-10: on this Mac.
- [ ] **One document per book and per repository** (`DECISIONS.md` D7). Raised at the M1 review and not objected to, so it stands as built. `corpus.max_docs_per_work: null` takes consecutive rows instead.
- [ ] **Relation as a property id** in `structured` (`DECISIONS.md` R6). Raised at the M1 review and not objected to, so it stands as built. A record reads `Marat Makhmutov,P19,Moscow`.
- [ ] **Git identity.** No `user.name` or `user.email` is set, so commits carry a machine-derived address. Set them and rewrite the authors before the first push.

From the spec's "Decisions for Skye", unchanged:

- [ ] Put the ten-character alphabet in `data/alphabet.txt` on one line. `punct` is provisional until then; rerun `lir corpus` afterwards.
- [ ] Choose where the full GPU stages run (M3 and M5): Colab (default) or this machine (M4 Max, 48 GB, MPS). M2 runs here.
- [ ] Choose the explorer's name and URL. Needed by M7.
- [ ] Decide whether the replication pair is worth a paid GPU session. Stretch goal only.
- [ ] Repo name and remote. The Colab notebook in M3 needs a URL to clone.

## Next: M2 models and pairing

Accept: patching B with its own captured states reproduces native logits to within 1e-3; the paired share on `web` is above 0.95; where the `translatent` package is installed, `pair_positions` agrees with its function on 20 documents. A health check prints each model's participation ratio and the CKA between the two models on `web`, and warns if the ratio is below 2 or the CKA below 0.2.

Plan:

1. Fetch `align_text.py` from github.com/poloclub/TransLatent and port `pair_positions` with its MIT notice. Do not write it from memory.
2. Model loading in `lir.models`: device choice, `float16` on a GPU and `float32` on CPU, `eval()`, no gradients, commit from the config.
3. Capture hook and patch hook on a 0-based decoder block, with the key-value cache off.
4. Start-rule probe on 20 documents: newline prefix against the tokenizer's start token, keep the lower native loss.
5. Health check: participation ratio per model and CKA between them on `web`.

Already in place for M2: `lir.models.encode_with_offsets` tokenizes under the default start rule, and both tokenizers are fast with character offsets. Qwen's tokenizer has no start token of its own; Granite's is `<|endoftext|>`.

## Watch list

- The pins in `pyproject.toml` come from a macOS arm64 install. On Colab the same pins resolve to Linux CUDA wheels. Unverified until the notebook first runs in M3.
- `runs/<run_id>/manifest.json` sits outside `results/`, so it is not committed. M8 needs it in the release. Settle at M6 whether `lir analyze` copies it into `results/`.
- `corpus.parquet` holds third-party text and is not committed. A fresh clone rebuilds it with `lir corpus`; the pinned dataset commits keep the bytes the same.
- If the M2 probe picks the tokenizer's start token, a document can tokenize one token differently from the corpus count. M3 must cut at 256 tokens as a guard.
- The licence file (MIT) and the TransLatent notice beside `pair_positions` are due at M2 and M8.
- Hugging Face requests are unauthenticated. Setting `HF_TOKEN` raises the rate limits.
