"""Why `randrot` misses its M5 limit when Qwen receives (DECISIONS.md, D16).

Run:    python notes/randrot_floor_check.py [config.yaml]

It takes under a minute on this Mac's MPS device. It is not a pipeline stage: it writes no file,
records nothing in the manifest, and the test suite does not run it.

Needs:  the package installed, and `lir corpus`, both `lir extract` runs and `lir fit` finished for
        the run the config names. It loads each model once, as the receiver.

Reads:  the `web` validation documents only, with their stored states, the paired positions and
        the controls under `runs/<run_id>/`. It reads no eval document.

For each direction it scores the receiver four ways on every document: unpatched (`native`), and
patched at every paired position with the `mean` state, with the `randrot` control, and with noise.
The noise is Gaussian, drawn with the config's seed, and placed at the same distance from the
receiver's mean as the native state it replaces. It knows nothing about the document. If it recovers
as much as `randrot` does, then what `randrot` recovers is not information carried by the map.

Prints: for each direction, the loss in nats under each of the four, averaged within documents and
then across them, and its recovery, (mean - loss) / (mean - native). Also the loss of a uniform
guess over the receiver's vocabulary, to place the `mean` floor against chance.

On the run recorded in D16 (blocks 14 and 20, seed 0) it printed:

    A2B: ibm-granite/granite-3.1-2b-base receives at block 20; 50 web validation documents; ...
      native   loss   1.833  recovery   1.000
      mean     loss   8.559  recovery   0.000
      randrot  loss   9.386  recovery  -0.123
      noise    loss   8.811  recovery  -0.037
    B2A: Qwen/Qwen2.5-1.5B receives at block 14; 50 web validation documents; ...
      native   loss   2.264  recovery   1.000
      mean     loss  14.833  recovery   0.000
      randrot  loss   9.871  recovery   0.395
      noise    loss   9.452  recovery   0.428

`float16` on MPS can move the last digit between machines.
"""
import sys

import numpy as np

from lir.config import load_config
from lir.corpus import read_corpus
from lir.evaluate import recovery, score_rows
from lir.extract import load_states
from lir.manifest import frozen_settings, read_manifest
from lir.maps import DIRECTIONS, load_controls, load_pairs
from lir.models import encode, load_lm, unload

NAMES = ("native", "mean", "randrot", "noise")


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    frozen = frozen_settings(cfg)
    stages = read_manifest(cfg)["stages"]
    web = read_corpus(cfg, "web")
    texts = dict(zip(web["doc_id"], web["text"]))
    rng = np.random.default_rng(cfg.seed)
    for direction, (src, rcv) in DIRECTIONS.items():
        pairs = load_pairs(cfg, direction, "web", "validation")
        states_src = np.asarray(load_states(cfg, src, "web", "validation"))
        states_rcv = np.asarray(load_states(cfg, rcv, "web", "validation"))
        controls = load_controls(cfg, direction)
        lm = load_lm(cfg["models"][rcv], rcv)
        layer = frozen["layers"][rcv]
        rule = stages[f"extract_{rcv}"]["start_rule"]      # the rule the stored states were made with
        losses: dict[str, list[float]] = {name: [] for name in NAMES}
        for doc_id, part in pairs.groupby("doc_id", sort=False):
            ids, _ = encode(lm.tokenizer, texts[doc_id], rule, cfg["corpus"]["max_tokens"])
            pos = part["pos_rcv"].to_numpy().astype(np.int64)
            own = states_rcv[part["row_rcv"].to_numpy()].astype(np.float64)
            distance = np.linalg.norm(own - controls.mean, axis=1, keepdims=True)
            noise = rng.standard_normal(own.shape)
            noise *= distance / np.linalg.norm(noise, axis=1, keepdims=True)
            rows = [
                None,
                np.tile(controls.mean, (len(pos), 1)),
                controls.randrot.apply(states_src[part["row_src"].to_numpy()]),
                (controls.mean + noise).astype(np.float32),
            ]
            for name, value in zip(NAMES, score_rows(lm, layer, ids, rows, pos).mean(axis=1)):
                losses[name].append(float(value))
        vocab = lm.model.config.vocab_size
        unload(lm)
        mean = {name: float(np.mean(values)) for name, values in losses.items()}
        print(f"{direction}: {cfg['models'][rcv]['hf']} receives at block {layer}; {len(losses['native'])} web validation documents; "
              f"a uniform guess over {vocab} tokens costs {np.log(vocab):.2f} nats")
        for name in NAMES:
            print(f"  {name:8s} loss {mean[name]:7.3f}  recovery {recovery(mean['mean'], mean[name], mean['native']):7.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
