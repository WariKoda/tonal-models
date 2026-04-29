# tonal-models

Public, reproducible build pipeline for every ML pitch model the
[Tonal](https://github.com/bdgraue/tonal) Android app downloads at
runtime.

The Tonal app itself is a closed-source Flutter project; *what it
puts on your device* should not be. This repository exists so the
binaries Tonal fetches are inspectable, the build scripts that
produced them are auditable, and the upstream licences travel with
each artefact.

## Layout

```
tools/                      Reproducible converters per model.
├── build_crepe_tflite.py   Keras  → TFLite (Float16)
└── build_pesto_tflite.py   PyTorch → ONNX → TFLite

LICENSES/                   Verbatim upstream licences.
├── SPICE-Apache-2.0.txt
├── SPICE-CC-BY-4.0.txt
├── CREPE-MIT.txt
└── PESTO-LGPL-3.0.txt

models/                     Per-model README; binaries live in
├── spice/                  GitHub Releases of this repo, not in
├── crepe/                  the tree.
└── pesto/
```

## Distribution

Each model is published as a GitHub Release of this repository:

- `spice-v1`   — `spice.tflite`, mirror of the Google TF-Hub build.
- `crepe-v1`   — `crepe_tiny.tflite`, output of
  `tools/build_crepe_tflite.py`.
- `pesto-v1`   — `pesto.tflite`, output of
  `tools/build_pesto_tflite.py` (planned).

Tonal pins each model by URL **and** SHA-256 in
`lib/core/pitch/domain/pitch_model.dart`. A failed checksum check
refuses to install — the catalogue is authoritative.

## Licences

Every model carries its upstream licence in full under
`LICENSES/`. Re-distribution from this repository preserves the
original attribution. The build scripts are released under the
same licence as the upstream they wrap; nothing here is created
by Tonal itself except the recipe.

| Model | Upstream | Licence (model) | Licence (code) |
| ----- | -------- | --------------- | -------------- |
| SPICE | Google / TF-Hub | CC-BY-4.0 | Apache-2.0 |
| CREPE-tiny | `marl/crepe` | MIT | MIT |
| PESTO | Sony CSL Paris | LGPL-3.0 | LGPL-3.0 |

## Reproducibility

The scripts pin every dependency (TensorFlow, PyTorch, `crepe`,
`pesto-pitch`, `onnx2tf`) and produce deterministic outputs. A
re-run on the same versions yields the same SHA-256 — every
catalogue update in Tonal can be reproduced by anyone with a Linux
shell and Python 3.11.

If you bump a dependency, do it deliberately, run the build,
update the SHA-256 in the Tonal catalogue, cut a fresh release.
Don't bump as a side effect of unrelated work.
