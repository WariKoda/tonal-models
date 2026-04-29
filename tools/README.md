# tools

Reproducible build recipes for every ML pitch model the Tonal
Android app downloads. Each script outputs a single ``.tflite``
file plus its SHA-256, ready to be attached to a GitHub Release of
this repository and pinned by the Tonal catalogue.

## CREPE-tiny

```sh
python -m venv .venv
. .venv/bin/activate
pip install crepe tensorflow
python tools/build_crepe_tflite.py --out build/crepe_tiny.tflite
```

After the build:

1. Cut a new GitHub Release `crepe-vN` of this repository, attach
   `build/crepe_tiny.tflite`.
2. Copy the printed SHA-256 + byte size into the per-model README
   under `models/crepe/`.
3. Update the Tonal catalogue
   (`lib/core/pitch/domain/pitch_model.dart`) with the release
   download URL, SHA-256, and byte size.
4. Flip `PitchEngineId.crepeTflite` in the Tonal catalogue from
   `available: false` to `available: true`.

Re-runs are deterministic as long as TF + `crepe` versions stay
pinned.

## PESTO

Skeleton at `tools/build_pesto_tflite.py`. PESTO ships PyTorch
checkpoints with an official ONNX export step; the recommended
sequence is captured in the script's docstring and in
`models/pesto/README.md`. The script exits early with a clear
message until the conversion is implemented, so accidental runs
don't generate broken TFLite artefacts.

## SPICE (mirror)

SPICE comes pre-built from Google. We mirror the bytes here so
Tonal pins them by URL + SHA against this repository instead of
TF-Hub's redirect chain. See `models/spice/README.md` for the
mirror procedure.
