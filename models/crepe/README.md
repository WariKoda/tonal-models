# CREPE-tiny

[`marl/crepe`](https://github.com/marl/crepe) ships only Keras /
TF1.x checkpoints. ``tools/build_crepe_tflite.py`` converts the
``tiny`` capacity to TFLite with Float16 quantisation.

- **Format:** TFLite (Float16-quantised).
- **Bytes / SHA-256:** filled in by the build script and committed
  to this README plus the corresponding GitHub Release.
- **Licence:** MIT. See `LICENSES/CREPE-MIT.txt`.

## Build

```sh
python -m venv .venv
. .venv/bin/activate
pip install crepe tensorflow
python tools/build_crepe_tflite.py --out build/crepe_tiny.tflite
```

The script prints byte size and SHA-256. Cut a `crepe-vN` GitHub
Release with `crepe_tiny.tflite` attached, then update Tonal's
catalogue.
