# PESTO

[Sony CSL Paris PESTO](https://github.com/SonyCSLParis/pesto) ships
PyTorch checkpoints. The conversion path is PyTorch → ONNX →
TFLite via ``onnx2tf``.

- **Format:** TFLite (Float16-quantised, planned).
- **Bytes / SHA-256:** TBD — conversion is currently blocked on
  the open work captured in
  [`tools/build_pesto_tflite.py`](../../tools/build_pesto_tflite.py).
- **Licence:** LGPL-3.0. See `LICENSES/PESTO-LGPL-3.0.txt`. The
  converted binary inherits this licence; redistribution must
  carry the upstream attribution.

## Status

Investigated 2026-04-29 with `pesto-pitch 2.0.1`,
`tensorflow 2.21.0`, `torch 2.x`, `onnx2tf 1.x` on Python 3.13.

- `pesto-pitch >= 2.0` removed the older
  `realtime.export_onnx` CLI; the current `pesto` CLI exposes
  no ONNX export.
- A naive `torch.onnx.export` (both `dynamo=True` and the
  legacy `dynamo=False` path) on the loaded `PESTO` module
  aborts with
  `RuntimeError: state_dict changed after running the tracer`,
  because PESTO's preprocessor + `CropCQT` carry mutable
  buffers the tracer doesn't recognise as parameters.
- `torch.jit.trace` would hit the same problem; `torch.jit.script`
  has not yet been validated against PESTO's complex-number
  CQT ops.
- Even with a working ONNX, the `onnx2tf` step likely lifts the
  HCQT preprocessor to `select_tf_ops`, which `tflite_flutter`
  doesn't bundle on Android.

The full open-work list is in the build script's docstring.

## Build (when the pipeline lands)

```sh
pip install pesto-pitch torch onnx onnx2tf
# 1. Hand-rolled torch.jit.script wrapper with cache clearing.
# 2. torch.onnx.export with dynamic_axes for variable-length input.
# 3. onnx2tf -i pesto.onnx -o pesto_saved_model
# 4. tf.lite.TFLiteConverter.from_saved_model with Float16.
# 5. Validate against pesto.predict on sustained sines (±1 cent).
```

When the pipeline finally produces a working `.tflite`, attach
the artefact to a `pesto-vN` GitHub Release of this repository,
fill the constants in
`lib/core/audio/pitch/pesto_tflite_engine.dart` (in the
`bdgraue/tonal` repository), and flip the catalogue entry to
`available: true`.
