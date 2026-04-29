# PESTO

[Sony CSL Paris PESTO](https://github.com/SonyCSLParis/pesto) ships
PyTorch checkpoints. The conversion path is PyTorch → ONNX →
TFLite via ``onnx2tf``.

- **Format:** TFLite (Float16-quantised, planned).
- **Bytes / SHA-256:** TBD — the converter is a skeleton at
  ``tools/build_pesto_tflite.py``; the decoder constants need a
  first real run to be inspected before Tonal can publish the
  engine.
- **Licence:** LGPL-3.0. See `LICENSES/PESTO-LGPL-3.0.txt`. The
  converted binary inherits this licence; redistribution must
  carry the upstream attribution.

## Build (when ready)

```sh
pip install pesto-pitch torch onnx onnx2tf
python -m realtime.export_onnx --checkpoint mir-1k_g7_44100_1024 --out build/pesto.onnx
onnx2tf -i build/pesto.onnx -o build/pesto_saved_model
python - <<'PY'
import tensorflow as tf
conv = tf.lite.TFLiteConverter.from_saved_model('build/pesto_saved_model')
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.target_spec.supported_types = [tf.float16]
open('build/pesto.tflite', 'wb').write(conv.convert())
PY
```
