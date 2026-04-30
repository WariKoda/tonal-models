# PESTO

[Sony CSL Paris PESTO](https://github.com/SonyCSLParis/pesto)
ships PyTorch checkpoints (LGPL-3.0). Tonal converts the
`mir-1k_g7` checkpoint into two assets and bundles them as the
`pesto-v1` release of this repository.

## Distribution

| File | What it is | Bytes | SHA-256 |
|---|---|---:|---|
| `pesto_tiny.tflite` | Float16-quantised post-CQT encoder + ConfidenceClassifier (with the trained absolute-pitch shift baked in as a final 20-bin roll over `output_dim=384`) | 283 312 | `c6abe359e26f52fb4fb105ffb6b4f43f8f8b750233136323f251b4ea54dfeb39` |
| `pesto_hcqt_kernels.bin` | Offline-built complex CQT kernels (`[251, 4096, 2]` Float32 + sqrt-lengths header) | 8 225 788 | `f934db4ce655386314c37985cdc4c9889f720411deeae96efac90e55b60458bf` |
| `pesto_tiny.meta.json` | Kontrakt-Sidecar (sample rate, n_bins, output_dim, fft_len, ...) | sidecar | `a6ed6a5e2ebce1a6aa03c9aa5e40c95bf8bdfe055c0e108dac71a2bed0b3354c` |
| `pesto_tiny.tar.gz` | Convenience bundle of all three above | 2 422 013 | `48d4843da8b58ef537602561181354c81e8dc49314fb91bd076ecc52156bd29f` |

Tonal downloads the `.tflite` and the `.bin` separately and pins
both SHAs in `lib/core/pitch/domain/pitch_model.dart`. The
`.tar.gz` is offered for convenience (manual sideloading,
verification scripts).

The numerical contract between the Dart-side HCQT and the TFLite
encoder is documented in [`CONTRACT.md`](CONTRACT.md). Both the
build script and the Tonal engine reference it.

## Architecture

PESTO upstream is a single PyTorch module:
`audio → HCQT → log10·20 → crop → Resnet1d → reduce_activations`.
The HCQT step uses complex-valued Conv1D, which `onnx2tf` lifts to
TF Flex ops — incompatible with `tflite_flutter` on Android.

This build splits the model:

```
[Dart] resample → HCQT (complex matvec) → log10·20 → ┐
                                                    ▼
                                          [TFLite] crop → Resnet1d → softmax → activations [384]
                                                                  └─→ ConfidenceClassifier → conf
                                                    │
[Dart] alwa-reduction (5-bin weighted mean) ←───────┘
```

The TFLite asset contains only Conv1D / LayerNorm / ReLU / Linear
/ Sigmoid — pure built-ins, zero Flex ops, verified at build time
by a magic-byte scan.

## License

PESTO is **LGPL-3.0** ([`LICENSES/PESTO-LGPL-3.0.txt`](../../LICENSES/PESTO-LGPL-3.0.txt)).
The TFLite encoder and HCQT kernel binary inherit this licence —
both are derived from PESTO source/weights. Tonal links to them
dynamically (download-at-runtime, no static linking), which is the
LGPL-3.0-compliant path for closed-source consumers.

## Build

Reproducible on:
- Python 3.13.7
- `torch` 2.11.0
- `tensorflow` 2.21.0
- `onnx` 1.21.0, `onnx2tf` 1.x, `onnx-graphsurgeon`
- A local clone of `SonyCSLParis/pesto` at `/tmp/pesto` (the
  `weights/mir-1k_g7.ckpt` checkpoint inside that tree is what we
  load).

```sh
git clone https://github.com/SonyCSLParis/pesto /tmp/pesto
python -m venv .venv && source .venv/bin/activate
pip install torch numpy scipy onnx onnx2tf onnx-graphsurgeon \
            onnxsim sng4onnx psutil tensorflow tf_keras omegaconf

python tools/build_pesto_tflite.py --out build/pesto
# Verifies: no Flex ops, PyTorch ↔ TFLite argmax parity in 5/5 trials.

python tools/build_pesto_hcqt_fixtures.py --out build/pesto
# Generates Dart-side HCQT test fixtures via naive matvec
# (no reflect-padding) — see CONTRACT.md for why.

cd build/pesto
tar -czf pesto_tiny.tar.gz pesto_tiny.tflite \
                           pesto_hcqt_kernels.bin \
                           pesto_tiny.meta.json
sha256sum pesto_tiny.* > SHA256SUMS
```

The post-CQT TFLite is byte-deterministic on these versions; the
kernel binary is also deterministic (kernels are pure functions of
the HCQT hyperparameters, no training state).
