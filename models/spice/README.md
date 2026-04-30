# SPICE

[Google's SPICE](https://www.tensorflow.org/hub/tutorials/spice)
self-supervised pitch estimator. Tonal ships a **self-converted**
TFLite from TF-Hub's `spice/2` SavedModel; the binary lives as a
GitHub Release asset of this repository so Tonal pins the bytes by
hash, independent of upstream redirect chains.

## Why self-convert (`spice-v2` onward)

Google's pre-built `lite-model/spice/1` from Kaggle/TF-Hub contains
a `FlexRFFT` op. `tflite_flutter` on Android does not bundle the
Flex delegate — any inference call against that binary fails:

```
Select TensorFlow op(s), included in the given model, is(are) not
supported by this interpreter. … Node 62 (FlexRFFT) failed to prepare.
```

TensorFlow 2.21 added a built-in TFLite kernel for `RFFT`, the only
spectral op SPICE's preprocessor uses. Re-converting the SavedModel
from scratch on TF 2.21+ produces a binary with **zero Flex ops**,
identical model weights, and bit-near-identical output (verified at
build time: ±1.8 × 10⁻⁷ on pitch, ±1.2 × 10⁻⁶ on uncertainty against
TF-Hub's `serving_default` signature, 440 Hz sine 1 s @ 16 kHz).

## Distribution

| File | Bytes | SHA-256 |
|---|---:|---|
| `spice.tflite` | 8 733 568 | `a49e9ba4741aae90a2a20bb4ce5399d30296a84b0f6ee4a261c695a9c6c7777a` |
| `spice.meta.json` | sidecar | parity numbers + upstream URL |

The Tonal catalogue (`lib/core/pitch/domain/pitch_model.dart`) pins
this SHA. The previous `spice-v1` mirror (`b88f96ff…`, 8 733 770
bytes) carried the FlexRFFT and is retained on the Releases page
for archival reasons but **must not** be used by clients without
the Flex delegate.

## License

Apache-2.0 (code) + CC-BY-4.0 (model card). See
[`LICENSES/SPICE-Apache-2.0.txt`](../../LICENSES/SPICE-Apache-2.0.txt)
and [`LICENSES/SPICE-CC-BY-4.0.txt`](../../LICENSES/SPICE-CC-BY-4.0.txt)
for full text. Citation:

> Gfeller, B., Frank, C., Roblek, D., Sharifi, M., Tagliasacchi, M.,
> & Velimirović, M. (2020). *SPICE: Self-Supervised Pitch
> Estimation*. IEEE/ACM TASLP.

## Build

Reproducible on:
- Python 3.13.7
- `tensorflow` 2.21.0 (the RFFT-as-built-in version)
- `tensorflow_hub` (any recent)

```sh
python -m venv .venv && source .venv/bin/activate
pip install tensorflow tensorflow_hub numpy

python tools/build_spice_tflite.py --out build/spice
# Verifies: no Flex ops, parity vs TF-Hub serving_default ≤ 1e-4.
```

The build is deterministic on this TF version — re-runs produce
the same SHA. After build, attach `spice.tflite` and
`spice.meta.json` to a `spice-v2` GitHub Release of this repository.
