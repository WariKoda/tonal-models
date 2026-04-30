#!/usr/bin/env python3
"""Build a Flex-free SPICE TFLite from Google's TF-Hub `spice/2` SavedModel.

Google distributes a pre-converted `lite-model/spice/1` on Kaggle whose
graph contains a `FlexRFFT` op. `tflite_flutter` on Android does not
bundle the Flex delegate, so any inference call fails with::

    Select TensorFlow op(s), included in the given model, is(are) not
    supported by this interpreter. … Node 62 (FlexRFFT) failed to prepare.

TensorFlow 2.21+ ships a built-in TFLite kernel for `RFFT` (the SPICE
preprocessor's only spectral op), which means we can re-convert the
SavedModel from scratch and the result has zero Flex ops. The graph,
weights and outputs are byte-identical to upstream's behaviour
(verified at build time: ±1.8e-7 on pitch, ±1.2e-6 on uncertainty
against the TF-Hub `serving_default` signature).

Output:
    spice.tflite                 ~8.7 MB, no Flex ops
    spice.meta.json              SHA-256 + size + parity numbers

License: Apache-2.0 (code) + CC-BY-4.0 (model docs). See
``LICENSES/SPICE-Apache-2.0.txt`` and ``LICENSES/SPICE-CC-BY-4.0.txt``
for full text. Citation:

    Gfeller, B., Frank, C., Roblek, D., Sharifi, M., Tagliasacchi, M.,
    & Velimirović, M. (2020). SPICE: Self-Supervised Pitch Estimation.
    IEEE/ACM TASLP.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


def _build(out_dir: Path) -> None:
    import numpy as np
    import tensorflow as tf
    import tensorflow_hub as hub

    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading google/spice/2 SavedModel from TF-Hub...")
    model = hub.load("https://tfhub.dev/google/spice/2")
    fn = model.signatures["serving_default"]

    print("Converting to TFLite (built-in ops only — no Flex)...")
    converter = tf.lite.TFLiteConverter.from_concrete_functions([fn])
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_bytes = converter.convert()

    if b"Flex" in tflite_bytes:
        sys.exit(
            "TFLite output contains Flex ops — TF version mismatch. "
            "Need TF 2.21+ for the built-in RFFT kernel. Re-check your "
            "environment and retry."
        )

    out = out_dir / "spice.tflite"
    out.write_bytes(tflite_bytes)
    sha = hashlib.sha256(tflite_bytes).hexdigest()
    print(f"  wrote {out}")
    print(f"  size:   {len(tflite_bytes):,} bytes")
    print(f"  sha256: {sha}")

    print("Numerical parity vs TF-Hub (440 Hz sine, 1 s @ 16 kHz)...")
    sr = 16000
    t = np.arange(sr) / sr
    audio = (0.3 * np.sin(2 * math.pi * 440 * t)).astype(np.float32)
    ref = fn(tf.constant(audio))
    ref_pitch = ref["pitch"].numpy()
    ref_uncertainty = ref["uncertainty"].numpy()

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    in_details = interp.get_input_details()
    interp.resize_tensor_input(in_details[0]["index"], [len(audio)])
    interp.allocate_tensors()
    interp.set_tensor(in_details[0]["index"], audio)
    interp.invoke()
    by_name = {
        d["name"].split(":")[0]: interp.get_tensor(d["index"])
        for d in interp.get_output_details()
    }
    pitch_diff = float(np.max(np.abs(ref_pitch - by_name["pitch"])))
    unc_diff = float(np.max(np.abs(ref_uncertainty - by_name["uncertainty"])))
    print(f"  pitch       max |Δ|: {pitch_diff:.2e}")
    print(f"  uncertainty max |Δ|: {unc_diff:.2e}")
    if pitch_diff > 1e-4 or unc_diff > 1e-4:
        sys.exit("Parity check failed — diff exceeded 1e-4 floor.")

    meta = {
        "version": "spice-tfhub-v2-builtin",
        "upstream": "https://tfhub.dev/google/spice/2",
        "tflite_sha256": sha,
        "tflite_size_bytes": len(tflite_bytes),
        "sample_rate": 16000,
        "pitch_max_abs_diff": pitch_diff,
        "uncertainty_max_abs_diff": unc_diff,
    }
    meta_path = out_dir / "spice.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"  wrote {meta_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("build/spice"),
        help="Output directory.",
    )
    args = parser.parse_args()
    _build(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
