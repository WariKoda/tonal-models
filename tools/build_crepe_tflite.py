#!/usr/bin/env python3
"""Build CREPE-tiny.tflite from the official Keras checkpoints.

Tonal ships SPICE as the primary ML pitch engine (ADR-0014). CREPE
is a planned second engine. The original ``marl/crepe`` repository
distributes only Keras / TF1.x checkpoints, so we maintain this
script ourselves to produce the TFLite asset Tonal downloads at
runtime.

Usage::

    python tools/models/build_crepe_tflite.py \\
        --capacity tiny \\
        --out build/crepe_tiny.tflite

Steps performed:

1. Install ``crepe`` from PyPI (which downloads the Keras weights
   on first import).
2. Load the chosen capacity ("tiny", "small", ..., "full").
3. Wrap the model in a deterministic 1024-sample float32 input so
   the converter sees a single-shape signature (CREPE's pitch path
   wants exactly 1024 samples at 16 kHz).
4. Convert to TFLite with Float16 quantisation. Float16 keeps the
   model under ~6 MB while staying within the ±1 cent envelope the
   migration plan calls for.
5. Write the bytes to ``--out`` and print SHA-256 + byte size for
   the catalogue entry in ``lib/core/pitch/domain/pitch_model.dart``.

Run this once when bumping ``crepe`` or switching capacities, then
upload the output to a GitHub Release of the Tonal repository and
fill the URL + SHA-256 in the catalogue. Re-running the script is
deterministic — the same Keras checkpoint produces the same TFLite
bytes as long as the TF version is pinned.

Tested with Python 3.11, ``crepe==0.0.16``, ``tensorflow==2.16.1``.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


def _build(capacity: str, output: Path) -> None:
    try:
        import crepe  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        import tensorflow as tf  # type: ignore[import-not-found]
    except ImportError as e:  # pragma: no cover — env-dependent
        print(
            f"Missing dependency: {e}.\n"
            "Install with: pip install crepe tensorflow",
            file=sys.stderr,
        )
        sys.exit(2)

    print(f"Loading CREPE-{capacity} Keras model …")
    crepe.core.build_and_load_model(capacity)
    model = crepe.core.models[capacity]

    # CREPE's published Keras model expects a (?, 1024) float32
    # tensor. Setting a fixed concrete signature lets the converter
    # avoid producing a dynamic-shape model — the runtime plug-in
    # would otherwise have to re-allocate per inference, which
    # `tflite_flutter` permits but Tonal's engine code prefers to
    # avoid.
    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=(1, 1024), dtype=tf.float32, name="audio"),
        ]
    )
    def serve(audio: "tf.Tensor") -> dict[str, "tf.Tensor"]:
        return {"pitch": model(audio, training=False)}

    print("Converting to TFLite (Float16 quantisation) …")
    converter = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()])
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(tflite_bytes)

    digest = hashlib.sha256(tflite_bytes).hexdigest()
    print()
    print(f"Wrote {output}")
    print(f"  bytes:   {len(tflite_bytes)}")
    print(f"  sha256:  {digest}")
    print()
    print(
        "Update lib/core/pitch/domain/pitch_model.dart with the URL\n"
        "you uploaded the file to (e.g. a GitHub Release asset),\n"
        "the size above, and the SHA-256 above. Then flip the\n"
        "catalogue entry for PitchEngineId.crepeTflite from\n"
        "available: false to true in\n"
        "lib/features/settings/domain/pitch_engine_catalogue.dart."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capacity",
        default="tiny",
        choices=["tiny", "small", "medium", "large", "full"],
        help="CREPE model capacity (default: tiny — what Tonal ships).",
    )
    parser.add_argument(
        "--out",
        default=Path("build/crepe_tiny.tflite"),
        type=Path,
        help="Path to write the TFLite file to.",
    )
    args = parser.parse_args(argv)
    _build(args.capacity, args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
