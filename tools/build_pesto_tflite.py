#!/usr/bin/env python3
"""Build PESTO.tflite from the Sony CSL Paris PyTorch checkpoints.

PESTO (`https://github.com/SonyCSLParis/pesto`) ships PyTorch
checkpoints and a documented ONNX export step; converting those to
TFLite is this script's job.

**Status: skeleton.** The conversion path is straightforward in
principle (PyTorch → ONNX → TFLite via ``onnx2tf`` or ``onnx-tf``),
but PESTO's published decoder constants (CQT bin base, bin step,
sample rate) need to be inspected once a converted model is in hand
so the matching engine in the Tonal app can be filled in. Until
then this script intentionally fails fast with a clear message
rather than producing a half-working artefact.

Usage when ready::

    python tools/build_pesto_tflite.py \\
        --checkpoint mir-1k_g7_44100_1024 \\
        --out build/pesto.tflite

Conversion sequence::

    1. ``pip install pesto-pitch torch onnx onnx2tf``
    2. ``python -m realtime.export_onnx \\
           --checkpoint <name> --out build/pesto.onnx``
       (PESTO's own export CLI — see the upstream README.)
    3. ``onnx2tf -i build/pesto.onnx -o build/pesto_saved_model``
    4. ``python -c "import tensorflow as tf;
        c = tf.lite.TFLiteConverter.from_saved_model(
            'build/pesto_saved_model');
        c.optimizations = [tf.lite.Optimize.DEFAULT];
        c.target_spec.supported_types = [tf.float16];
        open('build/pesto.tflite', 'wb').write(c.convert())"``

After the ``.tflite`` is produced, fill in the constants in the
Tonal app's ``PestoTflitePitchEngine`` (FMIN, BINS, CENT_BASE,
CENT_STEP) by inspecting the SavedModel signature, then flip the
catalogue entry from ``available: false`` to ``available: true``.

License notes: PESTO is LGPL-3.0. The TFLite binary inherits the
licence; redistribution must keep the upstream attribution.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _build(checkpoint: str, output: Path) -> None:  # pragma: no cover
    sys.exit(
        "PESTO conversion is not implemented yet — see the docstring "
        "of this script for the manual sequence. Once the constants "
        "in PestoTflitePitchEngine are filled in, replace this "
        "early-exit with the actual conversion.\n\n"
        f"  checkpoint: {checkpoint}\n"
        f"  out:        {output}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="mir-1k_g7_44100_1024",
        help="PESTO checkpoint name passed to the upstream export CLI.",
    )
    parser.add_argument(
        "--out",
        default=Path("build/pesto.tflite"),
        type=Path,
        help="Path to write the TFLite file to.",
    )
    args = parser.parse_args(argv)
    _build(args.checkpoint, args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
