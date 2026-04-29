#!/usr/bin/env python3
"""Build PESTO.tflite from the Sony CSL Paris PyTorch checkpoints.

PESTO (`https://github.com/SonyCSLParis/pesto`) ships PyTorch
checkpoints. Converting them to TFLite is more involved than the
CREPE pipeline; this script captures the open work in one place
rather than producing a half-working artefact.

**Status: blocked.** Investigated 2026-04-29.

What we found:

- ``pesto-pitch >= 2.0`` removed the ``realtime.export_onnx`` CLI
  that older docs referenced. The current ``pesto`` CLI exposes
  no ONNX export.
- A naive ``torch.onnx.export`` (both ``dynamo=True`` and
  ``dynamo=False``) on the loaded ``PESTO`` module trips on
  internal cached buffers
  (``RuntimeError: state_dict changed after running the tracer``).
  PESTO's preprocessor + ``CropCQT`` carry tensors that require
  ``torch.no_grad()`` re-entry plus explicit cache clearing for
  the tracer to converge.
- Even with a successful ONNX, the ``onnx2tf`` step needs the
  HCQT-preprocessor (variable-length input, internal complex-number
  ops) which onnx2tf 1.x lifts to ``select_tf_ops`` — that
  re-introduces TF-flex kernels that ``tflite_flutter`` doesn't
  bundle on Android.
- PESTO emits four output tensors per inference (pitch,
  confidence, CQT amplitude, full activation distribution) and the
  reduction step ('alwa', 'argmax', 'mean') is parameterised at
  load time. Picking the right reduction for Tonal is a separate
  decision (CREPE-style argmax + 5-wide weighted mean is the
  closest analogue but gives different cent estimates than PESTO's
  own ALWA reduction).

A future, working pipeline likely looks like:

    1. ``pip install pesto-pitch torch==<pinned> onnx onnx2tf``
    2. Hand-roll a ``torch.jit.script`` wrapper that fixes
       ``sr=44100`` and clears caches between calls — script,
       don't trace.
    3. ``torch.onnx.export(scripted_module, ...,
       opset_version=17, dynamic_axes={'audio': {1: 'samples'},
       'pitch': {1: 'frames'}, 'confidence': {1: 'frames'}})``.
    4. ``onnx2tf -i pesto.onnx -o pesto_saved_model
       --keep_ncw_or_nchw_or_ncdhw_input_names`` plus
       a manual review of the resulting graph for
       ``Flex*`` op fallbacks; replace any HCQT ops with
       built-ins where possible.
    5. ``tf.lite.TFLiteConverter.from_saved_model`` with
       Float16 quantisation.
    6. Validate against ``pesto.predict`` on a fixed input
       (Hz must agree to ±1 cent on a sustained sine).

Until that pipeline is implemented and validated, this script
exits early so accidental invocations don't ship a broken TFLite
to a Tonal release.

License notes: PESTO is LGPL-3.0. The TFLite binary inherits the
licence; redistribution must keep the upstream attribution.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _build(checkpoint: str, output: Path) -> None:  # pragma: no cover
    sys.exit(
        "PESTO conversion is blocked — see the docstring of this "
        "script for the open work. Until a validated pipeline "
        "lands, do not flip `PitchEngineId.pestoTflite` in the "
        "Tonal catalogue from `available: false` to `available: true`.\n\n"
        f"  checkpoint: {checkpoint}\n"
        f"  out:        {output}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="mir-1k_g7",
        help="PESTO checkpoint name (the only published one in "
             "pesto-pitch 2.0+ is `mir-1k_g7`).",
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
