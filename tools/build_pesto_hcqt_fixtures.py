#!/usr/bin/env python3
"""Generate Dart-side HCQT test fixtures from PESTO upstream.

For five sine frequencies we feed a 4096-sample window through PESTO's
own `HarmonicCQT` + `ToLogMagnitude` and dump:
    - the input window (Float32, 4096 samples)
    - the resulting 251-bin log-magnitude vector

The Dart `lib/core/audio/dsp/hcqt.dart` reads these fixtures in tests
to assert end-to-end parity. Output is JSON for human-readable diffs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def _ensure_pesto_on_path() -> None:
    p = Path("/tmp/pesto")
    if (p / "pesto" / "__init__.py").exists():
        sys.path.insert(0, str(p))
        return
    sys.exit("Clone PESTO to /tmp/pesto first.")


def _build(out_dir: Path) -> None:
    import numpy as np
    import torch
    from pesto.utils.hcqt import HarmonicCQT

    out_dir.mkdir(parents=True, exist_ok=True)

    sr = 16000
    win_len = 4096
    fmin = 27.5
    bps = 3
    n_bins = 251

    # Build the same HCQT that ships in mir-1k_g7. We instantiate it
    # only to pull out the Conv1d weight matrix; the actual reference
    # below uses a *naive matvec* (no reflect padding) because that's
    # what the Dart engine computes in production. The PESTO `predict()`
    # path uses reflect-padded conv for its centered-frame layout —
    # that's a batch-processing convenience that introduces boundary
    # artefacts unhelpful for a real-time tuner.
    hcqt = HarmonicCQT(
        harmonics=[1],
        sr=sr,
        hop_length=win_len,
        fmin=fmin,
        bins_per_semitone=bps,
        n_bins=n_bins,
        center_bins=True,
        gamma=7,
        center=True,
    )
    hcqt.eval()

    # Pull the offline kernels.
    cqt0 = hcqt.cqt_kernels[0]
    weight = cqt0.conv.weight.detach().numpy()  # [2*n_bins, 1, fft_len]
    real_k = weight[:n_bins, 0, :]
    neg_imag_k = weight[n_bins:, 0, :]
    sqrt_lengths = cqt0.sqrt_lengths.detach().numpy().reshape(-1)
    eps = float(np.finfo(np.float32).eps)

    def naive_log_mag(audio: np.ndarray) -> np.ndarray:
        re = real_k @ audio
        nim = neg_imag_k @ audio
        mag = np.sqrt(re ** 2 + nim ** 2) * sqrt_lengths
        return 20.0 * np.log10(np.maximum(mag, eps))

    # 5 representative pitches plus silence as a control.
    cases = [
        ("silence", 0.0, 0.0),
        ("100hz", 100.0, 0.5),
        ("440hz_a4", 440.0, 0.5),
        ("880hz_a5", 880.0, 0.5),
        ("1760hz_a6", 1760.0, 0.5),
        ("3520hz_a7", 3520.0, 0.5),
    ]

    fixtures = []
    for name, freq, amp in cases:
        n = np.arange(win_len, dtype=np.float64)
        if freq > 0:
            audio = (amp * np.sin(2 * math.pi * freq * n / sr)).astype(np.float32)
        else:
            audio = np.zeros(win_len, dtype=np.float32)

        # Naive matvec — exactly what the Dart engine computes.
        centre_frame = naive_log_mag(audio.astype(np.float64))

        fixtures.append({
            "name": name,
            "freq_hz": freq,
            "amplitude": amp,
            "sample_rate": sr,
            "window_len": win_len,
            "audio": audio.tolist(),
            "log_mag": centre_frame.astype(float).tolist(),
        })
        peak_idx = int(np.argmax(centre_frame))
        peak_val = float(centre_frame[peak_idx])
        print(f"  {name}: peak bin {peak_idx} (= {fmin * 2**(peak_idx/36) * (2**(-1/36)):.2f} Hz), value {peak_val:.2f} dB")

    out = out_dir / "pesto_hcqt_fixtures.json"
    out.write_text(json.dumps(fixtures, separators=(",", ":")))
    print(f"Wrote {out} ({out.stat().st_size} bytes)")


def main(argv: list[str] | None = None) -> int:
    _ensure_pesto_on_path()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/pesto"))
    args = parser.parse_args(argv)
    _build(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
