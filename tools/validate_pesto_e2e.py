#!/usr/bin/env python3
"""End-to-end PESTO validation:

1. Generate synthetic trumpet-like signals (fundamental + 6 harmonics
   with realistic 1/k decay) across the trumpet range.
2. Run upstream `pesto.predict()` → reference Hz + confidence.
3. Run the SPLIT pipeline (Tonal's path, in Python):
   a. Resample to 16 kHz.
   b. Apply HCQT via naive matvec on the offline kernels (= Dart engine).
   c. Feed log-magnitude into pesto_tiny.tflite (= TFLite encoder).
   d. alwa-decode → Hz.
4. Report cent deviation between (a) input ↔ split output, (b) upstream ↔ split.

The split path is what Tonal actually runs on-device, so this answers
"does our build agree with PESTO upstream within ±N cents on
trumpet-band signals?".
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import tensorflow as tf


def _ensure_pesto_on_path() -> None:
    p = Path("/tmp/pesto")
    if (p / "pesto" / "__init__.py").exists():
        sys.path.insert(0, str(p))
        return
    sys.exit("Clone PESTO to /tmp/pesto first.")


def _load_kernels(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    magic, version, n_bins, fft_len = struct.unpack_from("<4sIII", raw, 0)
    assert magic == b"TPSK", magic
    assert version == 1
    body = raw[16:]
    per = n_bins * fft_len * 4
    real = np.frombuffer(body[:per], dtype=np.float32).reshape(n_bins, fft_len)
    imag = np.frombuffer(body[per : 2 * per], dtype=np.float32).reshape(n_bins, fft_len)
    sqrt_lengths = np.frombuffer(body[2 * per : 2 * per + n_bins * 4], dtype=np.float32)
    return real, imag, sqrt_lengths


def _trumpet_signal(f0_hz: float, sr: int, duration_s: float) -> np.ndarray:
    """Synthetic trumpet: 6 harmonics with 1/k amplitude rolloff plus a
    light vibrato (~5 Hz, ±5 cents) so the signal isn't perfectly steady.
    """
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / sr
    # ±5 cents vibrato at 5 Hz
    cents_mod = 5.0 * np.sin(2 * math.pi * 5.0 * t)
    inst_freq = f0_hz * (2.0 ** (cents_mod / 1200.0))
    phase = 2 * math.pi * np.cumsum(inst_freq) / sr
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 7):
        sig += (1.0 / k) * np.sin(k * phase)
    sig *= 0.3 / np.max(np.abs(sig))
    return sig.astype(np.float32)


def _split_pipeline_predict(
    audio: np.ndarray,
    real: np.ndarray,
    imag: np.ndarray,
    sqrt_lengths: np.ndarray,
    interp: tf.lite.Interpreter,
    sr: int,
    fft_len: int,
    bps: int = 3,
    output_dim: int = 384,
) -> list[tuple[float, float]]:
    """Run Tonal's split pipeline frame-by-frame across `audio`.

    Yields (hz, confidence) per analysis frame. Frames are emitted at
    a 256 ms hop (one PESTO window each), matching the engine's
    natural cadence.
    """
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()
    in_idx = in_details[0]["index"]
    # output index lookup by shape
    out_act_idx = next(d["index"] for d in out_details if tuple(d["shape"]) == (1, 384))
    out_conf_idx = next(d["index"] for d in out_details if tuple(d["shape"]) == (1,))

    eps = float(np.finfo(np.float32).eps)
    results = []
    hop = fft_len  # one frame per window — same cadence Tonal uses
    n_frames = (len(audio) - fft_len) // hop + 1
    for f in range(n_frames):
        start = f * hop
        window = audio[start : start + fft_len]
        if len(window) < fft_len:
            break
        re = real @ window
        nim = imag @ window  # imag was stored with the negation undone; matches PyTorch
        mag = np.sqrt(re ** 2 + nim ** 2) * sqrt_lengths
        log_mag = (20.0 * np.log10(np.maximum(mag, eps))).astype(np.float32)
        log_mag = log_mag.reshape(1, 1, -1)

        interp.set_tensor(in_idx, log_mag)
        interp.invoke()
        activations = interp.get_tensor(out_act_idx)[0]
        confidence = float(interp.get_tensor(out_conf_idx)[0])

        # alwa decode
        peak = int(np.argmax(activations))
        lo = max(0, peak - (bps - 1))
        hi = min(output_dim - 1, peak + (bps - 1))
        idx = np.arange(lo, hi + 1)
        weights = activations[idx]
        if weights.sum() <= 0:
            continue
        semis = float((weights * (idx / bps)).sum() / weights.sum())
        hz = 440.0 * 2.0 ** ((semis - 69) / 12.0)
        results.append((hz, confidence))
    return results


def _cents(measured: float, expected: float) -> float:
    return 1200.0 * math.log2(measured / expected)


def _summarise(name: str, hz_values: list[float], expected_hz: float, confs: list[float]) -> None:
    if not hz_values:
        print(f"  {name:>12s}: no confident frames")
        return
    arr = np.array(hz_values)
    cents = [_cents(h, expected_hz) for h in hz_values]
    print(
        f"  {name:>12s}: median={np.median(arr):7.2f} Hz "
        f"(Δ={np.median(cents):+6.2f} ¢), "
        f"σ={np.std(cents):4.2f} ¢, "
        f"conf={np.mean(confs):.2f}, "
        f"frames={len(hz_values)}"
    )


def main() -> int:
    _ensure_pesto_on_path()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build/pesto"))
    parser.add_argument("--duration", type=float, default=2.0)
    args = parser.parse_args()

    sr = 16000
    fft_len = 4096

    real, imag, sqrt_lengths = _load_kernels(args.build / "pesto_hcqt_kernels.bin")
    interp = tf.lite.Interpreter(model_path=str(args.build / "pesto_tiny.tflite"))
    interp.allocate_tensors()

    from pesto.core import predict as upstream_predict

    # Trumpet-realistic pitches: written E3..C6, but we use sounding pitches
    # (Bb-trumpet sounds a major second below written).
    cases = [
        ("E3 (165 Hz)", 165.0),
        ("A3 (220 Hz)", 220.0),
        ("E4 (330 Hz)", 330.0),
        ("A4 (440 Hz)", 440.0),
        ("D5 (587 Hz)", 587.0),
        ("A5 (880 Hz)", 880.0),
        ("C6 (1047 Hz)", 1047.0),
    ]

    print(f"Synthetic trumpet, {args.duration}s @ {sr} Hz, 6 harmonics, ±5¢ vibrato")
    print()
    print("Per pitch: median Hz (Δcents from input), cent stddev, mean confidence, frame count")
    print()

    overall_split = []
    overall_upstream = []

    for label, f0 in cases:
        audio = _trumpet_signal(f0, sr, args.duration)

        # Upstream — full pipeline
        with torch.inference_mode():
            timesteps, preds_semis, conf, _, _ = upstream_predict(
                torch.from_numpy(audio),
                sr=sr,
                step_size=10.0,
                model_name="mir-1k_g7",
                reduction="alwa",
                convert_to_freq=True,
            )
        u_mask = conf > 0.5
        u_hz = preds_semis[u_mask].cpu().numpy().tolist()
        u_conf = conf[u_mask].cpu().numpy().tolist()

        # Split pipeline — what Tonal does
        split = _split_pipeline_predict(audio, real, imag, sqrt_lengths, interp, sr, fft_len)
        split_conf_mask = [(hz, c) for (hz, c) in split if c > 0.5]
        s_hz = [h for h, _ in split_conf_mask]
        s_conf = [c for _, c in split_conf_mask]

        print(f"{label}")
        _summarise("upstream", u_hz, f0, u_conf)
        _summarise("split", s_hz, f0, s_conf)
        if u_hz and s_hz:
            up_med = float(np.median(u_hz))
            sp_med = float(np.median(s_hz))
            cross = _cents(sp_med, up_med)
            print(f"  {'Δ split-up':>12s}: {cross:+6.2f} ¢")
            overall_split.append(_cents(sp_med, f0))
            overall_upstream.append(_cents(up_med, f0))
        print()

    if overall_split and overall_upstream:
        print("=== Aggregates over confident pitches ===")
        print(f"  Upstream median |Δ|: {np.median(np.abs(overall_upstream)):5.2f} ¢")
        print(f"  Split   median |Δ|: {np.median(np.abs(overall_split)):5.2f} ¢")
        cross_diffs = [s - u for s, u in zip(overall_split, overall_upstream)]
        print(f"  Split vs upstream median |Δ|: {np.median(np.abs(cross_diffs)):5.2f} ¢")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
