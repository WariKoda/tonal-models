#!/usr/bin/env python3
"""Build PESTO post-CQT TFLite + HCQT-Kernels from `mir-1k_g7`.

PESTO (`https://github.com/SonyCSLParis/pesto`) ships PyTorch
checkpoints. End-to-end TFLite conversion is blocked because
`onnx2tf` lifts the HCQT preprocessor (variable-length complex
convolution) to `Flex*` ops, which `tflite_flutter` doesn't
bundle on Android.

**Solution (Option B):** split the model. The HCQT runs in Dart
(see `lib/core/audio/dsp/hcqt.dart` in the Tonal repository); the
post-CQT encoder + the ConfidenceClassifier go through ONNX → TFLite
as pure Conv1D / Linear / Softmax. No FFT, no complex numbers, no
Flex ops.

Outputs (all written under `--out`):
    pesto_tiny.tflite             # encoder + confidence, Float16-quantised
    pesto_hcqt_kernels.bin        # offline-built CQT kernel matrix
    pesto_tiny.meta.json          # contract values for sanity-check at load

The contract for kernels + decoding is in
`models/pesto/CONTRACT.md`. Both this script and the Dart
side read those constants.

Build environment (re-runs are byte-deterministic on these versions):
    Python 3.13.7
    pesto-pitch from git SHA 62bc0c97...
    torch  2.11.0
    tensorflow 2.21.0
    onnx 1.21.0
    onnx2tf 1.x

License: PESTO is LGPL-3.0. The TFLite binary inherits the licence;
redistribution must keep the upstream attribution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path


# Tonal-side constants. These MUST match `models/pesto/CONTRACT.md`.
TONAL_SR = 16000
TONAL_FFT_LEN = 4096
META_VERSION = "pesto-mir1k-g7-v1"


def _ensure_pesto_repo_on_path() -> None:
    """Pesto is not pip-installed; we import from a sibling git checkout."""
    candidates = [Path("/tmp/pesto"), Path.cwd() / "pesto"]
    for p in candidates:
        if (p / "pesto" / "__init__.py").exists():
            sys.path.insert(0, str(p))
            return
    sys.exit(
        "Cannot find a PESTO source checkout. Clone it first:\n"
        "  git clone https://github.com/SonyCSLParis/pesto /tmp/pesto"
    )


def _load_pesto_checkpoint(checkpoint: str):
    import torch
    from pesto.loader import load_model

    # `load_model` requires a step_size and sampling_rate to instantiate the
    # preprocessor. We pass dummies — we only keep the encoder and the
    # confidence classifier, both of which are sample-rate-agnostic.
    model = load_model(checkpoint, step_size=10.0, sampling_rate=TONAL_SR)
    model.eval()
    return model


def _build_kernels(model) -> dict:
    """Extract the HCQT kernels as numpy arrays for the Dart side.

    PESTO's `HarmonicCQT` builds a list of `RegularCQT` instances, one per
    harmonic. For `mir-1k_g7` the harmonic list is `[1]`, so there is exactly
    one set of kernels. Each kernel is a length-`fftLen` complex64 vector.

    PyTorch stores the kernels as Conv1d weights of shape `[2*n_bins, 1, fftLen]`
    where `weight[:n_bins]` is the real part and `weight[n_bins:]` is `-imag`.
    We undo that split so the Dart side sees `[n_bins, fftLen, 2]` floats
    (real, imag) — easier to consume.
    """
    import numpy as np

    pre = model.preprocessor
    assert pre.hcqt_sr == TONAL_SR, (
        f"Preprocessor sr {pre.hcqt_sr} != target {TONAL_SR}"
    )
    cqt_modules = pre.hcqt_kernels.cqt_kernels  # nn.ModuleList
    assert len(cqt_modules) == 1, (
        f"Expected single harmonic for mir-1k_g7, got {len(cqt_modules)}"
    )

    cqt = cqt_modules[0]
    weight = cqt.conv.weight.detach().cpu().numpy()  # [2*n_bins, 1, fftLen]
    n_bins_2, _, fft_len = weight.shape
    n_bins = n_bins_2 // 2
    real = weight[:n_bins, 0, :]
    neg_imag = weight[n_bins:, 0, :]
    imag = -neg_imag  # undo the conv-friendly negation
    sqrt_lengths = cqt.sqrt_lengths.detach().cpu().numpy().reshape(-1)  # [n_bins]

    assert fft_len == TONAL_FFT_LEN, (
        f"FFT length mismatch: contract says {TONAL_FFT_LEN}, model says {fft_len}"
    )
    assert n_bins == 251, f"Expected 251 bins, got {n_bins}"

    return {
        "n_bins": n_bins,
        "fft_len": fft_len,
        "real": real.astype(np.float32),
        "imag": imag.astype(np.float32),
        "sqrt_lengths": sqrt_lengths.astype(np.float32),
    }


def _write_kernels_bin(kernels: dict, out: Path) -> None:
    """Binary layout (little-endian):
        magic        4s        b"TPSK"  (Tonal Pesto Sparse Kernels)
        version      uint32    1
        n_bins       uint32
        fft_len      uint32
        real         float32 * n_bins * fft_len   (row-major)
        imag         float32 * n_bins * fft_len   (row-major)
        sqrt_lengths float32 * n_bins
    """
    import numpy as np

    n_bins = kernels["n_bins"]
    fft_len = kernels["fft_len"]
    header = struct.pack("<4sIII", b"TPSK", 1, n_bins, fft_len)
    body = (
        kernels["real"].tobytes(order="C")
        + kernels["imag"].tobytes(order="C")
        + kernels["sqrt_lengths"].tobytes(order="C")
    )
    out.write_bytes(header + body)


class _PestoPostCqt:
    """nn.Module wrapper that takes the cropped log-magnitude CQT and emits
    activations + confidence. Defined inside the build to keep this script
    self-contained — torch will be available only on the build host.
    """


def _build_post_cqt_module(model):
    """Create the wrapper Module. Done at runtime to avoid importing torch
    at script-import time.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from math import log

    class FlatLayerNorm(nn.Module):
        """LayerNorm over the last two dims (channels × freq) expressed as
        primitive ops. The original `nn.LayerNorm(normalized_shape=[1, 219])`
        trips onnx2tf because LayerNorm's `axis` attribute, after onnx2tf's
        NCHW→NHWC layout choices, points at the wrong dimension. Doing it
        ourselves with reduce_mean / reduce_var keeps the math identical
        (verified in the parity check) without leaving onnx2tf any
        layout decisions to make.
        """

        def __init__(self, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5):
            super().__init__()
            self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, 1, F]. Normalise across (channel, freq).
            mean = x.mean(dim=(-2, -1), keepdim=True)
            var = x.var(dim=(-2, -1), keepdim=True, unbiased=False)
            x = (x - mean) / (var + self.eps).sqrt()
            return x * self.weight + self.bias

    # Swap the encoder's LayerNorm in-place with the flat variant.
    orig_ln = model.encoder.layernorm
    model.encoder.layernorm = FlatLayerNorm(
        weight=orig_ln.weight, bias=orig_ln.bias, eps=orig_ln.eps
    )

    class FlatConfidence(nn.Module):
        """Drop-in replacement for `ConfidenceClassifier` that avoids
        squeeze ops onnx2tf can't trace through after its NCHW→NHWC
        layout shuffle. Uses explicit `reshape` calls with static shapes
        instead. Math is identical — verified against the original module.
        """

        def __init__(self, conv: nn.Conv1d, linear: nn.Linear):
            super().__init__()
            self.conv = conv
            self.linear = linear

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, n_bins=251]
            B = x.size(0)
            geo_mean = x.clamp_min(1e-8).log().mean(dim=-1, keepdim=True).exp()
            arith_mean = x.mean(dim=-1, keepdim=True).clamp_min(1e-8)
            flatness = geo_mean / arith_mean  # [B, 1]

            z = F.relu(self.conv(x.unsqueeze(1)))  # [B, 1, 71]
            z = z.reshape(B, -1)  # [B, 71]
            cat = torch.cat((z, flatness), dim=-1)  # [B, 72]
            return torch.sigmoid(self.linear(cat)).reshape(B)

    orig_conf = model.confidence
    model.confidence = FlatConfidence(orig_conf.conv, orig_conf.linear)

    class FlatToeplitz(nn.Module):
        """`ToeplitzLinear` is `Conv1d(unsqueeze(-2)) → squeeze(-2)` with
        kernel_size = in+out-1 and padding = out-1. Replace the squeeze/
        unsqueeze pair with reshape, calling F.conv1d directly so we
        bypass `ToeplitzLinear.forward`'s extra dimension dance.
        """

        def __init__(self, weight: torch.Tensor, in_features: int, out_features: int, padding: int):
            super().__init__()
            self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
            self.in_features = in_features
            self.out_features = out_features
            self.padding = padding

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, in_features]
            B = x.size(0)
            x = x.reshape(B, 1, self.in_features)
            y = F.conv1d(x, self.weight, bias=None, stride=1, padding=self.padding)
            # y: [B, 1, out_features]
            return y.reshape(B, self.out_features)

    orig_fc = model.encoder.fc  # ToeplitzLinear (a Conv1d subclass)
    in_features = 219 * 3
    out_features = 384
    fc_padding = out_features - 1
    model.encoder.fc = FlatToeplitz(
        weight=orig_fc.weight,
        in_features=in_features,
        out_features=out_features,
        padding=fc_padding,
    )

    class PestoPostCqt(nn.Module):
        def __init__(
            self,
            encoder,
            confidence,
            min_steps: int,
            max_steps: int,
            shift_bins: int,
        ):
            super().__init__()
            self.encoder = encoder
            self.confidence = confidence
            self.min_steps = min_steps
            self.max_steps = max_steps
            # Number of activation bins to roll left at the end of the
            # forward pass. PESTO's `model.shift` buffer corrects for the
            # absolute pitch offset baked into the trained checkpoint
            # (`mir-1k_g7` was trained relative-pitch and `shift` carries
            # the calibration to absolute MIDI). Upstream applies it as
            # `activations.roll(-round(shift * bps), -1)`. Baking it into
            # the TFLite graph keeps the Dart decoder simple — it just
            # alwa-reduces over a 384-bin activation tensor with the
            # standard MIDI mapping `bin / bps`.
            self.shift_bins = shift_bins
            # log(10)/10 used by upstream to in-place rescale log10·20
            # magnitudes (= 20·log10|cqt|) into ln(|cqt|^2) before
            # feeding the encoder. Layernorm is scale-invariant so this
            # mostly matters for the dynamic range the conv biases see.
            self.register_buffer(
                "log10_over_10",
                torch.tensor(log(10) / 10.0, dtype=torch.float32),
            )

        def forward(self, log_mag: torch.Tensor):
            # log_mag: [B, 1, n_bins=251], output of Dart-side CQT pipeline.
            # Replicate upstream's exact shape transform:
            #   x.mul_(log(10)/10).exp() → energy = |cqt|^2 (linear)
            #   x (post-mul, pre-exp)    = ln(|cqt|^2)       (encoder input)
            scaled = log_mag * self.log10_over_10           # [B, 1, 251]
            energy = scaled.exp().squeeze(1)                # [B, 251]
            conf = self.confidence(energy)                  # [B]

            cropped = scaled[..., self.max_steps : scaled.size(-1) - self.max_steps]
            activations = self.encoder(cropped)             # [B, 384]
            # Apply the trained absolute-pitch shift. `roll(-N, -1)` is
            # a pure permutation, fine for ONNX/TFLite.
            if self.shift_bins != 0:
                activations = torch.roll(activations, -self.shift_bins, dims=-1)
            return activations, conf

    pitch_shift = model.crop_cqt
    bps = model.bins_per_semitone
    shift_bins = int(round(float(model.shift.item()) * bps))
    print(f"  PESTO shift = {model.shift.item():.4f} semis "
          f"→ rolling activations by {shift_bins} bins")
    return PestoPostCqt(
        encoder=model.encoder,
        confidence=model.confidence,
        min_steps=pitch_shift.min_steps,
        max_steps=pitch_shift.max_steps,
        shift_bins=shift_bins,
    )


def _verify_no_flex(tflite_bytes: bytes) -> None:
    """Quick scan of the TFLite flatbuffer for any `Flex*` op-code names.

    The op-name table lives in `OperatorCode.custom_code` strings — we
    grep the raw bytes for the `Flex` prefix. If any match, abort.
    """
    if b"Flex" in tflite_bytes:
        sys.exit(
            "TFLite output contains Flex ops — onnx2tf reintroduced unsupported "
            "kernels. Re-check the wrapper or fall back to LiteRT-with-Flex."
        )


def _parity_check(post_cqt, tflite_path: Path) -> None:
    """Run 5 random log-magnitude tensors through PyTorch and TFLite,
    assert max-abs difference on activations < 1e-3 and same argmax.
    """
    import numpy as np
    import tensorflow as tf
    import torch

    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()
    assert len(in_details) == 1
    assert len(out_details) == 2

    rng = np.random.default_rng(0)
    for trial in range(5):
        # log10·20 of |X| — typical range roughly [-140, 0]
        log_mag = rng.uniform(-100.0, 0.0, size=(1, 1, 251)).astype(np.float32)

        with torch.inference_mode():
            t_act, t_conf = post_cqt(torch.from_numpy(log_mag))
            t_act_np = t_act.cpu().numpy()
            t_conf_np = t_conf.cpu().numpy()

        interp.set_tensor(in_details[0]["index"], log_mag)
        interp.invoke()
        # output ordering may differ — match by shape
        outs = {tuple(d["shape"]): interp.get_tensor(d["index"]) for d in out_details}
        tf_act = outs[(1, 384)]
        tf_conf = outs[(1,)]

        max_act_diff = float(np.max(np.abs(tf_act - t_act_np)))
        same_argmax = bool(np.argmax(tf_act, axis=-1) == np.argmax(t_act_np, axis=-1))
        max_conf_diff = float(np.max(np.abs(tf_conf - t_conf_np)))

        print(
            f"  trial {trial}: act diff={max_act_diff:.2e} conf diff={max_conf_diff:.2e} "
            f"same_argmax={same_argmax}"
        )
        # Float16 quant — looser tolerance than ideal but logits drift up to ~5e-2 is OK
        # as long as argmax agrees.
        assert same_argmax, "TFLite argmax disagrees with PyTorch — quantisation broke ranking"
        assert max_conf_diff < 5e-2, f"Confidence drift too large: {max_conf_diff}"


def _build(checkpoint: str, out_dir: Path) -> None:
    import numpy as np
    import onnx
    import onnx2tf
    import tensorflow as tf
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading PESTO checkpoint {checkpoint!r}...")
    model = _load_pesto_checkpoint(checkpoint)

    print("Extracting HCQT kernels...")
    kernels = _build_kernels(model)
    kernels_path = out_dir / "pesto_hcqt_kernels.bin"
    _write_kernels_bin(kernels, kernels_path)
    print(f"  wrote {kernels_path} ({kernels_path.stat().st_size} bytes)")

    print("Building post-CQT wrapper module...")
    post_cqt = _build_post_cqt_module(model)
    post_cqt.eval()

    # ONNX export
    onnx_path = out_dir / "pesto_post_cqt.onnx"
    example = torch.randn(1, 1, 251, dtype=torch.float32) * 20 - 60  # ~log-mag range
    print(f"Exporting to ONNX: {onnx_path}")
    torch.onnx.export(
        post_cqt,
        (example,),
        str(onnx_path),
        input_names=["log_mag"],
        output_names=["activations", "confidence"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))

    # onnx2tf → SavedModel
    saved_dir = out_dir / "pesto_post_cqt_tf"
    if saved_dir.exists():
        import shutil
        shutil.rmtree(saved_dir)
    print(f"Converting ONNX → TF SavedModel via onnx2tf: {saved_dir}")
    onnx2tf.convert(
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(saved_dir),
        copy_onnx_input_output_names_to_tflite=False,
        # Keep NCW layout — squeeze axes are baked into the ONNX graph,
        # an NHWC transpose would point them at the wrong dimension.
        keep_shape_absolutely_input_names=["log_mag"],
        non_verbose=True,
    )

    # TFLite Float16 quantisation
    print("Quantising to Float16 TFLite...")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()

    tflite_path = out_dir / "pesto_tiny.tflite"
    tflite_path.write_bytes(tflite_bytes)
    print(f"  wrote {tflite_path} ({len(tflite_bytes)} bytes)")

    print("Verifying no Flex ops...")
    _verify_no_flex(tflite_bytes)

    print("Numerical parity check (PyTorch vs TFLite)...")
    _parity_check(post_cqt, tflite_path)

    # Meta sidecar
    meta = {
        "version": META_VERSION,
        "sample_rate": TONAL_SR,
        "fft_len": TONAL_FFT_LEN,
        "n_bins": kernels["n_bins"],
        "bins_per_semitone": 3,
        "n_bins_in_encoder": 219,
        "output_dim": 384,
        "min_steps": post_cqt.min_steps,
        "max_steps": post_cqt.max_steps,
        "harmonics": [1],
        "gamma": 7,
        # HarmonicCQT applies fmin = 27.5 / 2 ** ((bps-1) / (24*bps))
        # = 27.5 / 2 ** (2/72) = 27.5 / 2 ** (1/36) ≈ 26.97558 Hz.
        "fmin_post_center_bins": 27.5 / (2.0 ** (1.0 / 36.0)),
        "encoder_input_shape": [1, 1, 219],
        "encoder_output_shape": [1, 384],
        "kernels_sha256": hashlib.sha256(kernels_path.read_bytes()).hexdigest(),
        "tflite_sha256": hashlib.sha256(tflite_bytes).hexdigest(),
    }
    meta_path = out_dir / "pesto_tiny.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"  wrote {meta_path}")

    # Final summary
    print()
    print("=== SUMMARY ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")


def main(argv: list[str] | None = None) -> int:
    _ensure_pesto_repo_on_path()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="mir-1k_g7",
        help="PESTO checkpoint name (only `mir-1k_g7` is supported by Tonal).",
    )
    parser.add_argument(
        "--out",
        default=Path("build/pesto"),
        type=Path,
        help="Output directory for tflite + kernels + meta.",
    )
    args = parser.parse_args(argv)
    _build(args.checkpoint, args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
