# PESTO `mir-1k_g7` — Konvertierungs-Kontrakt

Quelle: `SonyCSLParis/pesto` git SHA `62bc0c97...`, Checkpoint
`pesto/weights/mir-1k_g7.ckpt`. Lizenz: LGPL-3.0.

Diese Datei ist **die einzige Wahrheitsquelle** für Konstanten, die sowohl
der Python-Build (`tools/build_pesto_tflite.py`) als auch die Dart-Engine
(`lib/core/audio/pitch/pesto_tflite_engine.dart` und
`lib/core/audio/dsp/hcqt.dart`) lesen. Bei jeder Änderung beide Seiten neu
verifizieren mit der Phase-4.1-Sine-Parität.

## Architektur-Splittung

```
Audio (Float32, 16 kHz) ─► [Dart] (V)CQT  ──► log10·20 ──► crop ──► [TFLite] Encoder
                                              (skalar)              (CNN)
                                                                    │
                                                          ┌─────────┴─────────┐
                                                          ▼                   ▼
                                                    Activations         (Confidence-CNN
                                                       (384 bins)        läuft separat
                                                          │              auf Pre-log Energy)
                                                          ▼
                                                  [Dart] alwa-Reduktion
                                                          ▼
                                                       MIDI semitones ─► Hz
```

Der TFLite-Anteil ist **nur der `encoder` (`Resnet1d`)** plus die
`ConfidenceClassifier`-CNN — beide rein in Conv1D + Linear,
keine FFT, kein komplex-wertiges Argument. Garantiert Flex-frei.

## HCQT (Harmonic-CQT, hier effektiv 1-Kanal-VQT)

Aus `mir-1k_g7.ckpt['hcqt_params']`:

| Parameter | Wert |
|---|---|
| `harmonics` | `[1]` (nur Fundamentale, kein Multi-Harmonic-Stack!) |
| `fmin` | `27.5` Hz, vor `center_bins`-Shift |
| `bins_per_semitone` | `3` (= 36 bins/Oktave) |
| `n_bins` | `251` (= ~84 Oktaven, deckt MIDI-Range vollständig ab) |
| `center_bins` | `True` → effektiv `fmin = 27.5 / 2^(1/36) ≈ 26.97558 Hz` (in `HarmonicCQT.__init__`: `fmin / 2 ** ((bps-1) / (24*bps))`) |
| `gamma` | `7` (VQT, **nicht** reine CQT!) |
| `center` | `True` (Reflect-Padding um Window) |
| `output_format` | `"Complex"` (intern) |
| `norm` (in `create_cqt_kernels`) | `1` (librosa-Norm) |

**Window-Funktion:** `"hann"` (`scipy.signal.get_window`, fftbins=True).

**Q-Faktor:** `Q = filter_scale / (2^(1/bins_per_octave) - 1)` mit
`filter_scale=1`, `bins_per_octave=36` → `Q ≈ 51.4789`.

**Kernel-Längen:** `lengths[k] = ceil(Q * sr / (freqs[k] + gamma/alpha))`
mit `alpha = 2^(1/36) - 1 ≈ 0.019441`, also `gamma/alpha ≈ 360.16`.

**FFT-Länge:** `fftLen = 2^ceil(log2(max(lengths)))`.

**Bei `sr = 16000`:** längste Kernel-Länge ist beim niedrigsten Bin
(freqs[0] ≈ 26.98 Hz):
`ceil(51.48 * 16000 / (26.98 + 360.16)) ≈ 2128` → `fftLen = 4096`.
hop_length = `int(10ms × 16000 / 1000 + 0.5) = 160` samples.

**Sample-Rate-Wahl:** Tonal verwendet **`sr = 16000`** für PESTO (analog
zu CREPE/SPICE). `_reset_hcqt_kernels` baut Kernel beim ersten Aufruf;
für Tonal wird der Kernel offline einmalig gebaut und versendet.

**Kernel-Erzeugung (Pseudocode entspricht
`create_cqt_kernels` in `pesto/utils/hcqt.py`):**

```python
freqs[k] = fmin * 2.0 ** (k / 36)               # k = 0..250
lengths[k] = ceil(Q * sr / (freqs[k] + gamma/alpha))
fftLen = 4096
kernels = zeros((251, 4096), complex64)
for k in 0..251:
    l = lengths[k]
    start = ceil(fftLen/2 - l/2) - (1 if l%2==1 else 0)
    win = hann(l, fftbins=True)
    sig = win * exp(arange(-l//2, l//2) * 1j * 2*pi*freqs[k]/sr) / l
    kernels[k, start:start+l] = sig / np.linalg.norm(sig, ord=1)  # L1-Norm
```

**Conv-Init in PESTO:** `Conv1d.weight = cat([real(kernels), -imag(kernels)])` — das gibt
`[2*n_bins, 1, fftLen] = [502, 1, 4096]`. Die ersten 251 Output-Kanäle
sind Re-Teil, die zweiten 251 sind `-Im`-Teil. (Negation, weil reelles
Faltungsmodell „kernel ⋆ signal" entspricht `conj(complex_kernel) ⊙ signal`
im Frequenzbereich — Sign-Konvention!)

**Magnitude:** `mag[k] = sqrt(re[k]^2 + im[k]^2)`.

**Librosa-Normalisierung:** `mag *= sqrt(lengths[k])` (siehe `BaseCQT.forward`,
Zeile 221, `normalization_type="librosa"` ist Default in `Preprocessor.forward`
(implizit, da `BaseCQT.forward` Default `"librosa"` hat)).

**Log-Magnitude (`pesto/data.py:ToLogMagnitude`):**
```
mag.clamp(min=eps).log10().mul(20)    # eps = float32 finfo.eps ≈ 1.19e-7
```

## Crop-CQT (Pitch-Shift-Toleranz)

Aus `hparams['pitch_shift']`: `min_steps = -16`, `max_steps = 16`
(in HCQT-Bins, **nicht** Semitonen — bei `bps=3` sind das ±16 / 3 ≈ ±5.33 Semitonen
Toleranz).

`CropCQT.forward(x) = x[..., max_steps : min_steps]` =
`x[..., 16 : -16]`. Bei `n_bins = 251` ergibt das `251 - 32 = 219` Bins,
exakt `encoder.n_bins_in = 219`. ✓

## Encoder (`Resnet1d`)

Aus `hparams['encoder']`:

| Parameter | Wert |
|---|---|
| `n_chan_input` | `1` (1 Harmonie ⇒ 1 Input-Kanal) |
| `n_chan_layers` | `[40, 30, 30, 10, 3]` |
| `n_prefilt_layers` | `3` |
| `prefilt_kernel_size` | `39` |
| `residual` | `True` |
| `n_bins_in` | `219` |
| `output_dim` | `384` (= 128 MIDI semitones × 3 bps) |
| `activation_fn` | `"leaky"`, slope 0.3 |
| `p_dropout` | `0.2` (irrelevant in eval-mode) |
| `final_norm` | `"softmax"` über `output_dim`-Achse |

**Input-Shape:** `[batch, 1, 219]` Float32 (log-magnitude, gecroppt).
**Output-Shape:** `[batch, 384]` Float32, summiert auf 1.

## ConfidenceClassifier

Hardcoded in `pesto/model.py:168-192`. Input ist **pre-log Energy**
(`mag^2`, also `exp(log_mag * ln(10)/10)` rückgewandelt, **nicht** gecroppt):
- `Conv1d(1, 1, kernel_size=39, stride=3)` → ReLU →
- Concat mit Spectral-Flatness → `Linear(72, 1)` → Sigmoid.

Input-Shape: `[batch, 1, 251]` (pre-crop, full HCQT). Output: `[batch]`
in `[0, 1]`.

**Performance-Hinweis:** Confidence kann optional in einem zweiten
TFLite-Modell laufen, oder zusammen mit dem Encoder in einem gemeinsamen
Wrapper. Tonal-Plan: **separates kleines TFLite** für Confidence, da
Encoder gecroppt-input bekommt und Confidence pre-crop. Reduziert
TFLite-Overhead.

## Reduction (`alwa`)

Aus `pesto/utils/reduce_activations.py`:

```
bps = output_dim / 128 = 3
center_bin = argmax(activations)        # in [0..383]
window = arange(1, 2*bps) - bps         # [-2, -1, 0, 1, 2]
indices = clip(center_bin + window, 0, output_dim - 1)
cropped = activations[indices]                              # [5]
pitches_cropped = (indices) / bps                           # MIDI semitones
pred = sum(cropped * pitches_cropped) / sum(cropped)        # gewichtetes Mittel
```

Output `pred` ist in **fraktionalen MIDI-Semitonen** (nicht Cents,
nicht Hz).

## Shift-Buffer

`PESTO.shift` ist ein `register_buffer` mit Default `0`, der vor der
Reduction angewendet wird:
```
activations.roll(-round(shift * bps).int().item(), -1)
```
Bei `shift=0` (Default) ist das ein No-Op. **Tonal nutzt `shift=0`.**

## MIDI → Hz

```
hz = 440 * 2 ** ((preds - 69) / 12)
```

(`preds` ist die alwa-Reduktion in fraktionalen Semitonen.)

## Hop / Streaming

Default `step_size = 10 ms` (`predict()`). Tonal-Engine ruft pro
Capture-Window genau einmal `analyze()` → ein Frame, kein Streaming.
Damit ist `StreamingCQT` (mit `cached_conv`) **nicht** nötig — wir
nutzen `RegularCQT`-Pfad konzeptuell, mit unserer offline gebauten
Kernel-Matrix.

## Wichtig: Kein Reflect-Padding zur Inferenzzeit

PESTOs `RegularCQT` setzt per Default `pad_mode="reflect"`,
`padding=fft_len/2`. Das ist eine **Batch-Processing-Konvenienz**, um
zentrierte Frames für ein endliches Audio-File zu erzeugen. Bei einem
kontinuierlichen Audio-Stream (Tuner) liefern wir **rohes Audio** ohne
Reflect-Padding — der zentrierte Frame liegt vollständig im Stream.

Mathematisch entspricht ein Frame ohne Reflect-Padding einem **dichten
komplexen Matrix-Vektor-Produkt** zwischen Kernel und Window:

```
re[k] = Σ_t real_kernel[k, t] · window[t]
im[k] = Σ_t imag_kernel[k, t] · window[t]
mag[k] = sqrt(re[k]² + im[k]²) · sqrt_lengths[k]
log_mag[k] = 20 · log10(max(mag[k], eps))
```

Die Test-Fixtures in `WariKoda/tonal-models` werden gegen genau diesen
Pfad generiert (`tools/build_pesto_hcqt_fixtures.py`), nicht gegen den
PyTorch-Conv-Pfad — die beiden unterscheiden sich an den Rändern um
einige dB, was bei niedrigen Frequenzen den Argmax verschieben kann.

## Tonal-spezifische Festlegungen

| Aspekt | Wert |
|---|---|
| Sample-Rate-Eingang | 16 kHz (resamplen von 44.1 kHz wie CREPE) |
| Window-Größe (an `analyze`) | 4096 samples (= fftLen, ein Frame) |
| Padding | linkes/rechtes Window-Half mit Stille (kein Streaming-Cache) |
| Reduction | `alwa` (5-Bin-Mittel) |
| Confidence-Threshold | TBD nach Phase 4.2 (analog SPICE 0.9 als Startwert) |

## Sanity-Check beim Modell-Load

`pesto_tiny.meta.json` wird neben `pesto_tiny.tflite` ausgeliefert und
enthält:
```json
{
  "version": "pesto-mir1k-g7-v1",
  "sample_rate": 16000,
  "fft_len": 4096,
  "n_bins": 251,
  "bins_per_semitone": 3,
  "n_bins_in_encoder": 219,
  "output_dim": 384,
  "min_steps": -16,
  "max_steps": 16,
  "harmonics": [1],
  "gamma": 7,
  "fmin_post_center_bins": 26.97557741089516,
  "encoder_input_shape": [1, 1, 219],
  "encoder_output_shape": [1, 384],
  "confidence_input_shape": [1, 1, 251]
}
```

Engine prüft beim Boot, dass alle Felder mit den Compile-Zeit-Konstanten
übereinstimmen — bei Mismatch hartes Refuse-to-load (kein Silent-Drift
nach Modell-Update).
