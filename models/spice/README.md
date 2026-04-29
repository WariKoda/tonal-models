# SPICE

[Google's SPICE](https://www.tensorflow.org/hub/tutorials/spice)
self-supervised pitch estimator. The original TFLite build is
distributed via TF-Hub. This directory is a placeholder; the
actual ``spice.tflite`` lives as a GitHub Release asset of this
repository (`spice-v1` and onwards) so Tonal pins the bytes by
hash, independent of the upstream redirect chain.

- **Format:** TFLite, mirror of `lite-model/spice/1`.
- **Bytes:** 8 733 770.
- **SHA-256:** `b88f96ffa5d0691a50774f7843ba2356bbddd5fb33981ef1913c9b06afe25e07`.
- **Licence:** Apache-2.0 (code) + CC-BY-4.0 (model card). See
  `LICENSES/SPICE-*`.

## Mirror procedure

```sh
curl -sL --compressed -o spice.tar.gz \
    'https://www.kaggle.com/api/v1/models/google/spice/tfLite/spice/1/download'
tar -xzf spice.tar.gz   # extracts 1.tflite
mv 1.tflite spice.tflite
sha256sum spice.tflite  # must match the SHA-256 above
```

Upload `spice.tflite` to the next `spice-vN` GitHub Release. Pin
the URL + SHA in
`https://github.com/bdgraue/tonal/blob/main/lib/core/pitch/domain/pitch_model.dart`.
