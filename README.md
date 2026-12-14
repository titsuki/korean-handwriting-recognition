# Korean handwriting verification

Given an image of one handwritten Hangul syllable and the expected character, this project returns whether they match. It uses **one shared model** that concatenates MobileNetV3-small image features with embeddings of the expected character's initial consonant, vowel, and final consonant. All supported characters use the same model.

The supported set contains 520 syllables established from the available data. Final evaluation achieved 99.21% positive acceptance, 3.05% near-character false acceptance, and 0.20% ordinary-negative false acceptance. However, one of the 30 fixed acceptance images was falsely accepted, so **overall quality acceptance failed**. See the [validation report](specs/001-verify-hangul-match/validation-report.md) for results, conditions, and limitations, and the [specification](specs/001-verify-hangul-match/spec.md) for the design requirements. Support does not extend to all 11,172 syllables, handwriting aesthetics, or stroke order. Each input image must contain one cropped syllable.

## Setup and usage

The reference environment is Linux x86_64 with Python 3.11 and CPU inference. Use a separate environment from the host's Python 3.14.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python -m pytest -q
```

Source data, weights, and detailed reports are stored in the Git-ignored `artifacts/` and `reports/` directories. The [quickstart](specs/001-verify-hangul-match/quickstart.md) covers data acquisition, auditing, training the new model and recognition baseline, and evaluating frozen models.

```bash
.venv/bin/python -m hangul_verifier prepare --help
.venv/bin/python -m hangul_verifier train --help
.venv/bin/python -m hangul_verifier evaluate --help
.venv/bin/python -m hangul_verifier benchmark --help
```

Existing recognition checkpoints are incompatible with the new model. Start the service with a calibrated bundle. If the bundle is missing, invalid, or uncalibrated, `/check` and `/metadata` return HTTP 503.

```bash
VERIFIER_CHECKPOINT=reports/final-v1/verifier.pt \
  .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
curl --fail-with-body http://127.0.0.1:8000/metadata
curl --fail-with-body -F 'file=@sample.png' -F 'expected_char=가' \
  http://127.0.0.1:8000/check
```

Successful responses contain `expected_char`, `correct`, `score`, `threshold`, and `model_version`, with `correct == (score >= threshold)`. The score represents match strength, not a calibrated probability. NFC-equivalent forms such as `가` and `가` produce the same input.

Images must be single-frame PNG or JPEG files no larger than 5 MiB, with each dimension at most 2,048 pixels and at most 4,194,304 pixels in total. The HTTP request body is limited to 6 MiB. Transparency is composited onto white, EXIF orientation is applied, and images are converted to 64×64 grayscale. Corrupt images return 400, exceeded limits return 413, unsupported formats return 415, invalid characters or fields and unsupported syllables return 422, and an unavailable verification model returns 503. Errors contain only `error: {code,message,field}`, keeping them distinct from a completed non-match. See the [public API contract](specs/001-verify-hangul-match/contracts/openapi.yaml).

## Migrating existing clients

`POST /check` retains the `file` and `expected_char` inputs and the overall `correct` result. **The `parts` field has been removed.** Remove component-level correctness displays and optionally display `score` and `threshold` instead.

The `/metadata` field `ready` indicates that the model is loaded and usable. Check `quality_status` (`not_evaluated`, `passed`, or `failed`) and `report_id` for quality acceptance. Latency acceptance is recorded in a separate benchmark report. Training alone does not establish that a model has passed quality acceptance.

## Data and utilities

HGU1 input supports two-byte EUC-KR labels and 8-bit images. Synthetic samples can be generated with `make_missing_hgu1.py gen --chars 가 --fonts FONT.ttf --num 100 --out_dir SYN_OUT`; syllables that encode to eight bytes are explicitly rejected. Synthetic characters are imported through manifests with provenance and used only for training, never for real-handwriting evaluation. The formal training run used real handwriting only. The legacy recognizer definition is retained for comparison training.

The SERI source data comes from [HangulDB](https://github.com/callee2006/HangulDB), pinned to commit `4307c32e89d971ba55cfac434b2a89b8d1e2e9e7`. The source dataset does not specify a license. Check the distribution terms for each dataset and font.

## License

Repository: Apache License 2.0. Nanum fonts: Open Font License. Existing auxiliary datasets include [APEACH](https://github.com/jason9693/APEACH) (CC BY-SA 4.0) and [QUESTION PAIR](https://github.com/songys/Question_pair) (MIT). These text datasets were not used in the formal handwriting evaluation.
