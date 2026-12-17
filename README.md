# Korean handwriting recognition and verification

Submit a cropped image of one handwritten Hangul syllable and an `expected_char` as multipart form data. Choose the endpoint based on the feedback you need.

| Endpoint | How it works | Response |
| --- | --- | --- |
| `POST /check` | The original recognizer predicts the initial consonant, vowel and final consonant from the image alone, then compares them with the expected syllable. | `parts`, `correct` |
| `POST /verify` | A separate model takes both the image and the expected syllable as inputs and scores their match. | `expected_char`, `correct`, `score`, `threshold`, `model_version` |
| `GET /metadata` | Lists the verification model's supported syllables, input limits, threshold and evaluation status. | Verifier metadata |

Existing recognition clients can keep calling `/check` unchanged. Clients using the score-based response from the earlier verification branch should switch to `/verify` with the same fields. The two models make independent decisions.

## Setup

The reference environment is Linux x86_64 with Python 3.11 and CPU inference.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python -m pytest -q
```

## Run the API

The server loads each checkpoint independently at startup. Use either model or both. An absent or invalid model returns HTTP 503 only on its own endpoints. Neither model substitutes for the other.

| Environment variable | Default file | Used by |
| --- | --- | --- |
| `RECOGNIZER_CHECKPOINT` | `mobilenet_multitask_best.pt` | `/check` |
| `VERIFIER_CHECKPOINT` | `artifacts/verifier.pt` | `/verify`, `/metadata` |

```bash
# Use the default checkpoint paths
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000

# Or specify a calibrated verifier alongside the original recognizer
VERIFIER_CHECKPOINT=reports/final-v1/verifier.pt \
  .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
```

### Recognition

```bash
curl --fail-with-body -F 'file=@sample.png' -F 'expected_char=가' \
  http://127.0.0.1:8000/check
```

For example, if the recognizer reads `각` instead of `가`, the final consonant differs. An empty `expected_part` means no final consonant was expected.

```json
{
  "parts": [
    {"name": "초성", "expected_part": "ㄱ", "correct": true},
    {"name": "중성", "expected_part": "ㅏ", "correct": true},
    {"name": "종성", "expected_part": "", "correct": false}
  ],
  "correct": false
}
```

The recognizer uses the component labels stored in the original checkpoint. The verifier's supported character list and image limits apply only to verification.

### Conditional verification

```bash
curl --fail-with-body http://127.0.0.1:8000/metadata
curl --fail-with-body -F 'file=@sample.png' -F 'expected_char=가' \
  http://127.0.0.1:8000/verify
```

A shared MobileNetV3-small model combines image features with embeddings of the expected character's three components. The decision is `correct == (score >= threshold)`. The score measures match strength and has no probability calibration. NFC-equivalent forms such as `가` and `가` produce the same input.

Images must be single-frame PNG or JPEG files no larger than 5 MiB, with each dimension at most 2,048 pixels and at most 4,194,304 pixels in total. The HTTP request body is limited to 6 MiB. Transparency is composited onto white, EXIF orientation is applied, and images are converted to 64×64 grayscale. Corrupt images return 400, exceeded limits return 413, unsupported formats return 415, invalid characters or fields and unsupported syllables return 422, and an unavailable verification model returns 503. Errors contain only `error: {code,message,field}`, keeping them distinct from a completed non-match. See the [public API contract](specs/001-verify-hangul-match/contracts/openapi.yaml).

The `/metadata` field `ready` indicates that the model is loaded and usable. Check `quality_status` (`not_evaluated`, `passed`, or `failed`) and `report_id` for quality acceptance. Latency acceptance is recorded in a separate benchmark report. Training alone does not establish that a model has passed quality acceptance.

The evaluated verifier supports 520 syllables. Final evaluation achieved 99.21% positive acceptance, 3.05% near-character false acceptance, and 0.20% ordinary-negative false acceptance. One of the 30 fixed acceptance images was falsely accepted, so **overall quality acceptance failed**. See the [validation report](specs/001-verify-hangul-match/validation-report.md) for conditions and limitations.

## Training

### Original recognition model

With SERI data in `SERI_Train/` and `SERI_Test/`, run the original training script to produce `mobilenet_multitask_best.pt`. It trains three classification heads and a shared embedding with triplet loss.

```bash
# If you need to download SERI and the auxiliary corpora on Ubuntu/Debian
sudo apt install fonts-nanum p7zip-full
bash setup.sh
# Optional synthetic samples for the original training workflow
PATH="$PWD/.venv/bin:$PATH" bash make_missing_hgu1.sh

.venv/bin/python mobilenet_contrastive_choseong_jung_jong.py
.venv/bin/python hgu1_viewer.py ./SERI_Test --out seri_test_export
```

### Verification model

Source data, weights, and detailed reports are stored in the Git-ignored `artifacts/` and `reports/` directories. The [quickstart](specs/001-verify-hangul-match/quickstart.md) covers data acquisition, auditing, training the new model and recognition baseline, and evaluating frozen models.

```bash
.venv/bin/python -m hangul_verifier prepare --help
.venv/bin/python -m hangul_verifier train --help
.venv/bin/python -m hangul_verifier evaluate --help
.venv/bin/python -m hangul_verifier benchmark --help
```

## Data and utilities

HGU1 input supports two-byte EUC-KR labels and 8-bit images. Synthetic samples can be generated with `make_missing_hgu1.py gen --chars 가 --fonts FONT.ttf --num 100 --out_dir SYN_OUT`. Syllables that encode to eight bytes are explicitly rejected. Synthetic characters are imported through manifests with provenance and used only for training, never for real-handwriting evaluation. The formal training run used real handwriting only. The comparison baseline bundle is separate from the original training script’s recognition checkpoint.

The SERI source data comes from [HangulDB](https://github.com/callee2006/HangulDB), pinned to commit `4307c32e89d971ba55cfac434b2a89b8d1e2e9e7`. The source dataset does not specify a license. Check the distribution terms for each dataset and font.

## License

This repository is licensed under the [Apache License 2.0](LICENSE).

### Third-party corpora

- [HangulDB (SERI)](https://github.com/callee2006/HangulDB) by callee2006 — License not specified.
- [APEACH corpus](https://github.com/jason9693/APEACH) by jason9693 — CC BY-SA 4.0.
- [QUESTION PAIR corpus](https://github.com/songys/Question_pair) by songys — MIT License.

The formal handwriting evaluation did not use the APEACH or QUESTION PAIR text corpora.

### Third-party fonts

The [Nanum fonts](https://launchpad.net/ubuntu/jammy/+source/fonts-nanum) are licensed under the Open Font License. They are also available from [naver/nanumfont](https://github.com/naver/nanumfont).
