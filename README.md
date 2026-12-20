# Korean Handwriting Recognition and Verification

**Did you write 가 or 각?** One final consonant makes the difference. Give the API a cropped image of one handwritten syllable and the character you meant to write.

![With 각 as the target, 가 fails the final consonant check. Adding ㄱ completes 각, and the match score rises above the threshold.](docs/images/hangul-demo.gif)

`/check` shows which part needs work. `/verify` scores how well the whole syllable matches the target. [Try the two demo images](#try-the-demo).

## Model Highlights

- **Multi-task recognition.** MobileNetV3-Small predicts the initial consonant (초성), vowel (중성) and final consonant (종성) from the image alone. Each component has its own classification head and cross-entropy loss.
- **Contrastive learning.** A triplet loss trains the shared embedding to group examples of the same syllable and separate different syllables.
- **Target-aware verification.** A second MobileNetV3-Small model combines image features with the target's three components. One model covers all 520 supported syllables.

## Results

| Model | Evaluation | Results |
| --- | --- | --- |
| Original recognizer | Validation after 30 epochs | **98.0% mean component accuracy** (97.5% initial, 97.8% vowel, 98.7% final) |
| Verifier | Handwritten image and target pairs | 99.21% of matches accepted, 3.05% of near misses and 0.20% of other mismatches falsely accepted |

The verifier **failed one acceptance check**. It accepted an incorrect target for 1 of 30 fixed handwriting samples.

<details>
<summary>How the models were evaluated</summary>

Near misses differ from the correct syllable in one component. The fixed check required each image to pass with its correct target and fail with a similar target. **29 of 30 passed.** Writer independence is unknown. The evaluation did not measure handwriting collected in a live application. Latency is measured separately.

</details>

## Get started

[Try the demo](#try-the-demo) · [Training](#training) · [Core ML export](#core-ml-export) · [OpenAPI reference](specs/001-verify-hangul-match/contracts/openapi.yaml)

<details>
<summary>Install dependencies and run the API</summary>

Run these commands from the repository root. The reference environment uses Python 3.11 on Linux x86_64 with CPU inference.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv/bin/python -m pytest -q
```

Supply a checkpoint for each model you want to run. Weights are excluded from Git. If you need to create them, see [Training](#training).

| Endpoint | Environment variable | Default file |
| --- | --- | --- |
| `POST /check` | `RECOGNIZER_CHECKPOINT` | `mobilenet_multitask_best.pt` |
| `POST /verify` and `GET /metadata` | `VERIFIER_CHECKPOINT` | `artifacts/verifier.pt` |

```bash
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
```

The server loads each model independently at startup. If a checkpoint is missing or invalid, only that model's endpoints return HTTP 503. To use a calibrated verifier from an evaluation run, set `VERIFIER_CHECKPOINT=reports/final-v1/verifier.pt` before starting the server.

</details>

### Try the demo

<details>
<summary>Submit both images and compare the results</summary>

The animation above shows two separate image submissions. Both use `각` as the target. The first image contains [가](docs/images/ga.png). The second adds the final ㄱ to form [각](docs/images/gak.png).

```bash
for image in ga gak; do
  for endpoint in check verify; do
    curl --fail-with-body -F "file=@docs/images/$image.png" -F 'expected_char=각' \
      "http://127.0.0.1:8000/$endpoint"
    echo
  done
done
```

| Image | `/check` for ㄱ, ㅏ, ㄱ | `/verify` score | Decision |
| --- | --- | ---: | --- |
| 가 | Correct, correct, incorrect | 0.001 | No match |
| 각 | Correct, correct, correct | > 0.999 | Match |

These results come from the two API endpoints using original pen drawings. For this demo, the three-head recognition baseline from the seed 42 run was exported to the original recognizer's checkpoint format. The verifier used `reports/final-v1/verifier.pt` with a threshold of approximately 0.198. Scores are rounded for display. Your results depend on the weights you load.

</details>

<details>
<summary>API responses, input limits and error codes</summary>

#### Component feedback

`POST /check` recognizes the handwriting first, then compares the predicted components with `expected_char`. For the first image, the final consonant is missing.

```json
{
  "parts": [
    {"name": "초성", "expected_part": "ㄱ", "correct": true},
    {"name": "중성", "expected_part": "ㅏ", "correct": true},
    {"name": "종성", "expected_part": "ㄱ", "correct": false}
  ],
  "correct": false
}
```

An empty `expected_part` means the target has no final consonant. The recognizer uses the component labels in its checkpoint. It operates independently of the verifier's supported character list and image limits.

#### Whole-syllable verification

`POST /verify` takes the same multipart fields, `file` and `expected_char`. It returns `expected_char`, `correct`, `score`, `threshold` and `model_version`. The model accepts the image when `score >= threshold` using unrounded values. The score measures match strength and has no probability calibration. NFC-equivalent forms such as `가` and `가` produce the same input.

Existing recognition clients can keep using `/check`. Clients using the score-based response from the earlier verification branch should send the same fields to `/verify`.

```bash
curl --fail-with-body http://127.0.0.1:8000/metadata
```

Use `/metadata` to check supported syllables, image limits, the threshold and model version. A `ready` model can serve requests. Its `quality_status` can still be `not_evaluated` or `failed`. The `report_id` identifies the evaluation when one is available.

The verifier accepts single-frame PNG and JPEG files up to 5 MiB, with a 6 MiB request limit. Each dimension is limited to 2,048 pixels and the image to 4,194,304 pixels. The service applies EXIF orientation, composites transparency onto white and converts the image to 64×64 grayscale.

A completed mismatch returns HTTP 200 with `correct: false`. Verification errors contain `error.code`, `error.message` and `error.field`.

| HTTP status | Verification error |
| --- | --- |
| 400 | Corrupt image or unreadable request |
| 413 | Request, file or image dimensions exceed a limit |
| 415 | Unsupported format or multiple frames |
| 422 | Invalid fields, invalid target or unsupported syllable |
| 503 | Verification model unavailable |

</details>

## Training

<details>
<summary>Train the original recognizer</summary>

If you already have HGU1 files in `SERI_Train/` and `SERI_Test/`, skip the download step. On Ubuntu or Debian, the following commands install the fonts and extraction tool and download SERI and the auxiliary corpora. Run `setup.sh` in a fresh checkout because it clears existing files in `misc_corpus/`.

```bash
sudo apt install fonts-nanum p7zip-full
bash setup.sh
```

The original trainer writes `mobilenet_multitask_best.pt`. To inspect samples first, run `.venv/bin/python hgu1_viewer.py ./SERI_Test --out seri_test_export`.

```bash
# Optional synthetic samples for the original recognition workflow
PATH="$PWD/.venv/bin:$PATH" bash make_missing_hgu1.sh

.venv/bin/python mobilenet_contrastive_choseong_jung_jong.py
```

</details>

<details>
<summary>Train and evaluate the verifier</summary>

The verification CLI prepares data, trains a model, evaluates frozen checkpoints and measures HTTP latency. Use a fresh output directory for each run.

```bash
.venv/bin/python -m hangul_verifier prepare --help
.venv/bin/python -m hangul_verifier train --help
.venv/bin/python -m hangul_verifier evaluate --help
.venv/bin/python -m hangul_verifier benchmark --help
```

Use `train --mode verifier` for a conditional verifier. A successful calibration produces `calibrated.pt` in the training output directory. Set `VERIFIER_CHECKPOINT` to that file to serve it. The `train --mode baseline` comparison bundle has a different format from the original recognizer checkpoint. The server does not automatically convert it.

</details>

<details>
<summary>Data and utilities</summary>

HGU1 input supports two-byte EUC-KR labels and 8-bit images. Generate synthetic samples with `.venv/bin/python make_missing_hgu1.py gen --chars 가 --fonts FONT.ttf --num 100 --out_dir SYN_OUT`. The generator rejects syllables that encode to eight bytes. The verifier imports synthetic characters through manifests with provenance and restricts them to training. The formal training run used real handwriting only.

The evaluation used [HangulDB (SERI)](https://github.com/callee2006/HangulDB) at commit `4307c32e89d971ba55cfac434b2a89b8d1e2e9e7`. Check the [dataset and font licenses](#license) before redistribution.

</details>

## Core ML export

To build the main recognizer for ChocoPada on iPad, use the `baseline.pt` bundle from `train --mode baseline`. It contains the weights, Unicode component order and supported syllables. The conditional verifier and the original `mobilenet_multitask_best.pt` checkpoint use different formats.

Install the optional exporter in the environment from [Get started](#get-started). Point `--baseline` to your trained bundle and choose a new output directory.

```bash
uv pip install --python .venv/bin/python -r requirements-coreml.txt
.venv/bin/python -m hangul_verifier export-coreml \
  --baseline artifacts/baseline-seed42/baseline.pt \
  --out artifacts/coreml
```

| Output | Use |
| --- | --- |
| `HangulMobile.mlmodel` | Open the single-file model in Xcode. |
| `HangulMobile.bin` | The same model bytes packaged as data for Swift Playgrounds. |
| `Labels.json` | Component labels, supported syllables and the source model version. |

Update `HangulMobile.bin` and `Labels.json` together in `ChocoPada.swiftpm/Resources/`. Keep the existing `HangulAux.bin`. The app uses that separate model for components absent from the supported syllables.

The input `ink` is a Float32 array of shape `[1, 64, 64]`. The app trims the drawing, resamples ink coverage to 64×64 and supplies `1 - 2 * coverage` (white = +1, ink = −1). Take the argmax of each Float32 output in Unicode order, with `initial` (19), `vowel` (21) and `finalSound` (28, index 0 for no final consonant).

Export works on Linux. Warnings about missing `libcoremlpython` concern the Apple inference runtime. Run `.venv/bin/python -m pytest -q tests/test_coreml_export.py` with the optional dependency installed to compare the serialized layers with PyTorch.

## License

This repository is licensed under the [Apache License 2.0](LICENSE).

### Third-party corpora

- [HangulDB (SERI)](https://github.com/callee2006/HangulDB) by callee2006 — License not specified.
- [APEACH corpus](https://github.com/jason9693/APEACH) by jason9693 — CC BY-SA 4.0.
- [QUESTION PAIR corpus](https://github.com/songys/Question_pair) by songys — MIT License.

The formal handwriting evaluation did not use the APEACH or QUESTION PAIR text corpora.

### Third-party fonts

The [Nanum fonts](https://launchpad.net/ubuntu/jammy/+source/fonts-nanum) are licensed under the Open Font License. They are also available from [naver/nanumfont](https://github.com/naver/nanumfont).
