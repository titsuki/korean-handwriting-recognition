"""Compatibility with the original image-only recognizer and its checkpoint."""
import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import app, combine_hangul, decompose_hangul_char, predict_hangul_parts
from contract_helpers import validate_response
from hangul_verifier.api import create_app
from hangul_verifier.images import IMAGE_LIMITS
from mobilenet_contrastive_choseong_jung_jong import MobileNetMultiHead
from test_api_success import png, runtime


@pytest.fixture
def checkpoint(tmp_path):
    # The order and size of each vocabulary come from training, not Unicode.
    model = MobileNetMultiHead(2, 2, 2, emb_dim=16, weights=None)
    with torch.no_grad():
        for head in (model.cho_head, model.jung_head, model.jong_head):
            head[-1].weight.zero_()
            head[-1].bias.copy_(torch.tensor([0., 1.]))
    path = tmp_path / "mobilenet_multitask_best.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "choseongs": ["ㄴ", "ㄱ"],
        "jungseongs": ["ㅓ", "ㅏ"],
        "jongseongs": ["", "ㄱ"],
        "labels": ["거", "각", "나"],
    }, path)
    return path


def post(client, path, char, image=None):
    return client.post(path, files={"file": ("sample.png", png() if image is None else image)},
                       data={"expected_char": char})


def test_original_entrypoint_with_only_main_checkpoint(checkpoint, monkeypatch):
    monkeypatch.chdir(checkpoint.parent)
    monkeypatch.delenv("RECOGNIZER_CHECKPOINT", raising=False)
    monkeypatch.delenv("VERIFIER_CHECKPOINT", raising=False)
    with TestClient(app) as client:
        predicted = predict_hangul_parts(Image.new("L", (32, 32)))
        assert predicted == decompose_hangul_char("각")
        assert combine_hangul(*predicted) == "각"
        result = post(client, "/check", "각")
        assert result.status_code == 200
        validate_response(result.json(), "RecognitionResult")
        assert result.json() == {
            "correct": True,
            "parts": [
                {"name": "초성", "expected_part": "ㄱ", "correct": True},
                {"name": "중성", "expected_part": "ㅏ", "correct": True},
                {"name": "종성", "expected_part": "ㄱ", "correct": True},
            ],
        }
        assert post(client, "/check", "가").json()["parts"][2] == {
            "name": "종성", "expected_part": "", "correct": False,
        }
        assert post(client, "/check", "가", b"broken").status_code == 400
        assert post(client, "/check", "가나").status_code == 422
        assert post(client, "/verify", "각").status_code == 503
        assert client.get("/metadata").status_code == 503


def test_independent_predictions_and_input_rules(checkpoint, monkeypatch):
    monkeypatch.setenv("RECOGNIZER_CHECKPOINT", str(checkpoint))
    verifier = runtime()
    with TestClient(create_app(runtime=verifier)) as client:
        # The same image and target may legitimately yield different decisions.
        result = post(client, "/check", "가").json()
        assert result["correct"] is False
        assert [part["correct"] for part in result["parts"]] == [True, True, False]
        assert post(client, "/check", "너").json()["parts"] == [
            {"name": "초성", "expected_part": "ㄴ", "correct": False},
            {"name": "중성", "expected_part": "ㅓ", "correct": False},
            {"name": "종성", "expected_part": "", "correct": False},
        ]
        assert not verifier[0].seen
        assert post(client, "/verify", "가").json()["correct"] is True
        assert post(client, "/verify", "각").status_code == 422
        assert post(client, "/check", "각").json()["correct"] is True

        stream = io.BytesIO()
        Image.new("L", (16, 16)).save(stream, format="BMP")
        assert post(client, "/check", "각", stream.getvalue()).status_code == 200
        assert post(client, "/verify", "가", stream.getvalue()).status_code == 415
        padded = stream.getvalue() + bytes(IMAGE_LIMITS["max_request_bytes"])
        assert post(client, "/check", "각", padded).status_code == 200
        assert post(client, "/verify", "가", padded).status_code == 413


def test_credentialed_cors_remains_specific_to_original_endpoint():
    headers = {"Origin": "https://example.org", "Access-Control-Request-Method": "POST"}
    with TestClient(create_app(runtime=runtime())) as client:
        check = client.options("/check", headers=headers)
        verify = client.options("/verify", headers=headers)
        assert check.headers["access-control-allow-credentials"] == "true"
        assert "access-control-allow-credentials" not in verify.headers


def test_bad_recognition_checkpoint_does_not_disable_verification(tmp_path, monkeypatch):
    path = tmp_path / "broken.pt"
    path.write_bytes(b"broken")
    monkeypatch.setenv("RECOGNIZER_CHECKPOINT", str(path))
    with TestClient(create_app(runtime=runtime())) as client:
        assert post(client, "/check", "가").status_code == 503
        assert post(client, "/verify", "가").status_code == 200
        assert client.get("/metadata").status_code == 200
