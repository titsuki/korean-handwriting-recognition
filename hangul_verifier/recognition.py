"""Image-only recognition using the original multi-head training checkpoints."""
import logging
import os
from pathlib import Path

import numpy as np
import torch
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms

from mobilenet_contrastive_choseong_jung_jong import CHO, JUNG, JONG, MobileNetMultiHead

from .hangul import compose, decompose

logger = logging.getLogger(__name__)
router = APIRouter()
_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])


def preprocess_image(image):
    # Preserve the interpolation and grayscale conversion used by the original API.
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))
    return _transform(image.convert("L").resize((64, 64))).unsqueeze(0)


def decompose_hangul_char(char):
    c, v, t = decompose(char)
    return CHO[c], JUNG[v], JONG[t]


def combine_hangul(cho, jung, jong):
    try:
        return compose(CHO.index(cho), JUNG.index(jung), JONG.index(jong or ""))
    except (TypeError, ValueError):
        return None


class Recognizer:
    def __init__(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.labels = tuple(checkpoint[key] for key in ("choseongs", "jungseongs", "jongseongs"))
        for labels, alphabet in zip(self.labels, (CHO, JUNG, JONG)):
            if not labels or len(set(labels)) != len(labels) or not set(labels).issubset(alphabet):
                raise ValueError("Invalid recognition labels")

        state = checkpoint["model_state_dict"]
        self.model = MobileNetMultiHead(
            *map(len, self.labels), emb_dim=state["embedding.weight"].shape[0], weights=None
        )
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def predict_hangul_parts(self, image):
        logits = self.model(preprocess_image(image))
        if not all(torch.isfinite(head).all() for head in logits):
            raise ValueError("Invalid recognition logits")
        return tuple(labels[head.argmax(1).item()] for labels, head in zip(self.labels, logits))


def load_recognizer():
    path = Path(os.environ.get("RECOGNIZER_CHECKPOINT", "mobilenet_multitask_best.pt"))
    return Recognizer(path)


class PartResult(BaseModel):
    name: str
    expected_part: str
    correct: bool


class RecognitionResult(BaseModel):
    parts: list[PartResult]
    correct: bool


@router.post("/check", response_model=RecognitionResult)
def check(request: Request, file: UploadFile = File(...), expected_char: str = Form(...)):
    """Recognize the image first, then compare each component with the expected syllable."""
    recognizer = request.app.state.recognizer
    if recognizer is None:
        raise HTTPException(503, "認識モデルを利用できません。")
    expected = decompose_hangul_char(expected_char)
    try:
        image = Image.open(file.file)
        image.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Invalid image") from error
    try:
        predicted = recognizer.predict_hangul_parts(image)
    except (ValueError, RuntimeError) as error:
        logger.exception("Recognition failed")
        raise HTTPException(503, "認識モデルを利用できません。") from error

    parts = [
        PartResult(name=name, expected_part=target, correct=target == actual)
        for name, target, actual in zip(("초성", "중성", "종성"), expected, predicted)
    ]
    return RecognitionResult(parts=parts, correct=predicted == expected)
