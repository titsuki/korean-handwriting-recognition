import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import io, os

# ネットワーク定義と分解用ラベルリスト（必要ならclass定義をコピペ）
class MobileNetMultiHead(torch.nn.Module):
    def __init__(self, num_cho, num_jung, num_jong, emb_dim=128):
        super().__init__()
        from torchvision import models
        base = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        base.features[0][0] = torch.nn.Conv2d(1, 16, 3, 2, 1, bias=False)
        self.features = base.features
        self.avgpool = base.avgpool
        in_feats = base.classifier[0].in_features
        self.embedding = torch.nn.Linear(in_feats, emb_dim, bias=False)
        self.cho_head = torch.nn.Sequential(
            torch.nn.Hardswish(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(emb_dim, num_cho)
        )
        self.jung_head = torch.nn.Sequential(
            torch.nn.Hardswish(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(emb_dim, num_jung)
        )
        self.jong_head = torch.nn.Sequential(
            torch.nn.Hardswish(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(emb_dim, num_jong)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        emb = self.embedding(x)
        cho_logits = self.cho_head(emb)
        jung_logits = self.jung_head(emb)
        jong_logits = self.jong_head(emb)
        return cho_logits, jung_logits, jong_logits

# 推論用の前処理
def preprocess_image(img):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img.astype(np.uint8))
    img = img.convert('L').resize((64, 64))
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    return tf(img).unsqueeze(0)  # (1, 1, 64, 64)

app = FastAPI(title="Hangul MobileNet‑Contrastive API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# モデルとラベルロード
ckpt = torch.load('mobilenet_multitask_best.pt', map_location='cpu')
choseongs = ckpt['choseongs']
jungseongs = ckpt['jungseongs']
jongseongs = ckpt['jongseongs']

model = MobileNetMultiHead(len(choseongs), len(jungseongs), len(jongseongs))
model.load_state_dict(ckpt['model_state_dict'], strict=False)
model.eval()

# --- API関数例 ---
def predict_hangul_parts(image):
    x = preprocess_image(image)
    with torch.no_grad():
        cho_logits, jung_logits, jong_logits = model(x)
        cho_idx = cho_logits.argmax(1).item()
        jung_idx = jung_logits.argmax(1).item()
        jong_idx = jong_logits.argmax(1).item()
        cho = choseongs[cho_idx]
        jung = jungseongs[jung_idx]
        jong = jongseongs[jong_idx]
    return cho, jung, jong

def combine_hangul(cho, jung, jong):
    # パーツ→ハングル合成
    CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
    JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
    JONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
    try:
        cho_idx = CHO.index(cho)
        jung_idx = JUNG.index(jung)
        jong_idx = JONG.index(jong) if jong else 0
        code = 0xAC00 + (cho_idx * 21 * 28) + (jung_idx * 28) + jong_idx
        return chr(code)
    except Exception as e:
        return None

def decompose_hangul_char(char):
    # char: 例 "각"
    CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
    JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
    JONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
    code = ord(char)
    if not (0xAC00 <= code <= 0xD7A3):
        raise ValueError(f"入力がハングル1文字ではありません: {char}")
    SIndex = code - 0xAC00
    L = SIndex // (21 * 28)
    V = (SIndex % (21 * 28)) // 28
    T = SIndex % 28
    choseong = CHO[L]
    jungseong = JUNG[V]
    jongseong = JONG[T]
    return choseong, jungseong, jongseong

@app.post("/check")
def predict(file: UploadFile = File(...), expected_char: str = Form(...)):
    # ── 画像読み込み ────────────────────────────────
    try:
        image = Image.open(io.BytesIO(file.file.read()))
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    # ── 推論 ───────────────────────────────────────
    pred_cho, pred_jung, pred_jong = predict_hangul_parts(image)
    expected_cho, expected_jung, expected_jong = decompose_hangul_char(expected_char)
    is_cho_correct = pred_cho == expected_cho
    is_jung_correct = pred_jung == expected_jung
    is_jong_correct = pred_jong == expected_jong
    pred_char = combine_hangul(pred_cho, pred_jung, pred_jong)
    is_correct = expected_char == pred_char
    parts = [
        {"name": "초성", "expected_part": expected_cho, "correct": is_cho_correct},
        {"name": "중성", "expected_part": expected_jung, "correct": is_jung_correct},
        {"name": "종성", "expected_part": expected_jong, "correct": is_jong_correct},
    ]
    return {
        "parts": parts,
        "correct": is_correct,
    }
