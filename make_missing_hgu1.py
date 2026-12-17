"""
make_missing_hgu1.py — v1.3.0  (clean rewrite, auto‑fit + aug, robust cli)
==========================================================================
Utility for
  1. **Scanning HGU1 dataset(s)** and listing which of the 11 ,172 Hangul
     syllables (U+AC00–U+D7A3) are **missing**
  2. **Synthesising** those missing glyphs using TrueType / OTF fonts with
     lightweight augmentations, exporting **HGU1** files compatible with the
     SERI dataset and training scripts.

Usage examples
--------------
# 1) Scan two dataset directories and write CSV / JSON summary
python make_missing_hgu1.py scan SERI_Train SERI_Test \
       --save_csv missing.csv --save_json missing.json

# 2) Generate 800 synthetic samples of '녕' and '넵'
python make_missing_hgu1.py gen --chars 녕넵 \
       --fonts /usr/share/fonts/truetype/nanum/NanumGothic.ttf \
               /usr/share/fonts/truetype/nanum/NanumBrush.ttf \
       --num 800 --img_size 64 --out_dir SYN_NYEONG

--------------------------------------------------------------
The generated directory layout will be:
  SYN_NYEONG/
    ├─ train/   *.hgu1          (90 %)
    └─ test/    *.hgu1          (10 %, synthetic diagnostics only; never real evaluation)
"""
from __future__ import annotations

import argparse, io, random, struct, sys
from collections import Counter
from pathlib import Path
from typing import Iterable, List

from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps, ImageEnhance
import numpy as np

# Hangul syllable block ----------------------------------------------------
HANGUL_BASE = 0xAC00
HANGUL_LAST = 0xD7A3
TOTAL_SYL   = HANGUL_LAST - HANGUL_BASE + 1  # 11 172

# -------------------------------------------------------------------------
# Helper: enumerate paths (files or directories recursively)
# -------------------------------------------------------------------------

def gather_hgu1_paths(paths: Iterable[str]) -> List[Path]:
    collected: List[Path] = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            sys.stderr.write(f"⚠️  Path not found: {p}\n")
            continue
        if path.is_dir():
            collected.extend(path.rglob("*.hgu1"))
        elif path.suffix.lower() == ".hgu1":
            collected.append(path)
    return collected

# -------------------------------------------------------------------------
# Scan dataset
# -------------------------------------------------------------------------

def scan_dataset(hgu1_files: Iterable[Path]) -> Counter:
    ctr: Counter = Counter()
    for fp in hgu1_files:
        try:
            with fp.open("rb") as f:
                if f.read(8) != b"HGU1    ":
                    continue
                while True:
                    header = f.read(6)
                    if len(header) < 6:
                        break
                    code_bytes = header[:2]
                    w, h = header[2], header[3]
                    f.seek(w * h, io.SEEK_CUR)
                    ctr[code_bytes] += 1
        except Exception as e:
            sys.stderr.write(f"⚠️  Failed to read {fp}: {e}\n")
    return ctr


def list_missing(counter: Counter) -> List[str]:
    missing: List[str] = []
    for cp in range(HANGUL_BASE, HANGUL_LAST + 1):
        ch = chr(cp)
        try:
            key = ch.encode("euc-kr")
        except UnicodeEncodeError:
            # Some rare syllables not encodable in EUC-KR, skip
            continue
        if len(key)==2 and counter.get(key, 0) == 0:
            missing.append(ch)
    return missing

# -------------------------------------------------------------------------
# Glyph rendering + augmentation
# -------------------------------------------------------------------------

def render_char(font: ImageFont.FreeTypeFont, char: str, img_size: int, margin_ratio: float = 0.10) -> Image.Image:
    """Render a single Hangul char into grayscale PIL.Image of size img_size×img_size.
    Ensures the glyph fits with padding = margin_ratio*img_size.
    Background white (255), glyph black (0) to match SERI dataset.
    """
    # initial large canvas to measure
    big = Image.new("L", (img_size * 4, img_size * 4), 255)
    d = ImageDraw.Draw(big)
    d.text((0, 0), char, font=font, fill=0)
    bbox = ImageOps.invert(big).getbbox()  # (L,T,R,B)
    if bbox is None:
        raise ValueError("Glyph bbox not found")
    glyph_w, glyph_h = bbox[2] - bbox[0], bbox[3] - bbox[1]

    # target size after scaling
    pad = int(img_size * margin_ratio)
    max_dim = img_size - 2 * pad
    scale = min(max_dim / glyph_w, max_dim / glyph_h)

    # render at scaled size
    size = int(font.size * scale)
    font_scaled = ImageFont.truetype(font.path, size)
    img = Image.new("L", (img_size, img_size), 255)
    draw = ImageDraw.Draw(img)
    w, h = draw.textbbox((0, 0), char, font=font_scaled)[2:]
    x = (img_size - w) // 2
    y = (img_size - h) // 2
    draw.text((x, y), char, font=font_scaled, fill=0)
    return img


def augment(img: Image.Image, max_rotate: float = 10.0, jitter: float = 0.08, blur_p: float = 0.3) -> Image.Image:
    """Lightweight hand‑written style augmentation (PIL‑only)."""
    # rotate
    angle = random.uniform(-max_rotate, max_rotate)
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=255)

    # brightness & contrast jitter
    if jitter > 0:
        br = 1 + random.uniform(-jitter, jitter)
        ct = 1 + random.uniform(-jitter, jitter)
        img = ImageEnhance.Brightness(img).enhance(br)
        img = ImageEnhance.Contrast(img).enhance(ct)

    # optional blur
    if random.random() < blur_p:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))
    return img


def synthesize_char(char: str, font_paths: List[str], n_samples: int, img_size: int = 64) -> List[Image.Image]:
    fonts = []
    for p in font_paths:
        try:
            fonts.append(ImageFont.truetype(p, size=img_size * 2))  # large base size
        except Exception:
            sys.stderr.write(f"⚠️  Cannot load font {p}\n")
    if not fonts:
        raise RuntimeError("No usable fonts")

    images: List[Image.Image] = []
    for _ in range(n_samples):
        font = random.choice(fonts)
        img = render_char(font, char, img_size)
        img = augment(img)
        images.append(img)
    return images

# -------------------------------------------------------------------------
# HGU1 write helper
# -------------------------------------------------------------------------

def two_byte_code(char: str) -> bytes:
    try:
        encoded=char.encode("euc-kr")
    except UnicodeEncodeError as error:
        raise ValueError("HGU1 requires one Hangul syllable with a two-byte EUC-KR code") from error
    if len(char)!=1 or not HANGUL_BASE<=ord(char)<=HANGUL_LAST or len(encoded)!=2:
        raise ValueError("HGU1 requires one Hangul syllable with a two-byte EUC-KR code")
    return encoded


def write_hgu1(char: str, images: List[Image.Image], out_path: Path):
    code_bytes=two_byte_code(char)
    for image in images:
        if not 1<=image.width<=255 or not 1<=image.height<=255:
            raise ValueError("HGU1 dimensions must be between 1 and 255")
    if not images:
        return 0
    out_path=Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("xb") as f:
        f.write(b"HGU1    ")
        for image in images:
            image=image.convert("L")
            f.write(code_bytes+bytes([image.width,image.height])+b"\x00\x00")
            f.write(image.tobytes())
    return len(images)

# -------------------------------------------------------------------------
# CLI sub‑commands
# -------------------------------------------------------------------------

def cmd_scan(args):
    files = gather_hgu1_paths(args.paths)
    print(f"Scanning {len(files)} files …")
    counts = scan_dataset(files)
    missing = list_missing(counts)
    print(f"→ Missing {len(missing)} / {TOTAL_SYL} syllables.")

    if args.save_csv:
        Path(args.save_csv).write_text("\n".join(missing), encoding="utf-8")
    if args.save_json:
        import json
        Path(args.save_json).write_text(json.dumps(missing, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_gen(args):
    chars = list(args.chars)
    if not chars:raise ValueError("At least one character is required")
    if args.num<=0:raise ValueError("Sample count must be positive")
    if not 1<=args.img_size<=255:raise ValueError("HGU1 dimensions must be between 1 and 255")
    if not 0<args.train_ratio<=1:raise ValueError("train_ratio must be in (0, 1]")
    for ch in chars:two_byte_code(ch)
    out_dir = Path(args.out_dir)
    if out_dir.exists():raise FileExistsError(f"Output exists: {out_dir}")

    for ch in chars:
        imgs = synthesize_char(ch, args.fonts, args.num, args.img_size)
        random.shuffle(imgs)
        n_train = int(round(args.num * args.train_ratio))
        train_imgs, test_imgs = imgs[:n_train], imgs[n_train:]

        write_hgu1(ch, train_imgs, out_dir / "train" / f"{ord(ch):04X}_{ch}.hgu1")
        write_hgu1(ch, test_imgs,  out_dir / "test"  / f"{ord(ch):04X}_{ch}.hgu1")
        print(f"  ✔ Generated '{ch}' train:{len(train_imgs)} test:{len(test_imgs)}")

# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser("HGU1 missing‑glyph helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="Scan dataset and list missing syllables")
    p_scan.add_argument("paths", nargs="+", help="HGU1 file(s) or directory(s)")
    p_scan.add_argument("--save_csv", default=None, help="Save missing list as CSV")
    p_scan.add_argument("--save_json", default=None, help="Save missing list as JSON")

    p_gen = sub.add_parser("gen", help="Generate synthetic glyphs and export HGU1")
    p_gen.add_argument("--chars", required=True, help="String of Hangul syllables to generate e.g. '녕넵'")
    p_gen.add_argument("--fonts", nargs="+", required=True, help="Path(s) to .ttf/.otf fonts")
    p_gen.add_argument("--num", type=int, default=400, help="Samples per character")
    p_gen.add_argument("--img_size", type=int, default=64, help="Output image size")
    p_gen.add_argument("--train_ratio", type=float, default=0.9, help="Train/test split ratio")
    p_gen.add_argument("--out_dir", default="SYN_OUT", help="Output root directory")

    args = parser.parse_args()
    if args.cmd == "scan":
        cmd_scan(args)
    elif args.cmd == "gen":
        cmd_gen(args)

if __name__ == "__main__":
    main()
