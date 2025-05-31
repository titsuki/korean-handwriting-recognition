#!/usr/bin/env python3
"""
hgu1_export.py – batch exporter for HGU1 bitmap‑font directories
===============================================================

* **HGU1 仕様 (2025‑05)**
    - ファイルヘッダ     : 8 B  =  b"HGU1    "
    - イメージヘッダ     : 6 B  =  code(2B, BE)  width(1B)  height(1B)  reserved(2B)
    - イメージデータ     : 8‑bit グレースケール  width×height バイト (row‑major)

本スクリプトはディレクトリ以下の *.hgu1 を再帰探索し、
各グリフを **PNG** に出力 & 対応表 **glyph_map.csv** を生成します。

例:
```bash
pip install pillow
python hgu1_export.py ./fonts --out exported
```

出力:
```
exported/
 ├── glyph_map.csv
 ├── AC8D_겍_00000.png
 ├── ...
```
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Iterator, Tuple

from PIL import Image  # type: ignore

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_DIM = 512          # 幅・高さの上限 (異常値ガード)
INVALID_FS_CHARS = re.compile(r'[\\/:*?"<>|]')  # Win32 禁止文字

# ---------------------------------------------------------------------------
# Low‑level parser
# ---------------------------------------------------------------------------

def parse_hgu1(path: Path) -> Iterator[Tuple[int, int, int, bytes, str]]:
    with path.open("rb") as f:
        if f.read(8) != b"HGU1    ":
            raise ValueError(f"{path} is not a valid HGU1 file")

        while True:
            header = f.read(6)
            if len(header) < 6:
                break  # EOF

            code_bytes = header[0:2]
            width   = header[2]
            height  = header[3]

            # Guard invalid dimensions
            if width == 0 or height == 0 or width > MAX_DIM or height > MAX_DIM:
                f.seek(width * height, 1)
                continue

            byte_len = width * height
            bitmap = f.read(byte_len)
            if len(bitmap) < byte_len:
                break  # truncated file

            try:
                char = code_bytes.decode("euc-kr")
            except UnicodeDecodeError:
                char = "�"

            code_int = int.from_bytes(code_bytes, "little")
            yield code_int, width, height, bitmap, char


def bitmap_to_image(width: int, height: int, bitmap: bytes) -> Image.Image:
    return Image.frombytes("L", (width, height), bitmap)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_char(ch: str) -> str:
    """Filesystem‑safe representation (single char expected)."""
    if len(ch) != 1 or ch == "�":
        return "UNK"
    return INVALID_FS_CHARS.sub("_", ch)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export glyphs from HGU1 files to PNG (grayscale) + CSV mapping"
    )
    ap.add_argument("indir", help="Directory that contains .hgu1 files")
    ap.add_argument("--out", default="export", help="Output directory (default: ./export)")
    args = ap.parse_args()

    in_dir = Path(args.indir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "glyph_map.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["file", "index", "euc-kr(hex)", "unicode", "char", "png"])

        for hgu1_file in in_dir.rglob("*.hgu1"):
            print(f"Processing {hgu1_file}…")
            try:
                for idx, (code_int, w, h, bitmap, char) in enumerate(parse_hgu1(hgu1_file)):
                    png_name = f"{hgu1_file.stem}_{safe_char(char)}_{idx:05d}.png"
                    try:
                        img = bitmap_to_image(w, h, bitmap)
                        img.save(out_dir / png_name)
                    except Exception as exc:
                        print(f"  [skip] PNG save error idx={idx}: {exc}", file=sys.stderr)
                        continue

                    uni_hex = f"{ord(char):04X}" if len(char) == 1 and char != "�" else "FFFD"
                    writer.writerow([
                        hgu1_file.name,
                        idx,
                        f"{code_int:04X}",
                        f"U+{uni_hex}",
                        char if len(char) == 1 else "",
                        png_name,
                    ])
            except Exception as exc:
                print(f"[error] {hgu1_file}: {exc}", file=sys.stderr)

    print(f"Done – PNGs & CSV saved under {out_dir}")


if __name__ == "__main__":
    main()
