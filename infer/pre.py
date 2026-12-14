"""Crop preprocessing of PP-FormulaNet plus-M, written the way PaddleX does it (Pillow + numpy).

Mirrors `Preprocess` / `PaddlexCanvas` / `PaddlexTensor` of src/core/formula_pre.cpp, which is a
port of PaddleX 3.7.2 UniMERNetImgDecode, UniMERNetTestTransform and LatexImageFormat (the
original-model benchmark in the README ran PaddleX 3.8.0):

  1. crop_margin: PIL convert("L"), min-max stretch, ink = stretched value < 200, bounding box
     (cv2.findNonZero + boundingRect in PaddleX; numpy gives the same box).
  2. Image.resize(BILINEAR) to short edge 384, long edge int(384 * long / short).
  3. Image.thumbnail((384, 384)) (BICUBIC, reducing_gap 2.0).
  4. Centred zero padding to 384x384 (ImageOps.expand, offset size // 2).
  5. float32 (x * (1/255) - 0.7931) / 0.1738, then cv2.COLOR_BGR2GRAY applied to RGB data
     (R weight 0.114, G 0.587, B 0.299, in the fused-multiply-add order of OpenCV's SIMD path),
     three equal channels, NCHW.

The C++ of snipocr-formula matches Pillow 13 bit for bit, so this module must run with Pillow 13.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


class CropTooLarge(ValueError):
    """The PaddleX path would build an intermediate above pre_max_mb (the C++ then uses another
    resize, which this reference does not implement)."""


def crop_margin(img: Image.Image) -> Image.Image:
    data = np.array(img.convert("L")).astype(np.uint8)
    max_val, min_val = int(data.max()), int(data.min())
    if max_val == min_val:
        return img
    stretched = (data.astype(np.float64) - min_val) / (max_val - min_val) * 255
    ys, xs = np.nonzero(stretched < 200)
    if len(xs) == 0:
        return img
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    return img.crop((x0, y0, x1 + 1, y1 + 1))


def canvas(img: Image.Image, out_h: int, out_w: int, pre_max_mb: float = 32.0) -> np.ndarray:
    """UniMERNetImgDecode: uint8 RGB canvas [out_h, out_w, 3]."""
    img = crop_margin(img.convert("RGB"))
    w, h = img.size
    target = min(out_h, out_w)
    short, long = (w, h) if w <= h else (h, w)
    new_long = int(target * long / short)
    if float(target) * new_long * 3.0 > pre_max_mb * 1024.0 * 1024.0:
        raise CropTooLarge(f"{w}x{h} ink crop needs a {target}x{new_long} intermediate "
                           f"(> pre_max_mb {pre_max_mb})")
    new_w, new_h = (target, new_long) if w <= h else (new_long, target)
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    img.thumbnail((out_w, out_h))
    dw, dh = out_w - img.width, out_h - img.height
    pw, ph = dw // 2, dh // 2
    img = ImageOps.expand(img, (pw, ph, dw - pw, dh - ph))
    return np.array(img)


_F32 = np.float32


def tensor(cv: np.ndarray) -> np.ndarray:
    """UniMERNetTestTransform on the uint8 canvas: float32 [1, 3, H, W] (three equal channels)."""
    scale = _F32(1.0 / 255.0)
    lut = (np.arange(256, dtype=_F32) * scale - _F32(0.7931)) / _F32(0.1738)
    r, g, b = lut[cv[..., 0]], lut[cv[..., 1]], lut[cv[..., 2]]

    def fma(a, c, addend):  # float32 fused multiply-add: the product is exact in float64
        return (a.astype(np.float64) * np.float64(c) + addend.astype(np.float64)).astype(_F32)

    gray = fma(b, _F32(0.299), fma(r, _F32(0.114), g * _F32(0.587)))
    return np.ascontiguousarray(np.broadcast_to(gray, (1, 3) + gray.shape), dtype=_F32)


def preprocess(img: Image.Image, out_h: int, out_w: int, pre_max_mb: float = 32.0) -> np.ndarray:
    return tensor(canvas(img, out_h, out_w, pre_max_mb))
