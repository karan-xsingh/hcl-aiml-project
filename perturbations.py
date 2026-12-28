"""Image corruptions used by the robustness test (PIL + numpy only)."""
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def blur(img, level):
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=level))


def noise(img, level):
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    rng = np.random.default_rng(int(arr.sum()) % (2 ** 32))   # deterministic per image
    arr = arr + rng.normal(0, level, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def brightness(img, level):
    return ImageEnhance.Brightness(img.convert("RGB")).enhance(level)


def contrast(img, level):
    return ImageEnhance.Contrast(img.convert("RGB")).enhance(level)


def rotate(img, level):
    return img.convert("RGB").rotate(level, resample=Image.BILINEAR, fillcolor=(0, 0, 0))


def jpeg(img, level):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=int(level))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# name -> (function, severity levels from mild to severe; the first/clean level is the reference)
PERTURBATIONS = {
    "Gaussian blur (radius)": (blur, [0, 1, 2, 3, 4]),
    "Gaussian noise (sigma)": (noise, [0, 10, 20, 40, 60]),
    "Brightness (factor)": (brightness, [1.0, 0.7, 0.4, 1.5, 2.0]),
    "Contrast (factor)": (contrast, [1.0, 0.7, 0.4, 1.5, 2.0]),
    "Rotation (degrees)": (rotate, [0, 15, 45, 90, 180]),
    "JPEG quality": (jpeg, [95, 60, 30, 15, 5]),
}
