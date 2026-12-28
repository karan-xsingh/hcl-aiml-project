import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from leakage_check import dhash, hamming_to_all  # noqa: E402
from perturbations import PERTURBATIONS  # noqa: E402


def _img(seed=0, size=64):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))


def test_dhash_identical_images_have_zero_distance():
    h = dhash(_img(1))
    assert hamming_to_all(h, h[None, :])[0] == 0


def test_dhash_different_images_are_far_apart():
    assert hamming_to_all(dhash(_img(1)), dhash(_img(2))[None, :])[0] > 40


@pytest.mark.parametrize("name", list(PERTURBATIONS))
def test_perturbations_keep_size_and_mode(name):
    fn, levels = PERTURBATIONS[name]
    for lvl in levels:
        out = fn(_img(3), lvl)
        assert out.size == (64, 64) and out.mode == "RGB"


def test_model_forward_and_gradcam():
    torch = pytest.importorskip("torch")
    from gradcam import GradCAM
    from model_utils import build_model, defect_index

    model = build_model(2, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    assert model(x).shape == (1, 2)
    cam, probs = GradCAM(model)(x, class_idx=0)
    assert cam.shape == (224, 224) and 0.0 <= cam.min() and cam.max() <= 1.0
    assert abs(float(probs.sum()) - 1.0) < 1e-4
    assert defect_index(["def_front", "ok_front"]) == 0


def test_all_architectures_output_two_classes():
    torch = pytest.importorskip("torch")
    from models_zoo import ARCHS, build_arch

    for arch in ARCHS:
        m = build_arch(arch, 2, pretrained=False).eval()
        assert m(torch.randn(1, 3, 224, 224)).shape == (1, 2)
