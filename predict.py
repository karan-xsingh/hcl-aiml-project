"""Predict a single image and save a Grad-CAM overlay.

Usage:
    python predict.py --image some_part.jpeg --checkpoint models/best_model.pt
"""
import argparse

from PIL import Image

from gradcam import GradCAM, overlay_heatmap
from model_utils import eval_transforms, load_checkpoint, get_device, defect_index


def predict_image(model, class_names, image, device, threshold=0.5):
    """Returns dict with label, defect probability, and Grad-CAM overlay image."""
    x = eval_transforms()(image).unsqueeze(0).to(device)
    pos = defect_index(class_names)
    cam_gen = GradCAM(model)
    try:
        # Explain the "defective" class so the heatmap shows suspected defect areas
        cam, probs = cam_gen(x, class_idx=pos)
    finally:
        cam_gen.remove()
    p_defect = float(probs[pos])
    return {
        "label": "DEFECTIVE" if p_defect >= threshold else "OK",
        "defect_probability": p_defect,
        "overlay": overlay_heatmap(image, cam),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoint", default="models/best_model.pt")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--out", default="gradcam_output.png")
    args = p.parse_args()

    device = get_device()
    model, class_names = load_checkpoint(args.checkpoint, device)
    result = predict_image(model, class_names, Image.open(args.image), device, args.threshold)
    print(f"Prediction: {result['label']}  (defect probability {result['defect_probability']:.3f})")
    result["overlay"].save(args.out)
    print(f"Grad-CAM saved → {args.out}")


if __name__ == "__main__":
    main()
