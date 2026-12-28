"""Shared helpers: model, transforms, checkpoint loading, device."""
import torch
import torch.nn as nn
from torchvision import models, transforms

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(num_classes=2, pretrained=True):
    """EfficientNet-B0 with ImageNet weights and a new 2-class head."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def train_transforms():
    # Casting images are grayscale; repeat to 3 channels for the pretrained net.
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transforms():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def defect_index(class_names):
    """Index of the 'defective' class (folder name containing 'def')."""
    for i, name in enumerate(class_names):
        if "def" in name.lower():
            return i
    return 0


def save_checkpoint(path, model, class_names):
    torch.save({"state_dict": model.state_dict(), "class_names": list(class_names)}, path)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    model = build_model(len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["class_names"]
