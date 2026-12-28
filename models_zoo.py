"""Architectures used in the model comparison."""
import torch.nn as nn
from torchvision import models

ARCHS = ["simple_cnn", "resnet18", "mobilenet_v3_small", "efficientnet_b0"]


class SimpleCNN(nn.Module):
    """Small 4-block CNN trained from scratch: the 'no transfer learning' baseline."""

    def __init__(self, num_classes=2):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_arch(name, num_classes=2, pretrained=True):
    if name == "simple_cnn":
        return SimpleCNN(num_classes)
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        return m
    if name == "efficientnet_b0":
        from model_utils import build_model
        return build_model(num_classes, pretrained)
    raise ValueError(f"Unknown architecture: {name}")
