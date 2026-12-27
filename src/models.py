"""Arsitektur, penyimpanan, dan pemuatan model."""
from pathlib import Path
import torch
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Healthy", "Coccidiosis", "Salmonella", "New Castle Disease"]
NAMES = {"mobilenetv2": "MobileNetV2", "resnet50": "ResNet50"}


def checkpoint(name):
    return ROOT / "models" / f"{name}_best.pth"


def build_model(name, pretrained=True):
    if name == "mobilenetv2":
        m = models.mobilenet_v2(weights="IMAGENET1K_V2" if pretrained else None)
        m.classifier[1] = nn.Linear(m.last_channel, len(CLASSES))
    elif name == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    else:
        raise ValueError(f"Model tidak dikenal: {name}")
    return m


def head(name, m):
    return m.classifier if name == "mobilenetv2" else m.fc


def load_model(name, device=None):
    if name not in NAMES:
        raise ValueError(f"Model tidak dikenal: {name}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    m = build_model(name, pretrained=False)
    state = torch.load(
        checkpoint(name),
        map_location=device,
        weights_only=True
    )
    m.load_state_dict(state)
    return m.to(device).eval()
