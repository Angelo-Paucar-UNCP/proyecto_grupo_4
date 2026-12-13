"""Arquitectura de la CNN (identica a la de entrenar.py) y preprocesamiento."""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def modelo():
    def bloque(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(bloque(3, 16), bloque(16, 32), bloque(32, 64), bloque(64, 64),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))


def a_tensor(img: Image.Image, lado: int) -> torch.Tensor:
    arr = np.array(img.convert("RGB").resize((lado, lado)), np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).float().unsqueeze(0) / 255
