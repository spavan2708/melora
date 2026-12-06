
import torch
import torch.nn as nn

from torchvision import models

from src.config import NUM_CLASSES


def create_resnet50(num_classes=NUM_CLASSES, pretrained=True):

    # Inference/evaluation from a complete checkpoint must not need the
    # separate ImageNet weights file. Keep the historical default for callers
    # that intentionally initialize a new transfer-learning model.
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None

    model = models.resnet50(weights=weights)

    # Freeze all pretrained parameters
    for param in model.parameters():
        param.requires_grad = False

    # Get input features of the original classifier
    num_features = model.fc.in_features

    # Replace original 1000-class classifier
    model.fc = nn.Linear(
        num_features,
        num_classes
    )

    return model
