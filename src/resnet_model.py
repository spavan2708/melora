
import torch
import torch.nn as nn

from torchvision import models


def create_resnet50(num_classes=7):

    # Load ResNet50 pretrained on ImageNet
    weights = models.ResNet50_Weights.DEFAULT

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
