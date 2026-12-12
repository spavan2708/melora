import numpy as np
import cv2
import torch.nn.functional as F

import torch
import torch.nn as nn

from torchvision import models
from PIL import Image
from pathlib import Path

from src.config import (
    CHECKPOINT_PATHS,
    CLASS_CODES,
    CLASS_NAMES,
    IMAGE_SIZE,
    INFERENCE_TRANSFORM_VARIANT,
    select_device,
)
from src.data import build_transform


MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "melora_final_phase5_2.pth"
TEMPERATURE = 1.4654481410980225


# ==========================================
# 2. DEVICE CONFIGURATION
# ==========================================

device = select_device()

print("Using device:", device)


# ==========================================
# 3. CLASS MAPPINGS
# ==========================================

class_names = CLASS_NAMES
idx_to_label = CLASS_CODES


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

transform = build_transform(
    training=False,
    variant=INFERENCE_TRANSFORM_VARIANT,
)


# ==========================================
# 5. LOAD TRAINED RESNET50
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    model = models.resnet50(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(idx_to_label)
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )

    model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    return model


# ==========================================
# 6. PREDICT IMAGE
# ==========================================

def predict_image(image_path, model):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs / TEMPERATURE,
            dim=1
        )

        confidence, predicted_idx = torch.max(
            probabilities,
            dim=1
        )

    predicted_idx = predicted_idx.item()

    predicted_label = idx_to_label[predicted_idx]

    return {
        "class_code": predicted_label,
        "class_name": class_names[predicted_label],
        "confidence": confidence.item(),
        "probabilities": {
            class_names[idx_to_label[i]]: probabilities[0][i].item()
            for i in range(len(idx_to_label))
        }
    }


# ==========================================
# 7. TEST THE PIPELINE
# ==========================================

if __name__ == "__main__":

    print("\nLoading ResNet50...")
    model = load_model()

    print("Model loaded successfully!")

    print("\nPrediction pipeline is ready!")


def generate_gradcam(image, model):
    """
    Generate a Grad-CAM heatmap for an uploaded PIL image.
    """

    model.eval()
    model.zero_grad()

    activations = {}
    gradients = {}

    target_layer = model.layer4[-1]

    # Capture feature maps and their gradients
    def forward_hook(module, inputs, output):
        activations["value"] = output

        output.register_hook(
            lambda grad: gradients.update({"value": grad})
        )

    hook_handle = target_layer.register_forward_hook(forward_hook)

    try:
        # Preprocess image
        image_tensor = transform(image.convert("RGB"))
        image_tensor = image_tensor.unsqueeze(0).to(device)

        # Forward pass WITH gradients enabled
        with torch.enable_grad():
            outputs = model(image_tensor)

            predicted_class = outputs.argmax(dim=1).item()

            score = outputs[0, predicted_class]
            score.backward()

        # Retrieve activations and gradients
        feature_maps = activations["value"]
        grads = gradients["value"]

        # Calculate channel importance
        weights = grads.mean(
            dim=(2, 3),
            keepdim=True
        )

        # Weighted feature maps
        cam = (weights * feature_maps).sum(
            dim=1,
            keepdim=True
        )

        cam = F.relu(cam)

        # Resize heatmap
        cam = F.interpolate(
            cam,
            size=transform.transforms[0].size
            if hasattr(transform.transforms[0], "size")
            else IMAGE_SIZE,
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize
        cam = (
            (cam - cam.min()) /
            (cam.max() - cam.min() + 1e-8)
        )

        return cam

    finally:
        hook_handle.remove()
        model.zero_grad()
