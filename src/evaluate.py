
import torch
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


def evaluate_model(model, test_loader, device, class_names):
    """Evaluate a model without gradients or parameter updates.

    This function deliberately refuses models with registered hooks. Grad-CAM
    hooks are stateful and may require gradients, which conflicts with safe
    inference-mode evaluation. Evaluate a clean model instance instead.
    """
    for module in model.modules():
        if (module._forward_hooks or module._forward_pre_hooks or
                module._backward_hooks):
            raise RuntimeError(
                "Evaluation requires a model without registered hooks. "
                "Create a clean model instance before evaluating."
            )

    module_modes = {module: module.training for module in model.modules()}
    all_predictions = []
    all_labels = []
    all_probabilities = []

    try:
        model.eval()
        with torch.inference_mode():
            for images, labels in test_loader:
                images = images.to(device)
                outputs = model(images)
                probabilities = torch.softmax(outputs, dim=1)
                predictions = outputs.argmax(dim=1)

                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
    finally:
        # Restore exact per-module modes (e.g. frozen BatchNorm left in eval).
        for module, was_training in module_modes.items():
            module.training = was_training

    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_probabilities = np.asarray(all_probabilities)
    labels = list(range(len(class_names)))

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=labels,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=labels,
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "report": report,
        "confusion_matrix": matrix,
        "predictions": all_predictions,
        "labels": all_labels,
        "probabilities": all_probabilities,
    }
