
import torch
import pandas as pd

from src.model import SkinCancerCNN
from src.resnet_model import create_resnet50
from src.evaluate import evaluate_model


def compare_models(
    test_loader,
    device,
    class_names,
    project_root
):

    models = {}

    # 1. Scratch CNN
    cnn = SkinCancerCNN(num_classes=7).to(device)
    cnn.load_state_dict(
        torch.load(
            project_root / "models" / "best_cnn.pth",
            map_location=device,
            weights_only=True
        )
    )
    models["Scratch CNN"] = cnn

    # 2. Frozen pretrained ResNet50
    pretrained = create_resnet50(num_classes=7).to(device)
    pretrained.load_state_dict(
        torch.load(
            project_root / "models" / "best_resnet50.pth",
            map_location=device,
            weights_only=True
        )
    )
    models["Pretrained ResNet50"] = pretrained

    # 3. Fine-tuned ResNet50
    finetuned = create_resnet50(num_classes=7).to(device)
    finetuned.load_state_dict(
        torch.load(
            project_root / "models" / "best_resnet50_finetuned.pth",
            map_location=device,
            weights_only=True
        )
    )
    models["Fine-tuned ResNet50"] = finetuned

    results = {}

    for name, model in models.items():

        print(f"\nEvaluating {name}...")

        results[name] = evaluate_model(
            model,
            test_loader,
            device,
            class_names
        )

        print(
            f"Accuracy: {results[name]['accuracy']:.4f}"
        )

        print(
            f"Balanced Accuracy: "
            f"{results[name]['balanced_accuracy']:.4f}"
        )

        print(
            f"Macro F1: {results[name]['macro_f1']:.4f}"
        )

    comparison = pd.DataFrame({
        name: {
            "Accuracy": result["accuracy"],
            "Balanced Accuracy": result["balanced_accuracy"],
            "Macro F1": result["macro_f1"]
        }
        for name, result in results.items()
    }).T

    return comparison, results
