import json
from pathlib import Path

import torch

from dataset import CLASS_TO_LABEL


CLASS_NAMES = [
    class_name
    for class_name, _ in sorted(CLASS_TO_LABEL.items(), key=lambda item: item[1])
]
POSITIVE_LABEL = CLASS_TO_LABEL["PNEUMONIA"]
DEFAULT_MODEL = Path("models/resnet18_fn_fine_tuned.pth")
THRESHOLD_PATH = Path("models/threshold.json")
PNEUMONIA_RECALL_TARGET = 0.98
DEFAULT_DECISION_THRESHOLD = 0.5


def predict_labels(pneumonia_probabilities, threshold: float) -> list[int]:
    """Apply the shared pneumonia probability threshold."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Pneumonia threshold must be between 0 and 1.")

    return [
        POSITIVE_LABEL if probability >= threshold else CLASS_TO_LABEL["NORMAL"]
        for probability in pneumonia_probabilities
    ]


def binary_metrics(true_labels, predicted_labels) -> dict[str, int | float | None]:
    """Return metrics with PNEUMONIA as the positive class."""
    if len(true_labels) != len(predicted_labels):
        raise ValueError("True and predicted label counts must match.")

    true_positive = sum(
        actual == POSITIVE_LABEL and predicted == POSITIVE_LABEL
        for actual, predicted in zip(true_labels, predicted_labels)
    )
    true_negative = sum(
        actual == CLASS_TO_LABEL["NORMAL"]
        and predicted == CLASS_TO_LABEL["NORMAL"]
        for actual, predicted in zip(true_labels, predicted_labels)
    )
    false_positive = sum(
        actual == CLASS_TO_LABEL["NORMAL"] and predicted == POSITIVE_LABEL
        for actual, predicted in zip(true_labels, predicted_labels)
    )
    false_negative = sum(
        actual == POSITIVE_LABEL and predicted == CLASS_TO_LABEL["NORMAL"]
        for actual, predicted in zip(true_labels, predicted_labels)
    )

    def divide(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    precision = divide(true_positive, true_positive + false_positive)
    recall = divide(true_positive, true_positive + false_negative)
    specificity = divide(true_negative, true_negative + false_positive)
    f1 = divide(
        2 * true_positive,
        2 * true_positive + false_positive + false_negative,
    )
    total = len(true_labels)
    accuracy = divide(true_positive + true_negative, total)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def load_model_checkpoint(model, model_path: Path, device: torch.device) -> dict:
    """Load this project's packaged checkpoint or a legacy state_dict."""
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint.get("model_config", {})

    model.load_state_dict(checkpoint)
    return {"training_mode": "legacy checkpoint (mode unknown)"}


def checkpoint_reference(model_path: Path, project_root: Path) -> str:
    resolved_path = model_path.resolve()
    try:
        return resolved_path.relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(resolved_path)


def load_threshold(
    project_root: Path,
    model_path: Path,
) -> dict:
    threshold_path = project_root / THRESHOLD_PATH
    if not threshold_path.exists():
        raise FileNotFoundError(
            f"Calibrated threshold not found: {threshold_path}. "
            "Run src/calibrate_threshold.py before evaluation or prediction."
        )

    with threshold_path.open(encoding="utf-8") as file:
        threshold_data = json.load(file)

    if "threshold" not in threshold_data or threshold_data["threshold"] is None:
        raise ValueError(f"No usable threshold is stored in {threshold_path}.")
    if threshold_data.get("checkpoint") != checkpoint_reference(
        model_path,
        project_root,
    ):
        raise ValueError(
            "The calibrated threshold was created for a different checkpoint. "
            "Run threshold calibration again for the selected model."
        )

    threshold = float(threshold_data["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Invalid threshold in {threshold_path}: {threshold}")

    return threshold_data


def display_metric(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}"
