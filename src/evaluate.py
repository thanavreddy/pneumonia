import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from classification import (
    CLASS_NAMES,
    DEFAULT_MODEL,
    PNEUMONIA_RECALL_TARGET,
    binary_metrics,
    display_metric,
    load_model_checkpoint,
    load_threshold,
    predict_labels,
)
from dataset import CLASS_TO_LABEL
from model import create_model
from prepare_data import create_dataloaders


BATCH_SIZE = 16


def split_summary(csv_path: Path) -> str:
    if not csv_path.exists():
        return f"{csv_path.name}: unavailable"

    dataframe = pd.read_csv(csv_path)
    normal_count = int((dataframe["label"] == CLASS_TO_LABEL["NORMAL"]).sum())
    pneumonia_count = int(
        (dataframe["label"] == CLASS_TO_LABEL["PNEUMONIA"]).sum()
    )
    return (
        f"{csv_path.name}: {len(dataframe)} images "
        f"(NORMAL={normal_count}, PNEUMONIA={pneumonia_count})"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Checkpoint to evaluate; threshold must be calibrated for this checkpoint",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = project_root / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    threshold_data = load_threshold(project_root, model_path)
    threshold = float(threshold_data["threshold"])
    data_root = project_root / "data" / "raw" / "chest_xray"
    _, _, test_loader = create_dataloaders(
        data_root=data_root,
        batch_size=BATCH_SIZE,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(num_classes=len(CLASS_NAMES), use_pretrained=False).to(device)
    model_config = load_model_checkpoint(model, model_path, device)
    model.eval()

    true_labels = []
    pneumonia_probabilities = []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            probabilities = torch.softmax(outputs, dim=1)
            true_labels.extend(labels.tolist())
            pneumonia_probabilities.extend(
                probabilities[:, CLASS_TO_LABEL["PNEUMONIA"]].cpu().tolist()
            )

    predicted_labels = predict_labels(pneumonia_probabilities, threshold)
    metrics = binary_metrics(true_labels, predicted_labels)
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=[CLASS_TO_LABEL["NORMAL"], CLASS_TO_LABEL["PNEUMONIA"]],
    )

    labels_present = set(true_labels)
    roc_auc = (
        roc_auc_score(true_labels, pneumonia_probabilities)
        if len(labels_present) == 2
        else None
    )
    pr_auc = (
        average_precision_score(true_labels, pneumonia_probabilities)
        if CLASS_TO_LABEL["PNEUMONIA"] in labels_present
        else None
    )
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=[CLASS_TO_LABEL["NORMAL"], CLASS_TO_LABEL["PNEUMONIA"]],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "evaluation_metrics.txt"

    test_normal_count = sum(
        label == CLASS_TO_LABEL["NORMAL"] for label in true_labels
    )
    test_pneumonia_count = sum(
        label == CLASS_TO_LABEL["PNEUMONIA"] for label in true_labels
    )
    target_achieved_text = (
        "yes"
        if threshold_data.get("target_met")
        else "no"
    )
    model_mode = model_config.get(
        "training_mode",
        threshold_data.get("training_mode", "legacy checkpoint (mode unknown)"),
    )
    model_config_lines = [
        f"{key}: {value}"
        for key, value in model_config.items()
        if key not in {
            "architecture",
            "training_mode",
            "best_validation_metrics",
        }
    ]

    summary = (
        f"The test set contains {metrics['false_negative']} false negative(s) "
        f"among {test_pneumonia_count} pneumonia-positive image(s). "
        f"Pneumonia recall is {display_metric(metrics['recall'])} at threshold "
        f"{threshold:.2f}."
    )
    report_text = "\n".join(
        [
            "Pneumonia detection test evaluation",
            "",
            "Model configuration",
            f"Architecture: {model_config.get('architecture', 'ResNet18')}",
            f"Training mode: {model_mode}",
            f"Checkpoint: {model_path}",
            *model_config_lines,
            f"Selected pneumonia threshold: {threshold:.2f}",
            "",
            "Dataset split information",
            "Validation: stratified image-level 80/20 split from original train directory, seed 42.",
            (
                "Test: original held-out test directory; not used to select the "
                "checkpoint or threshold. Patient-level overlap cannot be ruled out."
            ),
            split_summary(project_root / "data" / "splits" / "train.csv"),
            split_summary(project_root / "data" / "splits" / "val.csv"),
            (
                f"Test: {len(true_labels)} images "
                f"(NORMAL={test_normal_count}, PNEUMONIA={test_pneumonia_count})"
            ),
            "",
            "Test metrics (PNEUMONIA is the positive class)",
            f"Accuracy: {display_metric(metrics['accuracy'])}",
            f"Precision: {display_metric(metrics['precision'])}",
            f"Recall / Sensitivity: {display_metric(metrics['recall'])}",
            f"Specificity: {display_metric(metrics['specificity'])}",
            f"F1-score: {display_metric(metrics['f1'])}",
            f"ROC-AUC: {display_metric(roc_auc)}",
            f"PR-AUC (average precision): {display_metric(pr_auc)}",
            f"TP: {metrics['true_positive']}",
            f"TN: {metrics['true_negative']}",
            f"FP: {metrics['false_positive']}",
            f"FN: {metrics['false_negative']}",
            "",
            "Confusion matrix (rows=true NORMAL/PNEUMONIA, columns=predicted NORMAL/PNEUMONIA)",
            str(matrix),
            "",
            "Per-class classification report",
            report,
            "Validation recall target",
            f"Configured pneumonia recall target: {PNEUMONIA_RECALL_TARGET:.2%}",
            f"Validation target achieved: {target_achieved_text}",
            (
                "Validation recall at selected threshold: "
                f"{display_metric(threshold_data.get('validation_recall'))}"
            ),
            "",
            "Test summary",
            summary,
            "",
            (
                "Caution: the validation split is image-level; patient identifiers are "
                "not available to rule out patient-level leakage."
            ),
        ]
    )
    report_path.write_text(report_text + "\n", encoding="utf-8")

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Test Confusion Matrix (threshold={threshold:.2f})")
    plt.tight_layout()
    plt.savefig(results_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    print(report_text)
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
