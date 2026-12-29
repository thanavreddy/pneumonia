import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from classification import (
    CLASS_NAMES,
    DEFAULT_MODEL,
    PNEUMONIA_RECALL_TARGET,
    binary_metrics,
    checkpoint_reference,
    display_metric,
    load_model_checkpoint,
    predict_labels,
)
from dataset import CLASS_TO_LABEL, ChestXrayDataset
from model import create_model
from transforms import get_eval_transforms


BATCH_SIZE = 16


def main():
    parser = argparse.ArgumentParser(
        description="Choose a pneumonia threshold using validation data only."
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Checkpoint path relative to the project root, by default",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = project_root / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    validation_dataset = ChestXrayDataset(
        csv_path=project_root / "data" / "splits" / "val.csv",
        transform=get_eval_transforms(),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(num_classes=len(CLASS_NAMES), use_pretrained=False).to(device)
    model_config = load_model_checkpoint(model, model_path, device)
    model.eval()

    true_labels = []
    pneumonia_probabilities = []
    with torch.no_grad():
        for images, labels in validation_loader:
            probabilities = torch.softmax(model(images.to(device)), dim=1)
            true_labels.extend(labels.tolist())
            pneumonia_probabilities.extend(
                probabilities[:, CLASS_TO_LABEL["PNEUMONIA"]].cpu().tolist()
            )

    threshold_rows = []
    for step in range(10, 91):
        threshold = step / 100
        predictions = predict_labels(pneumonia_probabilities, threshold)
        metrics = binary_metrics(true_labels, predictions)
        threshold_rows.append({"threshold": threshold, **metrics})

    eligible_rows = [
        row
        for row in threshold_rows
        if row["recall"] is not None
        and row["recall"] >= PNEUMONIA_RECALL_TARGET
    ]

    if eligible_rows:
        selected = max(
            eligible_rows,
            key=lambda row: (
                row["specificity"] if row["specificity"] is not None else -1.0,
                row["precision"] if row["precision"] is not None else -1.0,
                row["f1"] if row["f1"] is not None else -1.0,
                row["threshold"],
            ),
        )
        selection_reason = (
            "Maximum specificity among thresholds meeting the validation "
            "pneumonia recall target."
        )
        target_met = True
    else:
        selected = max(
            threshold_rows,
            key=lambda row: (
                row["recall"] if row["recall"] is not None else -1.0,
                row["specificity"] if row["specificity"] is not None else -1.0,
                row["f1"] if row["f1"] is not None else -1.0,
                row["threshold"],
            ),
        )
        selection_reason = (
            "No threshold met the validation recall target. Fallback: maximum "
            "validation recall, then specificity."
        )
        target_met = False

    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    threshold_path = models_dir / "threshold.json"
    threshold_data = {
        "threshold": selected["threshold"],
        "recall_target": PNEUMONIA_RECALL_TARGET,
        "validation_recall": selected["recall"],
        "validation_specificity": selected["specificity"],
        "target_met": target_met,
        "selection_reason": selection_reason,
        "checkpoint": checkpoint_reference(model_path, project_root),
        "training_mode": model_config.get(
            "training_mode",
            "legacy checkpoint (mode unknown)",
        ),
    }
    with threshold_path.open("w", encoding="utf-8") as file:
        json.dump(threshold_data, file, indent=2)
        file.write("\n")

    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    analysis_path = results_dir / "threshold_analysis.txt"
    normal_count = sum(
        label == CLASS_TO_LABEL["NORMAL"] for label in true_labels
    )
    pneumonia_count = sum(
        label == CLASS_TO_LABEL["PNEUMONIA"] for label in true_labels
    )
    lines = [
        "Threshold calibration (validation set only)",
        f"Checkpoint: {model_path}",
        f"Training mode: {threshold_data['training_mode']}",
        f"Validation samples: {len(true_labels)}",
        f"Validation class counts: NORMAL={normal_count}, PNEUMONIA={pneumonia_count}",
        f"Recall target: {PNEUMONIA_RECALL_TARGET:.2%}",
        f"Selected threshold: {selected['threshold']:.2f}",
        f"Selected validation recall: {display_metric(selected['recall'])}",
        f"Selected validation specificity: {display_metric(selected['specificity'])}",
        f"Recall target achieved: {'yes' if target_met else 'no'}",
        f"Selection: {selection_reason}",
        "",
        "threshold | recall | specificity | precision | F1-score | false negatives",
    ]
    for row in threshold_rows:
        lines.append(
            f"{row['threshold']:.2f} | "
            f"{display_metric(row['recall'])} | "
            f"{display_metric(row['specificity'])} | "
            f"{display_metric(row['precision'])} | "
            f"{display_metric(row['f1'])} | "
            f"{row['false_negative']}"
        )
    analysis_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(selection_reason)
    print(f"Selected threshold: {selected['threshold']:.2f}")
    print(f"Validation recall: {display_metric(selected['recall'])}")
    print(f"Threshold metadata: {threshold_path}")
    print(f"Threshold report: {analysis_path}")


if __name__ == "__main__":
    main()
