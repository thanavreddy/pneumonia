import argparse
from pathlib import Path

import torch
from PIL import Image

from classification import (
    CLASS_NAMES,
    DEFAULT_MODEL,
    load_model_checkpoint,
    load_threshold,
    predict_labels,
)
from dataset import CLASS_TO_LABEL
from model import create_model
from transforms import get_eval_transforms


def predict_image(image_path, model_path=None):
    project_root = Path(__file__).resolve().parents[1]
    if model_path is None:
        model_path = project_root / DEFAULT_MODEL
    else:
        model_path = Path(model_path)
        if not model_path.is_absolute():
            model_path = project_root / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    threshold_data = load_threshold(project_root, model_path)
    threshold = float(threshold_data["threshold"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(num_classes=len(CLASS_NAMES), use_pretrained=False).to(device)
    load_model_checkpoint(model, model_path, device)
    model.eval()

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image_tensor = get_eval_transforms()(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probabilities = torch.softmax(model(image_tensor), dim=1)
        pneumonia_probability = probabilities[
            0,
            CLASS_TO_LABEL["PNEUMONIA"],
        ].item()

    predicted_index = predict_labels([pneumonia_probability], threshold)[0]
    return CLASS_NAMES[predicted_index], pneumonia_probability, threshold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to a chest X-ray image")
    parser.add_argument("--model", help="Optional path to the trained model")
    args = parser.parse_args()

    label, pneumonia_probability, threshold = predict_image(args.image, args.model)
    print(f"Prediction: {label}")
    print(f"P(PNEUMONIA): {pneumonia_probability:.4%}")
    print(f"Threshold: {threshold:.2f}")


if __name__ == "__main__":
    main()
