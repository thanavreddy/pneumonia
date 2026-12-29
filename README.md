# Chest X-ray Pneumonia Detection

A binary chest X-ray classification project built with **PyTorch and ImageNet-pretrained ResNet18**. The model classifies chest X-ray images as `NORMAL` or `PNEUMONIA`.

The project prioritizes pneumonia detection by using class-weighted training, recall-focused checkpoint selection and validation-based probability threshold calibration. The primary objective is to reduce false negatives.

> **Disclaimer:** This is an educational machine learning project. It is not a medical device and must not be used for clinical diagnosis or medical decision-making.

## Project overview

- **Task:** Binary image classification
- **Architecture:** ResNet18
- **Framework:** PyTorch
- **Transfer learning:** ImageNet-pretrained weights
- **Input size:** 224 × 224 RGB images
- **Loss function:** Weighted CrossEntropyLoss
- **Positive class:** PNEUMONIA
- **Training mode:** Full fine-tuning
- **Threshold calibration:** Validation-only
- **Hardware used:** NVIDIA Tesla T4 GPU (Google Colab)

## Dataset

The project uses the [Chest X-ray Images (Pneumonia) dataset](https://data.mendeley.com/datasets/rscbjbr9sj/2), which contains chest X-ray images categorized into NORMAL and PNEUMONIA classes.

After downloading and extracting the dataset, place it under:

```text
data/raw/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

The original training directory is used to generate a new stratified 80/20 training and validation split. The original test directory is kept separate for final evaluation. The original `val` directory is not used by the generated split pipeline.

Generate the splits:

```bash
python src/create_splits.py
```

This creates:

```text
data/splits/
├── train.csv
└── val.csv
```

The split uses random seed `42`.

### Dataset split

| Split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Training | 1,079 | 3,106 | 4,185 |
| Validation | 270 | 777 | 1,047 |
| Test | 234 | 390 | 624 |
| **Total** | **1,583** | **4,273** | **5,856** |

**Data leakage limitation:** The generated training and validation split is image-level, not patient-level. Reliable patient identifiers are not available to establish that images from the same patient do not appear across splits. Patient-level overlap cannot be ruled out, so validation and test results should be interpreted with this limitation in mind.

## Installation and setup

Clone the repository:

```bash
git clone https://github.com/thanavreddy/pneumonia.git
cd pneumonia
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Image preprocessing

All images are:

1. Converted to RGB.
2. Resized to 224 × 224 pixels.
3. Converted to PyTorch tensors.
4. Normalized using ImageNet mean and standard deviation.

Training uses mild augmentation:

- Small rotations.
- Minor translation and scale variations.

Strong blur and intensity jitter are avoided to preserve relevant chest X-ray features.

Validation, test, calibration and single-image prediction use deterministic preprocessing.

## Model training

The project uses a pretrained ResNet18 model with a two-class classification head.

Two training modes are supported.

### 1. Full fine-tuning

The pretrained feature extractor and classification head are updated during training.

```bash
python src/train.py \
    --mode fine-tune \
    --epochs 5 \
    --batch-size 16 \
    --learning-rate 0.0001 \
    --pneumonia-weight 2.0
```

### 2. Frozen feature extractor

The pretrained ResNet18 feature extractor is frozen, and only the final classification layer is trained.

```bash
python src/train.py \
    --mode freeze \
    --epochs 5 \
    --batch-size 16 \
    --learning-rate 0.0001 \
    --pneumonia-weight 2.0
```

### Class-weighted loss

The training process uses `CrossEntropyLoss` with configurable class weights.

```python
class_weights = torch.tensor([1.0, 2.0])
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

The higher weight assigned to PNEUMONIA increases the penalty for misclassifying pneumonia images.

This is intended to encourage higher pneumonia recall, although the resulting performance must be evaluated rather than assumed.

### Checkpoint selection

During training, validation predictions are evaluated at a default pneumonia probability threshold of `0.50`.

Checkpoints are selected using the following priority:

1. Higher pneumonia recall.
2. Higher specificity.
3. Higher F1-score.
4. Higher precision.

This prioritizes reducing false negatives while using the remaining metrics as tie-breakers.

New checkpoints are saved separately so that an existing baseline checkpoint is not overwritten.

| Training mode | Checkpoint |
|---|---|
| Full fine-tuning | `models/resnet18_fn_fine_tuned.pth` |
| Frozen feature extractor | `models/resnet18_fn_feature_extractor.pth` |

Training histories and plots are saved under:

```text
results/training/
```

## Threshold calibration

After training, the pneumonia probability threshold is calibrated using the validation set only.

Run:

```bash
python src/calibrate_threshold.py \
    --model models/resnet18_fn_fine_tuned.pth
```

The calibration process:

1. Runs inference on the validation set.
2. Evaluates thresholds from `0.00` to `1.00` in increments of `0.01`.
3. Calculates pneumonia recall, specificity, precision, F1-score and false negatives.
4. Selects the threshold with the highest specificity among those achieving at least 98% pneumonia recall.

If no threshold satisfies the recall target, a fallback is selected using the highest attainable recall, followed by specificity.

### Selected threshold

<pre>
Checkpoint: resnet18_fn_fine_tuned.pth
Recall target: 98%
Selected threshold: 0.87

Validation recall:     99.23%
Validation specificity: 99.26%

Recall target achieved: Yes
</pre>

The selected threshold is stored in:

```text
models/threshold.json
```

The complete threshold analysis is saved in:

```text
results/threshold_analysis.txt
```

The threshold metadata is associated with the checkpoint used during calibration. Evaluation and prediction require a matching checkpoint and calibration file.

## Test evaluation

The final model is evaluated on the original held-out test directory using the threshold selected on the validation set.

```bash
python src/evaluate.py \
    --model models/resnet18_fn_fine_tuned.pth
```

The test set is not used for checkpoint selection or threshold calibration.

### Test results

<pre>
Model: ResNet18
Training mode: Full fine-tuning
Pneumonia threshold: 0.87

Test images: 624
NORMAL: 234
PNEUMONIA: 390
</pre>

| Metric | Test result |
|---|---:|
| Accuracy | 85.10% |
| Precision | 81.00% |
| Recall / Sensitivity | **99.49%** |
| Specificity | 61.11% |
| F1-score | 89.30% |
| ROC-AUC | 93.54% |
| PR-AUC | 94.09% |

### Confusion matrix

Rows represent actual labels, and columns represent predicted labels.

| | Predicted NORMAL | Predicted PNEUMONIA |
|---|---:|---:|
| **Actual NORMAL** | 143 | 91 |
| **Actual PNEUMONIA** | 2 | 388 |

<pre>
                 Predicted
                 NORMAL  PNEUMONIA

Actual NORMAL      143       91
Actual PNEUMONIA     2      388
</pre>

The model correctly identified 388 out of 390 pneumonia images, resulting in only two false negatives.

However, 91 normal images were incorrectly classified as pneumonia. This contributes to the lower test specificity of 61.11%.

The difference between validation specificity (99.26%) and test specificity (61.11%) is substantial. It indicates that normal-image classification does not generalize as well to this test set, despite the high pneumonia recall.

These results demonstrate the trade-off between sensitivity and specificity. High recall alone does not establish clinical reliability.

### Evaluation outputs

The evaluation script generates:

```text
results/
├── evaluation_metrics.txt
└── confusion_matrix.png
```

## Single-image prediction

After training and threshold calibration, classify an individual chest X-ray image:

```bash
python src/predict.py path/to/xray.jpeg \
    --model models/resnet18_fn_fine_tuned.pth
```

The prediction script reports:

- Predicted class.
- Pneumonia probability.
- Selected classification threshold.

The same calibrated threshold is used for evaluation and prediction. Prediction will fail if the threshold metadata is missing or does not correspond to the selected checkpoint.

## Grad-CAM explainability

Grad-CAM is available as an optional visualization tool to inspect image regions contributing to the model's predictions.

Run:

```bash
python src/gradcam.py
```

The script uses the fine-tuned checkpoint and calibrated threshold and saves visualizations under:

```text
results/explainability/
```

Grad-CAM visualizations can help investigate model behaviour, but they do not establish that the model is reasoning from medically meaningful features.

## Project structure

```text
pneumonia/
├── data/
│   ├── raw/
│   │   └── chest_xray/
│   └── splits/
│       ├── train.csv
│       └── val.csv
├── models/
│   ├── resnet18_fn_fine_tuned.pth
│   └── threshold.json
├── results/
│   ├── training/
│   ├── evaluation_metrics.txt
│   ├── threshold_analysis.txt
│   └── confusion_matrix.png
├── src/
│   ├── classification.py
│   ├── create_splits.py
│   ├── dataset.py
│   ├── prepare_data.py
│   ├── transforms.py
│   ├── model.py
│   ├── train.py
│   ├── calibrate_threshold.py
│   ├── evaluate.py
│   ├── predict.py
│   └── gradcam.py
├── requirements.txt
└── README.md
```

## Complete execution pipeline

Run the following commands in order:

```bash
# 1. Generate training and validation splits
python src/create_splits.py

# 2. Train the model
python src/train.py \
    --mode fine-tune \
    --epochs 5 \
    --batch-size 16 \
    --learning-rate 0.0001 \
    --pneumonia-weight 2.0

# 3. Calibrate the threshold using validation data
python src/calibrate_threshold.py \
    --model models/resnet18_fn_fine_tuned.pth

# 4. Evaluate on the held-out test set
python src/evaluate.py \
    --model models/resnet18_fn_fine_tuned.pth

# 5. Predict an individual image
python src/predict.py path/to/xray.jpeg \
    --model models/resnet18_fn_fine_tuned.pth
```

## Limitations and future improvements

- The dataset split is image-level rather than patient-level.
- The model has considerably lower specificity on the held-out test set than on validation data.
- The current experiment uses a single ResNet18 architecture without model ensembles or extensive hyperparameter optimization.
- The dataset is a public research dataset and may not represent images from different hospitals, equipment or patient populations.
- Grad-CAM is an interpretability aid, not proof of clinical reasoning.
- The model has not undergone clinical validation.

Potential future work includes investigating false-positive predictions, evaluating patient-level splits when reliable identifiers are available, and assessing generalization on an independent dataset.

---

**Project goal:** Build a compact, reproducible and explainable PyTorch image-classification pipeline that demonstrates transfer learning, class-weighted training, threshold calibration and evaluation of the false-negative trade-off.