# Chest X-ray Pneumonia Detection

Binary chest X-ray classification with ImageNet-pretrained ResNet18. The positive
class is **PNEUMONIA**; training checkpoint selection and calibrated prediction
prioritize pneumonia recall to reduce false negatives.

This is an educational project, not a medical device or a substitute for clinical
diagnosis.

## Dataset and split

Download the Chest X-ray Images (Pneumonia) dataset from
[Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
and place it under:

```text
data/raw/chest_xray/
├── train/{NORMAL,PNEUMONIA}/
├── val/{NORMAL,PNEUMONIA}/
└── test/{NORMAL,PNEUMONIA}/
```

Generate a stratified validation split from the original `train` folder:

```bash
python src/create_splits.py
```

This produces `data/splits/train.csv` and `data/splits/val.csv` with an 80/20 split
and random seed 42. The original `test` folder is used only for the final evaluation;
it is never used for training or threshold selection.

**Leakage limitation:** this is an image-level split, not a patient-level split. The
distributed data does not provide a reliable patient ID for grouping, so multiple
images from one patient may be present across training, validation, or original test
folders. If reliable patient IDs become available, split by patient before training.
Validation/test metrics may otherwise be optimistic.

## Setup

```bash
pip install -r requirements.txt
```

Images are converted to RGB, resized to 224 × 224, converted to tensors, and normalized
with ImageNet mean and standard deviation. Validation, test, calibration, and single
image prediction use the same deterministic preprocessing. Training adds only mild
rotation and translation/scale augmentation; strong blur and intensity jitter are not
used.

## Training

Full fine-tuning:

```bash
python src/train.py --mode fine-tune --epochs 5 --batch-size 16 --learning-rate 0.0001 --pneumonia-weight 2.0
```

Frozen ResNet18 feature extractor (only the final linear layer is updated):

```bash
python src/train.py --mode freeze --epochs 5 --batch-size 16 --learning-rate 0.0001 --pneumonia-weight 2.0
```

`CrossEntropyLoss` gives PNEUMONIA a configurable higher class weight (default 2.0)
to increase the penalty for missed pneumonia examples. This is a starting setting,
not a guarantee of higher recall; validate the resulting model. Weighted sampling is
not used.

Checkpoint selection compares validation predictions at a 0.50 pneumonia threshold:
it prioritizes pneumonia recall, then specificity, F1, and precision. A separate
validation-only calibration later selects the deployment threshold. New FN-focused
checkpoints use separate filenames
so an existing `models/resnet18.pth` baseline is not overwritten:

- Fine-tuning: `models/resnet18_fn_fine_tuned.pth`
- Frozen features: `models/resnet18_fn_feature_extractor.pth`

Model weights are saved with their configuration and training mode. Per-mode training
history and plots are saved under `results/training/` with an `fn_` prefix.

## Calibrate the pneumonia threshold

After training, select a probability threshold using only the validation set:

```bash
python src/calibrate_threshold.py --model models/resnet18_fn_fine_tuned.pth
```

For the frozen model, pass `models/resnet18_fn_feature_extractor.pth` instead.
Calibration tests thresholds from 0.10 to 0.90 in 0.01 increments and chooses the
highest-specificity threshold with validation pneumonia recall of at least 98%.
If none meets the target, it reports that fact and saves a fallback threshold chosen
by highest attainable recall, then specificity. Inspect that report before proceeding.

Outputs:

- `models/threshold.json` — selected threshold, validation target status, and checkpoint
  identity. Evaluation and prediction reject a threshold calibrated for a different
  checkpoint.
- `results/threshold_analysis.txt` — recall, specificity, precision, F1, and FN count
  at every evaluated threshold.

## Independent test evaluation

Evaluate the same checkpoint that was calibrated:

```bash
python src/evaluate.py --model models/resnet18_fn_fine_tuned.pth
```

Or, if using the frozen model:

```bash
python src/evaluate.py --model models/resnet18_fn_feature_extractor.pth
```

The independent test set is evaluated once with the threshold already chosen on
validation. Metrics treat PNEUMONIA as positive and include accuracy, precision,
recall/sensitivity, specificity, F1, ROC-AUC, PR-AUC (average precision), TP/TN/FP/FN,
confusion matrix, and per-class classification report. Undefined metrics are labeled
`undefined` when their denominator or required class is absent.

Actual run outputs are:

- `results/evaluation_metrics.txt`
- `results/confusion_matrix.png`

No metric values are supplied in advance; these files are created only after running
the corresponding scripts against the actual dataset and saved checkpoint.

## Single-image prediction

Prediction uses the same checkpoint and calibrated threshold:

```bash
python src/predict.py path/to/xray.jpeg --model models/resnet18_fn_fine_tuned.pth
```

The command reports the class, `P(PNEUMONIA)`, and the threshold. Run threshold
calibration first; prediction intentionally errors if `models/threshold.json` is
missing or belongs to a different checkpoint.

## Optional Grad-CAM

Grad-CAM remains optional and visualizes a correctly classified pneumonia image from
the test set using the calibrated threshold:

```bash
python src/gradcam.py
```

It reads `models/resnet18_fn_fine_tuned.pth` and `models/threshold.json`, and writes
visualizations under `results/explainability/`.

## Execution sequence

```bash
python src/create_splits.py
python src/train.py --mode fine-tune --epochs 5 --batch-size 16 --learning-rate 0.0001 --pneumonia-weight 2.0
python src/calibrate_threshold.py --model models/resnet18_fn_fine_tuned.pth
python src/evaluate.py --model models/resnet18_fn_fine_tuned.pth
python src/predict.py path/to/xray.jpeg --model models/resnet18_fn_fine_tuned.pth
```

The threshold JSON and report files are runtime outputs; no precomputed or fabricated
evaluation results are included. Keep the existing baseline checkpoint/results for a
side-by-side comparison, and compare models using validation-selected thresholds and
the untouched test set.
