# Diabetic Retinopathy Grading with Deep Learning

**Course:** ISC-6733 Deep Learning on Cloud Platforms, UTSA (Fall 2026)
**Type:** Group project. <!-- TODO(Pedro): list group members and your specific contribution, and confirm everyone agrees to publish the code and report -->
**Status:** In progress

## Overview

Diabetic retinopathy (DR) is a complication of diabetes that can cause preventable vision loss if it is caught early. Screening relies on trained graders reading fundus photographs, and there are far more patients than graders. This project studies whether convolutional neural networks (CNNs) can grade fundus photographs on the full five-level DR severity scale (0 Healthy, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative) when only a few thousand labeled images are available.

## Dataset

- **Source:** Kaggle, "Diabetic Retinopathy Dataset" by S. Kumar ([kaggle.com/datasets/sachinkumar413](https://www.kaggle.com/datasets/sachinkumar413)). <!-- TODO(Pedro): confirm the exact dataset URL and its license/terms of use before redistributing anything -->
- **Contents:** Gaussian-filtered fundus photographs at 256×256 pixels, each labeled with one of the five severity grades.
- **Class balance:** The classes are imbalanced, with Healthy as the largest class and Severe the smallest.
- The images are **not** included in this repository (see `.gitignore`). Download them from Kaggle.

## Approach

The group project compares a small CNN trained from scratch with three ImageNet-pre-trained backbones:

1. SimpleCNN (trained from scratch)
2. VGG16 (transfer learning)
3. ResNet50 (transfer learning)
4. EfficientNet-B3 (fine-tuned end to end)

Design choices:

- One stratified 70/15/15 train/validation/test split, reused for every experiment.
- Training-time augmentation (flips, small rotations, brightness and contrast changes).
- Class-weighted cross-entropy to offset the class imbalance.
- Model and epoch selection on the validation set only; the test set is scored once.
- **Primary metric: quadratic weighted kappa (QWK)**, which penalizes large grading errors more heavily than small ones. Also reported: accuracy, macro F1, per-grade recall, and the share of predictions off by two or more grades.
- Explainability and sanity checks: Grad-CAM heat maps, and a check for shortcut learning (whether image color and contrast alone predict the label).
- Training on a cloud GPU (Google Colab), with a secondary rerun on Apple silicon (PyTorch MPS) to check whether the findings depend on the hardware.

<!-- TODO(Pedro): confirm which of these pieces you personally implemented -->

## Repository layout

```
data/        Dataset (not committed). See data/README.md
notebooks/   Training and evaluation notebooks
src/         Reusable Python code (data loading, models, metrics)
reports/     Report and presentation files you choose to share
```

## How to run

> <!-- TODO(Pedro): replace this section with exact commands once the notebook and code are added -->

1. Clone the repository and create an environment:
   ```bash
   git clone https://github.com/lplp3434/diabetic-retinopathy-deep-learning.git
   cd diabetic-retinopathy-deep-learning
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt   # TODO(Pedro): add requirements.txt with pinned versions
   ```
2. Download the dataset from Kaggle and place it under `data/`.
3. Open the training notebook in `notebooks/` (locally with a GPU, or in Google Colab) and run the cells in order.

## Results

> **TODO(Pedro):** Add the final results here from the submitted group report, with the group's permission. Include the selected model, the evaluation metrics (test accuracy, QWK, macro F1, per-grade recall, off-by-2+ rate), and any caveats the report raises, such as shortcut learning and uncertainty on the rare Severe and Proliferative grades. Do not add numbers that are not in the submitted report.

## License

Code is released under the [MIT License](LICENSE). The dataset is subject to its own terms on Kaggle.
