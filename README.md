# Biomedical ML Classification

An educational machine-learning benchmark comparing logistic regression and random forests for classifying breast mass samples using measurements of cell nuclei. The goal is to understand model evaluation, reproducibility, and the consequences of false negatives—not to build a clinical diagnostic tool.

## Data

The [Breast Cancer Wisconsin (Diagnostic) dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) is provided by the UCI Machine Learning Repository (Wolberg, Mangasarian, Street and Street) and loaded via [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html). It contains 569 samples and 30 features derived from digitized fine needle aspirate images. No private hospital records are used. Malignant is encoded as the positive class in this project. The dataset itself is not redistributed here.

## Reproduce the benchmark

Use Python 3.11 or 3.12. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
```

The script creates CSV summaries and three PNG charts in `results/`. It runs locally without downloading data after dependencies are installed.

## Method

1. Check feature dimensions and missing values.
2. Reserve 20% of samples as a stratified holdout (114 samples); 455 samples remain for training.
3. Compare a majority-class baseline, scaled logistic regression, and a 200-tree random forest using five-fold stratified cross-validation on training data.
4. Select the model by mean cross-validation ROC-AUC. Fit preprocessing only on the training folds to avoid leakage.
5. Evaluate the selected model and baseline on the holdout. Malignant recall, precision, balanced accuracy, ROC-AUC and a confusion matrix expose the limitations of accuracy alone.

## Reference results

These are actual outputs of the AI-assisted starter benchmark, run with the pinned package versions and random seed 42. They are not independent work by the portfolio owner.

| Model | Training CV ROC-AUC (mean) | Training CV malignant recall (mean) |
|---|---:|---:|
| Majority baseline | 0.5000 | 0.0000 |
| Logistic regression | 0.9958 | 0.9529 |
| Random forest | 0.9889 | 0.9353 |

The selected logistic regression achieved holdout accuracy of 96.49%, malignant recall of 92.86%, precision of 97.50%, balanced accuracy of 95.73% and ROC-AUC of 0.9960. It missed 3 of 42 malignant samples. The majority-class baseline achieved 63.16% accuracy but zero malignant recall, illustrating why accuracy alone is insufficient.

![Confusion matrix](results/confusion_matrix.png)

![ROC curve](results/roc_curve.png)

![Training feature distribution](results/feature_distribution.png)

## Limitations

- A small historical benchmark cannot establish performance on modern or diverse patient populations.
- The measurements are extracted features, not raw images; this is not an imaging or deep learning project.
- A single held-out split is not external validation. The holdout results are already visible; do not tune on them and claim an unbiased final evaluation.
- No clinical deployment, individualized advice, causal inference, or validated decision threshold is claimed.
- This is a common introductory dataset. A meaningful extension is needed to make this work a distinctive portfolio piece.

## Development status and attribution

The initial implementation, reference results and documentation were created with ChatGPT assistance. The portfolio owner's independent analysis, extensions and interpretation should be documented in subsequent commits. See `WORKSHOP.md` for the learning plan. Do not describe the starter benchmark as independently completed research.

## Version 1.2: Classification Error Analysis

### Objective
Investigate misclassified biomedical samples and evaluate
the effectiveness of threshold optimization at the
individual sample level.

### Findings

| Sample | Malignancy Score | Default | Optimized |
|---|---:|---|---|
| 73 | 6.14% | False Negative | False Negative |
| 190 | 31.45% | False Negative | Correct |
| 205 | 49.16% | False Negative | Correct |
| 455 | 50.92% | False Positive | False Positive |

### Error Visualization

![Classification Error Analysis](results/error_audit_scores.png)

### Interpretation
Threshold optimization recovered two previously
misclassified malignant samples without introducing
additional false positives on the existing holdout set.

Sample 73 remained misclassified, motivating further
investigation of biological feature distributions
and model interpretability.

### Limitations
The analysis is exploratory and uses a previously
examined holdout dataset. Model scores are not
clinically calibrated risk estimates.

This extension was developed with AI assistance
and executed and reproduced by the repository owner.

### Reproduce the Analysis

Run: python error_analysis.py

