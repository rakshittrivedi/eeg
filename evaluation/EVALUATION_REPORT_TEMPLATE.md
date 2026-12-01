# Model Evaluation Report

- **Generated At (UTC):** `{{TIMESTAMP}}`
- **Dataset / Split:** `{{DATASET_LABEL}}`
- **Random Seed:** `{{SEED}}`

---

## 1. Quantitative Classification Summary

{{METRICS_TABLE}}

---

## 2. Confusion Matrices (`[[TN, FP], [FN, TP]]`)

{{CONFUSION_MATRICES}}

- Confusion matrix grid figure: `{{CM_PLOT}}`
- ROC curves figure: `{{ROC_PLOT}}`

---

## 3. Clinical & Methodological Interpretation Checklist

- **Sensitivity (Recall) vs. Specificity:** Verify false-negative rate (`FN / (TP + FN)`) for Parkinson's Disease screening risk.
- **Subject-Level Split Integrity:** Confirm all epochs belonging to a participant reside in a single split (`GroupShuffleSplit` / `GroupKFold`).
- **ROC-AUC Applicability:** Computed only when continuous probability/logit scores are available and both classes appear in the evaluation fold.
- **Baseline Calibration:** Compare RL policies against classical linear/ensemble models and end-to-end CNN baselines (`EEGNet`, `DeepConvNet`, `ShallowConvNet`).
