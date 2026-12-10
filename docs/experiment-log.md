# Experiment log

## Baseline CNN: unweighted cross-entropy

- **Dataset:** DermaMNIST, 28 × 28 RGB; official train / validation / test splits.
- **Run:** 10 epochs, seed 42, batch size 32, Adam learning rate 0.001, MPS device.
- **Loss:** unweighted cross-entropy.
- **Checkpoint evaluated:** final epoch (10), `artifacts/dermamnist_cnn_28.pt`.
- **Test split:** not used.
- **Training loss:** 1.0923 at epoch 1; 0.8162 at epoch 10.
- **Final validation loss:** 0.8253.
- **Final validation accuracy:** 0.688.
- **Final validation macro recall:** 0.213.
- **Final validation macro F1:** 0.201.

### Validation per-class results

| ID | Class | Precision | Recall | Support |
|---:|---|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 0.000 | 0.000 | 33 |
| 1 | Basal cell carcinoma | 0.217 | 0.096 | 52 |
| 2 | Benign keratosis-like lesions | 0.410 | 0.436 | 110 |
| 3 | Dermatofibroma | 0.000 | 0.000 | 12 |
| 4 | Melanoma | 1.000 | 0.009 | 111 |
| 5 | Melanocytic nevi | 0.738 | 0.948 | 671 |
| 6 | Vascular lesions | 0.000 | 0.000 | 14 |

The melanoma precision is based on only one prediction: the model identified 1 of 111 validation melanomas and missed 110. The model made no predictions for classes 0, 3, or 6. Thus, the 68.8% accuracy hides very poor performance on several classes. A predictor that always chooses the majority class (nevi) would achieve 66.9% accuracy on this validation split.

### Confusion matrix

Rows are true labels and columns are predicted labels, ordered by class ID 0 through 6.

```text
[[  0,   5,  11,   0,   0,  17,   0],
 [  0,   5,  15,   0,   0,  32,   0],
 [  0,   5,  48,   0,   0,  57,   0],
 [  0,   4,   3,   0,   0,   5,   0],
 [  0,   1,   7,   0,   1, 102,   0],
 [  0,   2,  33,   0,   0, 636,   0],
 [  0,   1,   0,   0,   0,  13,   0]]
```

### Interpretation and limits

The unweighted baseline strongly favors the majority class. This is a concrete example of the false-reassurance hazard identified in the project brief; these validation results are not an estimate of clinical performance. The run's validation macro recall peaked at 0.265 in epoch 8, but this log reports the final-epoch checkpoint. No checkpoint-selection policy was applied. The test split remains reserved for final evaluation after model choices are made using validation data only.

## Class-weighted CNN: inverse-frequency cross-entropy

- **Dataset and architecture:** same DermaMNIST 28 × 28 splits and `SkinLesionCNN` as the unweighted run.
- **Run:** 10 epochs, seed 42, batch size 32, Adam learning rate 0.001, MPS device.
- **Training loss:** cross-entropy weighted using inverse training class frequency, with `weight[c] = N / (K × n_c)`.
- **Validation loss:** unweighted cross-entropy, so the reported loss uses the same metric as the baseline.
- **Checkpoint evaluated:** final epoch (10), `artifacts/dermamnist_cnn_28_weighted.pt`.
- **Test split:** not used.
- **Final validation loss:** 1.3279.
- **Final validation accuracy:** 0.418.
- **Final validation macro recall:** 0.311.
- **Final validation macro F1:** 0.252.

### Validation comparison with the unweighted baseline

| ID | Class | Unweighted recall | Weighted recall | Unweighted precision | Weighted precision |
|---:|---|---:|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 0.000 | 0.121 | 0.000 | 0.250 |
| 1 | Basal cell carcinoma | 0.096 | 0.077 | 0.217 | 0.211 |
| 2 | Benign keratosis-like lesions | 0.436 | 0.855 | 0.410 | 0.217 |
| 3 | Dermatofibroma | 0.000 | 0.167 | 0.000 | 0.021 |
| 4 | Melanoma | 0.009 | 0.333 | 1.000 | 0.250 |
| 5 | Melanocytic nevi | 0.948 | 0.410 | 0.738 | 0.979 |
| 6 | Vascular lesions | 0.000 | 0.214 | 0.000 | 0.273 |

The weighted model caught 37 of 111 validation melanomas, compared with 1 of 111 for the unweighted model, while still missing 74. Recall also increased for classes 0, 2, 3, and 6. Accuracy dropped by 27 percentage points, and recall for basal cell carcinoma and nevi decreased. The low precision for class 2 indicates many false predictions of benign keratosis-like lesions. Weighting changes the error trade-off; it does not solve the classification problem.

The weighted run's validation macro recall peaked at 0.412 in epoch 9, then ended at 0.311 in epoch 10. The unweighted run peaked at 0.265 in epoch 8 and ended at 0.213. As in the baseline section, the comparison reports final-epoch checkpoints under a fixed 10-epoch protocol; no checkpoint was selected by its best validation score. Small validation supports for rare classes make these epoch-to-epoch metrics noisy. Define a checkpoint-selection rule before producing a final model. The test split remains reserved.

### Weighted-run confusion matrix

Rows are true labels and columns are predicted labels, ordered by class ID 0 through 6.

```text
[[  4,   2,  22,   4,   1,   0,   0],
 [  2,   4,  42,   3,   0,   1,   0],
 [  3,   3,  94,   4,   5,   1,   0],
 [  0,   4,   6,   2,   0,   0,   0],
 [  0,   0,  69,   3,  37,   2,   0],
 [  7,   5, 199,  74, 103, 275,   8],
 [  0,   1,   2,   4,   2,   2,   3]]
```
