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

## Resolution comparison: unweighted CNN at 64 × 64

- **Dataset:** same official DermaMNIST splits at 64 × 64 RGB; class counts are identical to the 28 × 28 version.
- **Run:** 10 epochs, seed 42, batch size 32, Adam learning rate 0.001, MPS device.
- **Loss:** unweighted cross-entropy.
- **Checkpoint evaluated:** final epoch (10), `artifacts/dermamnist_cnn_64.pt`.
- **Test split:** not used.
- **Final validation loss:** 0.8669.
- **Final validation accuracy:** 0.681.
- **Final validation macro recall:** 0.191.
- **Final validation macro F1:** 0.181.
- **Peak validation macro recall during training:** 0.239 at epochs 7 and 8; final-epoch checkpoint retained for the fixed-epoch comparison.

### Validation per-class results

| ID | Class | Precision | Recall | Support |
|---:|---|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 1.000 | 0.030 | 33 |
| 1 | Basal cell carcinoma | 0.250 | 0.019 | 52 |
| 2 | Benign keratosis-like lesions | 0.396 | 0.327 | 110 |
| 3 | Dermatofibroma | 0.000 | 0.000 | 12 |
| 4 | Melanoma | 0.000 | 0.000 | 111 |
| 5 | Melanocytic nevi | 0.711 | 0.961 | 671 |
| 6 | Vascular lesions | 0.000 | 0.000 | 14 |

The 64 × 64 preview has more visible detail, but resolution alone did not improve this unweighted classifier. It still predicted nevi for most examples and missed every validation melanoma. Validation accuracy was 0.681, only slightly above the 0.669 majority-class baseline. Compare the final-epoch results under the same fixed 10-epoch protocol:

| Experiment | Resolution | Loss | Validation accuracy | Macro recall | Macro F1 |
|---|---:|---|---:|---:|---:|
| CNN baseline | 28 × 28 | Unweighted | 0.688 | 0.213 | 0.201 |
| CNN weighted | 28 × 28 | Inverse-frequency weighted | 0.418 | 0.311 | 0.252 |
| CNN baseline | 64 × 64 | Unweighted | 0.681 | 0.191 | 0.181 |

This comparison suggests class imbalance is a stronger issue than input resolution for this small baseline. The 64 × 64 result is not clinical evidence and does not establish that the higher-resolution input is ineffective with other architectures or training choices.

### Confusion matrix

Rows are true labels and columns are predicted labels, ordered by class ID 0 through 6.

```text
[[  1,   0,  11,   0,   0,  19,   0],
 [  0,   1,  12,   0,   0,  39,   0],
 [  0,   1,  36,   0,   0,  73,   0],
 [  0,   0,   0,   0,   0,  12,   0],
 [  0,   0,   5,   0,   0, 106,   0],
 [  0,   0,  26,   0,   0, 645,   0],
[  0,   0,   1,   0,   0,  13,   0]]
```

## Class-weighted CNN at 64 × 64

- **Dataset and architecture:** same official 64 × 64 DermaMNIST splits and `SkinLesionCNN` as the unweighted 64 × 64 run.
- **Run:** 10 epochs, seed 42, batch size 32, Adam learning rate 0.001, MPS device.
- **Training loss:** inverse-frequency weighted cross-entropy using weights computed from training labels only.
- **Validation loss:** unweighted cross-entropy.
- **Checkpoint evaluated:** final epoch (10), `artifacts/dermamnist_cnn_64_weighted.pt`.
- **Test split:** not used.
- **Final validation loss:** 1.4558.
- **Final validation accuracy:** 0.345.
- **Final validation macro recall:** 0.384.
- **Final validation macro F1:** 0.283.
- **Peak validation macro recall during training:** 0.470 at epoch 9; final-epoch checkpoint retained for the fixed-epoch comparison.

### Validation per-class results

| ID | Class | Precision | Recall | Support |
|---:|---|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 0.400 | 0.121 | 33 |
| 1 | Basal cell carcinoma | 0.283 | 0.500 | 52 |
| 2 | Benign keratosis-like lesions | 0.210 | 0.718 | 110 |
| 3 | Dermatofibroma | 0.011 | 0.167 | 12 |
| 4 | Melanoma | 0.250 | 0.243 | 111 |
| 5 | Melanocytic nevi | 0.990 | 0.297 | 671 |
| 6 | Vascular lesions | 0.273 | 0.643 | 14 |

Compared with weighted 28 × 28, the final 64 × 64 model had higher macro recall (0.384 vs 0.311) and macro F1 (0.283 vs 0.252), but lower accuracy (0.345 vs 0.418). It caught 27 of 111 validation melanomas and missed 84. Recall varied by class: it improved for basal cell carcinoma and vascular lesions, but decreased for melanoma, benign keratosis-like lesions, and nevi. This is a different error trade-off, not a reliable diagnostic result.

| Experiment | Resolution | Loss | Validation accuracy | Macro recall | Macro F1 |
|---|---:|---|---:|---:|---:|
| CNN baseline | 28 × 28 | Unweighted | 0.688 | 0.213 | 0.201 |
| CNN weighted | 28 × 28 | Inverse-frequency weighted | 0.418 | 0.311 | 0.252 |
| CNN baseline | 64 × 64 | Unweighted | 0.681 | 0.191 | 0.181 |
| CNN weighted | 64 × 64 | Inverse-frequency weighted | 0.345 | 0.384 | 0.283 |

The comparison above uses final-epoch checkpoints from 10-epoch runs. Macro recall peaked before the final epoch in all four runs. All four configurations have now been rerun with the same checkpoint-selection rule: choose the epoch with the highest validation macro F1. This validation comparison selects a candidate; because validation was used to compare both configurations and epochs, its scores are subject to selection optimism. The test split was reserved for the locked final evaluation recorded below.

### Confusion matrix

Rows are true labels and columns are predicted labels, ordered by class ID 0 through 6.

```text
[[  4,   9,  14,   6,   0,   0,   0],
 [  0,  26,  22,   3,   0,   1,   0],
 [  3,  13,  79,  10,   5,   0,   0],
 [  0,   8,   2,   2,   0,   0,   0],
 [  1,   4,  71,   4,  27,   1,   3],
 [  2,  30, 188, 155,  76, 199,  21],
 [  0,   2,   0,   3,   0,   0,   9]]
```

### Validation-selected checkpoints across configurations

| Experiment | Resolution | Loss | Selected epoch | Validation accuracy | Macro recall | Macro F1 |
|---|---:|---|---:|---:|---:|---:|
| CNN baseline | 28 × 28 | Unweighted | 8 | 0.684 | 0.265 | 0.232 |
| CNN weighted | 28 × 28 | Inverse-frequency weighted | 5 | 0.480 | 0.370 | 0.302 |
| CNN baseline | 64 × 64 | Unweighted | 8 | 0.690 | 0.239 | 0.231 |
| CNN weighted | 64 × 64 | Inverse-frequency weighted | 6 | 0.475 | 0.444 | 0.341 |

The weighted 64 × 64 model is the candidate because it has the highest validation macro F1 under the stated selection rule. Its per-class results are below. The candidate's one-time final test evaluation is recorded at the end of this log and is not used to adjust the model.

The weighted 64 × 64 checkpoint was selected at epoch 6 with validation macro F1 0.341. Re-evaluating it on the same validation split gave accuracy 0.475, macro recall 0.444, and macro F1 0.341. Because the validation split selected the epoch and is also used for this report, these figures are subject to selection optimism.

| ID | Class | Precision | Recall | Support |
|---:|---|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 0.123 | 0.545 | 33 |
| 1 | Basal cell carcinoma | 0.250 | 0.538 | 52 |
| 2 | Benign keratosis-like lesions | 0.296 | 0.427 | 110 |
| 3 | Dermatofibroma | 0.125 | 0.083 | 12 |
| 4 | Melanoma | 0.300 | 0.712 | 111 |
| 5 | Melanocytic nevi | 0.990 | 0.444 | 671 |
| 6 | Vascular lesions | 0.357 | 0.357 | 14 |

For melanoma, the selected checkpoint found 79 of 111 validation cases and missed 32. It predicted melanoma 263 times, of which 184 were false positives. A higher recall therefore came with low precision. This remains a weak educational prototype, not a basis for clinical decisions.

## Locked final test evaluation

**Dataset limitation identified after this evaluation:** A 2025 peer-reviewed data-quality audit found lesion overlap across the official DermaMNIST partitions, including 886 train–test image overlaps involving 641 lesions and 128 validation–test image overlaps involving 113 lesions. The metrics below remain the recorded one-time evaluation of this checkpoint, but they are not an independent estimate on unseen lesions and may be optimistic. The overlapping validation/test lesions also mean checkpoint selection and final evaluation are not fully independent. These results were not used for model selection, and must not be used to tune this candidate. See the [data card](data-card.md) for the source and detailed overlap counts.

- **Checkpoint:** `artifacts/dermamnist_cnn_64_weighted_best_macro_f1.pt`, selected at epoch 6 using validation macro F1.
- **Test split:** evaluated once after model selection; no model or threshold changes were made from these results.
- **Test loss:** 1.3478.
- **Test accuracy:** 0.473.
- **Test macro recall:** 0.424.
- **Test macro F1:** 0.333.

| ID | Class | Precision | Recall | Support |
|---:|---|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 0.113 | 0.485 | 66 |
| 1 | Basal cell carcinoma | 0.265 | 0.563 | 103 |
| 2 | Benign keratosis-like lesions | 0.289 | 0.418 | 220 |
| 3 | Dermatofibroma | 0.133 | 0.087 | 23 |
| 4 | Melanoma | 0.268 | 0.605 | 223 |
| 5 | Melanocytic nevi | 0.973 | 0.462 | 1,341 |
| 6 | Vascular lesions | 0.345 | 0.345 | 29 |

The test accuracy is below the 0.669 majority-class baseline. For melanoma, the model identified 135 of 223 cases, missed 88, and made 368 false-positive melanoma predictions (precision 0.268). Per-class errors remain substantial. Because lesions overlap between the official train and test partitions, these scores may be optimistic and should not be described as performance on independent unseen lesions. These benchmark results do not support clinical use. The test result is recorded and must not guide further tuning of this candidate.

### Test confusion matrix

Rows are true labels and columns are predicted labels, ordered by class ID 0 through 6.

```text
[[ 32,  20,   6,   0,   4,   3,   1],
 [ 23,  58,  15,   0,   4,   0,   3],
 [ 36,  31,  92,   1,  52,   4,   4],
 [  8,   7,   4,   2,   0,   2,   0],
 [ 21,  12,  44,   0, 135,   7,   4],
 [161,  80, 155,  11, 307, 620,   7],
 [  3,  11,   2,   1,   1,   1,  10]]
```

## DermaMNIST-C weighted CNN candidate (validation-selected)

- **Dataset:** DermaMNIST-C, 28 × 28 RGB; authors' corrected lesion-disjoint splits.
- **Dataset file:** `data/corrected/dermamnist_corrected_28.npz` (local only; ignored by Git).
- **Run:** 10 epochs, seed 42, batch size 32, Adam learning rate 0.001, MPS device.
- **Training loss:** inverse-frequency weighted cross-entropy, weights calculated from the corrected training split only.
- **Checkpoint rule:** highest validation macro F1 across the 10 epochs.
- **Selected checkpoint:** `artifacts/dermamnist_corrected_cnn_28_weighted_best_macro_f1.pt`, epoch 10.
- **Validation loss:** 0.8559.
- **Validation accuracy:** 0.693.
- **Validation macro recall:** 0.568.
- **Validation macro F1:** 0.408.
- **Test split:** not loaded or evaluated during training or candidate selection.

### Validation per-class results

| ID | Class | Precision | Recall | Support |
|---:|---|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 0.162 | 0.316 | 19 |
| 1 | Basal cell carcinoma | 0.262 | 0.500 | 22 |
| 2 | Benign keratosis-like lesions | 0.483 | 0.280 | 50 |
| 3 | Dermatofibroma | 0.077 | 0.400 | 5 |
| 4 | Melanoma | 0.224 | 0.864 | 22 |
| 5 | Melanocytic nevi | 0.994 | 0.757 | 448 |
| 6 | Vascular lesions | 0.462 | 0.857 | 7 |

The model identified 19 of 22 validation melanomas and missed 3, while making 66 false-positive melanoma predictions (precision 0.224). The validation accuracy of 0.693 is below the majority-class baseline of 448 / 573 = 0.782. Macro F1 and macro recall capture some performance on minority classes that accuracy hides, but the small supports make the per-class estimates unstable. The reported validation metrics also selected the checkpoint and are therefore subject to selection optimism. Do not compare these numbers directly with the old model's metrics: it used the original, overlapping partitions and different samples.

This checkpoint is the candidate for a one-time evaluation on the corrected test split. No threshold or model changes are planned from those test results.

### Validation confusion matrix

Rows are true labels and columns are predicted labels, ordered by class ID 0 through 6.

```text
[[  6,   6,   1,   1,   5,   0,   0],
 [  8,  11,   2,   1,   0,   0,   0],
 [  7,  11,  14,   2,  14,   2,   0],
 [  0,   3,   0,   2,   0,   0,   0],
 [  2,   0,   0,   0,  19,   0,   1],
 [ 14,  11,  12,  19,  47, 339,   6],
 [  0,   0,   0,   1,   0,   0,   6]]
```

## DermaMNIST-C one-time test evaluation

- **Checkpoint:** `artifacts/dermamnist_corrected_cnn_28_weighted_best_macro_f1.pt`, selected at epoch 10 by validation macro F1.
- **Dataset:** corrected DermaMNIST-C 28 × 28 split; the file checksum was verified before evaluation.
- **Test split:** loaded and evaluated once after candidate selection. No model, epoch, threshold, or preprocessing changes were made from these results.
- **Test loss:** 0.8883.
- **Test accuracy:** 0.676.
- **Test macro recall:** 0.551.
- **Test macro F1:** 0.400.

| ID | Class | Precision | Recall | Support |
|---:|---|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 0.188 | 0.371 | 35 |
| 1 | Basal cell carcinoma | 0.293 | 0.659 | 44 |
| 2 | Benign keratosis-like lesions | 0.461 | 0.333 | 105 |
| 3 | Dermatofibroma | 0.096 | 0.625 | 8 |
| 4 | Melanoma | 0.200 | 0.543 | 70 |
| 5 | Melanocytic nevi | 0.980 | 0.738 | 948 |
| 6 | Vascular lesions | 0.370 | 0.588 | 17 |

The test accuracy of 0.676 is below the majority-class baseline of 948 / 1,227 = 0.773. For melanoma, the model identified 38 of 70 cases and missed 32. It predicted melanoma 190 times, so 152 predictions were false positives (precision 0.200). The test macro F1 is close to the selected validation macro F1, but this single small benchmark does not establish clinical performance, patient-level generalization, or external validity. Authors report that DermaMNIST-C corrects lesion overlap; this project has not independently audited the identity grouping. Do not change the model or thresholds based on this test result.

### Test confusion matrix

Rows are true labels and columns are predicted labels, ordered by class ID 0 through 6.

```text
[[ 13,  12,   1,   3,   4,   2,   0],
 [  8,  29,   2,   0,   2,   0,   3],
 [ 11,  18,  35,   5,  30,   4,   2],
 [  1,   0,   0,   5,   0,   2,   0],
 [ 11,   0,  13,   1,  38,   6,   1],
 [ 25,  34,  25,  37, 116, 700,  11],
 [  0,   6,   0,   1,   0,   0,  10]]
```
