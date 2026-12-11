# DermaMNIST data card

## Summary

- **Purpose in this project:** educational training and evaluation of a seven-class image classifier.
- **Source:** DermaMNIST in the MedMNIST collection, based on HAM10000.
- **Modality and shape:** RGB dermatoscopic images standardized to 28 × 28 pixels; loaded array shape is `(N, 28, 28, 3)`.
- **Observed package version:** MedMNIST 3.0.2.
- **Intended use boundary:** benchmark and educational use only. MedMNIST states that its data are not intended for clinical use.
- **License:** DermaMNIST is listed as CC BY-NC 4.0. Review the license and intended public use before distributing a trained model or public demo. This project does not include the downloaded dataset in Git.

## Class mapping and observed split counts

| ID | Class | Train | Validation | Test |
|---:|---|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 228 (3.3%) | 33 (3.3%) | 66 (3.3%) |
| 1 | Basal cell carcinoma | 359 (5.1%) | 52 (5.2%) | 103 (5.1%) |
| 2 | Benign keratosis-like lesions | 769 (11.0%) | 110 (11.0%) | 220 (11.0%) |
| 3 | Dermatofibroma | 80 (1.1%) | 12 (1.2%) | 23 (1.1%) |
| 4 | Melanoma | 779 (11.1%) | 111 (11.1%) | 223 (11.1%) |
| 5 | Melanocytic nevi | 4,693 (67.0%) | 671 (66.9%) | 1,341 (66.9%) |
| 6 | Vascular lesions | 99 (1.4%) | 14 (1.4%) | 29 (1.4%) |
| **Total** |  | **7,007** | **1,003** | **2,005** |

Counts were read locally with `scripts/inspect_dataset.py`; the images themselves are downloaded under `data/` and ignored by Git.

## Important limitations

- The class distribution is strongly imbalanced: melanocytic nevi account for about two-thirds of each split. A majority-class prediction would achieve about 67% accuracy while recalling none of the other classes.
- The 28 × 28 resolution is useful for lightweight experimentation but omits detail available in clinical images and limits conclusions about image quality and deployment.
- Visual inspection of one training image per class confirmed substantial pixelation at 28 × 28. Use this version for the first lightweight pipeline and baseline; assess a higher-resolution version before building the Grad-CAM demo.
- The official MedMNIST split is an image split, not a patient- or lesion-disjoint split. A 2025 peer-reviewed data-quality audit found that 1,006 of the 7,470 unique HAM10000 lesions occur in more than one DermaMNIST partition. It reports 886 train–test image overlaps involving 641 lesions, 440 train–validation overlaps involving 332 lesions, and 128 validation–test overlaps involving 113 lesions; 40 lesions appear in all three partitions. This is lesion-level leakage, and it means results from this benchmark may overstate generalization to unseen lesions. Patient-level separation is not established by this project.
- Benchmark performance does not establish clinical validity, safety, or generalization to other devices, populations, or care settings.

## Evaluation implications

Keep the provided arrays separate in code, but disclose that lesions overlap across those partitions. The test score already recorded in the experiment log is a one-time evaluation of the candidate, not an independent estimate on unseen lesions; do not tune from it. A future, separately defined experiment should use lesion-disjoint partitions and its own model-selection process. Report per-class sensitivity/recall, macro-averaged metrics, a confusion matrix, and overall accuracy together. Do not infer clinical safety from a heatmap or confidence score.

## Corrected split for the next experiment

- **Dataset:** DermaMNIST-C, the corrected release accompanying Abhishek et al. (2025).
- **Local path:** `data/corrected/dermamnist_corrected_28.npz` (ignored by Git).
- **Resolution and format:** 28 × 28 RGB arrays, `uint8` pixels from 0 to 255.
- **Verified MD5:** `96e2862980877d45d9cacb5c25de6950`.
- **License:** CC BY-NC 4.0; do not commit the data, and review license implications before commercial use or distributing a model.
- **Split counts:** 8,215 train; 573 validation; 1,227 test.
- **Class counts, train / validation / test:**

| ID | Class | Train | Validation | Test |
|---:|---|---:|---:|---:|
| 0 | Actinic keratoses and intraepithelial carcinoma | 273 | 19 | 35 |
| 1 | Basal cell carcinoma | 448 | 22 | 44 |
| 2 | Benign keratosis-like lesions | 944 | 50 | 105 |
| 3 | Dermatofibroma | 102 | 5 | 8 |
| 4 | Melanoma | 1,021 | 22 | 70 |
| 5 | Melanocytic nevi | 5,309 | 448 | 948 |
| 6 | Vascular lesions | 118 | 7 | 17 |

The authors report that this corrected version eliminates cross-partition lesion overlap by moving images of lesions found in the training partition into training. It is lesion-disjoint according to that correction, but this project has not independently audited the split and does not establish patient-level separation or external validity. The validation split has only 22 melanoma, five dermatofibroma, and seven vascular-lesion examples, so per-class validation metrics will be noisy. The test split has 70 melanoma examples and even smaller supports for rare classes. Results from this new 28 × 28 experiment must be reported separately from the earlier experiment on the original split.

## References

- [Official MedMNIST v2 page](https://medmnist.com/v2)
- [Official MedMNIST+ resolution variants and files](https://zenodo.org/records/10519652)
- [Official MedMNIST class mapping and dataset metadata](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)
- [MedMNIST v2 paper](https://www.nature.com/articles/s41597-022-01721-8)
- [Abhishek et al., Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets, Scientific Data (2025)](https://www.nature.com/articles/s41597-025-04382-5)
- [DermaMNIST-C data release on Zenodo](https://zenodo.org/records/12739457)
