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
- This summary does not establish whether the provided splits are patient-level or independent by patient. Do not claim patient-level separation until the dataset metadata and split construction have been verified.
- Benchmark performance does not establish clinical validity, safety, or generalization to other devices, populations, or care settings.

## Evaluation implications

Keep the provided training, validation, and test splits separate. Use the validation split for model and threshold choices; reserve the test split for final evaluation. Report per-class sensitivity/recall, macro-averaged metrics, a confusion matrix, and overall accuracy together. Compare a majority-class baseline with an unweighted model and, later, a class-weighted approach. Do not infer clinical safety from a heatmap or confidence score.

## References

- [Official MedMNIST v2 page](https://medmnist.com/v2)
- [Official MedMNIST+ resolution variants and files](https://zenodo.org/records/10519652)
- [Official MedMNIST class mapping and dataset metadata](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)
- [MedMNIST v2 paper](https://www.nature.com/articles/s41597-022-01721-8)
