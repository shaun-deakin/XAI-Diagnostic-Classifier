# Explainable skin lesion classifier

An educational machine-learning project for seven-class skin-lesion image classification with PyTorch and Grad-CAM. This repository is a learning prototype, not a medical device or clinical decision tool.

## Project status

The repository includes a seven-class CNN baseline, validation metrics, a locked test evaluation, Grad-CAM tools, and a local Streamlit demo. This is an educational prototype; it is not intended for diagnosis or clinical decisions.

## Intended use and limitations

The prototype is for learning and model inspection. It is not intended to diagnose, screen, recommend treatment, or support patient care. Its initial dataset, DermaMNIST, contains small 28 × 28 benchmark images; results on it do not establish clinical performance. See [the project brief](docs/project-brief.md) for scope, assumptions, and early hazards.

## Repository layout

```text
.
├── data/                 # Downloaded datasets (not committed)
├── docs/                 # Scope, risk, and evaluation documentation
├── notebooks/            # Exploratory work
├── src/xai_derma/         # Reusable application and ML code
└── README.md
```

## Development setup

The development environment is macOS 15.1 on Apple M3 with 16 GB memory, using Python 3.13 and VS Code 1.147.0. PyTorch uses MPS when available.

Install the project and dependencies in its virtual environment:

```bash
python -m pip install -e .
```

The Streamlit app expects the selected checkpoint under the ignored `artifacts/` directory. Recreate it from the documented training data and configuration with:

```bash
python scripts/train_baseline.py --size 64 --weighted
```

Run the local demo with:

```bash
streamlit run app.py
```

## Reproducibility and version control

Use Git to record small, meaningful milestones. Do not commit downloaded data, credentials, virtual environments, caches, or large trained model files. Dataset download instructions and model artifact handling will be documented before those files are created.

## Performance and limitations

On the provided DermaMNIST test array, the selected candidate achieved macro-F1 0.333, melanoma recall 0.605, and melanoma precision 0.268. It missed 88 of 223 melanoma examples; accuracy (0.473) was below the majority-class baseline (0.669). A published data-quality audit found lesion overlap across the official splits, so these metrics are not an independent estimate on unseen lesions and may be optimistic. See [the experiment log](docs/experiment-log.md) and [data card](docs/data-card.md). They do not support clinical use.

The app does not detect non-dermatoscopic or low-quality images or out-of-distribution inputs. DermaMNIST's official partitions have published lesion overlap. Grad-CAM is a coarse visualization and is not proof of model reasoning or a safety control. See [the Grad-CAM notes](docs/xai-notes.md).

## Lesion-disjoint experiment

The original MedMNIST split has a documented same-lesion overlap. A corrected 28 × 28 release is stored locally at `data/corrected/dermamnist_corrected_28.npz` and is ignored by Git. Its source, checksum, license, split sizes, and limitations are recorded in the [data card](docs/data-card.md).

Inspect the corrected archive:

```bash
python scripts/inspect_dataset.py --dataset-file data/corrected/dermamnist_corrected_28.npz
```

Train a fresh weighted 28 × 28 candidate and select an epoch using the corrected validation split:

```bash
python scripts/train_baseline.py --size 28 --weighted --dataset-file data/corrected/dermamnist_corrected_28.npz
```

The checkpoint records the dataset path, and validation evaluation will load that same archive:

```bash
python scripts/evaluate_validation.py --checkpoint dermamnist_corrected_cnn_28_weighted_best_macro_f1.pt
```

The corrected validation split is small, especially for rare classes. Do not compare its validation score directly with the old model's score as if only the split had changed; the clean experiment uses different samples and a smaller validation set. The corrected test split was not opened during training or validation and is reserved for a one-time evaluation of the selected candidate.

The weighted 28 × 28 candidate is selected at epoch 10 with validation macro-F1 0.408. Its melanoma recall is 0.864 (19 of 22 cases), with precision 0.224; its 0.693 accuracy is below the validation majority-class baseline of 0.782. These validation metrics selected the checkpoint, and the small class supports make them unstable. The locked test evaluation is pending; see [the experiment log](docs/experiment-log.md).

Run the one-time evaluation on the corrected test split only after candidate selection:

```bash
python scripts/evaluate_corrected_test.py
```

This script verifies the dataset checksum and loads only the corrected test split. Do not tune the model or thresholds from its results.

## License and dataset

The project license and dataset license/usage conditions must be reviewed before public release. DermaMNIST is listed as CC BY-NC 4.0. No dataset images or trained weights are tracked by Git. See the [official MedMNIST documentation](https://medmnist.com/v2) and the [project brief](docs/project-brief.md).
