# Explainable skin lesion classifier

An educational machine-learning project for seven-class skin-lesion image classification with PyTorch and Grad-CAM. This repository is a learning prototype, not a medical device or clinical decision tool.

## Project status

The repository includes a seven-class CNN baseline, validation metrics, a locked test evaluation, Grad-CAM tools, and a local Streamlit demo. This is an educational prototype; it is not intended for diagnosis or clinical decisions.

## Intended use and limitations

The prototype is for learning and model inspection. It is not intended to diagnose, screen, recommend treatment, or support patient care. Its initial dataset, DermaMNIST, contains small 28 × 28 benchmark images; results on it do not establish clinical performance. See [the project brief](docs/project-brief.md) for scope, assumptions, and early hazards.

## Repository layout

```text
.
├── .github/workflows/    # Continuous integration
├── app.py                # Local Streamlit demo
├── data/                 # Downloaded datasets (not committed)
├── docs/                 # Scope, risk, evaluation, and provenance records
├── examples/             # Small, licensed manual upload fixtures
├── scripts/              # Training, evaluation, and inspection commands
├── src/xai_derma/        # Reusable application and ML code
├── tests/                # Synthetic-input unit tests
└── README.md
```

## Development setup

The development environment is macOS 15.1 on Apple M3 with 16 GB memory, using Python 3.13 and VS Code 1.147.0. PyTorch uses MPS when available.

Install the project and dependencies in its virtual environment:

```bash
python -m pip install -e .
```

Run the code-quality check and unit tests locally with:

```bash
python -m pip install -r requirements-test.txt
python -m ruff check .
python -m pytest -q
```

GitHub Actions runs Ruff and the unit tests on pushes and pull requests. The tests cover generated-image preprocessing, temporary synthetic checkpoints, and Grad-CAM output. The CI job installs CPU-only PyTorch and does not download the dataset or model checkpoint.

The Streamlit app loads `artifacts/dermamnist_corrected_cnn_28_weighted_best_macro_f1.pt`. Download the corrected dataset as described in the [data card](docs/data-card.md), then recreate the candidate from its training and validation splits with:

```bash
python scripts/train_baseline.py --size 28 --weighted --dataset-file data/corrected/dermamnist_corrected_28.npz
```

This command trains and selects using the corrected training and validation splits. The corrected test evaluation was already performed once; do not rerun it to tune or select a model.

Run the local demo with:

```bash
streamlit run app.py
```

## Reproducibility and version control

Use Git to record small, meaningful milestones. Do not commit downloaded data, credentials, virtual environments, caches, or large trained model files. Dataset sources, checksums, and local artifact paths are recorded in the project documentation.

Generate a provenance snapshot for the locally recreated selected model after committing the source revision you want it to identify:

```bash
python scripts/write_reproducibility_record.py
```

This writes [`docs/reproducibility-record.json`](docs/reproducibility-record.json) with the source Git revision, Python and package versions, full `pip freeze` snapshot, training configuration from the checkpoint, and SHA-256 hashes for the checkpoint and dataset. The checkpoint remains ignored by Git; the recorded hash lets a reviewer verify a separately supplied or recreated file. The environment snapshot is not a portable lockfile, and a fixed seed does not guarantee bit-for-bit retraining on different hardware or library versions.

## Performance and limitations

The original-split candidate achieved test macro-F1 0.333, melanoma recall 0.605, and precision 0.268. It missed 88 of 223 melanoma examples, but a published audit found lesion overlap across those official splits, so its metrics may be optimistic. The current app uses the corrected-split 28 × 28 candidate: test macro-F1 0.400, melanoma recall 0.543, precision 0.200; it missed 32 of 70 melanomas and made 152 false-positive melanoma predictions. Accuracy (0.676) was below the corrected test split's majority-class baseline (0.773). These small benchmark results do not support clinical use. See the [experiment log](docs/experiment-log.md) and [data card](docs/data-card.md).

The app does not detect non-dermatoscopic or low-quality images or out-of-distribution inputs. The app uses the authors' corrected lesion-disjoint split, but patient-level separation and external validity are not established. Grad-CAM is a coarse visualization and is not proof of model reasoning or a safety control. See [the Grad-CAM notes](docs/xai-notes.md).

## Risk and software verification

The [preliminary risk analysis](docs/risk-analysis.md) records prototype hazards, controls, evidence, and gaps. The [software requirements and verification plan](docs/software-requirements.md) links those risks to observable app behaviors and records manual UI checks and source inspection. This is learning documentation, not comprehensive software verification or evidence of clinical safety or regulatory conformity.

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

The weighted 28 × 28 candidate was selected at epoch 10 with validation macro-F1 0.408. Its melanoma recall was 0.864 (19 of 22 cases), with precision 0.224; accuracy was 0.693, below the validation majority-class baseline of 0.782. Validation selected the checkpoint, and small class supports make those estimates unstable. The corrected test split has now been evaluated once; its results are recorded in [the experiment log](docs/experiment-log.md) and must not be used to tune this candidate.

Run the one-time evaluation on the corrected test split only after candidate selection:

```bash
python scripts/evaluate_corrected_test.py
```

This script verifies the dataset checksum and loads only the corrected test split. Do not tune the model or thresholds from its results.

Check whether Grad-CAM maps change when model weights are randomized. This compares maps across all 22 melanoma images in corrected validation and does not load test data:

```bash
python scripts/check_gradcam_randomization.py
```

The script reports median, mean, and range of Spearman correlations, plus a representative overlay grid. The randomization check is a sanity check on explanation dependence, not proof of faithfulness or clinical usefulness. See [the XAI notes](docs/xai-notes.md).

## License and dataset

This repository is public, but it does not currently include a `LICENSE` file for the project source, so no code-reuse license has been stated. The dataset has separate terms: DermaMNIST is listed as CC BY-NC 4.0 in the [data card](docs/data-card.md). No dataset images or trained weights are tracked by Git. See the [official MedMNIST documentation](https://medmnist.com/v2) and the [project brief](docs/project-brief.md).
