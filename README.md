# Explainable skin lesion classifier

An educational machine-learning project for seven-class skin-lesion image classification with PyTorch and Grad-CAM. This repository is a learning prototype, not a medical device or clinical decision tool.

## Project status

We are starting with project scope and reproducible setup. The model, evaluation, and demo will be added in small, documented milestones.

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

The development environment is macOS 15.1 with VS Code 1.147.0. Python and dependency versions will be pinned in a later setup milestone after checking the machine architecture and available acceleration.

## Reproducibility and version control

Use Git to record small, meaningful milestones. Do not commit downloaded data, credentials, virtual environments, caches, or large trained model files. Dataset download instructions and model artifact handling will be documented before those files are created.

## License and dataset

The project license and dataset license/usage conditions must be reviewed before public release. See the [official MedMNIST documentation](https://medmnist.com/v2) and the [project brief](docs/project-brief.md).
