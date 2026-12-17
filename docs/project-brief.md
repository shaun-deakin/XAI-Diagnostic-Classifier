# Project brief: explainable skin-lesion image classifier

**Status:** Implemented educational prototype with documented limitations; not a clinical product.

## 1. Intended use

This software is an educational research prototype for exploring image classification and model interpretability. It accepts a single dermatoscopic image and returns scores for the seven DermaMNIST classes, alongside a Grad-CAM visualization for model inspection.

It is intended for use by the project author and learners evaluating machine-learning behavior. It is not intended to diagnose a patient, screen a population, recommend treatment, or support clinical decisions. A clinician should not use its output to change care.

## 2. Inputs, outputs, and boundaries

- **Input:** one PNG or JPEG image up to 10 MB. The interface asks for a dermatoscopic image, but it does not verify modality or image quality.
- **Output:** one score per model class, the highest-scoring class, and a Grad-CAM overlay associated with that prediction.
- **Out of scope:** non-dermatoscopic photos, multiple images or patient history, urgency assessment, treatment recommendations, and autonomous clinical use.
- **Failure behavior to design:** reject unreadable or unsupported files; communicate that unfamiliar image types and poor image quality can make outputs unreliable.

## 3. Data and evaluation plan

The initial learning dataset was the official MedMNIST DermaMNIST split, derived from HAM10000 and standardized to 28 × 28 pixels. A 2025 data-quality audit found lesion overlap across those partitions, so the recorded test results are not an independent estimate on unseen lesions and may be optimistic. We have downloaded the authors' corrected DermaMNIST-C 28 × 28 release for a new experiment with fresh model selection and a separately reserved test set. The corrected split is reported as lesion-disjoint, but patient-level separation and external validity are not established. The small images still limit conclusions about real-world image quality and clinical use.

We will report more than overall accuracy: per-class sensitivity/recall and precision, confusion matrix, macro-averaged metrics, and calibration or confidence limitations. Results describe this benchmark only; they do not establish clinical performance.

## 4. Early hazards to examine

| Hazard | Example harm or failure | Initial design / evaluation question |
|---|---|---|
| False reassurance | A malignant lesion is assigned a benign-looking class | How do per-class sensitivity and error examples expose this? |
| Dataset mismatch or bias | Performance differs for images or populations unlike the benchmark | What subgroup and external-validation evidence is missing? |
| Poor-quality or unsupported input | Scores are returned for a blurry, cropped, or non-dermatoscopic image | Can the interface detect basic input problems and state its limits? |
| Misread heatmap | A user treats Grad-CAM as proof of correct reasoning | How do we label and explain it as a model-inspection visualization? |
| Automation bias | A user defers to a confident-looking score | How do we prevent clinical-use framing and communicate uncertainty? |

These are preliminary learning notes, not a completed ISO 14971 risk-management file or a claim of IEC 62304 classification. Those depend on the product's defined intended use and applicable regulatory analysis.

See the [preliminary risk analysis](risk-analysis.md) for a traceable learning exercise. It does not establish clinical safety or regulatory conformity.

See the [prototype software requirements and verification record](software-requirements.md) for observable app behaviors traced to those risks, manual UI evidence, and automated test coverage. This evidence is limited and does not establish comprehensive verification.

## 5. Project decisions

- **Task:** seven-class lesion classification.
- **Development environment:** macOS 15.1, Apple M3 with 16 GB memory, and Visual Studio Code 1.147.0; Python 3.13 in a virtual environment.
- **Version control:** Git locally, with the project hosted on GitHub. Keep downloaded data and model artifacts out of Git; commit source, configuration, documentation, and small reproducible outputs.
- **Framework choice:** Python and PyTorch for the first implementation. We will decide where MONAI adds value after the basic data and model pipeline is clear.
- **Hardware:** Apple M3 with 16 GB memory; local training uses PyTorch MPS when available.

## 6. Learning and evidence plan

Work in small steps and commit each coherent milestone. The commit history should show the reasoning and engineering decisions: project scope, reproducible data loading, baseline model, evaluation, Grad-CAM, risk documentation, and demo interface. Never commit patient data, downloaded datasets, credentials, or large generated model files.

## Dataset reference

- [Official MedMNIST v2 dataset page](https://medmnist.com/v2)
- [MedMNIST v2 paper](https://www.nature.com/articles/s41597-022-01721-8)
