"""Write a JSON provenance snapshot for a trained project checkpoint."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    "artifacts/dermamnist_corrected_cnn_28_weighted_best_macro_f1.pt"
)
DEFAULT_OUTPUT = "docs/reproducibility-record.json"
RELEVANT_PACKAGES = (
    "torch",
    "torchvision",
    "monai",
    "medmnist",
    "numpy",
    "Pillow",
    "streamlit",
    "pytest",
)


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest without reading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_snapshot() -> dict:
    """Capture the source revision and whether it had uncommitted changes."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_DIR, text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=PROJECT_DIR, text=True
    )
    return {"revision": revision, "worktree_clean_before_record": not bool(status)}


def installed_package_versions() -> dict[str, str | None]:
    versions = {}
    for package in RELEVANT_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def make_record(checkpoint_path: Path) -> dict:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    required_keys = (
        "model_name",
        "dataset_name",
        "num_classes",
        "image_size",
        "seed",
        "epochs",
        "batch_size",
        "learning_rate",
        "loss",
        "checkpoint_kind",
        "selected_epoch",
        "selection_metric",
        "selection_value",
    )
    missing_keys = [key for key in required_keys if key not in checkpoint]
    if missing_keys:
        raise ValueError(
            "Checkpoint is missing reproducibility metadata: "
            + ", ".join(missing_keys)
        )

    dataset_relative_path = checkpoint.get("dataset_file")
    dataset_path = PROJECT_DIR / dataset_relative_path if dataset_relative_path else None
    dataset_record = None
    if dataset_path is not None:
        dataset_record = {
            "path": dataset_relative_path,
            "exists": dataset_path.is_file(),
            "sha256": sha256_file(dataset_path) if dataset_path.is_file() else None,
        }

    checkpoint_relative_path = checkpoint_path.relative_to(PROJECT_DIR)
    configuration = {
        key: checkpoint[key]
        for key in (
            "model_name",
            "dataset_name",
            "dataset_file",
            "num_classes",
            "image_size",
            "training_device",
            "seed",
            "epochs",
            "batch_size",
            "learning_rate",
            "loss",
            "class_weights",
            "checkpoint_kind",
            "selected_epoch",
            "selection_metric",
            "selection_value",
        )
        if key in checkpoint
    }
    configuration["optimizer"] = {
        "name": "Adam",
        "basis": "scripts/train_baseline.py at the recorded source revision",
    }
    configuration["selection_policy"] = (
        "Keep the epoch with the highest validation macro-F1; the test split "
        "was not used for model selection."
    )
    if "training_device" not in configuration:
        configuration["training_device"] = {
            "value": "mps",
            "basis": "docs/experiment-log.md records MPS for this legacy checkpoint; the checkpoint itself predates the training_device metadata field.",
        }

    pip_freeze = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"],
        cwd=PROJECT_DIR,
        text=True,
    ).splitlines()

    return {
        "record_schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": git_snapshot(),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "mps_available_when_record_generated": torch.backends.mps.is_available(),
        },
        "dependencies": {
            "direct_package_versions": installed_package_versions(),
            "pip_freeze": pip_freeze,
            "note": "Environment snapshot; not a cross-platform lockfile.",
        },
        "training_configuration": configuration,
        "dataset": dataset_record,
        "checkpoint": {
            "path": checkpoint_relative_path.as_posix(),
            "size_bytes": checkpoint_path.stat().st_size,
            "sha256": sha256_file(checkpoint_path),
        },
        "reproducibility_limits": [
            "A fixed random seed was recorded, but deterministic algorithms were not enabled; exact retraining equality is not guaranteed.",
            "The manifest identifies the local checkpoint and source revision; the checkpoint itself is excluded from Git and must be recreated from the documented dataset and training command.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(DEFAULT_CHECKPOINT),
        help="checkpoint path relative to the project root",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(DEFAULT_OUTPUT),
        help="output JSON path relative to the project root",
    )
    args = parser.parse_args()

    checkpoint_path = (
        args.checkpoint
        if args.checkpoint.is_absolute()
        else PROJECT_DIR / args.checkpoint
    )
    output_path = (
        args.output if args.output.is_absolute() else PROJECT_DIR / args.output
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    record = make_record(checkpoint_path)
    output_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote reproducibility record: {output_path}")
    print(f"Source revision: {record['source']['revision']}")
    print(f"Checkpoint SHA-256: {record['checkpoint']['sha256']}")
    if record["dataset"] is not None:
        print(f"Dataset SHA-256: {record['dataset']['sha256']}")


if __name__ == "__main__":
    main()
