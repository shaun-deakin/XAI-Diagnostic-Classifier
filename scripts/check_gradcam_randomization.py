"""Check whether Grad-CAM maps change when model weights are randomized."""

from copy import deepcopy
from pathlib import Path

import torch
from medmnist import INFO
from torchvision.utils import make_grid, save_image

from xai_derma.data import make_dataloaders
from xai_derma.explainability import GradCAM, overlay_heatmap
from xai_derma.models import SkinLesionCNN


CHECKPOINT_NAME = "dermamnist_corrected_cnn_28_weighted_best_macro_f1.pt"
TARGET_CLASS = 4
RANDOMIZATION_STAGES = (
    ("classifier", ("classifier",)),
    ("final convolution", ("features.6",)),
    ("middle convolution", ("features.3",)),
    ("first convolution", ("features.0",)),
)


def _rankdata(values: torch.Tensor) -> torch.Tensor:
    """Return average ranks, assigning tied values their mean rank."""
    values = values.flatten().to(torch.float64)
    sorted_values, order = torch.sort(values, stable=True)
    ranks = torch.empty_like(values)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        average_rank = (start + end - 1) / 2
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


def spearman_correlation(left: torch.Tensor, right: torch.Tensor) -> float:
    """Compute Spearman correlation between two heatmaps."""
    left_ranks = _rankdata(left)
    right_ranks = _rankdata(right)
    left_ranks -= left_ranks.mean()
    right_ranks -= right_ranks.mean()
    denominator = left_ranks.norm() * right_ranks.norm()
    if denominator <= 1e-12:
        return float("nan")
    return float(torch.dot(left_ranks, right_ranks) / denominator)


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    checkpoint_path = project_dir / "artifacts" / CHECKPOINT_NAME
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("dataset_name") != "DermaMNIST-C":
        raise ValueError("Expected the corrected DermaMNIST-C checkpoint.")

    loaders = make_dataloaders(
        project_dir / "data",
        batch_size=32,
        size=checkpoint["image_size"],
        splits=("val",),
        npz_path=project_dir / checkpoint["dataset_file"],
    )

    image = None
    for images, labels in loaders["val"]:
        matching = torch.where(labels == TARGET_CLASS)[0]
        if len(matching):
            image = images[matching[0] : matching[0] + 1]
            break
    if image is None:
        raise RuntimeError("No melanoma image was found in the validation split.")

    trained_model = SkinLesionCNN(num_classes=checkpoint["num_classes"])
    trained_model.load_state_dict(checkpoint["model_state_dict"])
    trained_model.eval()

    trained_cam = GradCAM(trained_model, trained_model.features[6])
    reference_map, reference_logits, _ = trained_cam.generate(
        image, target_class=TARGET_CLASS
    )
    trained_cam.close()
    trained_model.zero_grad(set_to_none=True)
    predicted_class = int(reference_logits.argmax(dim=1).item())
    predicted_score = float(torch.softmax(reference_logits, dim=1)[0, predicted_class])

    heatmaps = [("trained model", reference_map)]
    torch.manual_seed(42)
    randomized_model = deepcopy(trained_model)
    randomized_modules = dict(randomized_model.named_modules())

    for stage_name, layers_to_randomize in RANDOMIZATION_STAGES:
        for module_name in layers_to_randomize:
            randomized_modules[module_name].reset_parameters()

        randomized_cam = GradCAM(
            randomized_model,
            randomized_model.features[6],
        )
        heatmap, _, _ = randomized_cam.generate(image, target_class=TARGET_CLASS)
        randomized_cam.close()
        correlation = spearman_correlation(reference_map, heatmap)
        heatmaps.append((stage_name, heatmap))
        print(
            f"After randomizing through {stage_name}: "
            f"Spearman correlation to trained map = {correlation:.3f}"
        )

    image_tensor = image[0]
    panels = [image_tensor]
    panels.extend(overlay_heatmap(image_tensor, heatmap) for _, heatmap in heatmaps)
    output_path = (
        project_dir / "outputs" / "gradcam_randomization_validation.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(make_grid(panels, nrow=3, padding=8), output_path)

    class_names = INFO["dermamnist"]["label"]
    print(f"Candidate checkpoint: {checkpoint_path.name}")
    print("One validation melanoma; fixed target class: melanoma.")
    print(
        f"Trained model prediction: {class_names[str(predicted_class)]} "
        f"(uncalibrated score {predicted_score:.3f})."
    )
    print("The corrected test split was not loaded.")
    print("Panels: original | trained | classifier randomized | then final, middle, first convolution randomized")
    print(f"Saved to: {output_path}")
    print("Randomization sensitivity is a sanity check, not proof of faithful explanations.")


if __name__ == "__main__":
    main()
