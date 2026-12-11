"""Check whether Grad-CAM maps change when model weights are randomized."""

from copy import deepcopy
from math import isfinite
from pathlib import Path
from statistics import mean, median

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


def generate_heatmaps(
    model: SkinLesionCNN,
    images: torch.Tensor,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Generate fixed-target maps and logits for a set of images."""
    cam_generator = GradCAM(model, model.features[6])
    heatmaps = []
    logits_by_image = []
    try:
        for image in images:
            heatmap, logits, _ = cam_generator.generate(
                image.unsqueeze(0), target_class=TARGET_CLASS
            )
            heatmaps.append(heatmap)
            logits_by_image.append(logits)
    finally:
        cam_generator.close()
        model.zero_grad(set_to_none=True)
    return heatmaps, logits_by_image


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

    melanoma_images = []
    for images, labels in loaders["val"]:
        matching = torch.where(labels == TARGET_CLASS)[0]
        if len(matching):
            melanoma_images.extend(images[matching].unbind(dim=0))
    if not melanoma_images:
        raise RuntimeError("No melanoma image was found in the validation split.")
    melanoma_images = torch.stack(melanoma_images)

    trained_model = SkinLesionCNN(num_classes=checkpoint["num_classes"])
    trained_model.load_state_dict(checkpoint["model_state_dict"])
    trained_model.eval()

    reference_maps, trained_logits = generate_heatmaps(
        trained_model,
        melanoma_images,
    )
    trained_predictions = torch.cat(trained_logits, dim=0).argmax(dim=1)

    example_heatmaps = [("trained model", reference_maps[0])]
    torch.manual_seed(42)
    randomized_model = deepcopy(trained_model)
    randomized_modules = dict(randomized_model.named_modules())

    for stage_name, layers_to_randomize in RANDOMIZATION_STAGES:
        for module_name in layers_to_randomize:
            randomized_modules[module_name].reset_parameters()

        randomized_maps, _ = generate_heatmaps(
            randomized_model,
            melanoma_images,
        )
        correlations = [
            spearman_correlation(reference_map, randomized_map)
            for reference_map, randomized_map in zip(reference_maps, randomized_maps)
        ]
        finite_correlations = [value for value in correlations if isfinite(value)]
        if finite_correlations:
            print(
                f"After randomizing through {stage_name}: "
                f"median Spearman correlation = {median(finite_correlations):.3f}; "
                f"mean = {mean(finite_correlations):.3f}; "
                f"range = {min(finite_correlations):.3f}.."
                f"{max(finite_correlations):.3f}; "
                f"n = {len(finite_correlations)}/{len(correlations)}"
            )
        else:
            print(
                f"After randomizing through {stage_name}: "
                f"correlations undefined for all {len(correlations)} images."
            )
        example_heatmaps.append((stage_name, randomized_maps[0]))

    image_tensor = melanoma_images[0]
    panels = [image_tensor]
    panels.extend(
        overlay_heatmap(image_tensor, heatmap)
        for _, heatmap in example_heatmaps
    )
    output_path = (
        project_dir / "outputs" / "gradcam_randomization_validation_grid.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(make_grid(panels, nrow=3, padding=8), output_path)

    class_names = INFO["dermamnist"]["label"]
    example_logits = trained_logits[0]
    predicted_class = int(example_logits.argmax(dim=1).item())
    predicted_score = float(
        torch.softmax(example_logits, dim=1)[0, predicted_class]
    )
    print(f"Candidate checkpoint: {checkpoint_path.name}")
    print(
        f"Corrected validation melanomas: {len(melanoma_images)}; "
        "fixed target class: melanoma."
    )
    print(
        f"The trained model classified {int((trained_predictions == TARGET_CLASS).sum())} "
        "of these images as melanoma."
    )
    print(
        "Representative image prediction: "
        f"{class_names[str(predicted_class)]} "
        f"(uncalibrated score {predicted_score:.3f})."
    )
    print("The corrected test split was not loaded.")
    print(
        "Panels for the first validation melanoma: original | trained | "
        "classifier randomized | then final, middle, first convolution randomized"
    )
    print(f"Saved to: {output_path}")
    print("Randomization sensitivity is a sanity check, not proof of faithful explanations.")


if __name__ == "__main__":
    main()
