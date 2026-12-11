"""Create validation Grad-CAM examples for a correct and missed melanoma."""

from pathlib import Path

import torch
from medmnist import INFO
from torchvision.utils import make_grid, save_image

from xai_derma.data import make_dataloaders
from xai_derma.explainability import GradCAM
from xai_derma.models import SkinLesionCNN


def colorize(heatmap: torch.Tensor) -> torch.Tensor:
    """Map low-to-high activation to a blue-to-red RGB display."""
    zero = torch.zeros_like(heatmap)
    return torch.stack((heatmap, zero, 1 - heatmap))


def overlay(image: torch.Tensor, heatmap: torch.Tensor) -> torch.Tensor:
    """Blend red heat into the image in proportion to activation strength."""
    heat = heatmap.unsqueeze(0)
    alpha = 0.55 * heat
    return (image * (1 - alpha) + colorize(heatmap) * alpha).clamp(0, 1)


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    checkpoint_path = (
        project_dir
        / "artifacts"
        / "dermamnist_cnn_64_weighted_best_macro_f1.pt"
    )
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    model = SkinLesionCNN(num_classes=checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    loaders = make_dataloaders(
        project_dir / "data",
        batch_size=32,
        size=checkpoint["image_size"],
    )
    examples = {"true_positive": None, "false_negative": None}
    melanoma_id = 4

    with torch.no_grad():
        for images, labels in loaders["val"]:
            logits = model(images.to(device))
            probabilities = torch.softmax(logits, dim=1).cpu()
            predictions = logits.argmax(dim=1).cpu()

            for index, (label, prediction) in enumerate(zip(labels, predictions)):
                if int(label) != melanoma_id:
                    continue
                if int(prediction) == melanoma_id and examples["true_positive"] is None:
                    examples["true_positive"] = {
                        "image": images[index : index + 1].clone(),
                        "prediction": int(prediction),
                        "score": float(probabilities[index, prediction]),
                    }
                elif (
                    int(prediction) != melanoma_id
                    and examples["false_negative"] is None
                ):
                    examples["false_negative"] = {
                        "image": images[index : index + 1].clone(),
                        "prediction": int(prediction),
                        "score": float(probabilities[index, prediction]),
                    }

            if all(example is not None for example in examples.values()):
                break

    if any(example is None for example in examples.values()):
        raise RuntimeError("Could not find both a correct and missed melanoma in validation")

    class_names = INFO["dermamnist"]["label"]
    cam_generator = GradCAM(model, model.features[6])
    panels = []

    true_positive = examples["true_positive"]
    true_positive_image = true_positive["image"][0]
    true_positive_cam, _, _ = cam_generator.generate(
        true_positive["image"].to(device), target_class=melanoma_id
    )
    panels.extend(
        [
            true_positive_image,
            colorize(true_positive_cam.cpu()),
            overlay(true_positive_image, true_positive_cam.cpu()),
        ]
    )

    false_negative = examples["false_negative"]
    false_negative_image = false_negative["image"][0]
    predicted_class = false_negative["prediction"]
    predicted_cam, _, _ = cam_generator.generate(
        false_negative["image"].to(device), target_class=predicted_class
    )
    melanoma_cam, _, _ = cam_generator.generate(
        false_negative["image"].to(device), target_class=melanoma_id
    )
    panels.extend(
        [
            false_negative_image,
            colorize(predicted_cam.cpu()),
            overlay(false_negative_image, predicted_cam.cpu()),
            colorize(melanoma_cam.cpu()),
            overlay(false_negative_image, melanoma_cam.cpu()),
        ]
    )
    cam_generator.close()

    output_path = project_dir / "outputs" / "gradcam_validation_examples.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(make_grid(panels, nrow=3, padding=8), output_path)

    print(f"Candidate checkpoint: {checkpoint_path.name}")
    print("Validation examples only; the test split was not loaded.")
    print(
        "Correct melanoma: predicted "
        f"{class_names[str(true_positive['prediction'])]} "
        f"(softmax score {true_positive['score']:.3f}; not calibrated)."
    )
    print(
        "Missed melanoma: predicted "
        f"{class_names[str(predicted_class)]} "
        f"(softmax score {false_negative['score']:.3f}; not calibrated)."
    )
    print("Grid, left-to-right by row:")
    print("  correct melanoma: original | melanoma map | melanoma overlay")
    print("  missed melanoma: original | predicted-class map | predicted-class overlay")
    print("                   melanoma map | melanoma overlay")
    print(f"Saved to: {output_path}")
    print("Each map is normalized separately for display; map brightness is not comparable.")


if __name__ == "__main__":
    main()
