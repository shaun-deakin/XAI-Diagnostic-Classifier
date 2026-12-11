"""Local Streamlit interface for the educational DermaMNIST prototype."""

from pathlib import Path

import streamlit as st
import torch
from medmnist import INFO
from PIL import Image, UnidentifiedImageError
from torchvision.transforms import InterpolationMode, Resize, ToTensor
from torchvision.transforms.functional import to_pil_image

from xai_derma.explainability import GradCAM, overlay_heatmap
from xai_derma.models import SkinLesionCNN


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = (
    PROJECT_DIR
    / "artifacts"
    / "dermamnist_corrected_cnn_28_weighted_best_macro_f1.pt"
)
CLASS_NAMES = INFO["dermamnist"]["label"]
PREPROCESS = ToTensor()


@st.cache_resource
def load_model_and_gradcam():
    """Load and cache the locked model and its Grad-CAM hook."""
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    model = SkinLesionCNN(num_classes=checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = model.to(device).eval()
    gradcam = GradCAM(model, model.features[6])
    return model, gradcam, device, checkpoint


def main() -> None:
    st.set_page_config(page_title="DermaMNIST XAI prototype", layout="wide")
    st.title("Skin-lesion classifier: educational prototype")
    st.caption(
        "Seven-class image classification with a class-specific Grad-CAM overlay."
    )

    st.warning(
        "Not for diagnosis, screening, treatment, or patient-care decisions. "
        "On the corrected DermaMNIST-C test split, this model had macro-F1 "
        "0.400, melanoma recall 0.543 (38 of 70; 32 missed), and melanoma "
        "precision 0.200 (152 false-positive melanoma predictions). Accuracy "
        "was 0.676, below the 0.773 majority-class baseline. These low-resolution "
        "benchmark results do not establish clinical performance."
    )
    st.info(
        "Upload a dermatoscopic image only. This demo does not detect blur, "
        "non-dermatoscopic images, or inputs unlike the training data. "
        "Grad-CAM is a coarse visualization, not proof of reasoning."
    )

    if not CHECKPOINT_PATH.exists():
        st.error("The selected model checkpoint is missing from artifacts/.")
        st.code(
            "python scripts/train_baseline.py --size 28 --weighted "
            "--dataset-file data/corrected/dermamnist_corrected_28.npz"
        )
        st.stop()

    try:
        model, gradcam, device, checkpoint = load_model_and_gradcam()
    except (OSError, RuntimeError, KeyError) as error:
        st.error(f"Could not load the model checkpoint: {error}")
        st.stop()

    st.caption(
        f"Model input: {checkpoint['image_size']} × {checkpoint['image_size']} RGB; "
        f"device: {device}. Uploads are resized to a square with bilinear "
        "interpolation, which may not exactly reproduce the dataset conversion."
    )

    uploaded_file = st.file_uploader(
        "Choose one dermatoscopic image",
        type=["png", "jpg", "jpeg"],
        max_upload_size=10,
        help="PNG or JPEG, up to 10 MB. Do not use this prototype for patient care.",
    )
    if uploaded_file is None:
        st.stop()

    try:
        with Image.open(uploaded_file) as source_image:
            source_image.load()
            original_image = source_image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("The uploaded file could not be decoded as a PNG or JPEG image.")
        st.stop()

    image_size = checkpoint["image_size"]
    resize = Resize(
        (image_size, image_size),
        interpolation=InterpolationMode.BILINEAR,
    )
    model_image = resize(original_image)
    image_tensor = PREPROCESS(model_image)

    with st.spinner("Generating model output and Grad-CAM map…"):
        heatmap, logits, predicted_class = gradcam.generate(
            image_tensor.unsqueeze(0).to(device)
        )
        scores = torch.softmax(logits, dim=1)[0].detach().cpu()
        selected_score = float(scores[predicted_class])
        overlay = overlay_heatmap(image_tensor, heatmap.cpu())

    st.subheader("Model output")
    prediction_column, score_column = st.columns(2)
    prediction_column.metric(
        "Top model class",
        CLASS_NAMES[str(predicted_class)],
    )
    score_column.metric("Uncalibrated softmax score", f"{selected_score:.3f}")

    image_column, input_column, overlay_column = st.columns(3)
    image_column.image(
        original_image,
        caption="Uploaded image",
        width="stretch",
        alt="User-supplied dermatoscopic image",
    )
    input_column.image(
        model_image,
        caption=f"Resized {image_size} × {image_size} model input",
        width="stretch",
        alt=f"Image resized to the model's {image_size} by {image_size} input size",
    )
    overlay_column.image(
        to_pil_image(overlay),
        caption="Grad-CAM overlay for the top class",
        width="stretch",
        alt="Coarse class-specific Grad-CAM heatmap overlaid on the model input",
    )

    st.caption(
        "The score is not calibrated. Heatmaps are normalized per image, "
        "so their color intensity should not be compared between uploads."
    )
    with st.expander("Scores for all seven model classes"):
        ranked_scores = sorted(
            enumerate(scores.tolist()), key=lambda item: item[1], reverse=True
        )
        st.dataframe(
            [
                {
                    "Class": CLASS_NAMES[str(class_id)],
                    "Uncalibrated softmax score": round(score, 4),
                }
                for class_id, score in ranked_scores
            ],
            hide_index=True,
            width="stretch",
        )


if __name__ == "__main__":
    main()
