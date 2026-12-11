# Grad-CAM notes

## Implementation in this project

The Grad-CAM implementation hooks the baseline CNN's last convolutional layer (`model.features[6]`). For 64 × 64 inputs, that layer produces 16 × 16 feature maps. The code averages the gradients of a selected class logit over each feature map, uses those values as channel weights, sums the weighted maps, applies ReLU, and resizes the result to the input dimensions for display.

The example script uses validation images. For a missed melanoma it generates two class-conditional maps: one for the class the model predicted and one for the melanoma logit. The selected candidate's test split remains closed after its final evaluation.

## Interpretation limits

- Grad-CAM is a coarse visualization of class-specific gradient information, not a proof of the model's reasoning, a segmentation mask, or a clinical explanation.
- The heatmap is resized from a 16 × 16 activation map. Resizing improves display alignment but does not add spatial detail.
- Each map is normalized separately for display, so brighter colors cannot be compared as calibrated importance across images.
- A heatmap can look plausible even when the prediction is wrong. It is not a risk control that makes this model safe for clinical use.
- The console's softmax score is not a calibrated probability or a measure of clinical certainty.

## First qualitative review

The generated validation grid showed a hotspot over the lesion for a correctly predicted melanoma. For a missed melanoma predicted as a benign keratosis-like lesion, the map targeted to the predicted class and the map targeted to melanoma differed, while both highlighted broad areas of the lesion. This is a qualitative observation from one selected pair, not evidence that the model uses medically meaningful features or that the heatmap improves decisions.

The image output is kept under the ignored `outputs/` directory. Do not publish dataset-derived images or heatmaps until the dataset license and the intended public use have been reviewed.

## References

- Selvaraju et al., [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391).
- PyTorch, [`Tensor.register_hook`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.register_hook.html).
