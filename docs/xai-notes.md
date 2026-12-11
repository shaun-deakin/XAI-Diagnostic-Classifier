# Grad-CAM notes

## Implementation in this project

The Grad-CAM implementation hooks the CNN's last convolutional layer (`model.features[6]`). For the current 28 × 28 app input, that layer produces 7 × 7 feature maps; the earlier 64 × 64 experiments produced 16 × 16 maps. The code averages the gradients of a selected class logit over each feature map, uses those values as channel weights, sums the weighted maps, applies ReLU, and resizes the result to the input dimensions for display.

The example script uses validation images from the corrected DermaMNIST-C split and the current 28 × 28 candidate. For a missed melanoma it generates two class-conditional maps: one for the class the model predicted and one for the melanoma logit. Both the original and corrected test splits have now been evaluated once; neither result was used to change a model.

## Interpretation limits

- Grad-CAM is a coarse visualization of class-specific gradient information, not a proof of the model's reasoning, a segmentation mask, or a clinical explanation.
- The current app heatmap is resized from a 7 × 7 activation map. Resizing improves display alignment but does not add spatial detail.
- Each map is normalized separately for display, so brighter colors cannot be compared as calibrated importance across images.
- A heatmap can look plausible even when the prediction is wrong. It is not a risk control that makes this model safe for clinical use.
- The console's softmax score is not a calibrated probability or a measure of clinical certainty.

## Initial review of the original 64 × 64 candidate

The generated validation grid showed a hotspot over the lesion for a correctly predicted melanoma. For a missed melanoma predicted as a benign keratosis-like lesion, the map targeted to the predicted class and the map targeted to melanoma differed, while both highlighted broad areas of the lesion. This is a qualitative observation from one selected pair, not evidence that the model uses medically meaningful features or that the heatmap improves decisions.

That first grid used the original DermaMNIST split, which has documented lesion overlap. The current script now selects examples from the corrected validation split; inspect its output separately before making any qualitative claims about the 28 × 28 candidate.

## Corrected 28 × 28 candidate: validation examples

The updated script selected one correctly classified melanoma (top class melanoma, uncalibrated softmax score 0.278) and one missed melanoma (predicted vascular lesions, uncalibrated top-class score 0.434). It generated separate maps for the missed image's predicted class and the melanoma class. The model's top-class score was higher for the wrong prediction in this selected pair; scores from separate images are not calibrated and should not be compared as certainty.

These maps are upsampled from 7 × 7 activations, so they are very coarse. The target class changes the map, but this selected pair cannot establish that the model localizes medically meaningful features or that Grad-CAM improves decisions. This is a validation-only qualitative observation; no test images were used.

The image output is kept under the ignored `outputs/` directory. Do not publish dataset-derived images or heatmaps until the dataset license and the intended public use have been reviewed.

## Model-parameter randomization check

`scripts/check_gradcam_randomization.py` compares trained Grad-CAM maps with maps from models whose parameters are progressively reinitialized, starting at the classifier and moving backward through the convolutional layers. It repeats the comparison across all 22 melanoma images in corrected validation and always explains the melanoma class, so changes in prediction class do not confound map comparisons. It reports median, mean, and range of Spearman rank correlation to the trained maps, and saves an overlay grid for the first validation melanoma. The corrected test split is not loaded.

A map that changes as model parameters are randomized is evidence that this explanation depends on those parameters for the selected images. It does not show that the highlighted pixels are causally important, medically meaningful, or useful to a clinician. This is one sanity check on a small validation subset, not a validation of Grad-CAM for clinical use.

### Initial one-image randomization result

On the first corrected-validation melanoma (classified as melanoma by the trained model; uncalibrated score 0.278), Spearman correlation to the trained map was 0.977 after randomizing only the classifier, 0.378 after additionally randomizing the final convolution, −0.215 after randomizing through the middle convolution, and −0.270 after randomizing all convolution layers. The map was nearly unchanged by the classifier-only reset for this image, then changed as convolutional weights were randomized. This was an initial single-image observation, not a pass/fail conclusion about Grad-CAM overall.

The initial one-image grid is `outputs/gradcam_randomization_validation.png` and is ignored by Git.

### Follow-up across corrected validation melanomas

The follow-up run compared maps for all 22 corrected-validation melanomas, with the melanoma class fixed as the explanation target. The trained model predicted melanoma for 19 of the 22 images. Median (mean) Spearman correlation to each trained map was 0.964 (0.905) after classifier randomization, 0.201 (0.157) after randomizing through the final convolution, −0.089 (−0.081) through the middle convolution, and −0.244 (−0.204) through the first convolution. The corresponding ranges were 0.570 to 0.994, −0.283 to 0.467, −0.215 to 0.212, and −0.575 to 0.336.

Correlation was defined for 22/22, 20/22, 8/22, and 22/22 maps at those stages, respectively. Undefined correlations arise when a map has no rank variation, so the valid sample count drops at the intermediate stages; the summaries there describe only the maps with defined correlations. Randomization was cumulative: each stage also retains the resets from preceding stages. This small, single-seed validation sanity check suggests maps changed substantially as convolutional weights were randomized, while often remaining similar after classifier-only randomization. It does not establish causal feature importance, medical validity, or clinical utility. The corrected test split was not loaded. The representative grid is `outputs/gradcam_randomization_validation_grid.png` and is ignored by Git.

## References

- Selvaraju et al., [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02391).
- Adebayo et al., [Sanity Checks for Saliency Maps (NeurIPS 2018)](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html).
- PyTorch, [`Tensor.register_hook`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.register_hook.html).
