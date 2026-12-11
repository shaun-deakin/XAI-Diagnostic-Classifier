# Preliminary risk analysis (learning exercise)

**Status:** Draft for learning and design discussion. This is not an ISO 14971 risk-management file, a conformity assessment, or evidence that the software is safe for clinical use.

## Scope and intended use

The current app is an educational prototype for the project author and learners to inspect a seven-class image classifier. It accepts a single dermatoscopic image and displays a model-selected class, uncalibrated softmax scores, and a Grad-CAM visualization. It is not intended to diagnose, screen, recommend treatment, or support patient-care decisions. It must not be used with patient data or to guide care.

This boundary matters: regulatory qualification and classification depend on the manufacturer's intended purpose. The EU's June 2025 revision of MDCG 2019-11 discusses software intended for cancer diagnosis under MDR Rule 11; this project makes no such intended-purpose claim. We therefore do not assign this learning prototype an MDR class or an IEC 62304 software safety class. If the intended use changes, the regulatory and risk analysis must be revisited before implementation claims are made.

## Method and limitations

This table practices hazard-to-harm reasoning and traceability. It records a hazardous situation, a possible harm, proposed controls, and the evidence or gap for each control. It does not estimate probability, assign severity scores, define acceptable risk, or evaluate residual risk. Those decisions need a defined product context, objective acceptance criteria, suitable evidence, and a maintained risk-management process. ISO 14971:2019 describes a life-cycle risk-management process and requires manufacturers to establish risk-acceptability criteria; it does not prescribe universal acceptable risk levels.

The controls below are prototype safeguards and learning actions. A warning, a heatmap, or a favorable metric does not establish safety and would not by itself control the risks of a clinical product.

## Preliminary hazard analysis

| ID | Hazardous situation and possible harm | Prototype controls or learning actions | Evidence and open gap |
|---|---|---|---|
| R-01 | A melanoma image is assigned a non-melanoma class. If someone relies on it to defer assessment, diagnosis may be delayed and the patient may suffer harm from delayed treatment. | Keep the app explicitly nonclinical; show the observed melanoma misses and weak test performance; report per-class performance rather than accuracy alone. | The original-split candidate missed 88 of 223 melanoma examples, but its test estimate is compromised by documented lesion overlap. The corrected-split candidate missed 32 of 70 melanoma examples and made 152 false-positive melanoma predictions; accuracy was below the majority-class baseline. These remain small, low-resolution benchmark results, not clinical evidence or a safety margin. No clinical study, benefit-risk analysis, or clinical control is available. |
| R-02 | The model performs differently for image sources or patient groups unlike those represented in DermaMNIST. If an output is relied on, some groups could receive less reliable information and experience delayed or inappropriate care. | Document dataset provenance and known limits; make no generalization claims; use the authors' corrected lesion-disjoint dataset for the next experiment; identify subgroup and external validation as unmet evidence needs. | A 2025 data-quality audit reports 1,006 of 7,470 unique lesions in more than one original DermaMNIST partition, including 641 lesions represented in both train and test. DermaMNIST-C is reported by its authors to remove cross-partition lesion overlap, but this project has not independently audited it. It does not establish patient-level separation, subgroup performance, or external validity. |
| R-03 | A blurry, cropped, non-dermatoscopic, or otherwise unfamiliar image receives a plausible-looking score. If the score is relied on, it could lead to false reassurance or unnecessary follow-up. | State in the interface that blur and out-of-distribution inputs are not detected; limit the upload to the educational workflow and do not present it for care. | The app checks whether a PNG/JPEG can be decoded, but it does not assess focus, framing, modality, or distribution shift. No quality/OOD detector has been evaluated. |
| R-04 | A user treats a high softmax score as certainty. If it is used to rule out disease, a false negative could delay assessment; a false positive could cause avoidable anxiety or follow-up. | Label scores as uncalibrated softmax scores and show all class scores alongside the nonclinical-use statement. | No calibration analysis or clinically justified threshold has been performed. Softmax scores are not calibrated probabilities. |
| R-05 | A user interprets a Grad-CAM overlay as proof that the model used medically relevant evidence. If it increases trust in a wrong output, a false negative or false positive could be acted upon. | Label the map as a coarse model-inspection visualization; explain that it is not proof of reasoning, a segmentation mask, or a safety control. Do not rely on the heatmap as a human-in-the-loop risk control. | A qualitative review and a model-parameter randomization sanity check were performed on corrected-validation images only. Across 22 melanomas, median Spearman correlation to the trained map was 0.964 after classifier randomization and 0.201 after cumulative randomization through the final convolution. At the middle-convolution stage only 8/22 correlations were defined because some maps had no rank variation; the check used one seed and does not establish medical relevance or faithful localization. No user study shows that the visualization improves understanding or reduces automation bias. |
| R-06 | The image is resized to a square 28 × 28 input, distorting its aspect ratio or removing detail. A plausible but unreliable output could be mistaken for meaningful analysis. | Display the original image and the resized model input; disclose the resize operation and its limitation. | The interface exposes the transformation, but it does not detect or quantify information loss. The preprocessing may differ from the dataset conversion. |
| R-07 | An unreadable or unsupported upload is processed incorrectly or the user assumes a result was generated successfully. | Restrict upload types and size; show a decode error and stop when the file cannot be read; check that the model checkpoint exists and loads. | These are basic software error paths. They have not been verified through a documented input-validation procedure or a broader software verification plan. |

## Next evidence to build

1. Record the source, license, checksum, and reported lesion-disjoint split for DermaMNIST-C; keep patient-level and external-validity claims open.
2. Define explicit software requirements for supported file formats, size limits, decoding failures, image resizing, and missing or incompatible checkpoints.
3. Create a verification table mapping each requirement and prototype control to a reproducible check and recorded result.
4. If this were ever reframed for a medical purpose, define the user, clinical workflow, intended benefit, healthcare situation, and foreseeable misuse first; then restart regulatory qualification, classification, clinical evaluation, and risk analysis with qualified regulatory and clinical input.

## References

- European Commission, [MDCG 2019-11 rev.1: Guidance on Qualification and Classification of Software under MDR and IVDR (June 2025)](https://health.ec.europa.eu/system/files/2025-06/mdcg_2019_11_en.pdf).
- ISO, [ISO 14971:2019 — Medical devices: Application of risk management to medical devices](https://www.iso.org/standard/14971).
- IEC, [IEC 62304:2006+A1:2015 — Medical device software: Software life cycle processes](https://webstore.iec.ch/en/publication/22794).
