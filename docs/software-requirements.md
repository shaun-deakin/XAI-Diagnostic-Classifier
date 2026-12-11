# Prototype software requirements and verification plan

**Status:** Draft learning artifact. This is not a complete software requirements specification, verification report, or evidence of regulatory conformity or clinical safety.

## Scope

These requirements describe observable behavior in the current local educational prototype. They trace to hazards in the [preliminary risk analysis](risk-analysis.md). The verification procedures below are planned checks; no execution or pass result is claimed here. They are intended to guide later manual checks and automated software tests.

## Requirements and planned verification

| ID | Requirement | Risk link | Planned verification and acceptance evidence | Status |
|---|---|---|---|---|
| SWR-01 | The app shall display a prominent statement that it is not for diagnosis, screening, treatment, or patient-care decisions before the user submits an image. | R-01, R-05 | Launch the app and inspect the initial screen before upload; capture a screenshot showing the statement. | Implemented in UI; not formally verified |
| SWR-02 | The app shall accept one PNG or JPEG upload with a maximum size of 10 MB. | R-03, R-07 | Manually attempt each supported format and a file above the configured limit; confirm supported files are accepted and an oversized file cannot be submitted. | Configured in UI; not formally verified |
| SWR-03 | If an uploaded file cannot be decoded as an image, the app shall stop processing it and display an error. | R-07 | Submit a corrupt file renamed with a supported extension; confirm an error is shown and no prediction is displayed. | Implemented in UI; not formally verified |
| SWR-04 | For a decodable image, the app shall convert it to RGB and resize it to the checkpoint's square input dimensions using bilinear interpolation. | R-06 | Use a known non-square sample; inspect the displayed model input and compare its dimensions and color mode with the documented preprocessing. Record that aspect ratio is not preserved. | Implemented in UI; not formally verified |
| SWR-05 | The app shall display the original upload and the resized model input so the user can see the preprocessing transformation. | R-06 | Submit a known image; confirm both views are visible and captions identify the original and resized input. | Implemented in UI; not formally verified |
| SWR-06 | If the selected checkpoint is missing or cannot be loaded, the app shall display an error and stop before accepting an image for inference. | R-07 | Temporarily test in an isolated copy without the checkpoint, then with an incompatible checkpoint; confirm a visible error and no model output. Restore the original environment after the check. | Implemented in UI; not formally verified |
| SWR-07 | For a successfully processed image, the app shall display the top model class, all seven class scores, and label the scores as uncalibrated softmax scores. | R-04 | Submit a valid image; confirm seven class rows are shown and the top class and score match the sorted score list from the same inference. | Implemented in UI; not formally verified |
| SWR-08 | The app shall display the Grad-CAM map as a coarse, class-specific model-inspection visualization and shall state that it is not proof of reasoning. | R-05 | Submit a valid image; confirm the overlay is labeled and the limitation is visible. Review the interface to ensure no text presents the map as a safety control or clinical explanation. | Implemented in UI; not formally verified |
| SWR-09 | The app shall disclose that it does not detect blur, non-dermatoscopic images, or out-of-distribution inputs. | R-03 | Inspect the initial screen and confirm the limitation is visible before a prediction is requested. | Implemented in UI; not formally verified |

## Verification record

No verification activities are recorded as completed in this document. When a check is performed, record the requirement ID, app and checkpoint version, environment, input used (without patient data), observed result, pass/fail decision, date, and any issue reference. A successful demonstration on a few manual examples does not establish comprehensive software verification or clinical performance.

## Traceability limits

These requirements describe this learning prototype, not a medical device product. They do not assign a software safety class, define clinical acceptance criteria, or establish that the listed UI behaviors control risk adequately. Any intended-purpose change would require a new product definition and review of requirements, hazards, and verification evidence.
