# Third-party model notices

This repository contains local model files used by the analysis code. They are not original work of this project.

| File | Project | Upstream | License | Notes |
|---|---|---|---|---|
| `models/fer_v3.onnx` | OpenCV Zoo — Facial Expression Recognition (Progressive Teacher / MobileFaceNet, 2022july) | <https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition> | Apache-2.0 | 7-class expression classifier. Used as an auxiliary reference only. SHA-256 `4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9`. |
| `models/face_landmarker.task` | Google MediaPipe Face Landmarker (478 landmarks + 52 blendshapes) | <https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker> · model card: <https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf> | Apache-2.0 (per upstream model cards) | 478 landmarks and 52 blendshape coefficients; not a FACS certification. SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`. |
| `models/fer.onnx` | stale/incomplete duplicate | — | — | **Not used and not committed.** It is an exact 4,101,977-byte prefix of `fer_v3.onnx` (missing the last 689,915 bytes). |

The Apache License, Version 2.0 text is in `LICENSES/OpenCV-Zoo-LICENSE.txt` (retrieved from the OpenCV Zoo repository root `LICENSE`).

Notes:

- The license of a model does not grant rights to the source programme footage. The raw programme video, raw audio, extracted full frames and old programme videos are not committed to this repository; see the README for how to supply them locally.
- The analysis code (`scripts/v5/`, `tests/v5/`) is original work of this project; third-party packages retain their own licenses (see `requirements.lock` and their distributions).
- This is a research/reading aid, not a psychological measurement, lie detector, or identity/relationship inference tool.

