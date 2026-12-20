# Side-profile perception dropout experiment

Independent branch `experiment/side-profile-20261220` (does not modify the main V3
pipeline, UI, or production outputs).

Scope:
- read existing LibreFace / MediaPipe / DFER-CLIP / S2D reports;
- target the mild-profile dropout without lowering validity standards;
- reuse existing `models/face_landmarker.task` and the existing pinned LibreFace
  DISFA RepVGG checkpoint in the read-only astra-core handover directory;
- compare on the real SNH48 interview source, windows [18250,18750) and [19250,21967).

Artifacts:
- `experiments/side_profile/common.py`: visibility geometry, weighted similarity
  alignment, per-AU region map, gap metrics;
- `experiments/side_profile/track_adaptive.py`: head-pose adaptive crop tracker with
  real landmark output, no interpolation;
- `experiments/side_profile/au_profile.py`: two independent alignments/detections,
  LibreFace 12-AU inference, per-AU visible-region + repeatability quality gate;
- `experiments/side_profile/evaluate.py`: baseline vs optimized coverage/gap/reliability
  comparison and report generation;
- `tests/behavior_engine/test_side_profile.py`: unit tests.

Reproduce from this worktree root:

```bash
# 1) tracking (MediaPipe environment; no new model)
PYTHONPATH=. ../../../Kahuang-source/.venv/bin/python \
  experiments/side_profile/track_adaptive.py \
  --video "$SOURCE" --baseline-root ../kh-duo/outputs/duo \
  --out outputs/side_profile/tracking

# 2) LibreFace AU on baseline-failed + control frames (torch/timm astra env)
PYTHONPATH=. ../astra-core/outputs/astra/env/bin/python \
  experiments/side_profile/au_profile.py \
  --video "$SOURCE" --tracking-dir outputs/side_profile/tracking \
  --baseline-root ../kh-duo/outputs/duo --out outputs/side_profile/au \
  --arch ../astra-core/outputs/astra/weights/libreface/RepVGG.py \
  --weights ../astra-core/outputs/astra/weights/libreface/repvgg.pt

# 3) comparison metrics + report
PYTHONPATH=. ../../../Kahuang-source/.venv/bin/python \
  experiments/side_profile/evaluate.py \
  --video "$SOURCE" --baseline-root ../kh-duo/outputs/duo \
  --tracking-dir outputs/side_profile/tracking \
  --au-dir outputs/side_profile/au --out outputs/side_profile/eval
```

No new model or weight was downloaded. No value is generated for a frame without a
real MediaPipe detection and LibreFace forward pass; missing/held values are explicit.
