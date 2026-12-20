# V4 engineering goal and cloud bootstrap

Goal: improve the original four-stage offline engine by evaluating independent facial geometry, AU, temporal expression, local movement, body, person interaction and audio channels against the same original clips, before exposing new claims in the UI. Preserve the 8 GiB serial-model and CPU fallback controls, original artifacts, and the no-push boundary.

This branch is based on GitHub main at ca157ee, **not** the more recent desktop V3 checkout. It is a mergeable bootstrap, not the final V4. New heuristic thresholds are candidates for evaluation, not selected from a valid benchmark. No source timestamp or person identity is hard-coded.

## Implemented
- Four-stage legacy path remains unchanged except dependency compatibility. OpenCV is constrained below 5, which was observed to remove a symbol required by the legacy tracker.
- A separate offline command, `python -m behavior_engine v4-observations FEATURES.jsonl NEW_OUTPUT_DIRECTORY`, reads an existing raw per-person observation export. It will not replace an existing directory.
- Identifies measured short and sustained eye closure, mouth corner raise, lip press, head-yaw excursion, lateral lean and projected wrist-spread candidates. Separates person and shot, avoids interpolating gaps and separates global versus assigned speech. Rapid yaw changes suppress local face cues; they do not create emotion events. Independent checks are required for the heuristic thresholds.
- Each candidate contains onset, peak, end, source frame IDs and model-feature names. Invalid/missing gaze, hand contact, and psychological states are not invented.
- Cross-person timing relations carry participants and evidence IDs without implying targets, contact or causality.
- Benchmark utility uses one-to-one overlap matching per person/shot/event type; duplicate predictions count as false positives. Empty human truth is rejected rather than scored.

## Next integration checkpoint
Mount or transfer the latest V3 checkout and local commits, the original footage with the required timing, the 20 benchmark clips/split, and independent annotations/annotation status. Rebase or cherry-pick the bootstrap with the actual V3 schema mapping. Compare only license-cleared and versioned candidates on identical aligned crops. GPU performance must be tested on a verified 8 GiB device, not inferred from CPU.

## Revised acceptance scope: repository archives (desktop input not required)
Use `python -m behavior_engine.v4.archive` to crop the known main picture of each rendered archive, retaining playback clock and audio. For these encodes the measured ROI was x=504, y=24, width=1392, height=784. The derived SHA-256, original SHA-256 and crop rectangle are recorded. Neither cropped nor uncropped archive is the original production timeline.

Run Stage 1 on the derived asset to create feature and landmark files. The V4 CLI verifies the exact source digest before running optional experimental LibreFace DISFA AU on valid aligned face observations, Silero VAD and local CPU-int8 faster-whisper. It can generate 16:9 previews with audio, a local evidence page, stills for onset/peak/end, time-only cross-person edges and screen-space proximity samples. Hash-pinned LibreFace code and weights are external and are not distributed in the patch pack. Absolute package paths in an original local server need to be configured for that machine.

Example (after creating the workspace, configuring the model assets, and entering the repository root):

```sh
python -m behavior_engine.v4.archive archived.mp4 derived/input.mp4 --roi 504 24 1392 784
python -m behavior_engine stage 1 derived/input.mp4 --output-root work/base
HF_HUB_OFFLINE=1 python -m behavior_engine v4-observations \
  work/base/input/v2/stage1/frame_features.jsonl work/v4-001 \
  --video derived/input.mp4 --archive --silero --whisper-dir /path/to/local/whisper \
  --libreface-arch /path/to/pinned/RepVGG.py --libreface-weights /path/to/pinned/repvgg.pt
python -m behavior_engine.v4.audit work/v4-001 --decode
```

Verify that source starts close to PTS 0. A complete `manifest.json` is written last. Re-run with a new decision-output path; prior stage outputs may be re-used via the legacy cache. CPU-only archive path was tested; the optional experimental S2D check is isolated from the base environment and is not enabled in the UI.
