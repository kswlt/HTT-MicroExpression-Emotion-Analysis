# V4.1 repair: demonstrable upper-body motion on the available archive

## Reproduced failure
Two available clips had 769 hand detections in total. The old exact-frame ownership filter associated 1 detection per clip; this was not a Hand model sensitivity problem. Root causes found in a separate visual / raw-table review:
1. The legacy tracker could append face-only synthetic boxes to the same list passed to the pose stage. Ten percent padding around a face box still excludes elbows and wrists.
2. Scheduled unsampled pose frames could look like invalid frames to the generic V4 temporal gate, ending a body event. Missing observations and not-scheduled frames are different.
3. The old overlay did not mark the anatomy for the user. At archive time 56.00 s, the right-side display highlighted head turning even though wrists visibly moved across the frame.

Do not lower hand or face gates globally. Detect body from the entire clean main-picture ROI with the official MediaPipe Pose Landmarker Heavy checkpoint. Keep tracking anonymous and shot-bounded. Process only actual scheduled pose observations. Track visible wrists relative to the torso midpoint in shoulder-width units; require a minimum displacement, duration, monotonic support and stable shoulder scale. A wrist cue can remain valid when the elbow is occluded; no elbow is drawn in that case and no complete forearm cycle is claimed.

## Checked evidence
- On archive time 54.80–59.30 s (4.50 s, 135 source frames), six projected wrist candidates overlap the directional gestures. At 55.50–56.07 s right wrist moves laterally, and 55.70–56.03 s left wrist moves laterally. Right wrist subsequently moves down; events describe 2D motion only. The rendered evidence frame at 56.00 s visibly aligns the overlay with shoulders, elbows and wrists. Full clip decodes with archive audio.
- Archived control window 84.60–89.00 s, sampled separately: no detections during stable folded arms before 86.60 s; lateral candidates begin around 87.00 s as the hands visibly open out. This is a narrow control window, not independent accuracy or a meaningful population false-positive rate.
- Independent short-window check in clip2: visible 9.8–10.5 s hand motion is picked up; its earlier tiny 7.87 s hand-near-face action is not. Several candidates around 11.3–13.1 s overlap a torso lean, so wrist-only scores cannot cleanly distinguish every relative hand movement from perspective effects. No tactile contact, intentional gesture, or concealed psychological state is asserted.
- Edited split-screen cannot supply simultaneous-person ground truth; pose track linkage must not turn replay duplicates into interacting real people.

## Commands
```sh
python -m behavior_engine.v4.pose_heavy ROI.mp4 FEATURES.jsonl HEAVY.task BODY.jsonl --start 54.7 --end 59.33 --stride 1
python -m behavior_engine.v4.motion_reel ROI.mp4 BODY.jsonl V41_OUTPUT --start 54.8 --end 59.3
# Optional integration into the full V4 observation pipeline:
python -m behavior_engine v4-observations FEATURES.jsonl NEW_OUTPUT --video ROI.mp4 --whole-pose BODY.jsonl
```

The patch does not bundle model weights. Official source: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker. V4.1 proof uses processed archive timing, not the original 12:50 source. The optional body supplement and original face tracker have distinct identities; they are not linked as if calibrated. Not a production validation on raw footage or an 8 GB hardware validation.
