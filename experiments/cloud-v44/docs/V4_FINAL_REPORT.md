# V4 cloud archive delivery

**Scope completed:** publicly available GitHub baseline and the two full provided archive encodes, per the revised user instruction. This is not an original-footage production acceptance or an 8 GB GPU benchmark. Nothing was pushed to GitHub.

**Implemented and run:** source verification; MediaPipe geometry and pose; quality/trajectory-aware candidate timing; wrist re-association and conservative screen-space distances; LibreFace 2.0 AU intensity trial; Silero VAD and local Whisper transcript; participant-aware timing/evidence artifacts; horizontally rendered offline video with audio; a self-contained report when opened from the extracted archive.

**Research tests:** DIS, TV-L1 and RAFT-Small on controlled global motion applied to archived face crops. S2D on multiple real clip windows with experimental local preprocessing; raw scores remain in review materials. Neither test licenses a claim that the model reads emotion or that candidate accuracy improved on original footage. Conservative behaviors: no contact assertion, no assigned speaker in V4 ASR, no hidden mental states.

**Viewing:** in the archive open the two result directories’ `review.html` files to seek to evidence. The MP4 files use the archive playback clock, not the original program time. Keep the associated `frames` directory when moving a review. `comparisons/*-comparison.jpg` shows old rendered archive, cropped input, and V4 output at matching playback frames. Read V4_LIMITATIONS.md before interpreting figures.

**Reproduction:** patch series against ca157ee, tracking in branch `v4/cloud-bootstrap`. External model sources and verification inputs are documented rather than redistributing their weights or duplicating old video assets.
