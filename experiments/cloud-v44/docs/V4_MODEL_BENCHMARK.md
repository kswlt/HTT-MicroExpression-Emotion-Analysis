# V4 engineering checks (not accuracy)

Cloud platform: Python 3.12, FFmpeg, CPU. Verified baseline GitHub commit ca157ee.

- OpenCV 5.1.0.95 passed package installation but the real CLI route failed with `cv2.HOGDescriptor` missing.
- OpenCV 4.11.0.86, NumPy 1.26.4, SciPy 1.15.3 passed the legacy engine's 34 tests and a complete 2-second synthetic four-stage CLI run with local fallback backends.
- V4 adds 8 tests for temporal/quality gates, identity and shot isolation, one-to-one metric scoring and non-causal timing. A real-source accuracy benchmark is not yet scored.
- For formal validation, freeze clip identity and source PTS, split by source/person to avoid leakage, independently verify class, start/peak/end and actor identity, and count missing detections as abstentions rather than zeros. Use independent examples for speaking, blinking, neutral listening, head turns, hard negatives and confounded interactions. Report coverage and failure cases in addition to precision/recall. For unlabeled clips, report only engineering behavior.

Additional render-derived smoke input: four seconds (120 decoded frames) of the existing public-repo V5 preview, which already contains overlays. MediaPipe Face/Pose on CPU and all four stages ran; the resulting 144 observation rows produced 6 V4 candidates and 5 timing-only links. Stage 1 took 16.716 s in this run. The legacy tracker reported 11 track summaries, not 11 people. That fragmentation and the pre-rendered overlays mean this asset is unsuitable for identity or action accuracy scoring. The wrist-distance proxy is explicitly named projected wrist spread, not validated arm extension.

## Archive ROI diagnostics
The existing annotated clips are independently processed end-to-end for the available scope. A main picture ROI is used to prevent embedded closeups from being processed as extra people. Old archive slow motion and any title marks baked into the ROI remain; durations are **archive playback** seconds. Never map candidate timing to the unavailable 12:50 source sequence.

For the 20.63-second archive, full canvas vs ROI yielded 42 vs 28 track/shot groups and 33 vs 20 action candidates. Pose/hand sampling cadence was also changed for the ROI run, so this is a diagnostic, not an isolated accuracy ablation. In the ROI run, 93 hand observations did not pass the ownership gate. Tracks are not the number of people. Inspect missed candidates and uncertain ownership rather than estimating precision without annotations.

### Controlled optical flow
4 genuine crops × 2 imposed transforms. Mean endpoint error on known translation (px): DIS 0.041, TV-L1 0.009, RAFT-Small 0.119. Under a 9-degree rotation with translation/scale: DIS 0.567, TV-L1 0.409, RAFT-Small 0.399. Residual DIS after an independently estimated inverse transform averaged 0.224 px in those rotation cases. The solved motion was global and synthetic; the residual and endpoint error are different measurements. Use DIS with alignment as the CPU baseline and reserve heavier algorithms for ambiguous cases; do not infer micro-expression accuracy here.

## Compiled archive validation
Both available ROI-derived archive inputs have full validated V4 renders (1280×720, original archive sound). Evidence links were checked on disk and the generated streams fully decoded.

| Archive | Playback length | CPU Stage 1 | V4 candidates / time edges | LibreFace observations | ASR segments (unverified) |
|---|---:|---:|---:|---:|---:|
| V5 Huang | 95.57 s / 2,867 frames | 197.56 s | 73 / 115 | 86 | 32 |
| V5 Li preview | 20.63 s / 619 frames | 50.27 s | 20 / 11 | 54 | 5 |

These are engineering counts. The tracked-subject foreground may fragment into multiple IDs; the reports do not call IDs known persons. No manually validated accuracy was computed. The V4 report shows a bounded evidence shortlist, while its JSONL preserves all candidates.

## S2D feasibility (inference-only)
Strict pretrained DFEW split-01 plus the upstream MobileFaceNet landmark checkpoint was exercised on a CPU. The shorter archived clip yielded 7 usable windows across 0.5, 1, 2, and 4 seconds in **archive** time; observed forwards took 6.77–9.53 s per window. All seven selected the same class index (scores roughly 0.51), which does not show discriminating behavior for this clip. The windows heavily overlap and comprise one selected track. No affect-label accuracy claim or production activation is made. The legacy timm 0.6.12 import needed two dataclass default-factory fixes under Python 3.12; the separate optional runtime was used only for this experiment.

Matched playback frames were inspected in three columns (old annotated source, source ROI, V4 render). Zero-lag decoded audio waveform correlations were 0.99926 (95.57-second archive) and 0.99885 (20.63-second archive), measured in 16 kHz mono against the available archived input. This measures alignment and preservation of that archive sound, not recovery of the original production audio.

The second S2D trial added 7 usable windows from the 95.57-second archive. All seven selected class index 2 there; the 20.63-second archive selected index 1 on all seven. Across both CPU trials measured per-window forwards ranged from 6.52 to 10.19 s. Selection biased toward long clean tracks, so these results show execution but not robustness. No S2D window labels were promoted to the rendered interface.

Final tests: 34 legacy engine tests plus 18 V4 tests passed. The package wheel built; audit checked 146 HTML evidence/media links for the longer preview and 62 for the shorter. No NVIDIA/8 GiB validation was performed.
