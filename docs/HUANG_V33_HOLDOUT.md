# Huang Tingting V3.3 independent holdout check

## Scope

This is a reproducible cross-period diagnostic of the current V3.3 pipeline. It uses six pre-existing holdout windows, none overlapping the focused source interval 12:50–14:38.68. The windows are 65–69, 185–189, 352–356, 462–466, 575–579, and 718–722 seconds (600 frames total at 25 fps). They came from `scripts/v3/holdout.json`; they were not selected from this run's event output.

Source: `/home/kswlt/Downloads/SNH48总决选御三家专访完整版 Big磅来了：总选以来的感受及对未来的期望【冯薪朵 李艺彤 黄婷婷】.mp4`  
SHA-256: `82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e`  
Run directory: `outputs/huang_v33_holdout/`  
Reproduce: `.venv/bin/python -m behavior_engine v3 '<source>' outputs/huang_v33_holdout --windows scripts/v3/huang_v33_holdout.json --encoder libx264`

The run log is `outputs/huang_v33_holdout/run.log`; artifact manifests retain content hashes and stage lineage. Existing runs and V2 outputs were not overwritten.

## Findings

- V3.3 reported 600/600 face observations as detected and internally valid in these sampled windows. This is a model quality-gate count, not a manually verified face-detection accuracy score. It says nothing about unsampled frames or identity ground truth.
- The target person ID remained `target_focus` throughout the features and events. All 600 audio speaker labels were `unknown`; all 600 person-speech labels were `unknown` or `no_global_voice`. The ASR generated 12 pending-review transcript segments. No speaker attribution or human transcript accuracy is claimed.
- Hand-speed records were present in 36/600 frames, concentrated in windows 352–356 s (17) and 718–722 s (19). They were absent in the other four short windows. This confirms the pipeline can emit timed hand-speed samples in some windows; it does not confirm gesture recall or ownership.
- Macro model outputs were sampled 120 times (20/window). They remain uncalibrated appearance estimates and are not evidence of inner emotion.
- Stage2 emitted 31 atomic items: 8 candidate, 22 context, 1 confounded. Metrics: blink 17, smile 4, speech pause 3, jaw 2, pitch 2, browUp 1, flow 1, roll 1. No ground-truth positives or negatives were available, so these are output counts, not precision/recall.

Per-window detector/event counts and the original/output visual comparison are in [huang_v33_holdout_metrics.json](huang_v33_holdout_metrics.json) and [huang_v33_holdout_contact.jpg](huang_v33_holdout_contact.jpg).

## Repair made during this run

The first real multi-window run completed face through Stage3, then failed in Stage4 with `ValueError: render requires a single continuous window`. Stage4 only supported one continuous window, which made the existing disjoint holdout configuration non-renderable. The renderer now exports each disjoint interval as a separate short MP4 with an explicit source-frame/time map instead of concatenating gaps. A regression test covers filenames, exact window boundaries, source times, durations, and audio source metadata.

Outputs:

- `outputs/huang_v33_holdout/stage4/V3_window_00.mp4` — source 01:05–01:09
- `outputs/huang_v33_holdout/stage4/V3_window_01.mp4` — source 03:05–03:09
- `outputs/huang_v33_holdout/stage4/V3_window_02.mp4` — source 05:52–05:56
- `outputs/huang_v33_holdout/stage4/V3_window_03.mp4` — source 07:42–07:46
- `outputs/huang_v33_holdout/stage4/V3_window_04.mp4` — source 09:35–09:39
- `outputs/huang_v33_holdout/stage4/V3_window_05.mp4` — source 11:58–12:02

All six clips are 1920×1080 H.264/AAC, 4.00 s each, and pass full FFmpeg decode. For the first clip, decoded mono 8 kHz audio aligned to the source at 65.00 s with zero-sample lag and normalized correlation 0.999984. This audio-sync measurement was not repeated on all six clips.

Visual inspection of the contact sheet confirms the clips retain the three-person wide shot and the overlay clock corresponds to each source interval. The current V3.3 renderer still uses the older purple panel and makes the original wide shot small inside its dashboard; this is suitable for a pipeline holdout check but does not meet the later warm-white visual direction or mobile readability request. It is not a final style approval.

## Tests and runtime

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/behavior_engine` — **57 passed**. Plugin autoload must be disabled because a host ROS pytest plugin imports unavailable `lark` from the system ROS installation.
- Stage4 holdout rendering: 11.935 s for six separate 4-second clips.
- Stage timings printed on the first run: face 16.73 s; body 11.866 s; macro 9.704 s; motion 4.47 s; peers 2.865 s; audio 8.294 s; Stage1 0.133 s; Stage2 0.050 s; Stage3 1.856 s; Stage4 11.935 s. These are observed per-stage wall times on this host, not a GPU benchmark. Face/body/macro ran via CPU/XNNPACK; ASR reported CUDA. Peak GPU memory was not measured during this holdout run.

## Limits

There is no human-labelled holdout set here. Event correctness, gesture recall, AU quality, transcript word accuracy, and identity correctness remain unverified. The contact sheet is a visual check of representative frames, not a frame-by-frame human annotation. This run validates stage execution, lineage, independent time coverage, rendering/decode, and one audio sync sample only.
