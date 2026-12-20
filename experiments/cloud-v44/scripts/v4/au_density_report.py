"""Audit true LibreFace stride-1 coverage against a source-matched earlier release."""
import argparse
import collections
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

ap=argparse.ArgumentParser()
ap.add_argument("video",type=Path)
ap.add_argument("dense",type=Path)
ap.add_argument("baseline",type=Path)
ap.add_argument("--baseline-source",type=Path,required=True,
                help="baseline source provenance JSON, with derived_sha256 or source_sha256")
args=ap.parse_args()
def jlines(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
p=args.dense
meta=json.loads((p/"manifest.json").read_text())["face_au"]
rows=jlines(p/"face_au.jsonl")
audit=jlines(p/"face_au_availability.jsonl")
old=jlines(args.baseline)
source_digest=sha(args.video)
old_proof=json.loads(args.baseline_source.read_text())
if source_digest != meta["source_sha256"] or source_digest != (
    old_proof.get("derived_sha256") or old_proof.get("source_sha256")
):
    raise SystemExit("AU releases have different or unknown source provenance")
if sha(p/"face_au.jsonl") != meta["output_sha256"]:
    raise SystemExit("AU records do not match the manifest")
if sha(p/"face_au_availability.jsonl") != meta["availability"]["sha256"]:
    raise SystemExit("AU availability records do not match the manifest")
ff=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_frames","-show_entries","frame=best_effort_timestamp_time","-of","json",str(args.video)]))
pts=[float(r["best_effort_timestamp_time"]) for r in ff["frames"]]
if not pts or not all(pts[i]>pts[i-1] for i in range(1,len(pts))):
    raise SystemExit("missing or non-monotonic presentation clock")
if not rows or any(not 0 <= r["source_frame"] < len(pts) for r in rows):
    raise SystemExit("no AU detections, or measurement outside source frame bounds")
pts_diff=max(abs(pts[r["source_frame"]]-r["pts_sec"]) for r in rows)
if pts_diff > .000002:
    raise SystemExit("AU presentation timestamps do not match decoded frame PTS")
def rk(r):return r["actor_id"],r["shot_id"],r["source_frame"]
if collections.Counter(map(rk,rows)) != collections.Counter(rk(r) for r in audit if r["status"]=="measured"):
    raise SystemExit("AU outputs do not agree with the per-row availability record")
def quant(x,fn=statistics.median):
    return round(fn(x),6) if x else None
def q95(x):
    return sorted(x)[math.ceil(.95*len(x))-1]
def summarize(s,e):
    def filt(seq):return [r for r in seq if isinstance(r.get("pts_sec"),(int,float)) and s<=r["pts_sec"]<e]
    m,a,o=filt(rows),filt(audit),filt(old)
    measured_frames={r["source_frame"] for r in m}
    frames=[i for i,t in enumerate(pts) if s<=t<e]
    tracks=collections.Counter((r["actor_id"],r["shot_id"]) for r in m)
    track=tracks.most_common(1)[0][0] if tracks else None
    good=[r for r in a if (r["actor_id"],r["shot_id"])==track and r["status"]=="measured"]
    good.sort(key=lambda r:r["source_frame"])
    distances=[]; ratios=[]; rolls=[]; residual=[]; gaps=[]
    prev=None
    for r in good:
        crop=r["crop"]; residual.append(crop["max_residual_aligned_px"])
        if prev:
            gap=r["source_frame"]-prev["source_frame"]
            gaps.append(gap)
            prev_crop=prev["crop"]
            if gap==1:
                distances.append(math.dist(crop["center_source_px"],prev_crop["center_source_px"]))
                ratios.append(abs(crop["crop_width_source_px"]/prev_crop["crop_width_source_px"]-1)*100.)
                rolls.append(abs(crop["roll_deg"]-prev_crop["roll_deg"]))
        prev=r
    return {"range_pts_sec":[s,e],"video_frames":len(frames),
            "old_measured_rows":len(o),"old_video_frames_with_measurement":len({r["source_frame"] for r in o}),
            "same_new_run_stride8_sampled_rows":sum(r["source_frame"]%8==0 for r in m),
            "new_measured_rows":len(m),"new_video_frames_with_measurement":len(measured_frames),
            "frames_with_no_stage1_row":len(set(frames)-{r["source_frame"] for r in a}),
            "new_sample_status_counts":collections.Counter(r["status"] for r in a),
            "foremost_track_by_valid_row_count":track,"foremost_track_valid_rows":len(good),
            "same_track_adjacent_pairs":len(distances),"same_track_max_between_obs_gap_frames":max(gaps,default=None),
            "same_track_consecutive_motion":{"crop_center_shift_source_px_median":quant(distances),
                                            "crop_center_shift_source_px_p95":quant(distances,q95),
                                            "crop_width_change_percent_median":quant(ratios),
                                            "crop_width_change_percent_p95":quant(ratios,q95),
                                            "crop_roll_delta_deg_median":quant(rolls),
                                            "crop_roll_delta_deg_p95":quant(rolls,q95),
                                            "alignment_residual_aligned_px_p95":quant(residual,q95)}}
blocks=[summarize(s,e) for s,e in (meta.get("pts_windows_half_open") or [(pts[0],math.nextafter(pts[-1],math.inf))])]
print(json.dumps({"source_sha256":sha(args.video),"source_video_frames":len(pts),"old_full_clip_rows":len(old),"audit_status_counts":meta["sample_status_counts"],"old_au_file_sha256":sha(args.baseline),
                  "new_au_file_sha256":sha(p/"face_au.jsonl"),"sample_status_sha256":sha(p/"face_au_availability.jsonl"),
                  "pts_source":"container FFprobe best_effort_timestamp_time; all measured rows checked",
                  "maximum_sample_pts_error_s":pts_diff,"windows":[*blocks]}, ensure_ascii=False,indent=2))
