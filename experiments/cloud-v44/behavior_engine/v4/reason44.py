"""Source-bound deterministic multimodal summaries; no inferred speaker or mental state."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from array import array
from collections import defaultdict
from pathlib import Path
import sys


MOTION = {
    "head_turn_return_candidate": "头部转向后回转",
    "head_pitch_return_candidate": "头部俯仰后回位",
    "left_arm_raise_return_candidate": "左臂抬起并回落（二维候选）",
    "right_arm_raise_return_candidate": "右臂抬起并回落（二维候选）",
    "head_yaw_excursion": "头部转向",
    "sustained_head_orientation": "头部保持偏向（二维观测）",
    "torso_lateral_lean_candidate": "躯干侧向倾斜",
    "bilateral_wrist_opening_projection":"双手向两侧分开（画面）",
    "wrist_rise_projection": "手腕在画面中向上移动",
    "wrist_lower_projection": "手腕在画面中向下移动",
    "lateral_wrist_sweep_projection": "手腕在画面中横向移动",
    "brief_eye_closure": "短暂闭眼（面部几何）",
    "sustained_eye_closure": "持续闭眼（面部几何）",
    "mouth_corner_raise": "嘴角上抬（面部几何）",
    "lip_press_candidate": "嘴唇压紧（面部几何候选）",
    "projected_wrist_spread_candidate": "两腕在画面中横向分开",
}
AU_NAMES = {"AU01":"内眉上抬","AU02":"外眉上抬","AU04":"眉部下压",
            "AU05":"上眼睑抬起","AU06":"面颊上抬","AU07":"眼睑收紧",
            "AU09":"鼻部收皱","AU10":"上唇上抬","AU12":"嘴角上抬",
            "AU14":"嘴角收紧","AU15":"嘴角向下","AU17":"下巴上抬",
            "AU20":"嘴唇向两侧拉伸","AU23":"嘴唇绷紧","AU24":"压唇",
            "AU25":"唇部分开","AU26":"下颌下降","AU45":"眨眼"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def numeric(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return float(x)


def interval(row):
    a = next((x for k in ("start_s","start_sec","start") if (x := numeric(row.get(k))) is not None), None)
    b = next((x for k in ("end_s","end_sec","end") if (x := numeric(row.get(k))) is not None), None)
    return (a, b) if a is not None and b is not None and a < b else (None, None)


def overlap(a,b,c,d):
    return max(0.0,min(b,d)-max(a,c)) if c is not None else 0.0


def evidence_from(row, label, source):
    return {"label": label, "text": MOTION.get(label, label), "source": source,
            "source_frames": row.get("source_frames", []), "observation_id": row.get("event_id"),
            "start_s": interval(row)[0], "end_s": interval(row)[1],
            "measurement": row.get("peak_observation"), "shot_id": row.get("shot_id"),
            "measurement_fields":row.get("source_fields",[]),
            "right_censored":row.get("right_censored"),
            **({"outward_displacement_shoulder_widths":row["outward_displacement_shoulder_widths"]}
                if label=="bilateral_wrist_opening_projection" and "outward_displacement_shoulder_widths" in row else {})}


def audio_prosody(video, *, block_s=.1, sample_rate=16000):
    """RMS and clipping on source-aligned mono PCM blocks, not voice traits."""
    info = json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries",
        "stream=codec_type,start_time","-of","json",str(video)]))
    streams=info.get("streams", [])
    video_start = next((s.get("start_time") for s in streams if s.get("codec_type") == "video"),None)
    audio_start = next((s.get("start_time") for s in streams if s.get("codec_type") == "audio"),None)
    if video_start is None or audio_start is None:
        return []
    offset = float(audio_start)-float(video_start)
    pcm=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",str(video),"-map","0:a:0",
                                 "-vn","-ac","1","-ar",str(sample_rate),"-f","s16le","pipe:1"])
    a=array("h"); a.frombytes(pcm)
    if sys.byteorder=="big":
        a.byteswap()
    block=int(sample_rate*block_s)
    levels=[]
    for i in range(0,len(a)-block+1,block):
        x=a[i:i+block]
        q=math.sqrt(sum(s*s for s in x)/len(x))/32768
        levels.append({"start_s":offset+i/sample_rate, "end_s":offset+(i+block)/sample_rate,
                       "rms_dbfs":round(20*math.log10(max(q,1e-6)),3),
                       "clip_fraction":round(sum(abs(s)>=32760 for s in x)/len(x),6)})
    return levels


def acoustic_summary(prosody, a,b):
    selected=[x for x in prosody if a <= (x["start_s"]+x["end_s"])/2 < b]
    if len(selected)<4:
        return None
    levels=sorted(x["rms_dbfs"] for x in selected)
    # Inclusive deciles keep short windows comparable to longer windows.
    deciles=statistics.quantiles(levels,n=10,method="inclusive")
    lo,hi=deciles[0],deciles[-1]
    return {"label":"mixed_audio_level","text":f"混合音轨电平中位数 {statistics.median(levels):.1f} dBFS；分位差 {hi-lo:.1f} dB",
            "source":"ffmpeg_pcm_mono","source_frames":[],"scope":"global_mixed_audio",
            "start_s":selected[0]["start_s"],"end_s":selected[-1]["end_s"],
            "rms_median_dbfs":round(statistics.median(levels),3),"rms_p90_minus_p10_db":round(hi-lo,3),
            "block_count":len(levels),
            "max_clip_fraction":max(x["clip_fraction"] for x in selected)}


def _context(a,b,vad,asr,prosody):
    direct=[]; model=[]
    if (level := acoustic_summary(prosody,a,b)) is not None:
        direct.append(level)
    for i,row in enumerate(vad):
        c,d=interval(row)
        if overlap(a,b,c,d)<.15:
            continue
        model.append({"label":"global_vad","text":"检测到混合音轨有语音","source":"global_audio_vad",
            "source_frames":[],"observation_id":row.get("id",i),"start_s":c,"end_s":d,
            "scope":"global_mixed_audio"})
    for i,row in enumerate(asr):
        c,d=interval(row)
        value=row.get("text")
        if overlap(a,b,c,d)<.2 or not isinstance(value,str) or not value.strip():
            continue
        model.append({"label":"global_asr","text":value.strip()[:160],"source":"local_asr",
            "source_frames":[],"observation_id":row.get("id",i),"start_s":c,"end_s":d,
            "scope":"global_mixed_audio","speaker_id":None,"quality":"unverified_asr"})
    return direct,model


def _sessions(motion, au):
    rows=defaultdict(lambda: ([],[]))
    for row in motion:
        actor=row.get("actor_id") or row.get("person_id")
        c,d=interval(row)
        kind=row.get("kind")
        if actor and actor!="unknown" and c is not None and kind in MOTION:
            rows[(actor,row.get("shot_id"),row.get("identity_scope"))][0].append(row)
    for row in au:
        actor=row.get("actor_id") or row.get("person_id")
        t=numeric(row.get("pts_sec"))
        if t is None: t=numeric(row.get("time_s"))
        vals=row.get("intensities_0_to_5") or row.get("intensity_0_to_5") or row.get("au_intensity")
        if actor and actor!="unknown" and t is not None and isinstance(vals,dict) and vals:
            rows[(actor,row.get("shot_id"),row.get("identity_scope"))][1].append((t,row,vals))
    return rows


def _au_evidence(samples,a,b):
    by_au=defaultdict(list)
    for t,r,values in samples:
        if not a <= t < b: continue
        for key,val in values.items():
            v=numeric(val)
            if key in AU_NAMES and v is not None and 0<=v<=5:
                by_au[key].append((t,v,r.get("source_frame",r.get("frame_index"))))
    model=[]
    for au,seq in by_au.items():
        if len(seq)<2:
            continue
        med=statistics.median(v for _,v,_ in seq)
        if med < 1.4:
            continue
        model.append({"label":au,"text":f"{AU_NAMES[au]}（{au} 模型强度 {med:.1f}/5）",
            "source":"libreface_au","source_frames":sorted({v[2] for v in seq if isinstance(v[2],int)}),
            "start_s":min(v[0] for v in seq),"end_s":max(v[0] for v in seq),
            "median_intensity_0_to_5":round(med,3),"valid_samples":len(seq)})
    return sorted(model,key=lambda v:(-v["median_intensity_0_to_5"],v["label"]))[:2]


def summarize(motion,au,vad,asr,prosody,start,end,*,step=1.,flow=()):
    """Each actor gets only its own observed clip-local intervals; audio remains global."""
    actor_channels=_sessions(motion,au)
    flows=defaultdict(list)
    for f in flow:
        if f.get("actor_id") not in (None,"unknown") and f.get("trusted_local_residual") is True:
            k=(f["actor_id"],f.get("shot_id"),f.get("identity_scope"))
            flows[k].append(f)
            actor_channels.setdefault(k,([],[]))
    output=[]
    for i in range(math.ceil((end-start)/step)):
        a=round(start+i*step,6); b=round(min(end,start+(i+1)*step),6)
        g_direct,g_model=_context(a,b,vad,asr,prosody)
        global_clauses=[]
        if any(x["label"]=="global_vad" for x in g_model): global_clauses.append("音轨有语音，未归属人物")
        if any(x["label"]=="global_asr" for x in g_model): global_clauses.append("已有本地转录")
        if g_direct and not global_clauses: global_clauses.append("已测混合音轨电平")
        if global_clauses:
            output.append({"start_s":a,"end_s":b,"actor_id":None,"shot_id":None,
                "direct_observations":g_direct,"model_observations":g_model,
                "uncertainty":["混合音轨，不能归属人物"],"summary_zh":"；".join(global_clauses)})
        for (actor,shot,scope),(events,samples) in actor_channels.items():
            direct=[]
            for r in events:
                c,d=interval(r)
                if overlap(a,b,c,d)<.06: continue
                label=r["kind"]
                origin=r.get("source") or ("whole_picture_pose_projection" if r.get("identity_scope")=="whole_picture_pose_within_shot_only"
                                           else "vision_geometry_candidate")
                direct.append(evidence_from(r,label,origin))
            bilateral=[v for v in direct if v["label"]=="bilateral_wrist_opening_projection"]
            direct=[v for v in direct if v["label"]!="lateral_wrist_sweep_projection" or not any(
                overlap(v["start_s"],v["end_s"],other["start_s"],other["end_s"])>.066 for other in bilateral)]
            ranks={"bilateral_wrist_opening_projection":0,"head_turn_return_candidate":1,
                   "head_pitch_return_candidate":1,"left_arm_raise_return_candidate":1,
                   "right_arm_raise_return_candidate":1,"sustained_head_orientation":4}
            direct=sorted(direct,key=lambda x:(ranks.get(x["label"],2),x["start_s"],x["label"]))[:3]
            model=_au_evidence(samples,a,b)
            local=[r for r in flows[(actor,shot,scope)] if a <= r["start_s"] < b and
                   isinstance((r.get("regions") or {}).get("mouth"),dict)]
            if len(local)>=3:
                raw=statistics.median(r["regions"]["mouth"]["raw_median_px"] for r in local)
                residual=statistics.median(r["regions"]["mouth"]["residual_median_px"] for r in local)
                direct.append({"label":"mouth_residual_flow","text":f"口部对齐后残余位移 {residual:.2f} px",
                    "source":"head_aligned_DIS_resolution160","start_s":local[0]["start_s"],"end_s":local[-1]["end_s"],
                    "source_frames":sorted({n for r in local for n in r["source_frames"]}),
                    "median_raw_px":raw,"median_residual_px":residual,"pairs":len(local)})
            if not direct and not model: continue
            observable=[x for x in direct if x["label"]!="mouth_residual_flow"]
            # The narrower projected-wrist labels remain in the attributed evidence,
            # but do not repeat them in a headline when a bilateral action is supported.
            lead=([x for x in observable if x["label"] not in {
                "lateral_wrist_sweep_projection","wrist_lower_projection","wrist_rise_projection"
            }] if bilateral else observable)
            clauses=list(dict.fromkeys(x["text"] for x in lead[:2]+model[:1]))
            if not clauses and direct:
                clauses=["仅测得口部局部位移，未据此判定动作"]
            output.append({"start_s":a,"end_s":b,"actor_id":actor,"shot_id":shot,
                "identity_scope":scope,"direct_observations":direct,"model_observations":model,
                "uncertainty":[*(["只记录可见动作候选"] if any(x["label"]!="mouth_residual_flow" for x in direct) else []),
                               *(["对齐残余包含噪声，不能单独识别动作"] if any(x["label"]=="mouth_residual_flow" for x in direct) else []),
                               *(["AU为模型输出，非心理状态"] if model else [])],
                "summary_zh":"；".join(clauses)[:85]})
    global_at={r["start_s"]:i for i,r in enumerate(output) if r["actor_id"] is None}
    for i,row in enumerate(output):
        row["row_id"]=f"evidence44_{i:06d}"
        if row["actor_id"] is not None and row["start_s"] in global_at:
            row["related_evidence"]=[{"row_id":f'evidence44_{global_at[row["start_s"]]:06d}',
                                     "relation":"time_overlap_only"}]
    return output


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path else []


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--artifact-dir", required=True, type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--flow",type=Path,help="optional source-matched optical flow with companion manifest")
    p.add_argument("--start",type=float,default=0.)
    p.add_argument("--end",type=float,required=True)
    p.add_argument("--window",type=float,default=1.)
    args=p.parse_args(argv)
    if not (0<=args.start<args.end and .25<=args.window<=10 and math.isfinite(args.end)):
        p.error("invalid start/end/window")
    d=args.artifact_dir
    ver=json.loads((d/"manifest.json").read_text())
    source_sha=digest(args.video)
    proof=ver.get("source_sha256") or ver.get("input_video_sha256") or (ver.get("data_version") or {}).get("source_sha256")
    if proof!=source_sha:
        raise ValueError("analysis manifest does not match input video")
    names=["observations.jsonl","face_au.jsonl","global_speech.jsonl","audio_turns.jsonl"]
    paths=[d/n if (d/n).is_file() else None for n in names]
    inputs=[read_rows(p) for p in paths]
    flow=[]
    if args.flow:
        m=json.loads(args.flow.with_suffix(".manifest.json").read_text())
        if m.get("source_sha256")!=source_sha or m.get("observation_sha256")!=digest(args.flow):
            raise ValueError("flow cannot be verified against reason source")
        flow=read_rows(args.flow)
        # Matching media is not matching identity. Joining actor-level artifacts also
        # requires the identical Stage 1 measurement input, or an isolated namespace.
        if m.get("mode")=="same_stage1_tracks":
            if m.get("features_sha256")!=ver.get("input_sha256"):
                raise ValueError("flow identity could not be bound to the same Stage 1 input")
        elif m.get("mode")=="isolated_track_not_reconciled":
            if not all(isinstance(r.get("identity_scope"),str) and
                       r["identity_scope"].startswith("isolated_flow_window_") and
                       isinstance(r.get("actor_id"),str) and r["actor_id"].startswith(r["identity_scope"]+"_")
                       for r in flow):
                raise ValueError("isolated flow must retain an explicitly separate identity namespace")
        else:
            raise ValueError("unrecognized optical flow identity scope")
        paths.append(args.flow)
    outputs=summarize(*inputs,audio_prosody(args.video),args.start,args.end,step=args.window,flow=flow)
    out=args.output
    manifest=out.with_suffix(".manifest.json")
    if out.exists() or manifest.exists():
        raise FileExistsError(out)
    with out.open("x",encoding="utf-8") as f:
        for row in outputs: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    with manifest.open("x",encoding="utf-8") as f:
        json.dump({"schema":"v44-evidence-reasoning-1","source_sha256":source_sha,
            "observation_sha256":digest(out),"source_manifest_sha256":digest(d/"manifest.json"),
            "artifact_sha256":{p.name:digest(p) for p in paths if p},
            "mode":"deterministic_no_llm","window_s":args.window,"start_s":args.start,"end_s":args.end,
            "row_count":len(outputs)},f,indent=2)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
