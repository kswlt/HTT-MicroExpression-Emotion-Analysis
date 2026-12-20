import json
import shutil
import subprocess

import pytest

from behavior_engine.v4.lab_render import Analysis, bind_video, main, sha, trusted_rows


def make_json(p, data):
    p.write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
    return p


def make_rows(p, data):
    p.write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in data),encoding="utf-8")
    return p


def test_no_stale_or_inferred_observations(tmp_path):
    make_json(tmp_path/"manifest.json",{})
    make_rows(tmp_path/"face_au.jsonl",[
        {"actor_id":"left","pts_sec":1,"shot_id":2,"intensity_0_to_5":{"AU04":0.2}},
        {"actor_id":"right","pts_sec":1.25,"shot_id":2,"intensity_0_to_5":{"AU04":4.5}},
    ])
    make_rows(tmp_path/"observations.jsonl",[
        {"actor_id":"left","start_s":1,"peak_s":1.12,"end_s":1.3,"shot_id":2,"kind":"brief_eye_closure"}])
    v=Analysis(tmp_path, "no_registered_source")
    assert v.view(0)["sample"] is None
    assert v.view(1.26)["sample"]["actor_id"]=="left"
    assert len(v.view(1.26)["traces"])==1
    assert v.view(1.26)["vad"] is None
    assert v.view(2)["sample"] is None
    assert v.view(2)["exp"] is None


def test_binding_rejects_unmatched_source_and_optional_observation(tmp_path):
    video=tmp_path/"video"
    video.write_bytes(b"source")
    manifest={"input_sha256":"obs_hash","source_sha256":"incorrect"}
    with pytest.raises(ValueError,match="source"):
        bind_video(video,tmp_path,manifest)
    m=tmp_path/"alignment.json"
    make_json(m,{"source_sha256":sha(video),"analysis_input_sha256":"wrong",
                 "reference_source_sha256":"incorrect","clock_alignment":"PTS checked"})
    with pytest.raises(ValueError,match="source"):
        bind_video(video,tmp_path,manifest,m)
    manifest["source_sha256"]=sha(video)
    assert bind_video(video,tmp_path,manifest)==(sha(video),"exact_source_sha256")
    table=make_rows(tmp_path/"pose.jsonl",[])
    make_json(table.with_suffix(".manifest.json"),{"source_sha256":sha(video),"observation_sha256":"wrong"})
    with pytest.raises(ValueError,match="digest"):
        trusted_rows(table,sha(video))


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),reason="FFmpeg required")
def test_export_both_dimensions_and_preserves_audio(tmp_path):
    from behavior_engine.v4.lab_render import FONT_DIR
    if not (FONT_DIR/"NotoSansCJK-Regular.ttc").is_file():
        pytest.skip("CJK render font not installed")
    video=tmp_path/"source.mp4"
    subprocess.run(["ffmpeg","-loglevel","error","-nostdin","-f","lavfi","-i","color=c=red:s=320x180:r=10:d=1,drawbox=c=lime:t=fill:enable='gte(t,0.2)'",
                    "-f","lavfi","-i","sine=frequency=440:sample_rate=48000:duration=1",
                    "-c:v","libx264","-threads","1","-c:a","aac","-t","1",str(video)],check=True)
    out=tmp_path/"exports"
    make_json(tmp_path/"manifest.json",{"source_sha256":sha(video)})
    assert main(["--video",str(video),"--analysis",str(tmp_path),"--out",str(out),"--start",".2","--end",".8"])==0
    manifest=json.loads((out/"render_manifest.json").read_text())
    assert manifest["frame_count"]==6
    assert manifest["start_source_s"]==.2
    for form,w,h in (("landscape",1920,1080),("portrait",1080,1920)):
        p=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",
                                              str(out/f"{form}.mp4")]))
        v,a=p["streams"]
        assert (v["codec_type"],v["width"],v["height"],v["nb_frames"])==("video",w,h,"6")
        assert a["codec_type"]=="audio"
        assert abs(float(a["duration"])-.6)<.03
        rgb=subprocess.check_output(["ffmpeg","-loglevel","error","-i",str(out/f"{form}.mp4"),
                                     "-vf","crop=8:8:500:400,format=rgb24","-frames:v","1",
                                     "-f","rawvideo","-threads","1","pipe:"])
        assert len(rgb)==8*8*3 and rgb[1]>180 and rgb[0]<35


def test_duration_uses_exact_stream_ticks(monkeypatch):
    import math
    from behavior_engine.v4.lab_render import probe
    report={"format":{"duration":"95.566667"},"streams":[{
        "codec_type":"video", "width":1392, "height":784, "r_frame_rate":"30/1",
        "duration":"95.566667","duration_ts":1467904,"time_base":"1/15360"}]}
    monkeypatch.setattr(subprocess,"check_output",lambda args:json.dumps(report).encode())
    _,fps,exact=probe("archive.mp4")
    assert math.ceil(fps*exact)==2867


def test_alternate_evidence_stays_separate_from_au_and_shots(tmp_path):
    from behavior_engine.v4.lab_render import TimeIndex
    make_json(tmp_path/"manifest.json",{})
    make_rows(tmp_path/"face_au.jsonl",[
        {"actor_id":"au_subject","pts_sec":1.0,"shot_id":2,"intensity_0_to_5":{"AU04":0.2}}])
    v=Analysis(tmp_path,"no_registered_source")
    v.shots=TimeIndex([{"start":0.5,"end":2.0,"shot_id":2}],"start")
    v.regions=TimeIndex([
        {"actor_id":"au_subject","pts_sec":1.21,"shot_id":1,"eyes_xyxy":[0,0,10,10]},
        {"actor_id":"pose_subject","pts_sec":1.2,"shot_id":2,"eyes_xyxy":[0,0,10,10]}],"pts_sec")
    s=v.view(1.21)
    assert s["sample"]["actor_id"]=="au_subject"
    assert s["region"]["actor_id"]=="pose_subject"
    assert s["region_is_alternate"] is True
    assert v.view(1.32)["region"] is None


def test_reasoning_and_expression_are_digest_bound_and_time_limited(tmp_path):
    make_json(tmp_path/"manifest.json",{})
    source="synthetic-source"
    reason=make_rows(tmp_path/"reason.jsonl",[{
        "start_s":1.0,"end_s":1.25,"actor_id":"p1",
        "summary_zh":"嘴部开合同一时段叠加语音",
        "direct_observations":[{"label":"唇部开合","source_frames":[30]}],
        "uncertainty":["说话人未确认"]}])
    ex=make_rows(tmp_path/"expression.jsonl",[
        {"start_s":.95,"end_s":1.25,"actor_id":"p1","shot_id":1,"scores":{"neutral":.58,"happy":.42}},
        {"start_s":2.0,"end_s":3.0,"actor_id":"p1","shot_id":1,"scores":{"neutral":1.5}}])
    for path in (reason,ex):
        make_json(path.with_suffix(".manifest.json"),{"source_sha256":source,"observation_sha256":sha(path)})
    analysis=Analysis(tmp_path,source,expression=ex,reasoning=reason)
    assert analysis.view(1.1)["reasoning"]["summary_zh"]=="嘴部开合同一时段叠加语音"
    assert analysis.view(1.1)["exp"]["scores"]["happy"]==.42
    assert analysis.view(1.4)["reasoning"] is None
    assert analysis.view(2.2)["exp"] is None
    with pytest.raises(ValueError,match="mismatch"):
        Analysis(tmp_path,"unmatched",reasoning=reason)


def test_dense_au_retains_valid_peak_without_showing_over_gaps(tmp_path):
    make_json(tmp_path/"manifest.json",{})
    ts=[1.0,1.03333,1.06667,1.1,1.13333,1.6]
    make_rows(tmp_path/"face_au.jsonl",[
        {"actor_id":"p","pts_sec":t,"shot_id":3,"intensity_0_to_5":{"AU25":4.1 if i==2 else .05}}
        for i,t in enumerate(ts)])
    a=Analysis(tmp_path,"synthetic")
    assert a.au_gap<.1
    assert a.view(1.06667)["sample"]["intensity_0_to_5"]["AU25"]==4.1
    assert a.view(1.13333)["sample"]["intensity_0_to_5"]["AU25"]==.05
    assert a.view(1.16667)["sample"] is None
    assert a.view(1.3)["sample"] is None


def test_wrist_speed_has_no_segment_across_pose_dropout():
    from behavior_engine.v4.lab_render import wrist_signals
    seq=[]
    for sec,x in [(0,100),(.1,110),(.9,160)]:
        seq.append({"person_id":"body","shot_id":1,"pts_sec":sec,
                    "keypoints":{"left_shoulder":[100,60,0,.95],"right_shoulder":[150,60,0,.95],
                                 "left_wrist":[x,90,0,.95]}})
    rows=wrist_signals(seq).data
    assert rows[0]["wrist_speed"] is None
    assert rows[1]["wrist_speed"]==pytest.approx(2.0)
    assert rows[2]["wrist_speed"] is None



def test_bilateral_conclusion_takes_priority_only_within_verified_interval(tmp_path):
    make_json(tmp_path/"manifest.json",{})
    make_rows(tmp_path/"face_au.jsonl",[
        {"actor_id":"face","pts_sec":1,"shot_id":2,"intensity_0_to_5":{"AU04":.2}}])
    table=make_rows(tmp_path/"reason.jsonl",[
        {"start_s":1.0,"end_s":2.0,"actor_id":"face","shot_id":2,"summary_zh":"头部方向改变"},
        {"start_s":1.0,"end_s":2.0,"actor_id":"body","shot_id":2,"summary_zh":"双手向两侧分开",
         "direct_observations":[{"label":"bilateral_wrist_opening_projection",
                                  "start_s":1.20,"end_s":1.29}]}])
    make_json(table.with_suffix(".manifest.json"),{"source_sha256":"known","observation_sha256":sha(table)})
    a=Analysis(tmp_path,"known",reasoning=table)
    assert a.view(1.15)["reasoning"]["actor_id"]=="face"
    assert a.view(1.22)["reasoning"]["actor_id"]=="body"
    assert a.view(1.22)["sample"]["actor_id"]=="face"
    assert a.view(1.31)["reasoning"]["actor_id"]=="face"



def test_body_retains_its_own_source_bound_shot_namespace(tmp_path):
    from behavior_engine.v4.lab_render import TimeIndex
    make_json(tmp_path/"manifest.json",{})
    make_rows(tmp_path/"face_au.jsonl",[
        {"actor_id":"face","pts_sec":1.1,"shot_id":2,"intensity_0_to_5":{"AU04":.2}}])
    table=make_rows(tmp_path/"pose.jsonl",[{
        "pts_sec":1.09,"person_id":"body_s017_001","shot_id":17,"keypoints":{}}])
    make_json(table.with_suffix(".manifest.json"),{"source_sha256":"known","observation_sha256":sha(table)})
    make_rows(tmp_path/"observations.jsonl",[
        {"actor_id":"body_s017_001","start_s":1.0,"end_s":1.4,"peak_s":1.1,"shot_id":17,
         "kind":"bilateral_wrist_opening_projection","identity_scope":"whole_picture_pose_within_shot_only"}])
    a=Analysis(tmp_path,"known",pose=table)
    a.shots=TimeIndex([{"start":.9,"end":1.3,"shot_id":2},{"start":1.3,"end":1.8,"shot_id":3}],"start")
    assert a.view(1.1)["event"]["kind"]=="bilateral_wrist_opening_projection"
    assert a.view(1.1)["pose"][0]["shot_id"]==17
    assert a.view(1.1)["sample"]["shot_id"]==2
    assert a.view(1.31)["event"] is None



def test_live_hand_crop_never_reuses_previous_source_frame(tmp_path):
    from behavior_engine.v4.lab_render import TimeIndex
    make_json(tmp_path/"manifest.json",{})
    a=Analysis(tmp_path,"known")
    a.hand_regions=TimeIndex([{"pts_sec":1.0,"shot_id":2,"quality":.9,
                              "hand_xyxy":[5,5,70,70],"wrist_xy":[24,33]}],"pts_sec")
    assert a.view(1.0)["independent_hand"] is not None
    assert a.view(1.03333)["independent_hand"] is None
