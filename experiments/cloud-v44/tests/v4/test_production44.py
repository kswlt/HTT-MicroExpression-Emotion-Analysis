import hashlib
import json
from pathlib import Path

import pytest

from behavior_engine.v4.deploy_assets44 import manifest, required, target, verify
from behavior_engine.v4.production44 import approved_expression, main, offline_env, prepare_bound


def put(p,obj):
    p.write_text(json.dumps(obj),encoding="utf-8")
    return p


def hx(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_production_profiles_separate_from_cpu_smoke_and_have_pinned_assets(tmp_path):
    pp=manifest("profiles")
    models=manifest("models")
    assert pp["cloud-cpu"]["llm"] is None and pp["cloud-cpu"]["vlm"] is None
    assert pp["local-8gb"]["llm"]=="qwen3-4b" and pp["local-8gb"]["vlm"]=="qwen25-vl-3b"
    assert pp["local-8gb-large"]["llm"]=="qwen3-8b" and pp["local-8gb-large"]["vlm"]=="qwen25-vl-7b"
    for p in pp.values():
        for name in required(p,True):
            for spec in models[name]["files"]:
                assert len(spec["sha256"])==64 and spec["url"].startswith("https://")
                assert target(tmp_path,spec).is_relative_to(tmp_path)
    with pytest.raises(ValueError):
        target(tmp_path,{"path":"../escape"})
    file=tmp_path/"dummy"
    file.write_bytes(b"valid")
    assert verify(file,{"sha256":hx(file),"size":5})
    assert not verify(file,{"sha256":hx(file),"size":7})


def test_trial_not_automatically_shown(tmp_path):
    p=tmp_path/"e.jsonl"
    p.write_text("{}\n")
    put(p.with_suffix(".manifest.json"),{"source_sha256":"x","observation_sha256":hx(p),
        "approved_for_rendering":False})
    with pytest.raises(ValueError):
        approved_expression(p,"x")


def test_prepare_refuses_face_or_audio_from_other_source(tmp_path):
    v=tmp_path/"test.mp4"
    v.write_bytes(b"movie")
    f=put(tmp_path/"frame_features.jsonl",[])
    put(tmp_path/"manifest.json",{"data_version":{"source_sha256":hx(v)}})
    face=tmp_path/"face";face.mkdir()
    a=tmp_path/"audio";a.mkdir()
    put(face/"manifest.json",{"input_sha256":hx(f),"face_au":{"source_sha256":hx(v)}})
    put(a/"manifest.json",{"source_sha256":"other"})
    with pytest.raises(ValueError):
        prepare_bound(v,hx(v),f,face,a,tmp_path/"out")
    assert not (tmp_path/"out").exists()


def test_plan_does_not_require_runtime_or_download(capsys,monkeypatch):
    assert main(["--plan","--profile","local-8gb"])==0
    report=json.loads(capsys.readouterr().out)
    assert report["profile"]["device"]=="cuda"
    assert report["serial_order"].index("VLM_keyframe_review") < report["serial_order"].index("LLM_evidence_proposal")
    monkeypatch.setenv("OPENAI_API_KEY","must_not_inherit")
    assert offline_env()["HF_HUB_OFFLINE"]=="1" and "OPENAI_API_KEY" not in offline_env()


def test_expression_needs_verified_acceptance_report(tmp_path):
    p=tmp_path/"approved.jsonl"
    p.write_text("{}\n")
    report=put(tmp_path/"domain.json",{"passed_target_domain":True,"source_sha256":"x",
        "observation_sha256":hx(p),"independent_annotations_reviewed":True,"validation_method":"annotated holdout"})
    put(p.with_suffix(".manifest.json"),{"source_sha256":"x","observation_sha256":hx(p),
        "approved_for_rendering":True,"validation_status":"passed_target_domain","validation_report_sha256":hx(report)})
    with pytest.raises(ValueError):
        approved_expression(p,"x")
    assert approved_expression(p,"x",report)==["--expression",p]
    report.write_text("{}")
    with pytest.raises(ValueError):
        approved_expression(p,"x",report)
