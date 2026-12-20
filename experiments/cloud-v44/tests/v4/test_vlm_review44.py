import base64
import json
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from behavior_engine.v4 import vlm_review44 as vr


def fake_response(model, content, finish="stop"):
    return {"model":model,"choices":[{"finish_reason":finish,
            "message":{"role":"assistant","content":json.dumps(content)}}]}


def fake_observation(frame):
    return {"outcome":"observation_candidate","observation_codes":[
        {"code":"mouth_open_visible","source_frame":frame}]}


@pytest.mark.parametrize("addr", [
    "https://api.example.net/v1/chat/completions",
    "http://localhost:8081/v1/chat/completions",
    "http://127.0.0.1.evil.invalid:8081/v1/chat/completions",
    "http://user@127.0.0.1:8081/v1/chat/completions",
    "http://127.0.0.1:8081/v1/chat/completions?goto=outside",
    "http://127.0.0.1:8081/redirect",
])
def test_transport_address_is_literal_loopback_only(addr):
    with pytest.raises(ValueError):
        vr.endpoint_url(addr)


def test_non_200_loopback_response_is_never_followed():
    conn=SimpleNamespace(request=lambda *a,**kw: None,close=lambda:None,
                         getresponse=lambda:SimpleNamespace(status=302))
    with patch.object(vr.http.client,"HTTPConnection",return_value=conn) as constructor:
        with pytest.raises(vr.ReviewFailure,match="local_http_error"):
            vr.http_transport(vr.endpoint_url("http://[::1]:8081/v1/chat/completions"),{},10)
        constructor.assert_called_once_with("::1",8081,timeout=10)


@pytest.mark.parametrize("content,frames,finish", [
    ({"outcome":"observation_candidate","observation_codes":[{"code":"jealous","source_frame":3}]},[3],"stop"),
    (fake_observation(7),[3],"stop"),
    (fake_observation(3),[3],"length"),
    ({**fake_observation(3),"confidence":.98},[3],"stop"),
    (fake_observation(True),[1],"stop"),
])
def test_invalid_or_unbound_model_response_is_not_a_candidate(content,frames,finish):
    with pytest.raises(vr.ReviewFailure,match="invalid_model_response"):
        vr.model_result(fake_response("vlm-local",content,finish),frames,"vlm-local")


def test_model_alias_mismatch():
    with pytest.raises(vr.ReviewFailure,match="server_model_alias_mismatch"):
        vr.model_result(fake_response("other-server-alias",fake_observation(3)),[3],"vlm-local")


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),reason="video tools required")
def test_source_bound_prepare_review_and_abstain(tmp_path):
    video=tmp_path/"test.mp4"
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc=size=96x64:rate=10:duration=1",
                    "-c:v","libx264","-threads","1","-pix_fmt","yuv420p",str(video)],check=True)
    d=vr.digest(video)
    evidence=tmp_path/"measured.jsonl"
    vr.publish(evidence,[
        {"row_id":"m1","start_s":.1,"end_s":.5,"actor_id":"not-propagated",
         "direct_observations":[{"source_frames":[1,2,3,4,7]}]},
        {"row_id":"m2","start_s":.5,"end_s":1.0,"direct_observations":[{"source_frames":[6,7,9]}]},
    ],{"source_sha256":d})
    req=tmp_path/"request.jsonl"
    got=vr.prepare(video,evidence,req,0,1,2)
    assert [r["source_frames"] for r in got]==[[1,3,4],[6,7,9]]
    sent=[]

    def transport(endpoint,payload,timeout):
        assert endpoint.host=="127.0.0.1" and timeout==60
        assert payload["temperature"]==0
        messages=payload["messages"][-1]["content"]
        encoded=[base64.b64decode(m["image_url"]["url"].split(",",1)[1]) for m in messages
                 if m["type"]=="image_url"]
        assert len(set(encoded))==3 and all(img[:2]==b"\xff\xd8" for img in encoded)
        allowed=payload["response_format"]["schema"]["properties"]["observation_codes"]["items"]
        ids=allowed["properties"]["source_frame"]["enum"]
        sent.append(ids)
        result=fake_observation(ids[0]) if len(sent)==1 else fake_observation(999)
        return fake_response("vlm-local",result)

    out=tmp_path/"review.jsonl"
    rev=vr.review(video,req,out,endpoint="http://127.0.0.1:8081/v1/chat/completions",
                  model="vlm-local",parent=evidence,transport=transport)
    assert len(sent)==2
    assert rev[0]["actor_id"] is None
    assert rev[0]["support_status"]=="model_hypothesis_only"
    assert rev[0]["parent_row_id"]=="m1"
    assert rev[0]["observation_codes"]==[{"code":"mouth_open_visible","source_frames":[1]}]
    assert rev[1]["observation_codes"]==[]
    assert rev[1]["abstention_reason"]=="invalid_model_response"
    result_manifest=json.loads(vr.companion(out).read_text())
    assert result_manifest["source_sha256"]==d
    assert result_manifest["parent_evidence_sha256"]==vr.digest(evidence)
    assert result_manifest["observation_sha256"]==vr.digest(out)

    wrong=tmp_path/"tampered-clock.jsonl"
    vr.publish(wrong,[{**got[0],"source_pts_s":[.1,.32,.4]}],
               {"source_sha256":d,"parent_evidence_sha256":vr.digest(evidence)})
    with pytest.raises(ValueError,match="timestamp"):
        vr.review(video,wrong,tmp_path/"not-created.jsonl",
                  endpoint="http://127.0.0.1:8081/v1/chat/completions",model="vlm-local",
                  parent=evidence,transport=transport)
    assert len(sent)==2

    wrong_parent=tmp_path/"tampered-parent-link.jsonl"
    vr.publish(wrong_parent,[{**got[0],"parent_row_id":"m2"}],
               {"source_sha256":d,"parent_evidence_sha256":vr.digest(evidence)})
    with pytest.raises(ValueError,match="outside its measured parent"):
        vr.review(video,wrong_parent,tmp_path/"also-not-created.jsonl",
                  endpoint="http://127.0.0.1:8081/v1/chat/completions",model="vlm-local",
                  parent=evidence,transport=transport)
    assert len(sent)==2


def test_ephemeral_key_stays_in_loopback_bearer_header(monkeypatch):
    token="synthetic-test-not-real-token"
    monkeypatch.setenv("V44_LLAMA_API_KEY",token)
    sent=[]
    reply=SimpleNamespace(status=200,read=lambda w:b'{}')
    conn=SimpleNamespace(request=lambda *a,**kw:sent.append(kw),
                         close=lambda:None,getresponse=lambda:reply)
    with patch.object(vr.http.client,"HTTPConnection",return_value=conn):
        vr.http_transport(vr.endpoint_url("http://127.0.0.1:8081/v1/chat/completions"),{},10)
    assert sent[0]["headers"]["Authorization"]=="Bearer "+token
    assert token.encode() not in sent[0]["body"]
    monkeypatch.setenv("V44_LLAMA_API_KEY","invalid\nnot-allowed")
    with patch.object(vr.http.client,"HTTPConnection") as c:
        with pytest.raises(vr.ReviewFailure,match="invalid_local_api_key"):
            vr.http_transport(vr.endpoint_url("http://127.0.0.1:8081/v1/chat/completions"),{},10)
        c.assert_not_called()
