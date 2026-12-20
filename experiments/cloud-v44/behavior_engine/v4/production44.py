"""One local serial production run. Models are never downloaded during inference."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .deploy_assets44 import REPO, assets, manifest, required, sha_file


def save(p, obj):
    with p.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def obj(p):
    return json.loads(p.read_text(encoding="utf-8"))


def companion(p):
    return p.with_suffix(".manifest.json")


def offline_env():
    env=os.environ.copy()
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1",DO_NOT_TRACK="1",WANDB_MODE="offline",
               OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",PYTHONUNBUFFERED="1")
    # No external service key is needed or allowed to enter the children.
    for k in ("OPENAI_API_KEY","ANTHROPIC_API_KEY","HF_TOKEN","HUGGING_FACE_HUB_TOKEN","V44_LLAMA_API_KEY"):
        env.pop(k,None)
    return env


@contextmanager
def device_lock(profile):
    if profile["device"]!="cuda":
        yield
        return
    where=Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home()/".cache")/"behavior-lab"
    where.mkdir(parents=True,exist_ok=True)
    with (where/"serial-production.lock").open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("Another Behavior Lab production run owns the local GPU lock") from e
        yield


class Run:
    def __init__(self, out,env,gpu_uuid=None):
        self.out,self.env,self.gpu_uuid=out,env,gpu_uuid
        self.records=[]
        (out/"logs").mkdir()

    def gpu_snapshot(self):
        if not self.gpu_uuid:
            return None
        try:
            line=subprocess.check_output(["nvidia-smi","-i",self.gpu_uuid,
               "--query-gpu=memory.used,memory.free,memory.total","--format=csv,noheader,nounits"],
                encoding="utf-8",timeout=6).strip()
            used,free,total=map(int,line.split(","))
            return dict(used_mib=used,free_mib=free,total_mib=total)
        except (OSError,subprocess.SubprocessError,ValueError):
            return None

    def step(self,name,module,*argv,extra_env=None,min_free=0):
        before=self.gpu_snapshot()
        if min_free and (not before or before["free_mib"]<min_free):
            raise RuntimeError(f"{name}: insufficient confirmed free GPU memory (>={min_free} MiB required)")
        start=time.monotonic()
        log=self.out/"logs"/(name+".log")
        env={**self.env,**(extra_env or {})}
        print(f"[offline serial] {name}",flush=True)
        status="interrupted"
        try:
            with log.open("x") as f:
                c=subprocess.run([sys.executable,"-m",module,*map(str,argv)],cwd=REPO,env=env,
                                 stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
            if c.returncode:
                raise RuntimeError(f"{name} exited {c.returncode}; see {log.name}")
            status="completed"
        except Exception:
            status="failed"
            raise
        finally:
            self.records.append({"stage":name,"status":status,"seconds":round(time.monotonic()-start,3),
                                 "gpu_before":before,"gpu_after":self.gpu_snapshot(),"log":str(log.relative_to(self.out))})


def ff_duration(p):
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
                      "-show_entries","stream=duration:format=duration","-of","json",str(p)]))
    if not info.get("streams"):
        raise ValueError("No video stream")
    return float(info["streams"][0].get("duration",info["format"]["duration"]))


def prepare_bound(video, source, stage_features, face, audio, handoff):
    """Keep separate perception/ASR subprocesses bound by hashes and denials on mismatch."""
    base=obj(face/"manifest.json")
    am=obj(audio/"manifest.json")
    if (base.get("input_sha256")!=sha_file(stage_features) or
        base.get("face_au",{}).get("source_sha256")!=source or am.get("source_sha256")!=source or
        obj(stage_features.with_name("manifest.json")).get("data_version",{}).get("source_sha256")!=source):
        raise ValueError("V4, Stage 1, and independently measured audio must match the exact source and feature file")
    handoff.mkdir()
    for n,h in (("face_au.jsonl",base["face_au"]["output_sha256"]),
                ("face_au_availability.jsonl",base["face_au"]["availability"]["sha256"])):
        if sha_file(face/n)!=h:
            raise ValueError("AU file integrity mismatch")
        shutil.copyfile(face/n,handoff/n)
    for n in ("observations.jsonl","hand_tracks.jsonl","paired_projection.jsonl"):
        if (face/n).exists():
            shutil.copyfile(face/n,handoff/n)
    for n in ("audio_turns.jsonl","global_speech.jsonl"):
        a=am["outputs"][n.removesuffix(".jsonl")]
        if a["file"]!=n or a["sha256"]!=sha_file(audio/n):
            raise ValueError("audio artifact integrity mismatch")
        shutil.copyfile(audio/n,handoff/n)
    base.update(audio=am["audio"],audio_provenance={"audio_manifest_sha256":sha_file(audio/"manifest.json"),
                "attribution":"mixed audio, not assigned to a person"})
    save(handoff/"manifest.json",base)
    archive=video.with_suffix(".source.json")
    if archive.exists() and obj(archive).get("derived_sha256")==source:
        shutil.copyfile(archive,handoff/"source.source.json")
    else:
        save(handoff/"source.source.json",{"input_sha256":source,"derived_sha256":source,
                                          "clock":"native input playback PTS", "method":"unedited input to this run"})


def approved_expression(path, source, report=None):
    if path is None:
        if report is not None:
            raise ValueError("An expression acceptance report must accompany an observation file")
        return []
    m=obj(companion(path))
    scores_sha=sha_file(path)
    if (m.get("source_sha256")!=source or m.get("observation_sha256")!=scores_sha or
        m.get("approved_for_rendering") is not True or m.get("validation_status")!="passed_target_domain" or
        report is None or m.get("validation_report_sha256")!=sha_file(report)):
        raise ValueError("Dynamic appearance requires an exact linked target-domain validation report; trials cannot drive bars")
    acceptance=obj(report)
    if (acceptance.get("passed_target_domain") is not True or
        acceptance.get("source_sha256")!=source or acceptance.get("observation_sha256")!=scores_sha or
        acceptance.get("independent_annotations_reviewed") is not True or
        not isinstance(acceptance.get("validation_method"),str) or
        not acceptance["validation_method"].strip()):
        raise ValueError("Expression report lacks independent target-domain acceptance")
    return ["--expression",path]


def check_server(path):
    path=Path(path).expanduser().resolve()
    if not path.is_file() or not os.access(path,os.X_OK):
        raise FileNotFoundError("Provide the executable CUDA llama-server (--llama-server)")
    return path


def doctor(profile,a,assetset,env):
    argv=[sys.executable,"-m","behavior_engine.v4.deploy_doctor44","--production" if profile["device"]=="cuda" else "--profile"]
    if profile["device"]!="cuda":
        argv+=["cpu"]
    else:
        argv+=["--gpu-index",str(a.gpu_index),"--min-free-mib",str(profile["min_free_mib"]),
               "--ct2-compute",profile["asr_compute_type"],"--llama-server",str(a.llama_server)]
    for values in assetset.values():
        argv+=sum((["--asset",f"{p.name}={p}"] for p in values.values()),[])
    result=subprocess.run([*argv,"--json"],env=env,cwd=REPO,capture_output=True,text=True)
    if result.returncode and not result.stdout:
        raise RuntimeError("Unable to run production doctor: "+result.stderr[-500:])
    data=json.loads(result.stdout)
    return data,result.returncode


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path,nargs="?")
    p.add_argument("out",type=Path,nargs="?")
    p.add_argument("--profile",choices=manifest("profiles"),default="local-8gb")
    p.add_argument("--model-dir",type=Path,default=REPO/"models"/"deployment44")
    p.add_argument("--llama-server",type=Path,default=REPO/".local44"/"llama.cpp"/"build"/"bin"/"llama-server")
    p.add_argument("--start",type=float,default=0.)
    p.add_argument("--end",type=float)
    p.add_argument("--gpu-index",type=int,default=0)
    p.add_argument("--plan",action="store_true")
    p.add_argument("--no-render",action="store_true")
    p.add_argument("--archive",action="store_true",help="Input already contains archived overlays")
    p.add_argument("--dfer-upstream",type=Path,help="Clean pinned DFER-CLIP checkout; runs scientific trial, not production bars")
    p.add_argument("--dfer-window",nargs=2,type=float,action="append",default=[])
    p.add_argument("--approved-expression",type=Path)
    p.add_argument("--expression-validation-report",type=Path)
    a=p.parse_args(argv)
    profile=manifest("profiles")[a.profile]
    model_names=required(profile,bool(a.dfer_window))
    if a.plan:
        print(json.dumps({"profile":profile,"model_names":model_names,
            "serial_order":["cpu_geometry","full_view_pose","AU","dynamic_probe_if_explicit","ASR",
                            "source_bound_fusion","VLM_keyframe_review","LLM_evidence_proposal","render"],
            "llm_vlm":"Pending local GPU validation, output goes to review sidecars only",
            "network_at_inference":False},indent=2,ensure_ascii=False))
        return 0
    if not a.video or not a.out:
        p.error("VIDEO and a new OUTPUT_DIRECTORY are required")
    if bool(a.dfer_window)!=bool(a.dfer_upstream):
        p.error("Provide both --dfer-upstream and at least one --dfer-window, or neither")
    if profile["device"]=="cuda":
        a.llama_server=check_server(a.llama_server)
    env=offline_env()
    assetset=assets(a.model_dir,model_names)
    v=a.video.resolve(strict=True)
    out=a.out.resolve()
    end=a.end if a.end is not None else ff_duration(v)
    if not 0<=a.start<end<=ff_duration(v)+.001:
        p.error("Invalid native input playback range")
    source=sha_file(v)
    expr=approved_expression(a.approved_expression,source,a.expression_validation_report)
    if a.dfer_window:
        repo=a.dfer_upstream.resolve(strict=True)
        revision=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
        if revision!="d10d5a4310a60c477778a086a292b591ee50e2ce" or subprocess.run(
                ["git","-C",str(repo),"diff","--quiet","HEAD","--"]).returncode:
            raise ValueError("DFER-CLIP upstream is not the exact clean pinned official revision")
        if not all(a.start<=s<e<=end for s,e in a.dfer_window):
            p.error("DFER trial windows must be inside the requested render scope")
    with device_lock(profile):
        report,status=doctor(profile,a,assetset,env)
        out.mkdir(parents=True,exist_ok=False)
        save(out/"preflight.json",report)
        if status:
            raise SystemExit(f"Local preflight blocked; consult {out/'preflight.json'}. No model stage ran.")
        uuid=report.get("gpu",{}).get("recommended_child_cuda_visible_devices") if profile["device"]=="cuda" else None
        if profile["device"]=="cuda" and not uuid:
            raise RuntimeError("Production preflight did not resolve a single GPU UUID")
        if uuid:
            env["CUDA_VISIBLE_DEVICES"]=uuid
        runner=Run(out,env,uuid)
        features=out/"geometry"/v.stem/"v2"/"stage1"/"frame_features.jsonl"
        geometry=assetset["mediapipe-geometry"]
        face, audio, pose, evidence=(out/"fresh-au",out/"audio",out/"pose.jsonl",out/"evidence")
        summary=out/"reasoning.jsonl"
        config=out/"geometry.yaml"
        # JSON is a YAML subset. Restrict geometry stage to CPU detectors and no ASR.
        save(config,{"face":{"model_path":str(geometry["face"])},
                     "tracking":{"backend":"opencv_hog"},"audio":{"enabled":False},
                     "pose":{"enabled":False},"hsemotion":{"enabled":False},
                     "reasoning":{"local_llm_enabled":False,"local_vlm_enabled":False,"codex_review_enabled":False,"cloud_api_enabled":False}})
        completed=False
        try:
            runner.step("01-geometry","behavior_engine","stage","1",v,"--output-root",out/"geometry","--config",config)
            runner.step("02-full-pose","behavior_engine.v4.pose_heavy",v,features,geometry["pose"],pose,
                        "--stride",2,"--start",a.start,"--end",end)
            au=assetset["libreface-au"]
            runner.step("03-libre-face","behavior_engine","v4-observations",features,face,"--video",v,"--no-render",
                        "--whole-pose",pose,"--libreface-arch",au["arch"],"--libreface-weights",au["weights"],
                        "--au-stride",1,"--au-audit","--au-window",a.start,end,"--au-device",profile["au_device"],
                        *(["--archive"] if a.archive else []),min_free=2500 if uuid else 0)
            if a.dfer_window:
                runner.step("04-dfer-clip-trial","behavior_engine.v4.dynamic44_probe",v,repo,
                            assetset["dfer-clip-trial"]["weights"],out/"dfer-trial.json","--model","dfer-clip",
                            "--device",profile["device"],"--source-sha256",source,
                            *(x for band in a.dfer_window for x in ("--window",*band)),min_free=3500 if uuid else 0)
            w=assetset[profile["whisper"]]["model.bin"].parent
            runner.step("05-asr","behavior_engine.v4.audio",v,audio,"--whisper-dir",w,
                        "--asr-device",profile["asr_device"],"--asr-compute-type",profile["asr_compute_type"],
                        min_free=2200 if uuid else 0)
            inputs=out/"bound-inputs"
            prepare_bound(v,source,features,face,audio,inputs)
            runner.step("06-fuse","behavior_engine.v4.fusion42",v,inputs,evidence,"--features",features,"--pose",pose)
            shutil.copyfile(inputs/"face_au_availability.jsonl",evidence/"face_au_availability.jsonl")
            flow=evidence/"local-flow.jsonl"
            runner.step("07-local-flow","behavior_engine.v4.flow44",v,flow,"--features",features,"--landmarks",
                        features.with_name("face_landmarks.npz"),"--start",a.start,"--end",end)
            runner.step("08-summary","behavior_engine.v4.reason44","--video",v,"--artifact-dir",evidence,
                       "--start",a.start,"--end",end,"--flow",flow,"--output",summary)
            vlm_result=None
            if profile["vlm"]:
                request=out/"keyframe-requests.jsonl"
                runner.step("09-keyframes","behavior_engine.v4.vlm_review44","prepare",v,summary,request,
                            "--start",a.start,"--end",end,"--limit",2)
                if request.stat().st_size:
                    from .evidence_llm44 import LoopbackRunner
                    before=runner.gpu_snapshot()
                    if not before or before["free_mib"]<profile["min_free_mib"]:
                        raise RuntimeError("VLM start blocked by available memory")
                    vp=assetset[profile["vlm"]]
                    vlm_result=out/"vlm-review.jsonl"
                    # CUDA device env is inherited by this context-managed server only.
                    orig=os.environ.copy()
                    try:
                        os.environ.clear()
                        os.environ.update(env)
                        with LoopbackRunner(a.llama_server,vp["weights"],out/"logs/10-vlm-server.log",
                              ctx=profile["vlm_context"],gpu_layers=profile["vlm_gpu_layers"],threads=4,
                              boot_timeout=150,request_timeout=120,mmproj=vp["projector"],
                              alias="qwen-vl-local",mmproj_offload=profile["vlm_projector_cuda"]) as rr:
                            runner.step("10-vlm-review","behavior_engine.v4.vlm_review44","review",v,request,vlm_result,
                                  "--parent-evidence",summary,"--endpoint",f"http://127.0.0.1:{rr.port}/v1/chat/completions",
                                  "--model",rr.alias,"--model-sha256",sha_file(vp["weights"]),
                                  "--projector-sha256",sha_file(vp["projector"]),extra_env={"V44_LLAMA_API_KEY":rr.key})
                            save(out/"vlm-runtime.json",{"llm_backbone_offloaded_layers":rr.offloaded_layers,
                                "llm_backbone_total_layers":rr.total_layers,"projector_gpu_requested":profile["vlm_projector_cuda"],
                                "projector_gpu_verified_by_this_check":False})
                    finally:
                        os.environ.clear()
                        os.environ.update(orig)
            if profile["llm"]:
                lp=assetset[profile["llm"]]["weights"]
                runner.step("11-llm-review","behavior_engine.v4.evidence_llm44",v,summary,out/"llm-review.jsonl",
                            "--server",a.llama_server,"--model",lp,"--model-sha256",sha_file(lp),
                            "--profile",profile["llm"],"--gpu-layers",profile["llm_gpu_layers"],"--ctx",profile["llm_context"],
                            "--start",a.start,"--end",end,"--serial-lock",out/"llm-child.lock",
                            *(["--vlm",vlm_result] if vlm_result else []),min_free=profile["min_free_mib"])
            if not a.no_render:
                runner.step("12-render","behavior_engine.v4.lab_render","--video",v,"--analysis",evidence,
                            "--pose",pose,"--stage-features",features,"--reasoning",summary,"--start",a.start,"--end",end,
                            "--out",out/"render",*expr)
            completed=True
        finally:
            save(out/"run-status.json",{"profile":a.profile,"source_sha256":source,
                 "completed":completed,"network_policy":"no network required during inference; local model loopback only",
                 "llm_vlm_render_policy":"proposal sidecars pending human/model validation; not promoted to visible facts",
                 "gpu_snapshots":"between stages only, not a peak GPU measurement", "steps":runner.records})
    return 0


if __name__=="__main__":
    raise SystemExit(main())
