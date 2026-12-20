"""Read-only, offline V4.4 preflight. Passing is not model inference validation."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys

SCHEMA = "v4.4-deployment-doctor-1"
FILTERS = frozenset({"scale", "fps", "trim", "setpts", "setsar", "format", "aresample"})
ENCODERS = frozenset({"libx264", "aac"})
GPU_UUID = re.compile(r"^GPU-[0-9A-Fa-f-]{12,64}$")
ASSET_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
GPU_FIELDS = "index,uuid,name,memory.total,memory.free,driver_version"
PROCESS_FIELDS = "gpu_uuid,pid,process_name,used_gpu_memory"
JSON_SENTINEL = "__V44_DOCTOR_JSON__:"


def run(argv, *, timeout=20, extra_env=None, include_stderr=False):
    """Return only stdout to parsers, never emit arbitrary subprocess stderr."""
    env = os.environ.copy()
    # These tools are version/metadata probes only; never auto-fetch model assets.
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", LC_ALL="C")
    if extra_env:
        env.update(extra_env)
    kwargs = {"capture_output":True, "text":True, "encoding":"utf-8",
              "errors":"replace", "timeout":timeout, "env":env}
    try:
        p = subprocess.run(list(argv), check=False, **kwargs)
    except FileNotFoundError:
        return "not_found", ""
    except subprocess.TimeoutExpired:
        return "timed_out", ""
    except OSError:
        return "cannot_execute", ""
    output=p.stdout+("\n"+p.stderr if include_stderr else "")
    return ("ok",output) if p.returncode==0 else ("command_failed","")


def _uint(value):
    value=value.strip()
    return int(value) if re.fullmatch(r"[0-9]{1,12}",value) else None


def _csv(text):
    return csv.reader(io.StringIO(text), skipinitialspace=True)


def parse_gpus(csv_text):
    """nvidia-smi nounits; no guess for unsupported memory fields."""
    out=[]
    for row in _csv(csv_text):
        if len(row)!=6:
            continue
        index,uuid,name,total,free,driver=(v.strip() for v in row)
        index,total,free=(_uint(v) for v in (index,total,free))
        if index is None or not GPU_UUID.fullmatch(uuid):
            continue
        # Success on memory reservation is only possible when both values are known.
        if total is not None and free is not None and free>total:
            free=None
        out.append({"index":index,"uuid":uuid,"label":name[:100],
                    "total_mib":total,"free_mib":free,"driver":driver[:30]})
    return out


def parse_gpu_apps(csv_text, selected_uuid):
    """Report compute-process base names only; do not expose command lines or paths."""
    result=[]
    for row in _csv(csv_text):
        if len(row)!=4:
            continue
        uuid,pid,label,used=(x.strip() for x in row)
        pid=_uint(pid)
        if uuid!=selected_uuid or pid is None:
            continue
        label=PureWindowsPath(label.replace("/", "\\")).name
        result.append({"pid":pid, "label":label[:80] or "unreported",
                       "used_mib":_uint(used)})
    return result


def ff_names(stdout, kind):
    if kind=="filter":
        shape=r"^\s*[TSC.]{3}\s+([A-Za-z0-9_]+)\s+\S+"
    elif kind=="encoder":
        shape=r"^\s*[VAS.][A-Z.]{5}\s+([A-Za-z0-9_]+)\s+\S+"
    else:
        raise ValueError("Unsupported FFmpeg listing type")
    return set(re.findall(shape,stdout,re.MULTILINE))


def _first_version(text,program):
    m=re.search(r"^"+re.escape(program)+r" version ([^\s]{1,110})",text,re.MULTILINE)
    return m.group(1) if m else None


def ff_probe():
    status,vt=run(["ffmpeg","-version"])
    probe,pt=run(["ffprobe","-version"])
    fs,ft=run(["ffmpeg","-hide_banner","-filters"]) if status=="ok" else (status,"")
    es,et=run(["ffmpeg","-hide_banner","-encoders"]) if status=="ok" else (status,"")
    filters,encoders=ff_names(ft,"filter"),ff_names(et,"encoder")
    return {
        "ffmpeg_status":status,"ffprobe_status":probe,
        "ffmpeg_version":_first_version(vt,"ffmpeg"),"ffprobe_version":_first_version(pt,"ffprobe"),
        "filter_list_status":fs,"encoder_list_status":es,
        "required_filters":sorted(FILTERS),"missing_filters":sorted(FILTERS-filters),
        "required_encoders":sorted(ENCODERS),"missing_encoders":sorted(ENCODERS-encoders),
        "optional_h264_nvenc_listed":"h264_nvenc" in encoders,
    }


def cuda_selection(gpu, visible, devices=()):
    """For a local physical index, select by UUID without expanding an existing mask."""
    if gpu is None:
        return None,"GPU_NOT_SELECTED"
    if visible is not None:
        mask=[s.strip() for s in visible.split(",") if s.strip()]
        # A restricted mask is not ours to broaden. MIG IDs are not interchangeable.
        def allows(token):
            if token=="0" and len(devices)==1 and gpu["index"]==0:
                return True
            if token.startswith("GPU-") and len(token)>=12:
                matches=[d for d in devices if d["uuid"].lower().startswith(token.lower())]
                return len(matches)==1 and matches[0]["uuid"]==gpu["uuid"]
            return False
        permitted=any(allows(token) for token in mask)
        if not permitted:
            return None,"GPU_NOT_VISIBLE_IN_EXISTING_CUDA_MASK"
    return gpu["uuid"],None


PYTHON_RUNTIME_PROBE=r'''
import json,sys
mode,compute=sys.argv[1:]
r={}
if mode=="production":
    try:
        import torch
        t={"imported":True,"version":torch.__version__,"cuda_build":torch.version.cuda,
           "cuda_available":bool(torch.cuda.is_available()),"visible_device_count":torch.cuda.device_count(),
           "tiny_kernel_on_cuda":False}
        if t["cuda_available"] and t["visible_device_count"]==1:
            try:
                dev=torch.device("cuda:0")
                y=(torch.ones(8,device=dev)+3).sum()
                torch.cuda.synchronize(dev)
                t["tiny_kernel_on_cuda"]=bool(y.device.type=="cuda" and y.item()==32)
            except Exception as e:
                t["kernel_error_type"]=type(e).__name__
    except Exception as e:
        t={"imported":False,"error_type":type(e).__name__}
    r["torch"]=t
try:
    import ctranslate2
    target="cuda" if mode=="production" else "cpu"
    c={"imported":True,"version":ctranslate2.__version__,"device":target,
       "supported_compute_types":[], "requested_compute_type":compute}
    try:
        if target=="cuda":
            c["visible_device_count"]=ctranslate2.get_cuda_device_count()
        c["supported_compute_types"]=sorted(ctranslate2.get_supported_compute_types(target,device_index=0))
    except Exception as e:
        c["probe_error_type"]=type(e).__name__
except Exception as e:
    c={"imported":False,"error_type":type(e).__name__,"requested_compute_type":compute}
r["ctranslate2"]=c
print("__V44_DOCTOR_JSON__:"+json.dumps(r))
'''


def runtime_probe(profile, mask, compute):
    if profile=="production" and mask is None:
        return {"status":"skipped_no_selected_cuda_device"}
    status,out=run([sys.executable,"-c",PYTHON_RUNTIME_PROBE,profile,compute],
                   timeout=50,extra_env={"CUDA_VISIBLE_DEVICES":mask} if mask else {"CUDA_VISIBLE_DEVICES":""})
    if status!="ok":
        return {"status":status}
    for line in reversed(out.splitlines()):
        if line.startswith(JSON_SENTINEL):
            try:
                parsed=json.loads(line[len(JSON_SENTINEL):])
                if isinstance(parsed,dict):
                    return {"status":"ok",**parsed}
            except json.JSONDecodeError:
                break
    return {"status":"invalid_runtime_probe_output"}


def llama_probe(server, mask=None):
    binary=str(server) if server else shutil.which("llama-server")
    if not binary or (server is not None and not Path(binary).is_file()):
        return {"status":"not_found","version":None,"gpu_layer_option":False,"mmproj_option":False}
    if server:
        binary=str(Path(binary).resolve())
    env={"CUDA_VISIBLE_DEVICES":mask or ""}
    status,out=run([binary,"--version"],include_stderr=True,extra_env=env)
    # Some builds write --version to stderr. Never return arbitrary log lines.
    ver=re.search(r"(?im)^version:\s*([0-9]+)(?:\s*\(([a-z0-9]{6,40})\))?",out)
    version=tuple(x for x in ver.groups() if x) if ver else None
    help_status,help_text=(run([binary,"--help"],include_stderr=True,extra_env=env)
                           if status=="ok" else (status,""))
    device_state="skipped_no_selected_device"
    cuda_backend=False
    if mask:
        device_state="list_devices_option_missing"
        if "--list-devices" in help_text:
            device_state,devices=run([binary,"--list-devices"],include_stderr=True,extra_env=env)
            cuda_backend=(device_state=="ok" and bool(re.search(r"(?im)^\s*(?:[-*]\s*)?CUDA0\s*:",devices)))
    return {"status":status,"version":list(version) if version else None,"help_status":help_status,
            "gpu_layer_option":"--n-gpu-layers" in help_text,"mmproj_option":"--mmproj" in help_text,
            "list_devices_status":device_state,"selected_cuda_backend_listed":cuda_backend}


def asset_report(assets):
    out=[]
    for label,path in assets:
        p=Path(path)
        try:
            if p.is_file():
                size=p.stat().st_size
                ok=size>0 and os.access(p,os.R_OK)
                out.append({"label":label,"kind":"file","exists":True,"size_bytes":size,"readable_nonempty":ok})
            elif p.is_dir():
                # Model registry component checks / checksum pinning are separate.
                names=next(iter(p.iterdir()),None)
                out.append({"label":label,"kind":"directory","exists":True,
                            "readable_nonempty":names is not None})
            else:
                out.append({"label":label,"exists":False,"readable_nonempty":False})
        except OSError:
            out.append({"label":label,"exists":False,"readable_nonempty":False,"status":"unreadable"})
    return out


def collect(*,profile="production",gpu_index=0,min_free_mib=6000,min_total_mib=7200,
            llama_server=None,assets=(),ct2_compute=None):
    if profile not in {"production","cpu"}:
        raise ValueError("Unknown profile")
    if gpu_index<0 or min_free_mib<0 or min_total_mib<0:
        raise ValueError("GPU index and memory thresholds must be non-negative")
    production=profile=="production"
    compute=ct2_compute or ("float16" if production else "int8")
    blockers=[]
    warnings=[]
    add=lambda code,detail:blockers.append({"code":code,"detail":detail})
    warn=lambda code,detail:warnings.append({"code":code,"detail":detail})

    smi,const=run(["nvidia-smi","--query-gpu="+GPU_FIELDS,"--format=csv,noheader,nounits"])
    gpus=parse_gpus(const)
    chosen=[g for g in gpus if g["index"]==gpu_index]
    selected=chosen[0] if len(chosen)==1 else None
    selector,gpu_blocker=cuda_selection(selected,os.environ.get("CUDA_VISIBLE_DEVICES"),gpus)
    if production:
        if smi!="ok":
            add("NVIDIA_SMI_UNAVAILABLE","nvidia-smi did not return real hardware telemetry.")
        elif selected is None:
            add("GPU_INDEX_UNAVAILABLE","No unambiguous physical GPU matched the requested nvidia-smi index.")
        elif gpu_blocker:
            add(gpu_blocker,"Requested GPU is outside the already visible CUDA device set.")
        if selected:
            total,free=selected["total_mib"],selected["free_mib"]
            if total is None or free is None:
                add("GPU_MEMORY_UNAVAILABLE","Do not start GPU stages without direct total and free VRAM readings.")
            else:
                if total<min_total_mib:
                    add("GPU_TOTAL_BELOW_THRESHOLD",f"Need at least {min_total_mib} MiB total VRAM on this profile.")
                if free<min_free_mib:
                    add("GPU_FREE_BELOW_THRESHOLD",f"Need at least {min_free_mib} MiB free now; close competing work and rerun.")
    process_state="not_probed"
    processes=[]
    if smi=="ok" and selected:
        process_state,po=run(["nvidia-smi","--query-compute-apps="+PROCESS_FIELDS,"--format=csv,noheader,nounits"])
        if process_state=="ok":
            processes=parse_gpu_apps(po,selected["uuid"])
        elif production:
            warn("GPU_PROCESS_LIST_UNAVAILABLE","Free VRAM is directly measured, but compute-process labels were not available.")
    if production and selected and (selected["free_mib"] is None or selected["total_mib"] is None
                                  or selected["free_mib"]<min_free_mib or selected["total_mib"]<min_total_mib):
        runtime={"status":"skipped_insufficient_or_unknown_vram"}
    else:
        runtime=runtime_probe(profile,selector,compute)
    if production:
        torch=runtime.get("torch",{})
        if not (torch.get("cuda_build") and torch.get("cuda_available") and torch.get("tiny_kernel_on_cuda")):
            add("TORCH_CUDA_NOT_VERIFIED","A CUDA-only PyTorch smoke kernel did not execute on the selected GPU.")
    ct2=runtime.get("ctranslate2",{})
    if compute not in ct2.get("supported_compute_types",[]) or (production and ct2.get("visible_device_count")!=1):
        add("CTRANSLATE2_MODE_UNAVAILABLE",f"CTranslate2 did not confirm requested {compute} on {'cuda:0' if production else 'cpu'}.")
    ff=ff_probe()
    if ff["ffmpeg_status"]!="ok" or ff["ffprobe_status"]!="ok" or ff["missing_filters"] or ff["missing_encoders"]:
        add("FFMPEG_STACK_INCOMPLETE","FFmpeg and ffprobe with required CPU render filters and H.264/AAC encoders are needed.")
    llama=llama_probe(llama_server,selector if production else None) if production or llama_server else {"status":"not_requested"}
    if production:
        if llama["status"]!="ok":
            add("LLAMA_SERVER_UNAVAILABLE","llama-server did not accept a local version probe.")
        elif not llama.get("gpu_layer_option") or not llama.get("mmproj_option"):
            add("LLAMA_SERVER_FLAGS_UNAVAILABLE","This profile needs llama-server GPU-layer and multimodal projector CLI options.")
        elif not llama.get("selected_cuda_backend_listed"):
            add("LLAMA_SERVER_CUDA_NOT_LISTED","The selected CUDA device did not appear in llama-server --list-devices.")
    found=asset_report(assets)
    for item in found:
        if not item["readable_nonempty"]:
            add("REQUIRED_ASSET_UNAVAILABLE","Missing, empty or unreadable asset: "+item["label"])
    return {
        "schema":SCHEMA,"profile":profile,"ready_for_profile":not blockers,"model_inference_verified":False,
        "gpu":{"status":smi,"physical_index":gpu_index,"devices":gpus,"selected":selected,
               "recommended_child_cuda_visible_devices":selector,"min_total_mib":min_total_mib,
               "min_free_mib":min_free_mib,"process_list_status":process_state,"compute_processes":processes},
        "runtime":runtime,"media":ff,"llama_server":llama,"assets":found,
        "blockers":blockers,"warnings":warnings,
        "limits":["Offline preflight only. Model accuracy, fit, and actual GPU offload must be checked during local inference.",
                  "VRAM is a point-in-time observation, not a guarantee for a model.",
                  "Asset existence is reported only; a pinned registry or integrity tool must verify content.",
                  "CPU profile does not initialize PyTorch CUDA or attest to production readiness."],
    }


def parse_asset(text):
    key,sep,path=text.partition("=")
    if not sep or not ASSET_LABEL.fullmatch(key) or not path:
        raise argparse.ArgumentTypeError("asset must be LABEL=PATH")
    return key,Path(path)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--production",dest="profile",action="store_const",const="production")
    group.add_argument("--profile",choices=["production","cpu"])
    parser.set_defaults(profile="production")
    parser.add_argument("--gpu-index",type=int,default=0,help="physical index as reported by nvidia-smi")
    parser.add_argument("--min-free-mib",type=int,default=6000)
    parser.add_argument("--min-total-mib",type=int,default=7200)
    parser.add_argument("--llama-server",type=Path)
    parser.add_argument("--ct2-compute",choices=["float16","float32","int8","int8_float16","int8_float32","bfloat16"])
    parser.add_argument("--asset",type=parse_asset,action="append",default=[])
    parser.add_argument("--json",action="store_true",help="machine-readable report only")
    args=parser.parse_args(argv)
    if min(args.gpu_index,args.min_free_mib,args.min_total_mib)<0:
        parser.error("GPU index and memory thresholds must be non-negative")
    if len({k for k,_ in args.asset})!=len(args.asset):
        parser.error("asset labels must be unique")
    result=collect(profile=args.profile,gpu_index=args.gpu_index,min_free_mib=args.min_free_mib,
                   min_total_mib=args.min_total_mib,llama_server=args.llama_server,
                   assets=args.asset,ct2_compute=args.ct2_compute)
    if args.json:
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    else:
        print(f"V4.4 {args.profile}: "+("READY FOR PREFLIGHT" if result["ready_for_profile"] else "BLOCKED"))
        for item in result["blockers"]+result["warnings"]:
            print(f"- {item['code']}: {item['detail']}")
        print("Model inference validated: no (run the separate local GPU inference smoke test).")
    return 0 if result["ready_for_profile"] else 2


if __name__=="__main__":
    raise SystemExit(main())
