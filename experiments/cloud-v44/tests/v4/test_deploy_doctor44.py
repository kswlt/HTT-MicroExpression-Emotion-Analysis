import json
from pathlib import Path

import pytest

from behavior_engine.v4 import deploy_doctor44 as doc


UUID0="GPU-12345678-0123-4567-abcd-123456789abc"
UUID1="GPU-12345678-0123-4321-dcba-123456789def"


def gpu_row(free=6900):
    return f"0, {UUID0}, \"NVIDIA, Example\", 8192, {free}, 580.98\n"


def test_smi_csv_parser_does_not_guess_or_expose_paths():
    gpus=doc.parse_gpus(gpu_row()+"malformed line\n"+f"1, {UUID1}, other, 8192, N/A, 580.98\n")
    assert len(gpus)==2 and gpus[0]["label"]=="NVIDIA, Example"
    assert gpus[0]["free_mib"]==6900
    assert gpus[1]["free_mib"] is None
    assert doc.parse_gpus(gpu_row(8193))[0]["free_mib"] is None
    apps=doc.parse_gpu_apps(f"{UUID0}, 101, /home/private/foo, 45\n"
                            f'{UUID0}, 102, "C:\\private path\\abc.exe", [N/A]\n'
                            f"{UUID1}, 202, /another-app, 2\n",UUID0)
    assert apps==[{"pid":101,"label":"foo","used_mib":45},
                  {"pid":102,"label":"abc.exe","used_mib":None}]


def test_cuda_mask_matches_only_visible_unique_physical_device():
    a,b=doc.parse_gpus(gpu_row()+f"1, {UUID1}, other, 8192, 8000, 580.98\n")
    assert doc.cuda_selection(a,None,[a,b])==(UUID0,None)
    assert doc.cuda_selection(a,UUID0,[a,b])==(UUID0,None)
    assert doc.cuda_selection(a,"0",[a])==(UUID0,None)
    for val in (UUID1, "0", "GPU-12345678-0123", "", "-1", "MIG-not-a-full-device"):
        assert doc.cuda_selection(a,val,[a,b])==(None,"GPU_NOT_VISIBLE_IN_EXISTING_CUDA_MASK")


def test_media_flags_are_parsed_not_guessed_as_substrings():
    assert doc.ff_names(" ... scale V->V\n T.. fps V->V\n ..C datascale V->V\n", "filter")=={"scale","fps","datascale"}
    assert doc.ff_names(" V....D libx264 H.264\n A..... aac AAC\n", "encoder")=={"libx264","aac"}


@pytest.fixture
def ready_fakes(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES",raising=False)
    avail={"status":"ok","torch":{"imported":True,"cuda_build":"12.8","cuda_available":True,"tiny_kernel_on_cuda":True},
           "ctranslate2":{"supported_compute_types":["float16","int8_float16"],"visible_device_count":1}}
    actual=[]
    def runtime(profile,mask,compute):
        actual.append((profile,mask,compute))
        return avail
    monkeypatch.setattr(doc,"runtime_probe",runtime)
    monkeypatch.setattr(doc,"ff_probe",lambda:{"ffmpeg_status":"ok","ffprobe_status":"ok","missing_filters":[],"missing_encoders":[]})
    monkeypatch.setattr(doc,"llama_probe",lambda _path,mask:{"status":"ok","gpu_layer_option":True,
                "mmproj_option":True,"selected_cuda_backend_listed":bool(mask)})
    return actual,avail


def test_eight_gib_preflight_pins_uuid_and_does_not_claim_inference(monkeypatch, ready_fakes, tmp_path, capsys):
    actual,_=ready_fakes
    def external(argv,**kwargs):
        return ("ok",gpu_row()) if "--query-gpu=" in argv[1] else ("ok",f"{UUID0}, 123, /renderer, 51")
    monkeypatch.setattr(doc,"run",external)
    weight=tmp_path/"model.gguf"
    weight.write_bytes(b"file exists, not a model")
    assert doc.main(["--production","--asset",f"llm={weight}","--ct2-compute","int8_float16","--json"])==0
    report=json.loads(capsys.readouterr().out)
    assert report["ready_for_profile"] is True and report["model_inference_verified"] is False
    assert report["gpu"]["recommended_child_cuda_visible_devices"]==UUID0
    assert report["assets"][0]["kind"]=="file"
    assert actual==[("production",UUID0,"int8_float16")]


def test_memory_pressure_does_not_create_cuda_context(monkeypatch, ready_fakes, tmp_path):
    actual,_=ready_fakes
    monkeypatch.setattr(doc,"run",lambda argv,**k:("ok",gpu_row(4700)) if "--query-gpu=" in argv[1] else ("ok",""))
    result=doc.collect(profile="production",assets=[("not_present",tmp_path/"does_not_exist")])
    assert result["runtime"]["status"]=="skipped_insufficient_or_unknown_vram"
    assert {b["code"] for b in result["blockers"]}>={"GPU_FREE_BELOW_THRESHOLD","REQUIRED_ASSET_UNAVAILABLE"}
    assert not actual


def test_production_rejects_cpu_fallback_and_cpu_only_llama(monkeypatch, ready_fakes):
    _,avail=ready_fakes
    avail["torch"]["tiny_kernel_on_cuda"]=False
    avail["ctranslate2"]["supported_compute_types"]=["int8_float32"]
    monkeypatch.setattr(doc,"run",lambda argv,**k:("ok",gpu_row()) if "--query-gpu=" in argv[1] else ("ok",""))
    monkeypatch.setattr(doc,"llama_probe",lambda _path,mask:{"status":"ok","gpu_layer_option":True,
                        "mmproj_option":True,"selected_cuda_backend_listed":False})
    result=doc.collect(profile="production")
    assert result["ready_for_profile"] is False
    assert {b["code"] for b in result["blockers"]}=={
        "TORCH_CUDA_NOT_VERIFIED","CTRANSLATE2_MODE_UNAVAILABLE","LLAMA_SERVER_CUDA_NOT_LISTED"}


def test_llama_uses_only_local_cli_probes(monkeypatch, tmp_path):
    p=tmp_path/"llama-server"
    p.write_text("mock binary path")
    queried=[]
    def run(argv,**kwargs):
        queried.append((argv,kwargs))
        if argv[-1]=="--version":
            return "ok","version: 1472 (abcdef123)"
        if argv[-1]=="--help":
            return "ok","--n-gpu-layers --mmproj --list-devices"
        return "ok","Available devices:\n  CUDA0: NVIDIA example (8192 MiB)"
    monkeypatch.setattr(doc,"run",run)
    result=doc.llama_probe(p,UUID0)
    assert result["version"]==["1472","abcdef123"] and result["selected_cuda_backend_listed"]
    assert [argv[-1] for argv,_ in queried]==["--version","--help","--list-devices"]
    assert all(kw["extra_env"]["CUDA_VISIBLE_DEVICES"]==UUID0 for _,kw in queried)
    assert doc.llama_probe(Path(tmp_path/"does-not-exist"),UUID0)["status"]=="not_found"


def test_cloud_cpu_profile_is_not_local_production_acceptance(monkeypatch, ready_fakes):
    actual,avail=ready_fakes
    avail["ctranslate2"]["supported_compute_types"]=["int8"]
    monkeypatch.setattr(doc,"run",lambda *args,**kwargs:("not_found",""))
    cpu=doc.collect(profile="cpu")
    assert cpu["ready_for_profile"] and not cpu["model_inference_verified"]
    gpu=doc.collect(profile="production")
    assert not gpu["ready_for_profile"] and not gpu["model_inference_verified"]
    assert gpu["gpu"]["selected"] is None
    assert any(x["code"]=="NVIDIA_SMI_UNAVAILABLE" for x in gpu["blockers"])
    assert actual[0]==("cpu",None,"int8")
