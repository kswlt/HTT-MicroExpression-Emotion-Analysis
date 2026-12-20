"""Pinned offline llama.cpp runner. No host library installation or network clients."""
import base64
import contextlib
import os
import subprocess
import json
import time
import urllib.request
import socket
from pathlib import Path
from tracks import sha,cv

WEIGHTS={
 "Qwen3VL-2B-Instruct-Q4_K_M.gguf":"089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
 "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf":"f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82"
}

def encode(im):
    ok,buf=cv.imencode(".jpg",im,[cv.IMWRITE_JPEG_QUALITY,94])
    if not ok:
        raise ValueError("JPEG")
    return {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(buf).decode()}}

@contextlib.contextmanager
def server(out,label,weights=WEIGHTS,*,assets=None):
    base=assets or out
    paths=[base/"weights"/n for n in weights]
    for p in paths:
        if sha(p)!=weights[p.name]:
            raise ValueError(p.name)
    lib=base/"sysroot/usr/lib/x86_64-linux-gnu"
    ll=base/"llama-b13529"
    cuda=Path(os.environ.get("ASTRA_CUDA","../ort-cuda-20261220/.venv/lib/python3.11/site-packages/nvidia/cu13/lib"))
    # llama.cpp discovers backends relative to /proc/self/exe (the private loader).
    for file in ll.glob("libggml-cpu-*.so"):
        dest=lib/file.name
        if not dest.exists():
            dest.symlink_to(file.resolve())
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    cmd=[lib/"ld-linux-x86-64.so.2","--library-path",f"{lib}:{ll}:{cuda}",ll/"llama-server",
         "--offline","--host","127.0.0.1","--port",str(port),"-m",paths[0],
         "-ngl","99","-c","6144" if label.startswith("joint") else "4096","-np","1","--no-webui","--threads","4"]
    if len(paths)==2:
        cmd.extend(["--mmproj",paths[1]])
        if label!="blind":
            cmd.extend(["--image-min-tokens","1024"])
    env=dict(os.environ,GGML_BACKEND_PATH=str((ll/"libggml-cuda.so").resolve()))
    url=f"http://127.0.0.1:{port}"
    http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def ask(prompt,images=()):
        content=[encode(i) for i in images]+[dict(type="text",text=prompt)]
        body=json.dumps(dict(messages=[dict(role="user",content=content)],temperature=0,seed=17,max_tokens=384 if label.startswith("joint") else 512,
                             chat_template_kwargs={"enable_thinking":False})).encode()
        req=urllib.request.Request(url+"/v1/chat/completions",body,{"Content-Type":"application/json"})
        with http.open(req,timeout=150) as resp:
            obj=json.load(resp)
        choice=obj["choices"][0]
        return dict(text=choice["message"]["content"],finish=choice["finish_reason"],usage=obj["usage"],timings=obj.get("timings"))
    with (out/(label+"_server.log")).open("x") as log,(out/(label+"_gpu.csv")).open("x") as gpu:
        with subprocess.Popen(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits","--loop-ms=150"],stdout=gpu) as mon:
            try:
                time.sleep(.4)
                with subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env) as proc:
                    try:
                        for _ in range(180):
                            if proc.poll() is not None:
                                raise RuntimeError("server exited, see log")
                            try:
                                with http.open(url+"/health",timeout=2) as res:
                                    if json.load(res)["status"]=="ok":
                                        break
                            except OSError:
                                time.sleep(.5)
                        else:
                            raise TimeoutError("loading")
                        yield ask
                    finally:
                        proc.terminate()
            finally:
                mon.terminate()
