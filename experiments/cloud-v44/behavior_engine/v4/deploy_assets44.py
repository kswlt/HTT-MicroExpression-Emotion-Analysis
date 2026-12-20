"""Explicit model registry fetch and offline integrity checks for deployment."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.parse
import urllib.request

REPO=Path(__file__).resolve().parents[2]
CONFIG=REPO/"configs"/"deploy44"


def manifest(name):
    return json.loads((CONFIG/(name+".json")).read_text())


def sha_file(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def required(profile, optional_dfer=False):
    return list(dict.fromkeys(k for k in (
        "mediapipe-geometry","libreface-au",profile["whisper"],profile["llm"],profile["vlm"],
        "dfer-clip-trial" if optional_dfer else None) if k))


def target(root, spec):
    path=Path(spec["path"])
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Unsafe model path")
    root=Path(root).resolve()
    p=(root/path).resolve()
    if not p.is_relative_to(root):
        raise ValueError("Model path escapes the local model directory")
    return p


def verify(p,s):
    return p.is_file() and (not s.get("size") or p.stat().st_size==s["size"]) and sha_file(p)==s["sha256"]


class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, url):
        if urllib.parse.urlsplit(url).scheme!="https":
            raise ValueError("Download redirect is not HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, url)


def fetch(p,s):
    if verify(p,s):
        return
    if p.exists():
        raise ValueError(f"Existing asset digest/size mismatch; move the suspect file before retry: {p}")
    url=s["url"]
    if urllib.parse.urlsplit(url).scheme!="https":
        raise ValueError("Only HTTPS model downloads are allowed")
    p.parent.mkdir(parents=True,exist_ok=True)
    opener=urllib.request.build_opener(HTTPSOnly())
    temp=None
    try:
        with tempfile.NamedTemporaryFile(prefix=".pending-",dir=p.parent,delete=False) as out:
            temp=Path(out.name)
            with opener.open(urllib.request.Request(url,headers={"User-Agent":"Kahuang-Model-Setup/4.4"}),timeout=70) as src:
                while chunk:=src.read(1<<20):
                    if s.get("size") and out.tell()+len(chunk)>s["size"]:
                        raise ValueError("Download exceeds the pinned file size")
                    out.write(chunk)
        if not verify(temp,s):
            raise ValueError(f"Downloaded bytes do not match pinned weights: {p.name}")
        os.link(temp,p)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def assets(root,names,network=False):
    registry=manifest("models")
    result={}
    for name in names:
        found={}
        for s in registry[name]["files"]:
            path=target(root,s)
            if network:
                print(f"{name}: {path.name}",flush=True)
                fetch(path,s)
            elif not verify(path,s):
                raise FileNotFoundError(f"Missing or modified model file: {path}. Run setup/download or restore a verified local copy.")
            found[s["role"]]=path
        result[name]=found
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("download","verify","plan"))
    p.add_argument("--profile",default="local-8gb",choices=manifest("profiles"))
    p.add_argument("--model-dir",type=Path,default=REPO/"models"/"deployment44")
    p.add_argument("--with-dfer-trial",action="store_true")
    a=p.parse_args(argv)
    names=required(manifest("profiles")[a.profile],a.with_dfer_trial)
    if a.command=="plan":
        found={n:manifest("models")[n] for n in names}
    else:
        found=assets(a.model_dir,names,a.command=="download")
    print(json.dumps(found,indent=2,default=str,ensure_ascii=False))


if __name__=="__main__":
    main()
