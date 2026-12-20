"""Offline optional evidence ordering. Generated text is never shown or accepted."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from .reason44 import digest, read_rows


def candidates(row):
    values=[]
    if row.get("actor_id") is None:
        return values
    for key in ("direct_observations","model_observations"):
        for x in row.get(key,[]):
            txt=x.get("text")
            if isinstance(txt,str) and txt not in values and len(txt) <= 90:
                values.append(txt)
    return values[:6]


def select(phrases, cli, model, *, timeout=20):
    if not 2<=len(phrases)<=6:
        raise ValueError("selector needs two to six evidence phrases")
    prompt=("<|im_start|>system\n从编号列表选一条最值得核对的可见行动证据。优先有明确运动的"
            "客观观察，其次是测量的面部动作。不要猜心理或因果。只输出编号。<|im_end|>\n"
            "<|im_start|>user\n"+json.dumps(phrases,ensure_ascii=False,separators=(",",":"))+
            "\n编号从0开始。<|im_end|>\n<|im_start|>assistant\n")
    proc=subprocess.run([str(cli),"-m",str(model),"-n","2","-c","1024","-t","2","-ngl","0",
        "--temp","0","--no-display-prompt","--no-conversation","--simple-io","--perf",
        "--grammar",f"root ::= [0-{len(phrases)-1}]", "-p",prompt],
        check=True,capture_output=True,text=True,timeout=timeout,stdin=subprocess.DEVNULL)
    raw=proc.stdout.strip().removesuffix(" [end of text]").strip()
    if not re.fullmatch(r"[0-5]",raw) or int(raw)>=len(phrases):
        raise ValueError("model output does not match evidence-only selector contract")
    return int(raw),proc.stderr


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--cli",required=True,type=Path)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--model-sha256",required=True)
    p.add_argument("--start",type=float,default=0.)
    p.add_argument("--end",type=float,required=True)
    p.add_argument("--limit",type=int,default=3)
    p.add_argument("--reverse-options",action="store_true",help="test for position sensitivity")
    args=p.parse_args(argv)
    path=args.input
    manifest=json.loads(path.with_suffix(".manifest.json").read_text())
    if manifest["observation_sha256"]!=digest(path):
        raise ValueError("input observation digest mismatch")
    if args.model_sha256!=digest(args.model):
        raise ValueError("model digest mismatch")
    if not 1 <= args.limit <= 12: raise ValueError("limit must be 1–12")
    if args.output.exists() or args.output.with_suffix(".manifest.json").exists():
        raise FileExistsError(args.output)
    reviews=[]
    for r in read_rows(path):
        if not args.start<=r["start_s"]<args.end: continue
        phrases=candidates(r)
        if len(phrases)<2: continue
        if args.reverse_options: phrases.reverse()
        t=time.monotonic()
        review={"row_id":r.get("row_id"),"actor_id":r["actor_id"],"start_s":r["start_s"],
                "end_s":r["end_s"],"options":phrases,"status":"pending"}
        try:
            choice, log=select(phrases,args.cli.resolve(),args.model.resolve())
            review.update(status="model_selected_supplied_evidence",index=choice,text=phrases[choice],
                          timings=[s.strip() for s in log.splitlines() if "time =" in s][-8:])
        except (subprocess.SubprocessError,ValueError,OSError) as exc:
            review.update(status="abstain",error=type(exc).__name__)
            st=getattr(exc,"stderr",None)
            if isinstance(st,str): review["error_log"]=st[-400:]
        review["seconds"]=round(time.monotonic()-t,3)
        reviews.append(review)
        if len(reviews)>=args.limit: break
    with args.output.open("x") as f:
        for x in reviews: f.write(json.dumps(x,ensure_ascii=False)+"\n")
    peak=None
    if sys.platform.startswith("linux"):
        import resource
        peak=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    with args.output.with_suffix(".manifest.json").open("x") as f:
        json.dump({"source_sha256":manifest["source_sha256"],"observation_sha256":digest(args.output), "attempted":len(reviews),
                    "input_observation_sha256":digest(path),"model_sha256":args.model_sha256,
                    "cli_sha256":digest(args.cli),"mode":"optional_offline_ranking_not_primary_analysis",
                    "peak_child_rss_kib":peak,"reverse_options":args.reverse_options,
                    "accepted":sum(x["status"].startswith("model_") for x in reviews)},f,indent=2)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
