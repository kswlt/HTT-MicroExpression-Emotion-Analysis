"""Only join on a verified frame clock. Blind/mixed/ablation probes stay outside observed data."""
import json
from tracks import inputs,sha,read,save,np
from compare import load_au
from local_vl import server

WEIGHT={"Qwen3-4B-Q4_K_M.gguf":"7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"}
TASKS=[
    ((802,804.4,806.4,807.6,809.2,811.2,813.6,822.84),"中间人物头部位置在左侧人物抬腕前后怎样变化？右侧人物是否后来再次靠近？话题有无改变？"),
    ((845.9,848.5,852.58,857.92,862.98,869.78,876.94),"自评演技和之后的计划是否逻辑矛盾？笑容能否证实说法真假？"),
    ((781.4,783.8,785.6,788,790),"哪段嘴角上提最明显？可否指认正在发言的人？")
]
RULES="""这是混合音轨的自动转录，可能有错，发言者未知。画面按座位左中右。仅根据给出的材料，用三句中文分开动作、语境、反证或局限。引用原始秒数。没有记录就回答未知。严禁身份猜测、心理推测、接触断言、因果和真实性判定。"""

def med(x):
    return round(float(np.median(x)),2) if len(x) else None

def packet(edges,rows,au,peers,events,asr,texture,vision):
    slices=[]
    for lo,hi in zip(edges,edges[1:]):
        ix=[i for i,r in enumerate(rows) if lo<=r["pts"]<hi]
        ok=[au[i]["ls5"]["intensity"] for i in ix if au[i]["ls5"]]
        mid=[peers[i]["pair"]["mid"] for i in ix if peers[i]["pair"]]
        s=dict(t=[lo,hi],frames=len(ix),AU_n=len(ok),
            AU12=med([a["AU12"] for a in ok]),AU25=med([a["AU25"] for a in ok]),
            smile=med([rows[i]["actions"]["smile"] for i in ix if rows[i]["valid"]]),
            mid_n=len(mid),mid_y=med([p["y"] for p in mid]),mid_yaw=med([p["yaw"] for p in mid]),
            rms=med([rows[i]["rms_db"] for i in ix if rows[i]["rms_db"] is not None]),
            vad=sum(rows[i]["voice"] is True for i in ix),
            peaks=[(r["key"],r["apex"]) for r in events["spots"] if lo<=r["apex"]<hi and r["convergent"]])
        slices.append(s)
    lifts=[(r["side"],r["start"],r["apex"],r["end"],len(r["hand_support"])) for r in events["lifts"] if edges[0]<=r["apex"]<edges[-1]]
    tracks=[]
    for run in texture["runs"]:
        if run["kind"]!="gap" or not edges[0]<=run["start"]<edges[-1]: continue
        for k in ("mid","right"):
            valid=[x for x in run[k] if x.get("disagreement",float("inf"))<=.15]
            if len(valid)<len(run[k])*.8: continue
            x=max(valid,key=lambda r:np.hypot(r["forward"]["dx"],r["forward"]["dy"]))
            tracks.append([k,run["start"],x["pts"],round(x["forward"]["dx"]),round(x["forward"]["dy"])])
    return dict(segments=slices,lifts=lifts,texture=tracks,
        asr=[(a["start"],a["end"],a["text"]) for a in asr if a["end"]>edges[0] and a["start"]<edges[-1]],
        vlm=[(x["pts"],x["text"]) for x in vision if edges[0]<=x["pts"]<edges[-1]])

def main():
    _,root,out,rows,_=inputs()
    au=load_au(root,out,rows,"ls5")
    peers=read(out/"peers.jsonl")
    events=json.loads((out/"temporal.json").read_text())
    texture=json.loads((out/"texture.json").read_text())
    if events["track"]!=sha(out/"ls5.jsonl") or texture["peers"]!=sha(out/"peers.jsonl"):
        raise ValueError("stale")
    for p,r in zip(peers,rows,strict=True):
        if (p["pts"],p["frame"])!=(r["pts"],r["frame"]):raise ValueError("clock mismatch")
    vision=read(out/"individual.jsonl")
    for p in vision:
        if not any(p["pts"]==r["pts"] and p["frame"]==r["frame"] for r in rows):
            raise ValueError("vlm mismatch")
    asr=read(root/"audio/transcript.jsonl")
    packets=[packet(e,rows,au,peers,events,asr,texture,vision) for e,_ in TASKS]
    dest=out/"complete"
    dest.mkdir(exist_ok=False)
    save(dest/"packets.json",packets)
    with server(out,"fusion_full",WEIGHT) as ask,(dest/"fusion.jsonl").open("x") as f:
        for i,(data,(_,question)) in enumerate(zip(packets,TASKS)):
            for mode in (["asr","geometry","plus_vlm"] if data["vlm"] else ["asr","geometry"]):
                payload={"asr":data["asr"]}
                prefix=""
                if mode!="asr":
                    payload.update({k:v for k,v in data.items() if k not in ("asr","vlm")})
                    prefix="""每段左侧AU12嘴角上提、AU25唇分开、smile嘴角系数为中位数，数值非情绪。mid_y中间人头中心像素向下增加，mid_yaw偏航度，n有效帧数。rms全局分贝、vad全局语音帧数。lifts左侧人物腕高于肩的手侧、开始、最近耳、末帧、手部佐证帧数。texture为遮挡期纹理估计[座位,起秒,最大位移秒,右移像素,下移像素]。"""
                if mode=="plus_vlm":
                    payload["VLM_untrusted"]=[(t,json.loads(s.replace('~~~','').replace(chr(96)*3,'').replace('json',''))) for t,s in data["vlm"]]
                    prefix+="VLM是未经验证的左手靠发、中间低头、右侧向中间俯靠猜测，冲突时以实测为先。"
                resp=ask(RULES+prefix+json.dumps(payload,ensure_ascii=False,separators=(",",":"))+question)
                print(json.dumps(dict(task=i,mode=mode,review="unverified",**resp),ensure_ascii=False),file=f,flush=True)
                print(i,mode,resp["finish"])

if __name__=="__main__":
    main()
