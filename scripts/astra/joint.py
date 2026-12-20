"""Matched Qwen-VL triads. Each inference is a review proposal, never an observation."""
import json,sys
from tracks import inputs,frames,read,sha,np,save
from compare import load_au
from local_vl import server

WEIGHTS={
"4":{'Qwen3VL-4B-Instruct-Q4_K_M.gguf':'66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a','mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf':'30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d'},
"8":{'Qwen3VL-8B-Instruct-Q4_K_M.gguf':'67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2','mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf':'c6ba85508d82f42590e6eb77d5340369ab6fecf107a7561d809523d8aa5f3bfd'}}
TRIADS=[[804,805.4,807.2],[808,808.8,810.4],[810.4,811.6,812.4],[846.4,849.6,858.4]]
INSTRUCTION="""先仅输出三行，按三张画面输入顺序，每行用三个字符，1可见、0相反、?无证据。三列依次为左边人物腕高过肩、中间人物明显低头、右边人物俯靠向中间。缺测时可凭清晰画面判断。再用两句话概括有证据的变化和反证，引用输入时码。不得把先后当作原因，不能猜心理、接触或说话人。"""
CONTEXT="""比较左侧人物可见嘴角变化与语境。若有台词，判断自我评价与后续计划是否矛盾。能否区分苦笑、普通笑、说话牵动？只写可核对的依据、其他解释及遗漏信息。三句中文。无说话人归属，不推测内心。"""

def graph(root,out,rows):
    au=load_au(root,out,rows,"ls5")
    poses=read(root/"body/pose.jsonl")
    peers=read(out/"peers.jsonl")
    timeline=json.loads((out/"temporal.json").read_text())
    if timeline["track"]!=sha(out/"ls5.jsonl"):raise ValueError("stale AU")
    words=read(root/"audio/transcript.jsonl")
    output=[]
    for nn,times in enumerate(TRIADS):
        nodes=[]
        for t in times:
            i=round(t*25)-rows[0]["frame"]
            r=rows[i]
            p=poses[i//5]
            f=peers[i]
            assert r["pts"]==p["pts"]==f["pts"]==t and r["person_id"]==p["person_id"]
            x=p["points"]
            wrist={}
            for side in ("left","right"):
                w,s=side+"_wrist",side+"_shoulder"
                if w in x and s in x:
                    wrist[side]=round((x[s][1]-x[w][1])/p["scale"],2)
            pair=f["pair"]
            # Half-open 0.4 s neighbourhood. Values never span a landmark outage.
            region=au[i-5:i+5]
            intensity=None
            if all(a["ls5"] for a in region):
                intensity=[round(float(np.median([a["ls5"]["intensity"][k] for a in region])),2)
                           for k in ("AU06","AU12","AU25")]
            nodes.append(dict(t=t,腕高于肩为正=wrist,手点=list(r["hands"]),左AU6_12_25=intensity,
                中头中心Y向下增=round(pair["mid"]["y"]) if pair else None,
                中偏航=round(pair["mid"]["yaw"]) if pair else None,
                右头中心XY=[round(pair["right"][k]) for k in ["x","y"]] if pair else None,
                左偏航=round(r["yaw"]) if r["valid"] else None,
                全局语音=r["voice"],全局分贝=round(r["rms_db"]) if r["rms_db"] is not None else None))
        lo,hi=(845.9,876.94) if nn==3 else (times[0]-1,times[-1]+1)
        turns=[[r["start"],r["end"],r["text"]] for r in words if r["end"]>lo and r["start"]<hi]
        arcs=[dict(手侧=r["side"],起=r["start"],最近耳=r["apex"],止=r["end"],独立手点帧数=len(r["hand_support"]))
              for r in timeline["lifts"] if lo<=r["apex"] and hi>=r["start"]]
        output.append(dict(观测=nodes,左人物抬腕段=arcs,混音ASR未校订说话者未知=turns))
    return output

def main():
    video,root,out,rows,_=inputs()
    size=sys.argv[4]
    label="joint"+size
    packets=graph(root,out,rows)
    save(out/(label+"_graph.json"),packets)
    need={round(t*25) for g in TRIADS for t in g}
    ims={r["frame"]:im for r,im in frames(video,rows) if r["frame"] in need}
    with server(out,label,WEIGHTS[size]) as ask,(out/(label+".jsonl")).open("x") as f:
        for i,g in enumerate(TRIADS):
            for mode in ["structured","vision","hybrid"]+(["reverse"] if i<3 else []):
                times=g[::-1] if mode=="reverse" else g
                images=[] if mode=="structured" else [ims[round(t*25)] for t in times]
                prompt="原片秒数"+str(times)+"。"
                if mode in ("structured","hybrid"):
                    prompt+=json.dumps(packets[i],ensure_ascii=False,separators=(",",":"))
                resp=ask(prompt+(INSTRUCTION if i<3 else CONTEXT),images)
                print(i,mode,resp["finish"],resp["usage"]["prompt_tokens"])
                print(json.dumps(dict(task=i,mode=mode,times=times,review="unverified",**resp),ensure_ascii=False),file=f,flush=True)
if __name__=="__main__":
    main()
