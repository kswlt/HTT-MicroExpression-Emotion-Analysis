"""Stage 3, local evidence review. Generated answers are quarantined from sensor fields."""
import sys,json
import numpy as np
import cv2 as cv
from ..v3.store import read,lines,write,dump
from .graph import graph
from .models import ASSETS
from local_vl import server
from joint import WEIGHTS
from fuse import WEIGHT

# Review queries, not classifications or event labels.
QUESTIONS=[
 (0,[732.8,738,744],"留出段的问句与后续信息是什么关系？两人动作能确定发言者吗？"),
 (1,[782.4,783.6,784.4],"两人面部变化是否重叠，能否从起点差推定谁带动谁？"),
 (1,[804,805.4,807.2],"中间人的朝向和手部活动在左侧抬腕之前是否已出现？之后是否有明确回看左侧的证据？"),
 (1,[808.8,810.4,811.6],"右侧持牌人介入前后，中间人的注意方向怎样变化？有没有停止互动的反证？"),
 (1,[813.4,814.6,816.4],"提到游戏之后的回答是否回到原先的设想？能否区分回避式回应与澄清？"),
 (1,[846.4,849.6,858.4],"画面笑容与话中自我评价有何反差？是否足以区分苦笑、普通笑、说话牵动？后续计划是否矛盾？")]
SYSTEM="""只做证据复核，画面左为黄婷婷，中间李艺彤，右为持牌人。所有秒数均为原片。ASR可能错，混音说话人未知，不能把一句话指认给某人。头朝右不等于看某人，重叠不等于触碰，先后不等于因果。不可推断心理、关系或真假。用三行中文分别写支持证据、反证或缺测、另一种解释。引用秒数。禁止复述全文或罗列数字，不补写缺失信息。"""
def pack(g,task):
    w,times,q=task
    ts=g["windows"][str(w)]["tracks"]
    base={p:dict(AU12=x["baseline"]["AU12"]["p10_p50_p90"],头部偏航=x["baseline"]["yaw"]["p10_p50_p90"]) for p,x in ts.items()}
    audio=[[t["start"],t["text"]] for t in g["asr"] if t["window"]==w]
    allowed=("corner_support","wrist_left","wrist_right","look_R","look_L","leftward_texture","facing_candidate")
    nodes=[[n["person"],n["kind"],n["start"],n["end"]] for n in g["nodes"] if n["kind"] in allowed and n["window"]==w
           and n["end"]>=times[0]-1.5 and n["start"]<=times[-1]+1.5]
    return dict(times=times,question=q,baseline=base,events=nodes,asr=audio)

def reason(video,out):
    s=graph(video,out)
    def execute(d,version):
        g=read(s.root/"graph/interaction.json")
        packets=[pack(g,t) for t in QUESTIONS]
        shots={round(t*25) for _,times,_ in QUESTIONS for t in times}
        imgs={i:img for _,i,img in s.frames() if i in shots}
        for task,p in zip(QUESTIONS,packets):
            w,times,q=task
            for pid in ("huang","li"):
                rows={r["frame"]:r for r in lines(s.root/"joined"/(pid+".jsonl"))}
                p[pid]=[]
                for t in times:
                    x=rows[round(t*25)]
                    p[pid].append(dict(t=t,yaw=round(x["head"]["yaw"]) if x["head"] else None,
                        AU12=round(x["au"]["AU12"],2) if x["au"] else None,头部质量=x["head_state"]))
        write(d/"inputs.json",packets)
        results=[]
        for label,weights in [("text4",WEIGHT),("joint8",WEIGHTS["8"])]:
            with server(d,label,weights,assets=ASSETS) as ask:
                for j,p in enumerate(packets):
                    images=[]
                    if label=="joint8":
                        # A single horizontal strip preserves order and avoids cross-image token drift.
                        crops=[imgs[round(t*25)][57:677,94:1186] for t in p["times"]]
                        strip=np.hstack([cv.resize(im,(546,310),interpolation=cv.INTER_AREA) for im in crops])
                        cv.imwrite(str(d/f"evidence{j}.jpg"),strip)
                        images=[strip]
                    prompt=SYSTEM+" 黄为huang，李为li。look_R/L为画面右/左方向，wrist为抬腕，corner_support为嘴角上提候选，texture为纹理估计。基线是10/50/90分位。"+json.dumps(p,ensure_ascii=False,separators=(",",":"))
                    a=ask(prompt,images)
                    print(label,j,a["finish"],a["usage"]["prompt_tokens"],flush=True)
                    results.append(dict(model=label,task=j,level="unverified_hypothesis",**a))
                    write(d/"drafts.json",results)
    s.stage("reason",["graph"],dict(text=WEIGHT,visual=WEIGHTS["8"]),["behavior_engine/duo/reason.py","scripts/astra/local_vl.py"],execute)
    return s
if __name__=="__main__":
    reason(*sys.argv[1:])
