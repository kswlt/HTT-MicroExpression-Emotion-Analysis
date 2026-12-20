"""Retest 8B with a single spatial question and clips separated by seat."""
import json
from tracks import inputs,frames,cv,np
from joint import TRIADS,WEIGHTS
from local_vl import server

QUERIES=[
    "红衣白裙人物至少一只手抬到耳边，手腕明显高过自己肩膀",
    "画面中央戴皇冠的人明显低头向下看自己的手",
    "拿着白色牌子的人明显弯下身子，头靠近另一人的肩膀"]
EXTENTS=[(0,.4),(.31,.74),(.46,1)]
def main():
    video,root,out,rows,_=inputs()
    need={round(t*25) for g in TRIADS for t in g}
    ims={r["frame"]:im for r,im in frames(video,rows) if r["frame"] in need}
    graphs=json.loads((out/"joint4_graph.json").read_text())
    with server(out,"focused",WEIGHTS["8"]) as ask,(out/"focused.jsonl").open("x") as f:
        def record(key,question,images):
            resp=ask(question,images)
            print(key,resp["finish"],resp["text"][:55])
            print(json.dumps(dict(key=key,prompt=question,review="unverified",**resp),ensure_ascii=False),file=f,flush=True)
        for i,ts in enumerate(TRIADS[:3]):
            for j,(lo,hi) in enumerate(EXTENTS):
                pieces=[ims[round(t*25)][:620,round(lo*1280):round(hi*1280)] for t in ts]
                strip=np.hstack([np.pad(c,((0,0),(8,8),(0,0)),constant_values=220) for c in pieces])
                prompt="横向排列的左、中、右三张照片分别编号A、B、C。哪几张照片清楚显示"+QUERIES[j]+"？先给字母组合，若没有写无，看不清写未知。再给一句视觉证据。"
                record([i,j],prompt,[strip])
        for i in [0,3]:
            turns=graphs[i]["混音ASR未校订说话者未知"]
            if i==0:turns+=graphs[2]["混音ASR未校订说话者未知"]
            words=sorted(set(tuple(x) for x in turns))
            if i==3:
                question="自评与计划的关系是什么？自动转录中‘撒谎’的表述能否作为对本次发言的自我否定？"
            else:
                question="原本设想的节目和被提到的游戏是不是同一方案？谈话最后有没有收回原本做综艺的想法？"
                words+= [(s["start"],s["end"],s["text"]) for s in map(json.loads,(root/"audio/transcript.jsonl").open()) if 814<=s["start"]<825]
            prompt="以下是混合音轨上带秒数的自动转录，发言人未知。只解释命题关系，列出支持与反证。不得补写动作或指认说话者。用两句中文。"+str(words)+question
            record(["semantics",i],prompt,[])

if __name__=="__main__":
    main()
