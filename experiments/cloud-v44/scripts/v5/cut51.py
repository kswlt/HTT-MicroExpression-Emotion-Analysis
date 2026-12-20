"""Editorial shot selection, with evidence-dependent cards and labels."""
import sys,json
from .portrait import config,prepare,measure,out_dir
from .audio_mix import mix_audio
from .renderer import Renderer

def compile_edit(c,d,r):
    blocks=[];n=0
    fps=int(d.fps)
    cuts=c["portrait"]["edit"]
    selected={}
    for name,a,e,*rate in cuts:
        if not rate: continue
        hits=[u for u in r["smiles"] if a<=u["apex"]<e]
        selected[name]=max(hits,key=lambda x:x["support"]["lift"],default=None)
    left,right=selected["replay"],selected["contrast"]
    for name,a,e,*rate in cuts:
        x=selected.get(name)
        if rate:
            if not 0<=a<e<=d.n: raise ValueError(name)
            rep=rate[0];length=(e-a)*rep
            block=dict(kind="live" if rep==1 else "slow",source=[a,e,rep],repeat=rep,
                       source_map=dict(a=a,e=e,r=rep),audio="original" if rep==1 else "bridge")
        elif name=="compare":
            if not left or not right: continue
            length=a
            speed=c["portrait"]["comparison_rate"]
            anchor=right["apex"]
            frames=[anchor+(j-length//2)//speed for j in range(length)]
            if not all(0<=i<d.n and d.qok[i] and d.shot[i]==right["shot"] for i in frames):
                frames=[anchor]*length
            block=dict(kind="compare",left=left["apex"],right=anchor,right_frames=frames,
                       speed=speed if len(set(frames))>1 else 0,audio="bridge")
        else:
            length=e
            block=dict(kind="freeze",still=a,audio="bridge")
        block.update(id=name,out_start=n,out_end=n+length,beats=[],event_id=x["id"] if x else None)
        def beat(at,word,tell,theme=0):
            frame=n+(at-a)*rep if rate else n
            if n<=frame<n+length:
                block["beats"].append(dict(n=frame,src=at,theme=theme,word=word,tell=tell))
        def card(headline,l1,l2):
            block["copy"]=dict(card_id=name,headline=headline,l1=l1,l2=l2)
        if name=="opening":
            beat(a,"看嘴角","先记住这个笑容",1)
            card("同样嘴角上扬，差别藏在哪？","先记住这一次。","再看她被问到恋爱时的反应。")
        elif name=="setup":
            beat(a,"听问题","“小白”到底有多小白？")
            card("从“多小白”到“谈过吗”","“到底有多么小白？”","留意第二个问题出现前，她已经有过一次合眼。")
        elif name=="question":
            beat(a,"听原话","“嗯……就是……”")
            card("追问前后，她合了两次眼","先听她接话，再听那句追问。","看两次合眼之间，她有没有重新睁眼。")
            eyes=[u for u in r["eyes"] if a<=u["start"]<e]
            if len(eyes)>=2 and eyes[0]["end"]+1<eyes[1]["start"]:
                beat(eyes[0]["start"],"短暂合眼",f'可见 {eyes[0]["frames"]} 帧',2)
                beat(eyes[0]["end"]+1,"睁眼","她还在接话")
                ask=round(c["analysis"]["known_questions"][-1]["start"]*fps)
                if eyes[0]["end"]<ask<eyes[1]["start"]:
                    beat(ask,"听追问","“你谈过恋爱吗？”")
                beat(eyes[1]["start"],"再次合眼",f'切镜前可见 {eyes[1]["frames"]} 帧',2)
        elif name=="compare":
            beat(a,"看唇缝","对比两次上提高点",3)
            card("两次笑，差别藏在唇缝里",
                 f'峰值附近，左侧唇缝占嘴宽 {left["gap"]*100:.1f}%，右图约 {right["gap"]*100:.1f}%。',
                 "左边双唇几乎合拢，右边逐渐露出牙齿。")
        elif name=="end":
            beat(a,"听她说","“不想总是提”",2)
            card("她说得最清楚的，是自己的顾虑","“我不想总是提这个事情。”","至于谈没谈过，这段话里没有明说。")
        elif name=="reply":
            beat(a,"听原话","“面露难色”")
            if x:beat(x["start"],x["label"],"她在形容自己",1)
            beat(round(c["analysis"]["known_dialogue"][5]["start"]*fps),"解释顾虑","“不想总是提”")
            social={item["label"] for item in left["readings"]} if left else set()
            if "无奈" in social:
                card("尴尬和无奈，分别从哪儿来？","被追问时，她用“面露难色”形容自己。","无奈的感觉，来自那句“不想总是提”。")
            else:
                card("她先说的是自己的反应","她没有直接回答有或没有。","听听她接下来怎么说。")
        elif not x:
            beat(a,"看原片","动作证据有限")
            card("这一段先保留原画面","没有足够的连续证据。","暂不判断笑容类型。")
        elif name=="replay":
            beat(a,"慢看","先看眼睛，再看嘴角")
            beat(x["start"],"苦笑？" if x["reading"] else x["label"],
                 "闭眼之后，嘴角才抬起" if x["reading"] else "看嘴角的形状",1)
            lag=x["lag_frames"];change=x["press_windows"]
            if lag and change:
                line=f'先合眼，约 {lag/fps:.1f} 秒后嘴角才明显上提。'
                if change[1]-change[0]>.04:
                    prior=x["press_prior"]
                    if prior is not None and prior>change[0]+.04 and x["support"]["rise"]:
                        card("从追问到微笑，压唇先降后升",line,
                             f'提问时 {prior:.2f}　合眼时 {change[0]:.2f}　上提前 {change[1]:.2f}')
                    else:
                        card("合眼之后，嘴角才明显上提",line,"留意嘴角上提之前的唇部变化。")
                else:card("先看清动作的顺序",line,"切镜后另算，不延长这次动作。")
            else:card("看嘴角开始变化的那一刻",x["label"],"镜头边界限制了判断。")
        elif name=="closeup":
            mixed = bool(left and left["reading"] and x["support"]["decay"])
            options=[item["label"] for item in left["readings"][1:]] if mixed else []
            detail="也像".join(["像"+options[0]+"，",*options[1:]]) if len(options)>1 else ("像"+options[0] if options else "从近景重新观察")
            beat(a,"苦笑？" if mixed else "换了镜头",detail,2)
            v=x["support"]
            if v["decay"]:
                beat(x["apex"]+1,x["label"],"嘴角回落，双唇压紧",2)
                card("笑意是怎么收回去的？" if mixed else "近景里，两个动作走向相反",
                     "切到近景，嘴角落下来，双唇却越抿越紧。",
                     "这抹笑有些勉强，也可能是在等人接话。" if mixed else "切镜前后的闭眼时长分开计算。")
            else:card("换了镜头，重新观察",x["label"],"近景不能补全切镜前的动作。")
        elif name=="contrast":
            beat(a,"换个片段","这次先看唇缝")
            beat(x["start"],x["label"],"留意眼睛和嘴角",1)
            if x["support"]["open"] and d.a["ear"][x["apex"]]>.2:
                card("这次嘴角抬到高点，眼睛还睁着","双唇已经分开，能看见牙齿。","把两次嘴角上提的高点放在一起看。")
            else:card("换个片段对照",x["label"],"只比较画面中可见的动作。")
        if rate:
            # A low quality shot never inherits an earlier facial interpretation.
            changes={bt["n"]:bt for bt in block["beats"]}
            new=[];prev=None;last=None
            for idx in range(a,e):
                pos=n+(idx-a)*rep
                last=changes.get(pos,last)
                show=last if d.qok[idx] else dict(word="听原声",tell="画面不足，暂停测量",theme=0)
                key=(show["word"],show["tell"])
                if key!=prev:new.append(dict(show,n=pos,src=idx))
                prev=key
            block["beats"]=new
        assert block["beats"][0]["n"]==n and "copy" in block
        blocks.append(block);n+=length
    return dict(fps=fps,total_frames=n,blocks=blocks,duration_s=n/fps)

def run(render=True):
    c=config();d,b=prepare(c);r=measure(d,b,c)
    t=compile_edit(c,d,r)
    for key,obj in [("events",r),("timeline",t)]:
        (out_dir(c)/(key+".json")).write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding="utf8")
    assert mix_audio(t,c)["sample_frames_equal"]
    print(t["total_frames"],t["duration_s"])
    if render: Renderer(c).render()
if __name__=="__main__":
    run("--no-video" not in sys.argv)
