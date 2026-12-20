"""Warm-white review prints. One source frame per tick, one source audio cut."""
import sys,subprocess,os,json,wave
from pathlib import Path
from functools import lru_cache
import cv2 as cv
import numpy as np
from PIL import ImageFont,Image,ImageDraw
from .reason import reason
from .editorial import CUTS,START,END,verify_review,caption
from ..v3.store import lines,write
PAPER="#F7F7F4"
INK="#24242B"
MUTE="#606368"
RULE="#CFD0CC"
PURPLE="#785993"
TEAL="#1C7176"
AMBER="#A85224"

@lru_cache(None)
def font(size,style):
    name="Serif" if style=="serif" else "Sans"
    weight="Regular" if style=="normal" else "Bold"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/Noto{name}CJK-{weight}.ttc",size,index=2)

@lru_cache(1100)
def glyph(text,size,color,style,width):
    f=font(size,style)
    while f.getlength(text)>width and size>15:
        size-=1
        f=font(size,style)
    box=f.getbbox(text)
    im=Image.new("RGBA",(box[2]-box[0]+6,box[3]-box[1]+6))
    ImageDraw.Draw(im).text((3-box[0],3-box[1]),text,fill=color,font=f)
    return im

def tc(t):
    return f"{int(t)//60:02d}:{t%60:05.2f}"

def render(video,out,aspect,start=795,end=810):
    s=reason(video,out)
    g=verify_review(s)
    vertical=aspect=="portrait"
    W,H=(1080,1920) if vertical else (1920,1080)
    series=[{r["frame"]:r for r in lines(s.root/"joined"/(p+".jsonl"))} for p in ("huang","li")]
    supported=[{i for n in g["nodes"] if n["person"]==p and n["kind"]=="corner_support"
                for i in range(round(n["start"]*25),round(n["end"]*25)+1)} for p in ("huang","li")]
    dfer=[{r["frame"]:r for r in lines(Path(out)/(p+"/deep/dynamic.jsonl"))} for p in ("huang","li")]
    pcm_path=s.root/"global_audio/audio/mix.wav"
    try:
        with wave.open(str(pcm_path),"rb") as wav:
            pcm=np.frombuffer(wav.readframes(wav.getnframes()),"<i2").astype(float)/32768
            rate=wav.getframerate()
    except Exception:
        pcm=np.zeros(0);rate=16000
    palette={"happy":"#C69A42","neutral":"#8493A0","surprise":"#9B83B8","sad":"#668DB2","angry":"#CF776A","fear":"#829B81","disgust":"#9C8A72"}
    labels={"happy":"微笑外观","neutral":"中性外观","surprise":"惊讶外观","sad":"悲伤外观","angry":"愤怒外观","fear":"恐惧外观","disgust":"厌恶外观"}
    def run(d,version):
        cv.setNumThreads(1)
        d.mkdir(parents=True,exist_ok=True)
        cap=cv.VideoCapture(str(video))
        cap.set(1,start*25)
        target=d/("KH_"+aspect+".mp4")
        temp=target.with_suffix(".tmp.mp4")
        cmd=["ffmpeg","-nostdin","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r","25","-i","pipe:0",
             "-ss",str(start),"-t",str(end-start),"-i",str(video),"-map","0:v:0","-map","1:a:0","-t",str(end-start),
             "-c:v","libx264","-threads","6","-preset","veryfast","-crf","18","-maxrate","4200k","-bufsize","6000k",
             "-pix_fmt","yuv420p","-c:a","aac","-b:a","160k","-movflags","+faststart",str(temp)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for i in range(start*25,end*25):
                ok,im=cap.read()
                if not ok or round(cap.get(1))!=i+1:raise IOError(i)
                im=cv.cvtColor(im,cv.COLOR_BGR2RGB)
                t=i/25
                j=max(n for n,x in enumerate(CUTS) if x[0]<=t)
                _,headline,summary,h,l,_,task=CUTS[j]
                topic=caption(g,t)
                context_text="对话摘意   /   "+topic if topic else "此处暂无转录"
                canvas=Image.new("RGB",(W,H),PAPER)
                draw=ImageDraw.Draw(canvas)
                def say(x,y,text,size,col=INK,style="normal",width=None):
                    tile=glyph(text,size,col,style,width or W-x-10)
                    canvas.paste(tile,(x-3,y-3),tile)
                def line(x,y,x1,y1,color=RULE,n=2):draw.line((x,y,x1,y1),color,n)
                def pic(img,x,y,w,h):
                    canvas.paste(Image.fromarray(cv.resize(img,(w,h),interpolation=cv.INTER_LINEAR)),(x,y))
                def curve(index,x,y,width,label,color,kind):
                    data=series[index]
                    def value(frame):
                        r=data.get(frame)
                        if r is None:return None
                        if kind=="face":return r["au"]["AU12"] if r["au"] else None
                        if kind=="yaw":return r["head"]["yaw"] if r["head"] else None
                        arm=r["body"]["arms"].get("left") if r["body"] else None
                        return arm["above"] if arm else None
                    size=25 if vertical else 21
                    say(x,y,label,size,color,"bold")
                    z=x+(155 if vertical else 138)
                    end=x+width
                    def py(v):
                        low,high={"face":(0,.7),"yaw":(-70,70),"arm":(-2,.55)}[kind]
                        return y+33-round(47*max(0,min(1,(v-low)/(high-low))))
                    line(z,py(0),end,py(0),RULE,1)
                    old=None
                    for f in range(i-125,i+1):
                        if kind=="arm" and f%5:continue
                        a=value(f)
                        if a is None:
                            old=None
                            continue
                        u=round(end-(i-f)*(end-z)/125)
                        v=py(a)
                        if kind=="arm":
                            draw.ellipse((u-3,v-3,u+3,v+3),fill=color)
                        elif old:line(*old,u,v,color,3)
                        old=(u,v)
                        if f==i:draw.ellipse((u-4,v-4,u+4,v+4),fill=color)
                    current=value(i if kind!="arm" else i-i%5)
                    if current is None:
                        say(end-3,y+2,"缺",size-3,MUTE)
                def seat(k,x,y,width):
                    name=["黄婷婷","李艺彤"][k]
                    desc=[h,l][k]
                    corroborated=i in supported[k] and series[k][i]["au"] is not None
                    cx=[300,684][k]
                    if vertical:
                        pic(im[68:260,cx-200:cx+200],x,y,150,72)
                        say(x+164,y+2,name,31,INK,"serif")
                        say(x+164,y+43,desc,22,TEAL,"bold",width-165)
                        start=y+82
                    else:
                        pic(im[64:300,cx-178:cx+178],x,y,160,112)
                        say(x+177,y+7,name,34,INK,"serif")
                        say(x+177,y+56,desc,22,TEAL,"bold",width-178)
                        if corroborated:say(x+177,y+91,"AU 与两模型支持",18,PURPLE,"bold")
                        start=y+116
                    slot=(i//10)*10
                    dynamic=dfer[k].get(slot)
                    scores=None if not dynamic or dynamic.get("missing") else dynamic.get("dfer")
                    scores_s2d=None if not dynamic or dynamic.get("missing") else dynamic.get("s2d")
                    prev=dfer[k].get(slot-10)
                    alpha=(i-slot)/10
                    def bar_value(model,key,val):
                        old=None if not prev or prev.get("missing") else prev.get(model,{}).get(key)
                        return old+(val-old)*alpha if old is not None else val
                    if vertical:
                        sy=start
                        for model_name,model_scores in (("DFER",scores),("S2D",scores_s2d)):
                            say(x,sy,model_name,16,MUTE,"bold");sy+=22
                            top=sorted(((a,b) for a,b in (model_scores or {}).items() if b>=.05),key=lambda z:z[1],reverse=True)[:3]
                            for rank,(key,val) in enumerate(top):
                                yy=sy+rank*23
                                say(x,yy,labels.get(key,key),16,palette.get(key,MUTE),"bold",100)
                                bx=x+108;bw=width-160
                                draw.rectangle((bx,yy+4,bx+bw,yy+15),fill="#E5E5E0")
                                draw.rectangle((bx,yy+4,bx+round(bw*bar_value(model_name.lower(),key,val)),yy+15),fill=palette.get(key,MUTE))
                                say(bx+bw+7,yy,f"{val*100:.0f}%",14,INK)
                            sy+=max(1,len(top))*23+3
                        curve(k,x,sy,width-20,"AU12",PURPLE,"face")
                        curve(k,x,sy+39,width-20,"头姿偏航",TEAL,"yaw")
                        curve(k,x,sy+78,width-20,"左腕高度",TEAL,"arm")
                    else:
                        sy=start
                        for model_name,model_scores in (("DFER",scores),("S2D",scores_s2d)):
                            say(x,sy,model_name,15,MUTE,"bold");sy+=20
                            top=sorted(((a,b) for a,b in (model_scores or {}).items() if b>=.05),key=lambda z:z[1],reverse=True)[:3]
                            for rank,(key,val) in enumerate(top):
                                yy=sy+rank*22
                                say(x,yy,labels.get(key,key),15,palette.get(key,MUTE),"bold",86)
                                bx=x+92;bw=width-143
                                draw.rectangle((bx,yy+4,bx+bw,yy+15),fill="#E5E5E0")
                                draw.rectangle((bx,yy+4,bx+round(bw*bar_value(model_name.lower(),key,val)),yy+15),fill=palette.get(key,MUTE))
                                say(bx+bw+4,yy,f"{val*100:.0f}%",13,INK)
                            sy+=max(1,len(top))*22+2
                        curve(k,x,sy,width-20,"AU12",PURPLE,"face")
                        curve(k,x,sy+39,width-20,"头姿偏航",TEAL,"yaw")
                        curve(k,x,sy+78,width-20,"左腕高度",TEAL,"arm")
                if vertical:
                    pic(im,0,0,1080,608)
                    say(46,646,tc(t),31,TEAL,"bold")
                    say(264,648,"原片复核   /   双人观察",27,MUTE)
                    line(46,709,948,709)
                    seat(0,46,735,421)
                    seat(1,525,735,421)
                    line(496,735,496,1165)
                    say(46,1180,"近 5 秒   ·   方向、AU 与腕点按采样显示   ·   缺测留白",22,MUTE)
                    line(46,1225,948,1225)
                    say(46,1260,headline,44,INK,"serif",897)
                    say(46,1320,summary,28,INK,"normal",895)
                    say(46,1385,context_text,24,AMBER,"bold",890)
                    say(46,1450,"动作顺序",24,TEAL,"bold")
                    for q,evt in enumerate([n for n in g["nodes"] if n["window"]==1 and n["person"] in ("huang","li") and 795<=n["peak"]<=810 and n["kind"] in ("wrist_left","look_R","corner_support")][:5]):
                        say(46,1490+q*48,f'{tc(evt["peak"])}  {g["roles"][evt["person"]]}  {evt["kind"]}',20,INK)
                else:
                    pic(im,0,0,1344,756)
                    line(1344,0,1344,1080)
                    say(46,796,tc(t),32,TEAL,"bold")
                    say(246,798,"原片复核   /   双人观察",26,MUTE)
                    say(46,862,headline,55,INK,"serif",1240)
                    say(46,952,summary,34,INK,"normal",1240)
                    say(46,1026,context_text,25,AMBER,"bold")
                    # Live mixed-audio RMS waveform and event markers.
                    wx,wy,ww=1380,1060,500
                    line(wx,wy+5,wx+ww,wy+5,RULE,1)
                    if len(pcm):
                        t0=max(0,int(t*rate));t1=min(len(pcm),int((t+5)*rate))
                        n=100
                        for q in range(n):
                            a=t0+(t1-t0)*q//n;b=t0+(t1-t0)*(q+1)//n
                            if b>a:
                                v=float(np.sqrt(np.mean(pcm[a:b]**2)))
                                hh=min(30,round(v*210))
                                line(wx+q*ww//n,wy+5-hh,wx+q*ww//n,wy+5+hh,"#B47C48",2)
                    seat(0,1380,22,502)
                    line(1380,490,1883,490)
                    seat(1,1380,510,502)
                    line(1380,1010,1883,1010)
                    say(1380,1018,"双人事件序列",18,TEAL,"bold")
                    events=[n for n in g["nodes"] if n["window"]==1 and n["person"] in ("huang","li") and t<=n["peak"]<=t+5 and n["kind"] in ("wrist_left","look_R","corner_support")]
                    for q,evt in enumerate(events[:3]):
                        px=1380+q*166
                        line(px,1050,px+145,1050,RULE,2)
                        draw.ellipse((px+min(140,max(0,int((evt["peak"]-t)*28))),1045,px+min(148,max(8,int((evt["peak"]-t)*28)+8)),1053),fill=PURPLE if evt["person"]=="huang" else TEAL)
                proc.stdin.write(canvas.tobytes())
                if i%125==0:print(aspect,i,flush=True)
        finally:
            cap.release()
            proc.stdin.close()
            rc=proc.wait()
        if rc:raise RuntimeError("encode failed")
        os.replace(temp,target)
        write(d/"clock.json",dict(version=version,start=start,end=end,fps=25,source=g["source"],cuts=[[*c[:5],c[-1]] for c in CUTS],review="Codex"))
    if os.getenv("DUO_PREVIEW")=="1":
        run(s.root/"sample_preview", "preview")
    else:
        s.stage("sample_"+aspect,["graph","joined","reason"],dict(aspect=aspect,start=start,end=end),["behavior_engine/duo/film.py","behavior_engine/duo/editorial.py"],run)
    return s
if __name__=="__main__":
    render(*sys.argv[1:])
