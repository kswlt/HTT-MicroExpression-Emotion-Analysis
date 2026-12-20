"""Warm-white review prints. One source frame per tick, one source audio cut."""
import sys,subprocess,os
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

def render(video,out,aspect):
    s=reason(video,out)
    g=verify_review(s)
    vertical=aspect=="portrait"
    W,H=(1080,1920) if vertical else (1920,1080)
    series=[{r["frame"]:r for r in lines(s.root/"joined"/(p+".jsonl"))} for p in ("huang","li")]
    supported=[{i for n in g["nodes"] if n["person"]==p and n["kind"]=="corner_support"
                for i in range(round(n["start"]*25),round(n["end"]*25)+1)} for p in ("huang","li")]
    def run(d,version):
        cv.setNumThreads(1)
        cap=cv.VideoCapture(str(video))
        cap.set(1,START*25)
        target=d/("KH_"+aspect+".mp4")
        temp=target.with_suffix(".tmp.mp4")
        cmd=["ffmpeg","-nostdin","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r","25","-i","pipe:0",
             "-ss",str(START),"-t",str(END-START),"-i",str(video),"-map","0:v:0","-map","1:a:0","-t",str(END-START),
             "-c:v","libx264","-threads","6","-preset","veryfast","-crf","18","-maxrate","4200k","-bufsize","6000k",
             "-pix_fmt","yuv420p","-c:a","aac","-b:a","160k","-movflags","+faststart",str(temp)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for i in range(START*25,END*25):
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
                        pic(im[68:351,cx-200:cx+200],x,y,width,round(width*283/400))
                        say(x,y+325,name,40,INK,"serif")
                        if corroborated:say(x+152,y+336,"多模型支持笑容",23,PURPLE,"bold")
                        say(x,y+391,desc,30,TEAL,"bold",width)
                        start=y+475
                    else:
                        pic(im[64:352,cx-178:cx+178],x,y,210,170)
                        say(x+237,y+16,name,41,INK,"serif")
                        say(x+237,y+89,desc,26,TEAL,"bold",width-238)
                        if corroborated:say(x+237,y+136,"多模型支持笑容",22,PURPLE,"bold")
                        start=y+212
                    gap=80 if vertical else 68
                    curve(k,x,start,width-26,"嘴角上提",PURPLE,"face")
                    curve(k,x,start+gap,width-26,"头部转向",TEAL,"yaw")
                    curve(k,x,start+2*gap,width-26,"左腕高度",TEAL,"arm")
                if vertical:
                    pic(im,0,0,1080,608)
                    say(46,646,tc(t),31,TEAL,"bold")
                    say(264,648,"原片复核   /   双人观察",27,MUTE)
                    line(46,709,948,709)
                    seat(0,46,748,421)
                    seat(1,525,748,421)
                    line(496,748,496,1425)
                    say(46,1456,"近 5 秒   ·   转向上为右   ·   腕点按肩线比较   ·   缺测留白",24,MUTE)
                    line(46,1511,948,1511)
                    say(46,1553,headline,54,INK,"serif",897)
                    say(46,1643,summary,35,INK,"normal",895)
                    say(46,1730,context_text,29,AMBER,"bold",890)
                else:
                    pic(im,0,0,1344,756)
                    line(1344,0,1344,1080)
                    say(46,796,tc(t),32,TEAL,"bold")
                    say(246,798,"原片复核   /   双人观察",26,MUTE)
                    say(46,862,headline,55,INK,"serif",1240)
                    say(46,952,summary,34,INK,"normal",1240)
                    say(46,1026,context_text,25,AMBER,"bold")
                    seat(0,1380,40,502)
                    line(1380,450,1883,450)
                    seat(1,1380,487,502)
                    line(1380,895,1883,895)
                    say(1380,926,"近 5 秒   /   缺测留白",24,MUTE,"bold")
                    say(1380,979,"紫线为 AU12，转向曲线上方代表画面右侧",22,MUTE,"normal",505)
                    say(1380,1020,"腕点每秒采样 5 次，横线代表同侧肩高",22,MUTE,"normal",505)
                proc.stdin.write(canvas.tobytes())
                if i%125==0:print(aspect,i,flush=True)
        finally:
            cap.release()
            proc.stdin.close()
            rc=proc.wait()
        if rc:raise RuntimeError("encode failed")
        os.replace(temp,target)
        write(d/"clock.json",dict(version=version,start=START,end=END,fps=25,source=g["source"],cuts=[[*c[:5],c[-1]] for c in CUTS],review="Codex"))
    s.stage("sample_"+aspect,["graph","joined","reason"],dict(aspect=aspect,start=START,end=END),["behavior_engine/duo/film.py","behavior_engine/duo/editorial.py"],run)
    return s
if __name__=="__main__":
    render(*sys.argv[1:])
