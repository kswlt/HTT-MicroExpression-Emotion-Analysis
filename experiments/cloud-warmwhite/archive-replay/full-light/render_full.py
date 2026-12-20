"""Warm paper full archive compositor. Inputs measured metadata only; never imports design mock values."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, math, subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

WORK=Path(__file__).resolve().parent
SRC=Path("/tmp/full-light-source.mp4")
SRC_SHA="a257db85434baec89de427d61365c748badbb16eb82f0d1dc14aac4400f438d1"
ROI_SHA="fa2eefb6a0419b2dee39cd97c30dc068868362a4e9a7854e2f4f43729ab47ba2"
W,H,N=720,406,2867
BG="#F7F7F4"; INK="#24242B"; DIM="#656571"; BAR="#E5E3E4"; LINE="#D6D5D0"
PUR="#745b93"; ICE="#267b91"; ORG="#ab5b29"
AU=[("AU01","内眉上提"),("AU04","眉部下压"),("AU06","面颊抬起"),("AU07","眼睑收紧"),
    ("AU12","嘴角上提"),("AU25","嘴唇分开"),("AU26","下颌下降")]
EM=["中性","高兴","惊讶","悲伤","厌恶","愤怒","恐惧"]

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,"sha256").hexdigest()
def rows(path):
    if not path.is_file(): return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def tc(sec):
    return f"{int(sec)//60:02}:{sec%60:05.2f}"
@lru_cache
def font(n,b=False):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',n,index=2)
@lru_cache(maxsize=2200)
def stamp(value,n,col,bold):
    f=font(n,bold)
    a=Image.new("RGBA",(max(1,math.ceil(f.getlength(value))+2),n*2))
    ImageDraw.Draw(a).text((0,0),value,font=f,fill=col,anchor="lt")
    return a
def put(im,x,y,v,n=16,col=INK,b=False,right=False):
    a=stamp(str(v),n,col,b)
    if right:x-=a.width
    im.paste(a,(round(x),round(y)),a)
def bar(im,x,y,w,h,f,c=PUR):
    d=ImageDraw.Draw(im);d.rounded_rectangle((x,y,x+w,y+h),radius=h//2,fill=BAR)
    if f is None:return
    g=max(1,min(w,round(w*f)))
    layer=Image.new('RGB',(g,h)); a=tuple(int(c[i:i+2],16) for i in (1,3,5))
    lv=np.linspace(np.array(a)*.55+255*.45,a,g).astype(np.uint8)
    layer=Image.fromarray(np.repeat(lv[np.newaxis,:,:],h,axis=0),'RGB')
    im.paste(layer,(x,y))

def valid_key(kp,name,q=.83):
    p=kp.get(name,[])
    return np.array(p[:2],dtype=float) if len(p)==4 and p[-1]>=q and 0<=p[0]<1392 and 0<=p[1]<784 else None

class Signals:
    def __init__(self):
        raw=WORK/"v42/evidence/clip1"
        assert json.loads((raw/"source.source.json").read_text())["input_sha256"]==SRC_SHA
        p=raw/"pose.jsonl"; m=json.loads((raw/"pose-manifest.json").read_text())
        assert m["source_sha256"]==ROI_SHA and m["observation_sha256"]==sha(p)
        faces=WORK/"face.json"
        self.faces=json.loads(faces.read_text()) if faces.exists() else {}
        crops=WORK/"eye-mouth.json"
        if crops.is_file():
            crop_data=json.loads(crops.read_text())
            for k,c in crop_data.items():
                r=self.faces.get(k)
                if (r and r.get("subject_verified") is True and c.get("source_frame")==int(k)
                        and abs(float(c.get("pts_sec",-1))-int(k)/30)<.0005):
                    r.update(eye=c["eye"],mouth=c["mouth"])
        self.analysis=json.loads((WORK/"captions.json").read_text()) if (WORK/"captions.json").exists() else []
        self.hand={};self.velocity={}
        grouped={}
        for d in rows(p):
            i=d["frame_index"]
            if abs(d["pts_sec"]-i/30)>.0005:continue
            grouped.setdefault(i,[]).append(d)
        prev={}
        for i,group in sorted(grouped.items()):
            if len(group)!=1:continue
            d=group[0]; kp=d["keypoints"]; side=[]
            a,b=valid_key(kp,"left_shoulder",.78),valid_key(kp,"right_shoulder",.78)
            if a is None or b is None:continue
            center=(a+b)/2; width=np.linalg.norm(a-b)
            if width<30:continue
            for name in ("left_wrist","right_wrist"):
                v=valid_key(kp,name)
                if v is None:continue
                key=(d["person_id"],d["shot_id"],name); local=(v-center)/width
                prior=prev.get(key);prev[key]=(i,local)
                if prior is None or not 1<=i-prior[0]<=6:continue
                vel=float(np.linalg.norm(local-prior[1])/(i-prior[0])*30)
                if vel<=9:side.append(vel)
            if side:self.velocity[i]=max(side)
        hp=WORK/"v44/motion/hand_observations.jsonl"
        proof=json.loads((WORK/"v44/qc/scoped-hands.json").read_text())
        assert proof["source_sha256"]==ROI_SHA and proof["observation_sha256"]==sha(hp)
        for d in rows(hp):
            i=d["frame_index"]; pts=np.array(d["landmarks"],dtype=float)[:,:2]
            if pts.shape!=(21,2) or abs(d["pts_sec"]-i/30)>.0005:continue
            if np.any(pts[:,0]<0) or np.any(pts[:,0]>1392) or np.any(pts[:,1]<0) or np.any(pts[:,1]>784):continue
            spread=np.ptp(pts,axis=0); score=float(spread[0]*spread[1])
            if score<120:continue
            if i not in self.hand or score>self.hand[i][0]:self.hand[i]=(score,pts)
        pcm=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(SRC),'-map','0:a:0','-ac','1','-ar','12000','-f','f32le','-']),dtype='<f4')
        self.audio={i:float(max(-80,20*math.log10(max(1e-5,np.sqrt(np.mean(pcm[i*400:(i+1)*400]**2)))))) for i in range(min(N,len(pcm)//400))}
        self.au_line={}
        for k,r in self.faces.items():
            if not isinstance(r,dict):continue
            if r.get("subject_verified") is False:continue
            aa=r.get("au") or {}
            p=aa.get("AU25")
            if isinstance(p,(int,float)) and 0<=p<=5:self.au_line[int(k)]=float(p)
    def narrative(self,t):
        for s,e,a,b in self.analysis:
            if s<=t<e:return a,b
        if 57<=t<59.75:return "没有直接往来","说到不联系时，她短暂闭眼、收唇。"
        if 59.75<=t<63.3:return "仍从朋友处得知消息","双手在她转向交代消息来源时再次展开。"
        return "保留原片语境","本段不补写未复核的情绪或意图。"
    def face(self,i):
        row=self.faces.get(str(i)) or {}
        return {} if row.get("subject_verified") is False else row

def header(im,x,y,w,left,right):
    put(im,x,y,left,19,INK,True); put(im,x+w,y+3,right,12,DIM,right=True)
    ImageDraw.Draw(im).line((x,y+26,x+w,y+26),fill=LINE,width=1)

def narrative(im,x,y,w,i,data,portrait):
    t=i/30; a,b=data.narrative(t)
    put(im,x,y,"语境分析",13,PUR,True); put(im,x+w,y,tc(t),14,DIM,right=True)
    n=35 if portrait else 32
    while n>22 and font(n,True).getlength(a)>w:n-=1
    put(im,x,y+26,a,n,INK,True)
    n=18
    while n>13 and font(n).getlength(b)>w:n-=1
    put(im,x,y+(68 if portrait else 65),b,n,DIM)
def meters(im,x,y,w,i,data):
    header(im,x,y,w,"动态表情与面部动作","归档实测")
    gap=23;cw=(w-gap)//2; right=x+cw+gap
    put(im,x,y+35,"动态表情",16,INK,True)
    put(im,right,y+35,"AU 动作强度 · 0–5",16,INK,True)
    d=ImageDraw.Draw(im);d.line((x+cw+10,y+34,x+cw+10,y+210),fill=LINE)
    au=data.face(i).get("au") or {}
    if not au: put(im,right+cw,y+40,"缺测",11,DIM,right=True)
    put(im,x+cw,y+39,"未通过验证",11,DIM,right=True)
    labelw=107; lw=cw-labelw-42
    for j,((code,label),cls) in enumerate(zip(AU,EM)):
        yy=y+62+j*21
        put(im,x,yy,cls,14,DIM);bar(im,x+51,yy+5,cw-83,5,None);put(im,x+cw,yy,"—",13,DIM,right=True)
        f=au.get(code)
        if not isinstance(f,(int,float)) or not 0<=f<=5:f=None
        put(im,right,yy,f"{code} {label}",14,INK)
        bar(im,right+labelw,yy+5,lw,5,None if f is None else f/5)
        put(im,right+cw,yy,"—" if f is None else f"{f:.2f}",13,PUR if f is not None else DIM,True,right=True)

def nib(im,x,y,w,h,label):
    d=ImageDraw.Draw(im)
    d.rectangle((x,y,x+w-1,y+h-1),outline=LINE)
    put(im,x+w//2-25,y+h//2-5,label,12,DIM)

def tile(im,frm,x,y,w,h,box,points=None):
    try:
        xx0,yy0,xx1,yy1=map(float,box)
        if max(xx0,yy0,xx1,yy1)<=1.001:
            xx0,xx1=xx0*W,xx1*W; yy0,yy1=yy0*H,yy1*H
        else:
            xx0,xx1=xx0*W/1392,xx1*W/1392; yy0,yy1=yy0*H/784,yy1*H/784
        b=(max(0,round(xx0)),max(0,round(yy0)),min(W,round(xx1)),min(H,round(yy1)))
        if b[2]-b[0]<6 or b[3]-b[1]<5:raise ValueError()
    except (TypeError, ValueError):
        nib(im,x,y,w,h,"无合格观测");return
    piece=ImageOps.contain(frm.crop(b),(w,h),method=Image.Resampling.BILINEAR)
    px=x+(w-piece.width)//2;py=y+(h-piece.height)//2;im.paste(piece,(px,py))
    if points is not None:
        pts=[(px+(v[0]*W/1392-b[0])*piece.width/(b[2]-b[0]),py+(v[1]*H/784-b[1])*piece.height/(b[3]-b[1])) for v in points]
        d=ImageDraw.Draw(im)
        for j,k in [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(17,0)]:
            d.line([pts[j],pts[k]],fill="#d8fbff",width=2)
        for a,b in pts:
            d.ellipse((a-1,b-1,a+1,b+1),fill=ICE)

def evidence(im,frm,x,y,w,i,data,portrait):
    header(im,x,y,w,"眼 · 嘴 · 手","实拍局部 · 合格帧才显示")
    cw=(w-22)//3; hh=80 if portrait else 64; face=data.face(i)
    for k,(label,b) in enumerate([("眼部",face.get("eye")),("嘴部",face.get("mouth")),("手部",None)]):
        xx=x+k*(cw+11);pts=None
        if k==2 and i in data.hand:
            pts=data.hand[i][1]; a=pts.min(axis=0)-16; z=pts.max(axis=0)+16
            b=[a[0],a[1],z[0],z[1]]
        put(im,xx,y+33,label,15,PUR if k<2 else ICE,True)
        tile(im,frm,xx,y+57,cw,hh,b,pts)

def waveform(im,x,y,w,h,i,data):
    header(im,x,y,w,"同步波形","近 6 秒 · 留空即缺测")
    d=ImageDraw.Draw(im);left=84; g=x+left; ww=w-left
    q=max(0,i-180); end=q+180
    y0=y+41; hh=(h-59)//3
    for j,(name,col,source,lo,hi,dt) in enumerate([("面部 AU25",PUR,data.au_line,0,5,1),("画面腕速",ICE,data.velocity,0,7,4),("混合音轨",ORG,data.audio,-58,-8,1)]):
        yy=y0+j*hh
        put(im,x,yy+3,name,12,col,True)
        d.line((g,yy+hh-1,g+ww,yy+hh-1),fill=LINE)
        prev=None
        for k in range(q,i+1):
            val=source.get(k)
            if val is None:continue
            px=g+ww*(k-q)/180
            py=yy+max(0,min(hh-2,(1-(val-lo)/(hi-lo))*(hh-2)))
            if prev and k-prev[0]<=dt:
                d.line((prev[1],prev[2],px,py),fill=col,width=1 if name=="混合音轨" else 2)
            elif name!="混合音轨":d.point((px,py),fill=col)
            prev=(k,px,py)
    mark=g+ww*(i-q)/180; d.line((mark,y0-3,mark,y0+3*hh),fill="#8e8b93",width=1)
    put(im,g,y0+3*hh+4,tc(q/30),11,DIM);put(im,g+ww,y0+3*hh+4,tc(end/30),11,DIM,right=True)

def draw(frm,i,data,portrait,previous=None):
    memo_every=3
    if portrait:
        im=Image.new('RGB',(720,1280),BG)
        im.paste(frm,(0,0))
        narrative(im,32,424,581,i,data,True)
        meters(im,32,531,581,i,data)
        evidence(im,frm,32,759,581,i,data,True)
        waveform(im,32,919,581,234,i,data)
    else:
        im=Image.new('RGB',(1280,720),BG)
        im.paste(frm.resize((772,434),Image.Resampling.BILINEAR),(0,0))
        ImageDraw.Draw(im).line((789,23,789,553),fill=LINE)
        narrative(im,25,449,723,i,data,False)
        meters(im,813,31,440,i,data)
        evidence(im,frm,813,266,440,i,data,False)
        put(im,813,430,"证据说明",16,INK,True)
        put(im,813,463,"语音为混合音轨；腕速为画面姿态观测。",15,DIM)
        put(im,813,490,"未验证的表情分类不显示分数。",15,DIM)
        waveform(im,25,564,1228,137,i,data)
    return im

def encode(data,variant):
    labels={"portrait":("抖音竖版","720x1280","1080:1920"),"landscape":("B站横版","1280x720","1920:1080")}
    label,base,scale=labels[variant]; portrait=variant=="portrait"
    temp=WORK/f"silent-{variant}.mp4";target=WORK/f"黄婷婷-暖白完整归档-{label}.mp4"
    dec=subprocess.Popen(['ffmpeg','-v','error','-threads','1','-filter_threads','1','-i',str(SRC),'-map','0:v:0','-vf','crop=1392:784:504:24,scale=720:406:flags=bicubic,format=rgb24','-an','-frames:v',str(N),'-f','rawvideo','-threads','1','pipe:1'],stdout=subprocess.PIPE)
    enc=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-video_size',base,'-pix_fmt','rgb24','-framerate','30','-i','pipe:0','-vf',f'scale={scale}:flags=bicubic,setsar=1','-c:v','libx264','-threads','2','-filter_threads','1','-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-an','-video_track_timescale','15360','-frames:v',str(N),str(temp)],stdin=subprocess.PIPE)
    try:
        for i in range(N):
            b=dec.stdout.read(W*H*3)
            if len(b)!=W*H*3:raise ValueError("incomplete source")
            frm=Image.frombytes('RGB',(W,H),b)
            im=draw(frm,i,data,portrait)
            if i==1831:im.save(WORK/f"暖白完整-{label}-预览.jpg",quality=90)
            enc.stdin.write(im.tobytes())
            if i and i%300==0:print(variant,i,flush=True)
        enc.stdin.close()
        dec.stdout.close()
        if dec.wait(timeout=30)!=0 or enc.wait(timeout=45)!=0:raise RuntimeError("encode failed")
    finally:
        for p in (dec,enc):
            if p.poll() is None:p.kill();p.wait()
    subprocess.run(['ffmpeg','-y','-v','error','-i',str(temp),'-i',str(SRC),'-map','0:v:0','-map','1:a:0','-c','copy','-movie_timescale','48000','-movflags','+faststart',str(target)],check=True)
    print(target,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('variant',choices=['portrait','landscape','both','still']);a=p.parse_args()
    if sha(SRC)!=SRC_SHA:raise RuntimeError("unverified source")
    data=Signals()
    print("validated data",len(data.faces),len(data.velocity),len(data.hand),len(data.analysis),flush=True)
    if a.variant=="still":
        b=subprocess.check_output(['ffmpeg','-v','error','-ss','61','-i',str(SRC),'-vf','crop=1392:784:504:24,scale=720:406','-frames:v','1','-threads','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
        frm=Image.frombytes('RGB',(W,H),b)
        for p in [True,False]:draw(frm,1830,data,p).save(WORK/f'still-{p}.jpg',quality=90)
    elif a.variant=="both":
        with concurrent.futures.ThreadPoolExecutor(2) as workers:
            list(workers.map(lambda v:encode(data,v),["portrait","landscape"]))
    else:encode(data,a.variant)
if __name__=="__main__":main()
