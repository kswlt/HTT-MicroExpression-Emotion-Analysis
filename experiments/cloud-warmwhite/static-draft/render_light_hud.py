"""Static design study only. All percentages, traces and tracking glyphs are mock data."""
from __future__ import annotations
import argparse
from functools import lru_cache
from math import sin, cos, pi, exp
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

BG="#F7F7F4"; INK="#24242B"; DIM="#5f5f67"; MUTE="#656571"
PUR="#745b93"; ICE="#267b91"; AMB="#ab5b29"; LINE="#d4d4d0"
LABEL="#42424c"
FONT="/usr/share/fonts/opentype/noto/NotoSansCJK-{}.ttc"
EX=[("中性",52),("高兴",16),("惊讶",10),("悲伤",8),("厌恶",6),("愤怒",5),("恐惧",3)]
AU=[("AU01  内眉上提",1.28),("AU04  眉部下压",.62),("AU06  面颊抬起",.88),
    ("AU07  眼睑收紧",1.16),("AU12  嘴角上提",1.54),("AU25  嘴唇分开",2.10),("AU26  下颌下降",1.37)]
# Normalized ROI on the sample's preserved 16:9 frame, not detections.
ROIS=[(.408,.206,.618,.362),(.431,.347,.573,.493),(.306,.594,.484,.847)]
COLORS=[PUR,PUR,ICE]

@lru_cache
def font(n,bold=False):
    return ImageFont.truetype(FONT.format('Bold' if bold else 'Regular'),n,index=2)

def text(d,x,y,s,n=23,fill=INK,b=False,anchor="lt"):
    return d.text((x,y),s,font=font(n,b),fill=fill,anchor=anchor)

def rgb(s):
    return tuple(int(s[i:i+2],16) for i in (1,3,5))

def mix(a,b,t):
    return tuple(round(le*(1-t)+ri*t) for le,ri in zip(rgb(a) if isinstance(a,str) else a,rgb(b) if isinstance(b,str) else b))

def gbar(im,x,y,w,h,f,c):
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((x,y,x+w,y+h),radius=h//2,fill="#e9e6e8")
    sw=round(w*max(0,min(1,f)))
    if sw<2:
        return
    strip=Image.new("RGB",(sw,h))
    stripe=ImageDraw.Draw(strip)
    for j in range(sw):
        stripe.line((j,0,j,h), fill=mix(mix(c,BG,.56),c,j/max(1,sw-1)))
    mask=Image.new("L",(sw,h),0); ImageDraw.Draw(mask).rounded_rectangle((0,0,sw,h),radius=h//2,fill=255)
    im.paste(strip,(x,y),mask)

def band(d,x,y,w,no,zh,eng,c=PUR,compact=False):
    text(d,x,y-2,zh,30 if not compact else 28,INK,True)
    if eng:
        text(d,x+w,y+4,eng,17 if compact else 18,MUTE,anchor='rt')
    d.line((x,y+42,x+w,y+42),fill=LINE,width=1)

def flag(d,x,y,msg):
    w=round(font(19,True).getlength(msg))
    text(d,x+w,y,msg,19,AMB,True,anchor="rt")

def signal(x,channel):
    p=(.22,.66,.78)[channel%3]; q=(.61,.38,.45)[channel%3]
    a=(.91,.77,.56)[channel%3]
    # Deliberate fabricated patterns; no source inference.
    return (.45 + (.043,.064,.055)[channel%3]*sin(2*pi*(8+channel*2)*x+.6)
            +.063*sin(2*pi*(2.8+channel*.5)*x+.9*channel)
            +.049*cos(2*pi*16.5*x+channel)
            +.19*a*exp(-((x-p)/.034)**2)+.22*exp(-((x-q)/.09)**2)
            +.047*sin(x*186+.39*channel)*exp(-((x-.49)/.22)**2))

def curve(d,x,y,w,h,channel,c,start=0,end=1,dense=185,fill=False):
    pts=[]
    for i in range(dense):
        t=i/(dense-1); out=signal(start+(end-start)*t,channel)
        if fill:
            out=max(.08,min(.94,.49+(out-.49)*1.65))
        pts.append((round(x+t*w),round(y+h*(1-out))))
    if fill:
        floor=y+h-3
        d.polygon([*pts,(pts[-1][0],floor),(pts[0][0],floor)],fill=mix(c,BG,.12))
    d.line(pts,fill=mix(c,BG,.18),width=7,joint="curve")
    d.line(pts,fill=c,width=2,joint="curve")

def waveform(im,x,y,w,h,portrait):
    d=ImageDraw.Draw(im)
    band(d,x,y,w,"","同步波形","同一时轴 · 模拟",ICE,compact=not portrait)
    gy=y+62; h=h-92
    left=167 if portrait else 197
    gx=x+left; ww=x+w-gx
    for i in range(7):
        xx=round(gx+ww*i/6)
        d.line((xx,gy-4,xx,gy+h),fill="#deded9")
        text(d,xx,gy+h+10,"00:"+str(57+i) if i<3 else "01:0"+str(i-3),16,MUTE,anchor="mt")
    labels=[("面部","AU25 · 2.10",PUR,.42),("肢体","2.4 肩宽/秒",ICE,.48),("语音","−19.4 dBFS",AMB,.67)]
    for j,(name,metric,col,f) in enumerate(labels):
        yy=round(gy+j*h/3); hh=h//3
        d.line((gx,yy+hh//2,gx+ww,yy+hh//2),fill="#e2e1de")
        text(d,x,yy+3,name,21,col,True)
        text(d,x+49,yy+8,metric,14,DIM)
        if hh>=39: gbar(im,x,yy+30,left-20,4,f,col)
        curve(d,gx,yy+2,ww,max(15,hh-7),j,col,fill=True)
    marker=gx+round(ww*.66)
    for n in range(gy-8,gy+h,10):
        d.line((marker,n,marker,n+5),fill="#464653",width=1)
    d.polygon(((marker-4,gy-12),(marker+4,gy-12),(marker,gy-6)),fill=INK)

def meters(im,x,y,w,portrait):
    d=ImageDraw.Draw(im)
    band(d,x,y,w,"","表情与面部动作","数值均为模拟",PUR,compact=not portrait)
    gap=36 if portrait else 28; col=(w-gap)//2
    d.line((x+col+gap//2,y+55,x+col+gap//2,y+(329 if portrait else 310)),fill=LINE)
    for q,entries in enumerate((EX,AU)):
        xx=x+q*(col+gap)
        text(d,xx,y+56,"动态表情" if q==0 else "AU 动作强度",24,INK,True)
        text(d,xx+col,y+60,"7 类分布" if q==0 else "强度 0–5",16,DIM,anchor="rt")
        step=33 if portrait else 30; start=y+100
        lab=158 if portrait and q else 72 if portrait else 139 if q else 66
        right=57 if portrait else 49
        for j,(name,val) in enumerate(entries):
            yy=start+j*step
            text(d,xx,yy,name,22 if portrait else 20,LABEL)
            ww=col-lab-right
            gbar(im,xx+lab,yy+8,ww,8,val/(100 if q==0 else 5),PUR if q==0 else "#d1a1ff")
            text(d,xx+col,yy,f"{val}%" if q==0 else f"{val:.2f}",22 if portrait else 20,PUR,True,anchor="rt")

def corner(d,x,y,w,h,c):
    for dx,dy,sx,sy in [(0,0,1,1),(w,0,-1,1),(0,h,1,-1),(w,h,-1,-1)]:
        a,b=x+dx,y+dy
        d.line((a+sx*15,b,a,b,a,b+sy*15),fill=c,width=2)

def example_marks(im,x,y,w,h,j,c):
    layer=Image.new("RGBA",im.size)
    q=ImageDraw.Draw(layer)
    points=[
        [(.24,.51),(.40,.39),(.55,.43),(.69,.5),(.54,.59),(.39,.59),(.24,.51)],
        [(.19,.55),(.38,.44),(.49,.46),(.62,.44),(.81,.52),(.61,.62),(.42,.62),(.19,.55)],
        [(.25,.75),(.36,.56),(.57,.54),(.74,.39)]][j]
    rgbc=rgb(c)
    coords=[(x+round(a*w),y+round(b*h)) for a,b in points]
    q.line(coords,fill=(248,247,244,230),width=5)
    q.line(coords,fill=(*rgbc,255),width=2)
    for j,(a,b) in enumerate(coords):
        q.ellipse((a-4,b-4,a+4,b+4),fill=(248,247,244,255))
        q.ellipse((a-2,b-2,a+2,b+2),fill=(*rgbc,245))
    im.paste(layer,(0,0),layer)

def evidence(im,src,x,y,w,portrait):
    d=ImageDraw.Draw(im)
    band(d,x,y,w,"","眼 · 嘴 · 手","实拍裁切 · 模拟轨迹",ICE,compact=not portrait)
    gap=20 if portrait else 14; cw=(w-2*gap)//3
    bh=110 if portrait else 100
    for j,(label,metric,col,roi) in enumerate(zip(["眼部","嘴部","手部"],["开合","唇形","轨迹"],COLORS,ROIS)):
        xx=x+j*(cw+gap); yy=y+81
        text(d,xx,y+49,label,21,col,True)
        text(d,xx+cw,y+53,metric,15,DIM,anchor='rt')
        a,b,s,t=roi
        patch=src.crop((round(a*src.width),round(b*src.height),round(s*src.width),round(t*src.height)))
        patch=ImageOps.fit(patch,(cw,bh),method=Image.Resampling.LANCZOS)
        patch=Image.blend(patch,Image.new("RGB",patch.size,"#24242b"),.04)
        im.paste(patch,(xx,yy))
        d=ImageDraw.Draw(im); corner(d,xx,yy,cw-1,bh-1,col)
        example_marks(im,xx,yy,cw,bh,j,col)
        d=ImageDraw.Draw(im)
        d.line((xx,yy+bh+28,xx+cw,yy+bh+28),fill=LINE,width=1)
        curve(d,xx+1,yy+bh+13,cw-2,28,j,col,start=.18,end=.75,dense=82)

def narrative(im,x,y,w,portrait):
    d=ImageDraw.Draw(im)
    text(d,x,y,"语境分析   00:57–01:03.30",20,PUR,True)
    flag(d,x+w-202,y,"静态稿 · 模拟数据")
    if portrait:
        text(d,x,y+46,"没有直接往来，",51,INK,True)
        text(d,x,y+105,"仍从朋友处得知消息。",51,INK,True)
        text(d,x,y+179,"双手再次展开时，她正从讲关系转到交代消息来源。",28,LABEL)
    else:
        text(d,x,y+41,"没有直接往来，仍从朋友处得知消息。",44,INK,True)
        text(d,x,y+108,"双手再次展开时，她正从讲关系转到交代消息来源。",27,LABEL)

def paint_portrait(src):
    im=Image.new("RGB",(1080,1920),BG)
    im.paste(ImageOps.fit(src,(1080,608),method=Image.Resampling.LANCZOS),(0,0))
    narrative(im,48,635,870,True)
    meters(im,48,873,870,True)
    evidence(im,src,48,1216,870,True)
    waveform(im,48,1480,870,276,True)
    # Right 162 px are protected below footage; lower 168px kept available to platform.
    return im

def paint_landscape(src):
    im=Image.new("RGB",(1920,1080),BG)
    im.paste(ImageOps.fit(src,(1160,652),method=Image.Resampling.LANCZOS),(0,0))
    d=ImageDraw.Draw(im); d.line((1180,26,1180,841),fill=LINE,width=1)
    narrative(im,38,686,1084,False)
    meters(im,1214,41,668,False)
    evidence(im,src,1214,416,668,False)
    d=ImageDraw.Draw(im)
    d.line((1214,676,1882,676),fill=LINE,width=1)
    text(d,1214,696,"回看位置",22,INK,True)
    text(d,1214,740,"00:59.20     语句收尾",25,PUR,True)
    text(d,1214,780,"01:01.10     转向说明消息来源",25,ICE,True)
    waveform(im,37,853,1845,207,False)
    return im

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame",type=Path,required=True,help="approved 16:9 frame used as photo placement")
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    src=Image.open(a.frame).convert('RGB')
    paint_portrait(src).save(a.out/"暖白科学纪录片-抖音竖版-静态稿.png",compress_level=5)
    paint_landscape(src).save(a.out/"暖白科学纪录片-B站横版-静态稿.png",compress_level=5)
if __name__=="__main__":main()
