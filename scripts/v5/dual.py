"""Two live panels. Independent action intensities and a normalized FER vector."""
from functools import lru_cache
import numpy as np
import cv2 as cv
from PIL import Image, ImageDraw

ACTIONS=[("嘴角上提","smile"),("双唇压紧","press"),("眼睛闭合","blink"),("眼周收紧","squint"),("压眉","browDown"),("下颌张开","jaw"),("嘴角左右差","asym")]
FER=[("中性",4),("喜悦",3),("惊讶",6),("悲伤",5),("愤怒",0),("恐惧",2),("厌恶",1)]
PINK="#DA396A"; PLUM="#7353CB"; INK="#241F39"; MUTED="#655E78"

def bgr(h):return tuple(bytes.fromhex(h[1:]))[::-1]
def array(p):return cv.cvtColor(np.asarray(p),cv.COLOR_RGB2BGR)

class Dual:
    def __init__(self,renderer):
        self.r=renderer
        self.text=renderer.text
        self.base=self.surface()

    def surface(self):
        p=Image.new("RGB",(456,1032),self.r.colors["paper"])
        d=ImageDraw.Draw(p)
        for top,bottom,title,tag,color,soft,rows in [
            (200,606,"微表情动作","动作系数",PLUM,"#F0ECFB",ACTIONS),
            (618,1031,"情绪分布","HSE · B2" if self.r.cfg.get("portrait",{}).get("model")=="enet_b2_7" else "模型分类",PINK,"#FCECF2",FER)]:
            d.rounded_rectangle((0,top,455,bottom),22,fill="white")
            d.rounded_rectangle((22,top+21,28,top+49),3,fill=color)
            self.text(d,42,top+34,title,31,INK,790)
            d.rounded_rectangle((295,top+14,435,top+55),20,fill=soft)
            self.text(d,365,top+34,tag,21,color,660,pos="mm")
            for j,(label,key) in enumerate(rows):
                y=top+90+j*42
                self.text(d,23,y,label,26,INK,570,width=129)
                start,end=(163,348) if rows is ACTIONS else (98,310)
                d.rounded_rectangle((start,y-7,end,y+7),7,fill="#F0EDF5")
        d.line((22,568,434,568),fill="#EFEAF5",width=2)
        self.text(d,23,585,"抬眉",23,PLUM,660)
        d.line((107,596,352,596),fill="#E7DFF4",width=2)
        d.line((22,990,434,990),fill="#EFEAF5",width=2)
        self.text(d,228,1010,"画面分类分数，不代表真实情绪",22,MUTED,530,pos="mm")
        return array(p)

    @lru_cache(maxsize=48)
    def banner(self,k,status):
        b=self.r.beat_list[k]
        x,y=np.meshgrid(np.linspace(0,1,456),np.linspace(0,1,188))
        l,r=[("#373061","#7762BC"),("#6B285A","#D04C79"),("#482450","#A54475"),("#23455F","#448889")][b["theme"]%4]
        a,z=[np.array(list(bytes.fromhex(h[1:]))) for h in (l,r)]
        p=Image.fromarray((a+(z-a)*(.80*x+.20*y)[:,:,None]).astype("uint8"))
        d=ImageDraw.Draw(p,"RGBA")
        for j in range(10):
            d.ellipse((275+j*8,-175+j*6,593+j*6,108+j*6),outline=(255,255,255,29),width=2)
        d.ellipse((24,24,35,35),fill="#FFCAE1")
        self.text(d,47,29,"情绪观感" if status!="暂停测量" else "对话语境",22,"#FFEDF5",630)
        self.text(d,431,29,status,21,"#FFEDF5",560,pos="rm")
        self.text(d,21,90,b["word"],69,"#FFFFFF",810,"serif",width=412)
        self.text(d,24,156,b["tell"],28,"#FFFFFF",550,width=405)
        mask=Image.new("L",p.size,0)
        ImageDraw.Draw(mask).rounded_rectangle((0,0,455,187),22,fill=255)
        p.paste(self.r.colors["paper"],(0,0,*p.size),Image.eval(mask,lambda t:255-t))
        return array(p)

    @lru_cache(maxsize=1600)
    def number(self,value,color,size):
        p=Image.new("RGB",(126,38),"white")
        self.text(ImageDraw.Draw(p),122,18,value,size,color,610,"m","rm")
        return array(p)

    @lru_cache(maxsize=1)
    def caution(self):
        p=Image.new("RGB",(432,36),"white")
        self.text(ImageDraw.Draw(p),216,18,"闭眼可能影响“悲伤”分类",22,MUTED,540,pos="mm")
        return array(p)

    def draw(self,base,k,block,i):
        r=self.r
        ok=r.data.qok[i]
        status={"compare":"右图慢放" if block.get("speed") else "右图定格","slow":"慢放逐帧","freeze":"定格"}.get(block["kind"],"原速逐帧")
        dst=base[24:1056,24:480]
        dst[:]=self.base
        dst[:188]=self.banner(k,status if ok else "暂停测量")
        for action,rows,top,start,end,color in [(True,ACTIONS,200,163,348,PLUM),(False,FER,618,98,310,PINK)]:
            valid=ok and (action or np.isfinite(r.scores[i]).all())
            for j,(_,key) in enumerate(rows):
                y=top+90+j*42
                u=abs(float(r.a[key][i])) if action else r.scores[i,key]
                value="—";fill=MUTED
                if valid and np.isfinite(u):
                    u=float(np.clip(u,0,1))
                    value=f"{u:.2f}" if action else f"{u*100:.1f}%"
                    fill=color if u>=.45 else INK
                    w=round((end-start)*u)
                    if w>=14:
                        cv.line(dst,(start+7,y),(start+w-7,y),bgr(color),14,cv.LINE_AA)
                    elif w>0:
                        cv.rectangle(dst,(start,y-6),(start+w-1,y+6),bgr(color),-1)
                width=84 if action else 121
                dst[y-19:y+19,438-width:438]=self.number(value,fill,29)[:,-width:]
        if ok and r.a["blink"][i]>=.45 and r.a["ear"][i]<.2 and r.scores[i,5]>.35:
            dst[992:1028,12:444]=self.caution()
        v=f"{r.a['browUp'][i]:.2f}" if ok else "—"
        dst[569:607,359:438]=self.number(v,PLUM,24)[:,-79:]
        if ok:
            a=i
            while a>0 and i-a<60 and r.data.qok[a-1] and r.data.shot[a-1]==r.data.shot[i]:a-=1
            ids=np.arange(a,i+1)
            pts=np.column_stack((350-(i-ids)*4,596-r.a["browUp"][ids]*24)).round().astype("int32")
            cv.polylines(dst,[pts],False,bgr(PLUM),3,cv.LINE_AA)
            cv.circle(dst,pts[-1],4,bgr(PLUM),-1,cv.LINE_AA)
