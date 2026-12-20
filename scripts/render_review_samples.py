import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
"""Export short H/V review cuts from an already computed V3 store."""
import argparse, subprocess
from pathlib import Path
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from behavior_engine.v3.render import (Screen, put, clock, caption, event_display,
                                       MUTED, VIOLET, WHITE, INK)

FREG='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FBOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def font(n,b=False): return ImageFont.truetype(FBOLD if b else FREG,n)
def label(im,s,xy,size,fill=INK,b=False): ImageDraw.Draw(im).text(xy,s,font=font(size,b),fill=fill)
def fit(s,size,width):
    f=font(size); ell='…'
    if f.getlength(s)<=width:return s
    while s and f.getlength(s+ell)>width:s=s[:-1]
    return s+ell

def sample_age(row,sample):
    if sample is None or not sample.get('valid'):
        return None
    age=row['pts']-sample['pts']
    return age if 0<=age<=.24 else None

def sample_status(row,sample):
    age=sample_age(row,sample)
    if age is None:return '不可用'
    when=clock(sample['pts'])
    if row['frame']==sample['frame'] and row['body_sample']:
        return '本帧实测 '+when
    return f'最近实测 {when} · {round(age*1000)}ms'

def body_values(pose,hand_speed):
    lean=pose.get('torso_lean_deg')
    span=pose.get('arm_span_ratio')
    left=pose.get('left_elbow')
    right=pose.get('right_elbow')
    elbows='左 '+('不可用' if left is None else f'{left:.0f}°')+' / 右 '+('不可用' if right is None else f'{right:.0f}°')
    return [
        ('躯干侧倾',None if lean is None else f'{lean:+.1f}°'),
        ('双腕间距',None if span is None else f'{span:.2f} 肩宽'),
        ('手部速度',None if hand_speed is None else f'{hand_speed:.2f} 肩宽/秒'),
        ('肘角（左/右）',elbows),
    ]

def render(src,root,dest,orient,lo,hi):
    screen=Screen(SimpleNamespace(root=Path(root),fps=25))
    cap=cv.VideoCapture(str(src));cap.set(cv.CAP_PROP_POS_FRAMES,lo)
    size='1920x1080' if orient=='landscape' else '1080x1920'
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',size,'-r','25','-i','-','-ss',str(lo/25),'-t',str((hi-lo)/25),'-i',str(src),'-map','0:v','-map','1:a:0','-c:v','libx264','-preset','veryfast','-crf','19','-c:a','aac','-b:a','192k','-movflags','+faststart',str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
      for i in range(lo,hi):
        ok,raw=cap.read()
        if not ok: raise IOError(i)
        # Original source video is full frame. The face/action panel comes from the
        # corresponding V3 observations. Avoid drawing the unused main-player UI.
        rgb=cv.cvtColor(raw,cv.COLOR_BGR2RGB)
        if orient=='landscape':
          page=Image.new('RGB',(1920,1080),'#F7F7F4')
          # Whole original frame remains visible. Evidence panel uses warm white and
          # muted modality colors, with no subtitles attributed to the target.
          page.paste(Image.fromarray(rgb).resize((1320,743)),(580,36))
          label(page,'黄婷婷｜面部动作与姿态',(42,42),35,'#24242B',True)
          label(page,'原片 '+clock(i/25),(42,91),27,'#6957A5',True)
          label(page,'Blendshape映射系数 · 非AU/情绪概率',(42,128),18,'#77747C')
          row=screen.rows[i]; sample=screen.samples[i]
          names=[('嘴角上扬',row['actions'].get('smile'),'#6957A5'),('眼睑闭合',row['actions'].get('blink'),'#6957A5'),('下颌张开',row['actions'].get('jaw'),'#6957A5'),('双唇压紧',row['actions'].get('press'),'#6957A5'),('眉部上移',row['actions'].get('browUp'),'#6957A5'),('眉部下移',row['actions'].get('browDown'),'#6957A5')]
          d=ImageDraw.Draw(page)
          for j,(name,val,color) in enumerate(names):
            y=172+j*62; label(page,name,(44,y),23,'#42414A');
            d.rounded_rectangle((205,y+5,447,y+18),6,fill='#E9E7E1')
            if val is not None:d.rounded_rectangle((205,y+5,205+int(242*max(0,min(1,val))),y+18),6,fill=color)
            label(page,'缺测' if val is None else f'{val:.2f}',(460,y),22,'#24242B',True)
          fresh=sample_age(row,sample) is not None
          pose=sample['pose'] if fresh else {}
          label(page,'身体与手部',(44,568),26,'#257E88',True)
          label(page,sample_status(row,sample),(245,574),17,'#77747C')
          body=body_values(pose,sample.get('hand_speed') if fresh else None)
          for j,(name,val) in enumerate(body):label(page,name+'   '+(val or '不可用'),(45,610+j*38),21,'#257E88')
          event=screen.shown.get(i)
          if event:
            kind,text=event_display(event)
            label(page,kind,(44,750),18,'#B56D54',True)
            label(page,fit(text,18,460),(150,750),18,'#42414A')
            label(page,'原片 '+clock(event['onset_sec'])+'–'+clock(event['offset_sec']),(44,778),16,'#77747C')
          else:
            label(page,'动作观察',(44,750),18,'#257E88',True)
            label(page,'当前无持续候选动作',(150,750),18,'#77747C')
          d.line((40,802,510,802),fill='#DAD8D1',width=2)
          label(page,'全局语音转录｜说话人未确认',(42,824),23,'#257E88',True)
          seg=screen.text[row['segment']] if row.get('segment') is not None else None
          if seg:
            text,uncertain=caption(seg,i/25)
            label(page,fit(text,21,462),(42,856),21,'#24242B')
            label(page,'自动识别 · 待人工核字'+(' · 含低置信词' if uncertain else ''),(42,888),18,'#8A6574')
          else:
            label(page,'当前时刻没有转录片段',(42,856),20,'#5D5B62')
          label(page,'说话人未知；不归属黄婷婷',(42,920),20,'#5D5B62')
          label(page,'可见动作记录；不推断心理动机',(42,958),20,'#42414A')
        else:
          page=Image.new('RGB',(1080,1920),'#F7F7F4')
          page.paste(Image.fromarray(rgb).resize((1080,608)),(0,0))
          row=screen.rows[i];sample=screen.samples[i];d=ImageDraw.Draw(page)
          label(page,'黄婷婷｜可见动作观察',(40,648),36,'#24242B',True)
          label(page,'原片 '+clock(i/25),(40,700),29,'#6957A5',True)
          label(page,'Blendshape映射系数 · 非AU/情绪概率',(42,748),22,'#77747C')
          for j,(name,key) in enumerate([('嘴角上扬','smile'),('眼睑闭合','blink'),('下颌张开','jaw'),('双唇压紧','press'),('眉部上移','browUp'),('眉部下移','browDown')]):
            y=785+j*78;val=row['actions'].get(key)
            label(page,name,(42,y),27,'#42414A');d.rounded_rectangle((310,y+7,822,y+23),8,fill='#E9E7E1')
            if val is not None:d.rounded_rectangle((310,y+7,310+int(512*max(0,min(1,val))),y+23),8,fill='#6957A5')
            label(page,'缺测' if val is None else f'{val:.2f}',(846,y),26,'#24242B',True)
          fresh=sample_age(row,sample) is not None
          pose=sample['pose'] if fresh else {}
          label(page,'身体与手部',(42,1285),30,'#257E88',True)
          label(page,sample_status(row,sample),(350,1290),21,'#77747C')
          body=body_values(pose,sample.get('hand_speed') if fresh else None)
          for j,(name,val) in enumerate(body):label(page,name+'    '+(val or '不可用'),(42,1345+j*46),25,'#257E88')
          event=screen.shown.get(i)
          if event:
            kind,text=event_display(event)
            label(page,kind,(42,1510),23,'#B56D54',True)
            label(page,fit(text,23,970),(42,1544),23,'#42414A')
            label(page,'原片 '+clock(event['onset_sec'])+'–'+clock(event['offset_sec']),(42,1576),18,'#77747C')
          else:
            label(page,'动作观察｜当前无持续候选动作',(42,1550),23,'#257E88',True)
          label(page,'全局转录｜说话人未确认',(42,1610),26,'#257E88',True)
          seg=screen.text[row['segment']] if row.get('segment') is not None else None
          if seg:
            text,uncertain=caption(seg,i/25)
            label(page,fit(text,25,990),(42,1650),25,'#24242B')
            label(page,'自动识别 · 待人工核字'+(' · 含低置信词' if uncertain else ''),(42,1692),21,'#8A6574')
          else:
            label(page,'当前时刻没有转录片段',(42,1650),22,'#5D5B62')
          label(page,'说话人未知；不归属黄婷婷',(42,1730),22,'#5D5B62')
          label(page,'动作仅作画面观察，不推断心理动机',(42,1780),22,'#42414A')
        arr=np.asarray(page)
        p.stdin.write(arr.tobytes())
    cap.release()
    if p.wait(): raise RuntimeError('ffmpeg encoding failed')

def main():
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('root');p.add_argument('out');p.add_argument('--orientation',choices=['landscape','portrait'],required=True);p.add_argument('--start',type=float,default=790);p.add_argument('--end',type=float,default=808);a=p.parse_args();Path(a.out).parent.mkdir(parents=True,exist_ok=True);render(a.source,a.root,a.out,a.orientation,round(a.start*25),round(a.end*25))
if __name__=='__main__':main()
