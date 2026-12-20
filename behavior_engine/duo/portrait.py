"""Render a reviewed portrait from the immutable duo export. No inference."""
from pathlib import Path
import sys, json, hashlib, subprocess, wave
import numpy as np
import cv2
from PIL import Image,ImageDraw
from .film import glyph,tc,INK,PAPER
from .editorial import SOURCE

V,T,O,G,R='#805D98','#147873','#AB5328','#606769','#DCDDD9'
C=dict(happy=('微笑','#DDA33E'),neutral=('中性','#7794AB'),surprise=('惊讶','#A58AC9'),
       sad=('悲伤','#5589CC'),angry=('愤怒','#DC796B'),fear=('恐惧','#669884'),disgust=('厌恶','#AD8575'))
# Editorial review of this source only, using graph, frames and mixed ASR.
NOTES=[
(770,'从台前到制作端','访谈先谈制作人的挑战。接下来值得听的是，','她想参与节目的哪一步？'),
(778.76,'把理想拆成两步','谈到开公司，话题先落在一个更近的目标。','留意接下来谁来设计节目、谁来参加。'),
(783,'两人的笑容有一段重叠','谈到自制综艺，两人嘴角先后上提，只差一个采样步长。','共同听到这个设想，也能解释相近的时间。'),
(787.54,'她想安排谁上节目？','从带团队到邀请团员，设想里已经有了两种角色。','一个负责组织，另一组人上镜。'),
(793.32,'话题从制作转向体验','豪车和豪宅把抽象的节目构想变成了具体场景。','对话也从“怎么做”转向“谁想参加”。'),
(800,'先看中间和右侧的手','聊到让女孩体验豪华生活，李艺彤转向持牌人。','两人的手靠近，单靠画面重叠无法确认接触。'),
(804.8,'抬手前，互动已经开始','李艺彤先朝右、再低头。黄婷婷这时才抬腕顺发。','先后顺序能看清，发梢有没有碰到肩膀看不清。'),
(807.2,'抬头时，她朝向前方','李艺彤抬头时，话题也转到恋爱体验。','画面没有显示她明确回看黄婷婷。'),
(809.6,'同一只手，第二次顺发','两次抬腕都靠近耳侧，动作也符合整理头发。','要判断互动有没有结束，还得看李艺彤接着朝哪边转。'),
(812,'手放下了，互动还在继续','持牌人再次靠近，李艺彤又转向右侧。','这削弱了“撩发让两人停止互动”的解释。'),
(815,'从游戏绕回综艺','刚才接的是恋爱游戏，现在又区分节目的类型。','转录无法确认两句出自同一人，不能据此认定改口。'),
(822.84,'游轮的例子接上了前文','豪华游轮呼应了先前的豪车和豪宅。','中途聊过游戏，体验式综艺这条主线仍然在。'),
(827,'两个目标并不冲突','前面谈自己组团队做节目，现在又谈创业。','前者是具体项目，后者是更远的职业设想。'),
(834.44,'提问把话题带到另一个领域','前面已经说清想做什么节目。接下来的问题，','开始追问综艺之外还有什么打算。'),
(841,'从节目设计谈到演技','问题问的是新动向。留意回答先给项目名称，','还是先谈自己目前能做什么。'),
(846,'先评价能力，再谈计划','问的是演戏的新动向，回答却从演技不足说起。','自我评价还不能说明是否愿意尝试。'),
(849,'笑容与自我评价同时出现','黄婷婷嘴角上提时，谈话里正用脸红举例。','混音难辨是谁在说，笑容也可能是听者的反应。'),
(854.34,'接下来，听她怎样选角色','前面的例子在解释表演的难处。','判断回答是否前后一致，要看她打算怎样起步。'),
(860.2,'配角和客串补全了回答','先说经验不足，再提出从小角色开始。','对当下能力的判断和愿意尝试可以同时成立。'),
(866.7,'从经历谈到练习','谈到美术背景后，回答又回到磨练演技。','这给先选配角、客串的想法补上了理由。'),
(873.58,'有保留的是熟练度','综艺更得心应手，演戏仍愿意尝试。','从小角色练起，正好把这两个判断连了起来。')]
def rank(r):
    if not r or r['missing']:return {}
    scores={k:(r['dfer'][k]+r['s2d'][k])/2 for k in C}
    return dict(sorted(((k,v) for k,v in scores.items() if v>=.09),key=lambda z:-z[1])[:4])

def init(source,root):
    global g,rows,slots,events,audio
    g=json.loads((root/'interaction.json').read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==SOURCE==g['source']['sha256']
    rows={p:{r['frame']:r for r in tr if r['window']} for p,tr in g['frame_tracks'].items()}
    slots={p:{r['frame']+8:r for r in x['dynamic']} for p,x in g['windows']['1']['tracks'].items()}
    events=[n for n in g['nodes'] if n['window']]
    with wave.open(str(root/'global_audio/audio/mono.wav')) as f:
        assert f.getframerate()==16000 and f.getnchannels()==1
        a=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(float)
    audio=np.sqrt(np.mean(a[:len(a)//160*160].reshape(-1,160)**2,axis=1))
    audio=np.minimum(1,audio/np.percentile(audio,99.8))

def frame(i):
    t=i/25
    canvas=Image.new('RGB',(1080,1312),PAPER)
    d=ImageDraw.Draw(canvas)
    def txt(x,y,s,size,color=INK,style='bold',w=940,opacity=1):
        tile=glyph(s,size,color,style,w)
        mask=tile if opacity==1 else tile.getchannel('A').point(lambda a:a*opacity)
        canvas.paste(tile,(x-3,round(y)-3),mask)
    def line(x,y,end,color=R,n=2):d.line((x,y,end,y),color,n)
    def bar(x,y,w,h,v,col):
        d.rectangle((x,y,x+w,y+h),fill='#E5E6E2')
        if v is not None and round(v*w)>0:d.rectangle((x,y,x+round(v*w),y+h),fill=col)
    txt(42,24,tc(t),31,T)
    txt(250,29,'表情分类   /   DFER-CLIP 与 S2D 均分   ·   非心理概率',24,G)
    line(42,79,988)
    d.line((514,104,514,680),R,2)
    for p,x,col,name in [('huang',42,V,'黄婷婷'),('li',548,T,'李艺彤')]:
        r=rows[p][i]
        txt(x,104,name,42,INK,'serif')
        j=max((f for f in slots[p] if f<=i+5),default=0)
        # Nearest centre, constrained to this window's actual 16 frames.
        if j>i+5 or j<i-7:j=0
        cur=slots[p].get(j)
        new=rank(cur)
        old=rank(slots[p].get(j-10))
        nxt=rank(slots[p].get(j+10))
        phase=(i-j+5)
        u=min(1,(phase+1)/6)
        u=u*u*(3-2*u)
        if new:
            agree=max(cur['dfer'],key=cur['dfer'].get)==max(cur['s2d'],key=cur['s2d'].get)
            txt(x+204,120,'首项一致' if agree else '首项有分歧',23,col)
            for pos,(k,v) in enumerate(new.items()):
                prev=pos+(.28*np.sign(list(old).index(k)-pos) if k in old else .22)
                moving=prev!=pos and k in old
                opacity=1 if k in old else min(1,(phase+1)/4)
                if k not in nxt:opacity=min(opacity,max(.25,(10-phase)/4))
                if moving:opacity*=.55+.45*u
                y=179+47*(prev+(pos-prev)*u)
                label,c=C[k]
                if opacity>.02:
                    txt(x,y,label,28,INK,opacity=opacity)
                    width=old.get(k,v)*(1-u)+v*u
                    shade=tuple(round(b+(a-b)*opacity) for a,b in zip(bytes.fromhex(c[1:]),(247,247,244)))
                    if opacity>.02:bar(x+81,round(y)+6,258,17,width,shade)
                    txt(x+352,y,f'{v:.0%}',27,INK,opacity=opacity)
            if len(new)<4:
                a,b=[max(cur[m],key=cur[m].get) for m in ('dfer','s2d')]
                txt(x,327,f'DFER  {C[a][0]}   /   S2D  {C[b][0]}',22,G)
        else:
            txt(x,197,'该窗口缺测',28,G)
            txt(x,250,'连续有效帧不足',23,G)
        line(x,371,x+437)
        txt(x,389,'面部动作   /   AU 强度  0–5',23,V)
        for q,(key,label) in enumerate([('AU06','提颊'),('AU12','嘴角上提'),('AU25','唇分开')]):
            v=r['au'][key] if r['au'] else None
            y=434+38*q
            txt(x,y,label,24)
            bar(x+123,y+6,225,12,v/5 if v is not None else None,V)
            txt(x+362,y,'缺测' if v is None else f'{v:.2f}',23,G)
        yaw=r['head']['yaw'] if r['head'] else None
        head='缺测' if yaw is None else ('右' if yaw>0 else '左')+str(round(abs(yaw)))+'°'
        eye=r['iris']
        eyes='缺测' if eye is None else f'{eye:+.2f}'
        txt(x,563,f'头向 {head}    虹膜偏移 {eyes}',23,T,w=435)
        body=rows[p][i-i%5]['body']
        wrist=body and body['arms'].get('left')
        hand='腕点缺测' if not wrist else ('左腕高于肩' if wrist['above']>0 else '左腕低于肩')
        txt(x,607,hand,24,T)
        short=next((e for e in events if e['person']==p and e['kind'].startswith('short_') and e['peak']<=t<e['peak']+.65),None)
        if short:txt(x+185,607,{'short_smile':'嘴角','short_jaw':'下颌','short_blink':'眼睑'}[short['kind']]+'变化候选',22,V)
        line(x,664,x+437,R,1)
        for f in range(i-99,i+1):
            h=rows[p].get(f,{}).get('head')
            if h:
                y=664-round(np.clip(h['yaw'],-75,75)*.22)
                xx=x+round((f-i+99)*4.37)
                d.ellipse((xx,y-2,xx+4,y+2),fill=T)
    line(42,701,988)
    _,title,l1,l2=max(n for n in NOTES if n[0]<=t)
    txt(42,732,'互动复核',24,O)
    txt(186,721,title,40,INK,'serif',790)
    txt(42,791,l1,30,INK,'normal',935)
    txt(42,838,l2,30,INK,'normal',935)
    line(42,900,988)
    txt(42,927,'互动时间线',27)
    txt(306,931,'前后各 5 秒    /    自动转录分段 · 说话人未知',22,G)
    def px(sec):return round(590+(sec-t)*78)
    for q,(p,n,c) in enumerate([('huang','黄婷婷',V),('li','李艺彤',T)]):
        y=988+q*47
        txt(42,y,n,23,c)
        line(200,y+11,980)
        end=190
        for e in events:
            label={'wrist_left':'抬腕','look_R':'向右','look_L':'向左','corner_support':'嘴角上提','look_front':'朝前'}.get(e['kind'])
            if e['person']!=p or not label or e['end']-e['start']<.36:continue
            a,b=max(200,px(e['start'])),min(980,px(e['end']))
            if b<=a:continue
            line(a,y+25,b,c,5)
            if a>end and a+len(label)*21<988:
                txt(a,y,label,20,c)
                end=a+len(label)*21+4
    txt(42,1091,'原声',23,O)
    for k in range(-97,98):
        m=round(t*100+k*100/19.5)
        if 0<=m<len(audio):
            h=round(audio[m]*20)
            d.line((590+k*4,1103-h,590+k*4,1103+h),O,3)
    for a in g['asr']:
        lo,hi=max(200,px(a['start'])),min(980,px(a['end']))
        if hi>lo+3:line(lo,1135,hi-3,O if a['start']<=t<a['end'] else '#DEBDA7',6)
    d.line((590,968,590,1146),INK,2)
    d.polygon([(584,965),(596,965),(590,975)],INK)
    txt(42,1173,'对话摘意',23,O)
    a=next((a for a in g['asr'] if a['start']<=t<a['end']),None)
    if a:
        s={797.38:'让普通女孩体验豪华生活',806.42:'设想一位女孩与多人恋爱的情境',814.44:'想自己设计另一种类型的综艺',852.84:'这句转录不清'}.get(a['start'],a['text'])
    else:s='当前无转录'
    txt(200,1167,s,28,INK,'normal',775)
    txt(42,1242,"头向曲线为近 4 秒偏航   ·   虹膜偏移以画面右侧为正   ·   腕点 5 Hz",21,G)
    return canvas

if __name__=='__main__':
    src,root=map(Path,sys.argv[1:3])
    init(src,root)
    out=root/'portrait_full'
    out.mkdir(exist_ok=True)
    if '--check' in sys.argv:
        cap=cv2.VideoCapture(str(src))
        for t0 in (783.6,805.4,808.8,811.6,849.6,876):
            i=round(t0*25)
            cap.set(1,i)
            im=Image.new('RGB',(1080,1920))
            im.paste(Image.fromarray(cv2.cvtColor(cap.read()[1],cv2.COLOR_BGR2RGB)).resize((1080,608)))
            im.paste(frame(i),(0,608))
            im.resize((540,960)).save(out/f'{t0}.jpg',quality=94)
    else:
        dst=out/'KH_1250_portrait.mp4'
        if dst.exists():raise FileExistsError(dst)
        temp=out/'render.part.mp4'
        proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-ss','770','-i',str(src),
            '-f','rawvideo','-pix_fmt','rgb24','-s','1080x1312','-r','25','-i','pipe:0',
            '-filter_complex','[0:v]scale=1080:608,setsar=1[top];[1:v]format=yuv420p[panel];[top][panel]vstack=shortest=1[v]',
            '-map','[v]','-map','0:a:0','-t','108.68','-c:v','libx264','-threads','8','-preset','veryfast',
            '-crf','18','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-movflags','+faststart',str(temp)],stdin=subprocess.PIPE)
        for i in range(19250,21967):
            proc.stdin.write(frame(i).tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError('encoding failed')
        temp.rename(dst)
