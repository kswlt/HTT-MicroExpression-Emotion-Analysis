import sys,json,shutil,re
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import rankdata
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
labels=dict(blink='合眼',ear='眼裂比',browUp='抬眉',browGap='眉间距比',browDown='压眉',smile='嘴角上提',asym='上提左右差',squint='眼周收紧',jaw='下颌张开',press='压唇',flow='局部光流',yaw='偏航',pitch='俯仰',roll='侧倾',width='唇宽比',lipGap='唇隙比',speed='点位速度')
def measure(d,review):
    m=read(d/'meta.json');a=np.genfromtxt(d/'metrics.csv',names=True,delimiter=',')
    r=read(review) if review else {}
    fps=m['fps'];n=m['n'];m.update({k:v for k,v in r.items() if k!='events'})
    valid=a['valid']==1
    m.update(valid=int(valid.sum()),eligible=sum(e-s for s,e,*_ in m['shots']),labels=labels)
    scores=np.zeros(n)
    for k in ['angular','speed','jaw','blink']:
        v=a[k];z=np.isfinite(v);ranks=np.ones(n);ranks[z]=rankdata(v[z])/z.sum()
        scores+=ranks
    w=max(3,round(.4*fps));scores[~valid]=np.inf
    sliding=np.lib.stride_tricks.sliding_window_view(scores,w).mean(1)
    windows=[i for s,e,*_ in m['shots'] for i in range(s,e-w+1) if np.isfinite(sliding[i])]
    good=[]
    for i in sorted(windows,key=lambda i:sliding[i]):
        if all(abs(i-j)>=w for j in good):good.append(i)
        if len(good)>=max(1,round(valid.sum()*.12/w)):break
    if not good:raise ValueError('No valid baseline window')
    ix=np.concatenate([np.arange(i,i+w) for i in good])
    def val(v):return round(float(v),6) if np.isfinite(v) else None
    base={k:val(np.nanmedian(a[k][ix])) for k in a.dtype.names[4:]}
    m.update(baseline=base,stable=[[i,i+w] for i in sorted(good)])
    cand=[]
    for s,e,*_ in m['shots']:
        for k in ['blink','flow','browUp','smile']:
            v=a[k];cutoff=max(np.nanpercentile(v,{'blink':88,'flow':99,'browUp':98,'smile':97}[k]),base[k])
            peaks=find_peaks(v[s:e],height=cutoff,prominence=np.nanstd(v),distance=round(fps*.22))[0]+s
            for f in peaks:
                f=int(f);lo=max(s,f-round(.45*fps));hi=min(e,f+round(.45*fps)+1)
                if k=='blink' and a['ear'][f]>.74*np.nanpercentile(a['ear'][lo:hi],80):continue
                threshold=(v[f]+np.nanmedian(v[lo:hi]))/2
                l=h=f
                while l>lo and v[l-1]>threshold:l-=1
                while h+1<hi and v[h+1]>threshold:h+=1
                cand.append(dict(k=k,f=f,start=l,end=h,value=val(v[f]),time=val(a['time'][f]),duration=val((h-l+1)/fps)))
    m['candidates']=sorted(cand,key=lambda x:x['f']);ev=[]
    for j,(title,area,frames,key,ctx,obs,level,limit) in enumerate(r.get('events',[])):
        b,s,p,e,t=frames
        assert b<s<=p<=e<t and valid[frames].all() and a['shot'][b]==a['shot'][t]
        assert a[key][p]>=np.nanmax(a[key][s:e+1])-1e-6,(title,s+np.nanargmax(a[key][s:e+1]))
        name=r['ids'][j] if 'ids' in r else 'E%02d'%(j+1)
        assert re.fullmatch('[A-Za-z0-9_-]+',name) and all(q['id']!=name for q in ev)
        obj=dict(id=name,title=title,area=area,frames=frames,key=key,context=ctx,observation=obs,quality=level,limit=limit,
            start=val(a['time'][s]),peak=val(a['time'][p]),end=val(a['time'][e]),duration=val((e-s+1)/fps),missing=int((~valid[s:e+1]).sum()),
            delta=val(a[key][p]-a[key][b]),stages=[{k:val(a[k][i]) for k in labels} for i in frames],
            clip=[max(m['shots'][int(a['shot'][p])][0],b-round(.25*fps)),min(m['shots'][int(a['shot'][p])][1],t+round(.25*fps)+1)])
        ev.append(obj)
    m['events']=ev
    save(d/'events.json',ev);save(d/'candidates.json',m['candidates']);save(d/'analysis.json',m)
    print('stable',good,'candidate count',len(cand),flush=True)
    print(' '.join(str(c['f'])+c['k'][:2] for c in m['candidates']),flush=True)
    if ev:
        if Path(review).resolve()!=(d/'review.json').resolve():shutil.copyfile(review,d/'review.json')
        from report import report
        report(d,m,a)
    return m
if __name__=='__main__':measure(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else None)

