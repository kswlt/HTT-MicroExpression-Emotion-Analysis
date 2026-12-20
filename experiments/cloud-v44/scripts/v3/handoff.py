"""Build a portable, local snapshot. No remote calls or uploads."""
from pathlib import Path
import csv, io, sys, json, hashlib, zipfile, bisect
import numpy as np
from story import beats, readings
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'second_cut'))
from edit import frames,N
from bili import A, valid
assert Path('scripts/v3/story.py').is_file()
dest=Path('handoff')
dest.mkdir(exist_ok=True)
names=['愤怒','厌恶','恐惧','喜悦','中性','悲伤','惊讶']
s=np.load('tmp/scores.npy')
ok=np.isfinite(s).all(1)
assert np.allclose(s[ok].sum(1),1) and np.count_nonzero(ok)==1527
lowq=valid & ((A['facePx']<60)|(np.abs(A['yaw'])>40))
starts={(j,i):n for n,(i,j,rep,q) in enumerate(frames) if q==0}
short=sorted((starts[j,i],word,tell) for j,items in beats.items() for i,c,word,tell in items)
long=[(starts[j,i],headline,a,b) for j,i,headline,a,b in readings]
assert long==sorted(long)
with open('publish/V3/成片对时表.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f)
 w.writerow(['成片帧','成片秒','原片帧','原片秒','原速或回放','观感依据','低置信','观感词_编辑解读','短句','标题','解读上','解读下']+[x+'_模型分数%' for x in names])
 for n,(i,j,r,q) in enumerate(frames):
  cue=short[bisect.bisect_right([a[0] for a in short],n)-1][1:]
  comment=long[bisect.bisect_right([a[0] for a in long],n)-1][1:]
  w.writerow([n,round(n/30,4),i,round(i/30,4),'原速' if not j else str(1/r)+'倍回放','画面及语境' if ok[i] else '仅语境','是' if lowq[i] else '',*cue,*comment,*([round(x*100,5) for x in s[i]] if ok[i] else ['']*7)])
print(N,len(short),len(long))
files=[Path(a) for a in ['README.md','AGENTS.md','requirements.lock','requirements.txt','setup.ps1','start.ps1','models/face_landmarker.task','models/fer_v3.onnx','tmp/scores.npy','tmp/voice.wav','tmp/v2score.wav','卡黄CP全纪录-李艺彤x黄婷婷.pdf']]
for folder in ('scripts','viewer','input','output','publish'):
 files.extend(sorted(p for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and not p.is_symlink()))
for p in files:assert p.resolve().is_relative_to(Path.cwd()) and p.is_file(),p
archive=dest/'卡黄分析_Dot项目包.zip'
pre=(dest/'先读我.md').read_bytes()
sums={'先读我.md':hashlib.sha256(pre).hexdigest()}
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 z.writestr('先读我.md',pre)
 for p in files:
  key=p.as_posix()
  sums[key]=hashlib.sha256(p.read_bytes()).hexdigest()
  z.write(p,key,compress_type=zipfile.ZIP_STORED if p.suffix in ('.jpg','.png','.mp4') else zipfile.ZIP_DEFLATED)
 z.writestr('SHA256.json',json.dumps(sums,ensure_ascii=False,indent=2))
with zipfile.ZipFile(archive) as z:
 assert all(hashlib.sha256(z.read(k)).hexdigest()==h for k,h in sums.items())
 assert len(z.namelist())==len(sums)+1
 print('verified',len(z.namelist()),archive.stat().st_size)

