import sys,json,subprocess,hashlib
from pathlib import Path
import numpy as np,cv2 as cv
def probe(p):
    v=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_type,duration,nb_frames','-of','json',str(p)]))['streams']
    return {s['codec_type']:s for s in v}
def verify(d):
    m=json.loads((d/'analysis.json').read_text(encoding='utf8'))
    n=m['n'];fps=m['fps']
    a=np.genfromtxt(d/'metrics.csv',delimiter=',',names=True)
    assert len(a)==n and np.array_equal(a['frame'],np.arange(n))
    shape=np.fromfile(d/'xyz.bin','<f4').reshape(n,478,3)
    assert np.array_equal(np.isfinite(shape).all(axis=(1,2)),a['valid']==1)
    names=list(a.dtype.names);assert names.index('noseSneerRight')-names.index('_neutral')+1==52
    assert np.isfinite(np.fromfile(d/'rotation.bin','<f4').reshape(n,3,3)).all(axis=(1,2)).sum()==m['valid']
    with (d/'source.mp4').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==m['sha256']
    src=probe(d/'source.mp4');ann=probe(d/'annotated.mp4')
    assert int(ann['video']['nb_frames'])==n
    if 'audio' in src:assert 'audio' in ann
    expected={}
    for e in m['events']:
        name=e['id'];s,h=e['clip'];size=h-s
        for suf,factor in [('',1),('_slow',4)]:
            path=d/f'clips/{name}{suf}.mp4';meta=probe(path)
            assert abs(float(meta['video']['duration'])-size*factor/fps)<=1.1/fps,(path,meta)
            if factor==4:assert int(meta['video']['nb_frames'])==size
            if factor==1 and 'audio' in src:assert 'audio' in meta
        for i in e['frames']:
            expected[i]=d/f'keyframes/{name}_{i}.png'
            assert (d/f'keyframes/{name}_{i}_face.jpg').exists()
    cap=cv.VideoCapture(str(d/'source.mp4'))
    for i in range(n):
        ok,img=cap.read();assert ok
        if i in expected:assert np.array_equal(img,cv.imread(str(expected[i]))),i
    cap.release()
    for f in ['report.md','index.html','events.json','style.css','app.js','mesh.json']:assert (d/f).stat().st_size
    print(f"Verified {n} rows, {m['valid']} detections, {len(expected)} pixel-identical frames, {len(m['events'])*2} clips.")
if __name__=='__main__':verify(Path(sys.argv[1]))
