"""13:05 to EOF. Keep original timestamps in tables and contact strips."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
from benchmark import rows, digest, SHA, _load_compact_data


def frame(cap, i):
    cap.set(cv.CAP_PROP_POS_FRAMES, i)
    ok, x = cap.read()
    assert ok and round(cap.get(cv.CAP_PROP_POS_FRAMES)) == i+1
    return x


def main(root, movie, transcript, out):
    s = root/'stage1'
    source = Path(json.loads((s/'target_focus_manifest.json').read_text())['source_path'])
    assert digest(source)==SHA
    out.mkdir(parents=True,exist_ok=False)
    raw, ui = cv.VideoCapture(str(source)), cv.VideoCapture(str(movie))
    f,b,a = [list(rows(s/(k+'.jsonl'))) for k in ('target_focus','target_body','audio_features')]
    first = 19625
    assert all(c.get(cv.CAP_PROP_FPS)==25 and c.get(cv.CAP_PROP_FRAME_COUNT)==len(f)==21967 for c in (raw,ui))
    e = [r for r in rows(root/'stage2/atomic_events.jsonl') if r['offset_sec']>=785]
    g = [r for r in rows(root/'stage2/event_clusters.jsonl') if r['time_range']['end_sec']>=785]
    words = list(rows(transcript))
    data = _load_compact_data(root,len(f),neutral_sad_gain=.75)
    base = _load_compact_data(root,len(f),neutral_sad_gain=0)
    select = {i:[] for i in range(first,len(f))}
    for r in rows(s/'frame_features.jsonl'):
        if r['frame_index'] in select:
            select[r['frame_index']].append(r)
    def context(t):
        return '|'.join(w['text'] for w in words if w['start']<=t<w['end'])
    def matches(i,r):
        return r['raw_face_valid'] and f[i]['bbox_x0']<=(r['bbox_x0']+r['bbox_x1'])/2<=f[i]['bbox_x1']
    with (out/'frames.csv').open('w') as file:
        wr = csv.writer(file)
        wr.writerow('frame pts quality x_matched_ids yaw blink smile jaw browDown flow body_sample hand_count_sample touch_sample ui_blink ui_neutral_before ui_neutral_after global_vad asr_unknown clusters'.split())
        for i,rr in select.items():
            x,y,t = f[i],b[i],i/25
            wr.writerow([i,t,x['valid_quality'],'|'.join(r['person_id'] for r in rr if matches(i,r)),x['yaw'],
                         *[round(x['actions'][k],4) for k in ('blink','smile','jaw','browDown')],x['flow_mean'],
                         y['observed'],*[y[k] if y['observed'] else None for k in ('hand_count','hand_touching_face')],
                         round(data['actions'][i,2],4),round(base['macro'][i,0],4),round(data['macro'][i,0],4),
                         a[i]['speech_mask_global'],context(t),'|'.join(c['cluster_id'] for c in g if c['time_range']['start_sec']<=t<=c['time_range']['end_sec'])])
    with (out/'events.csv').open('w') as file:
        wr=csv.writer(file)
        wr.writerow('cluster type pid start apex end x_center focus_x0 focus_x1 global_vad asr_unknown'.split())
        for r in e:
            i = r['apex_frame']
            rr = next((x for x in select[i] if x['person_id']==r['person_id'] and x['bbox_x0'] is not None),None)
            cid = next(c['cluster_id'] for c in g if r['event_id'] in c['atomic_event_ids'])
            wr.writerow([cid,r['event_type'],r['person_id'],r['onset_sec'],r['apex_sec'],r['offset_sec'],
                         round((rr['bbox_x0']+rr['bbox_x1'])/2,1) if rr else None,f[i]['bbox_x0'],f[i]['bbox_x1'],
                         a[i]['speech_mask_global'],context(i/25)])
    print(len(e),len(g),Counter(r['event_type'] for r in e),sum(any(matches(i,r) for r in rr) for i,rr in select.items()))
    for t in (785.0,787.76,792.16,795.16,796.6,802.48,805.36,807.76,810.4,813.72,818.36,830.88,832.92,849.36,850.44,868.44,878.0):
        i = round(t*25)
        im = frame(raw,i)
        screen = frame(ui,i)
        cv.imwrite(str(out/f'{t:.2f}_ui.jpg'),screen)
        face = frame(raw,max(first,i-4))
        tiles = []
        for j in range(max(first,i-4),max(first,i-4)+9):
            if tiles:
                ok,face = raw.read()
                assert ok
            x = int((f[j]['bbox_x0']+f[j]['bbox_x1'])/2)
            y = int((f[j]['bbox_y0']+f[j]['bbox_y1'])/2)
            tile = face[y-96:y+96,x-96:x+96].copy()
            cv.putText(tile,f'{j/25:.2f}',(4,187),0,.48,(0,255,255),1,cv.LINE_AA)
            tiles.append(tile)
        cv.imwrite(str(out/f'{t:.2f}.jpg'),np.vstack([np.hstack([cv.resize(im,(864,486)),cv.resize(screen,(864,486))]),np.hstack(tiles)]))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
