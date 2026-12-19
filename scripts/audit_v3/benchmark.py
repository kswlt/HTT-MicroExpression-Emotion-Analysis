"""Read-only audit of this 25 fps interview. No human labels or accuracy claims."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from render_v2_ui import _load_compact_data

SHA = '82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e'


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def stats(values):
    return np.round(np.percentile(values, [0, 50, 95, 100]), 4).tolist() if len(values) else []


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--clips', action='store_true')
    p.add_argument('--source', type=Path)
    p.add_argument('--asr', type=Path)
    args = p.parse_args()
    s, t = args.root/'stage1', args.root/'stage2'
    out = args.out
    meta = json.loads((s/'target_focus_manifest.json').read_text())
    src = args.source or Path(meta['source_path'])
    if digest(src) != SHA or meta['source_sha256'] != SHA or meta['fps'] != 25:
        raise ValueError('Wrong video or frame rate')
    out.mkdir(parents=True, exist_ok=False)
    f, b, audio = [list(rows(s/(k+'.jsonl'))) for k in ('target_focus','target_body','audio_features')]
    n = len(f)
    assert n == len(b) == len(audio) == 21967
    for data in (f,b,audio):
        assert all(r.get('frame_index', i)==i and abs(r['pts_sec']-i/25)<1e-5 for i,r in enumerate(data))
    e, g, packs = [list(rows(t/(k+'.jsonl'))) for k in ('atomic_events','event_clusters','evidence_packs')]
    atoms = {r['event_id']:r for r in e}
    assert len(atoms)==len(e) and Counter(k for c in g for k in c['atomic_event_ids'])==Counter(atoms.keys())
    ui = _load_compact_data(args.root,n,neutral_sad_gain=.75)
    base = _load_compact_data(args.root,n,neutral_sad_gain=0)
    shift = ui['macro'][:,0]-base['macro'][:,0]
    valid = np.array([bool(r['valid_quality'] and r['detected'] and not r['interpolated']) for r in f])
    flow = np.array([r['flow_mean'] or 0 for r in f])
    def change(key):
        x = np.array([r[key] for r in f],float)
        return abs(np.diff(x,prepend=x[0]))
    obs = [r for r in b if r['observed']]
    main_faces, hits, pids = set(), set(), defaultdict(set)
    counts = Counter()
    brow_gap = []
    landmark_steps = []
    last = {}
    lm = np.load(s/'face_landmarks.npz')
    keys = set(lm.files)
    lookup = {(r['person_id'],r['apex_frame']):None for r in e}
    for r in rows(s/'frame_features.jsonl'):
        i, pid = r['frame_index'], r['person_id']
        if (pid,i) in lookup:
            lookup[pid,i] = r
        if not r['raw_face_valid']:
            continue
        main_faces.add(i)
        x = (r['bbox_x0']+r['bbox_x1'])/2
        pids[pid].add(int(x//(1280/3)))
        if f[i]['bbox_x0'] is not None and f[i]['bbox_x0']<=x<=f[i]['bbox_x1']:
            hits.add(i)
            counts[pid]+=1
            if valid[i]:
                brow = (r['raw_bs_browDownLeft']+r['raw_bs_browDownRight'])/2
                brow_gap.append(abs(brow-f[i]['actions']['browDown']))
            key = f'{pid}__{i}'
            if key in keys:
                points = lm[key][:,:2]
                if pid in last and last[pid][0]==i-1:
                    prev = last[pid][1]
                    delta = points-prev
                    landmark_steps.append(np.median(np.linalg.norm(delta-np.median(delta,axis=0),axis=1)))
                last[pid]=(i,points)
    vis = [r for r in e if r['person_id'] not in ('unknown','interaction')]
    def side(r):
        a = lookup[r['person_id'], r['apex_frame']]
        if not a or not a['raw_face_valid']:
            return 'unknown'
        i = r['apex_frame']
        return 'inside' if f[i]['bbox_x0'] is not None and f[i]['bbox_x0'] <= (a['bbox_x0']+a['bbox_x1'])/2 <= f[i]['bbox_x1'] else 'outside'
    durations = [round(r['offset_sec']-r['onset_sec'],5) for r in e]
    spans = [r['time_range'] for r in g]
    mods = [r['metadata']['modalities'] for r in g]
    near = [r for j,r in enumerate(e) if any(q['event_type']==r['event_type'] and q['person_id']==r['person_id'] and abs(r['apex_sec']-q['apex_sec'])<=.5 for q in e[:j])]
    refs = [a for pack in packs for a in pack['l0_micro'] if 'keyframe_' in a['ref_id']]
    who = Counter((r['event_type'],side(r)) for r in vis)
    m = dict(brow_gap=stats(brow_gap),matched_rows=len(brow_gap),lm_pairs=len(landmark_steps),
             landmark_residual=stats(landmark_steps),by_side={str(k):v for k,v in who.items()},
             mismatch=sum(c['mismatch_flag'] for c in g),
             visual_truncated=sum(r['truncated_by_occlusion'] for r in vis),
             focus_main_match=sum(i>=19625 for i in hits),
             focus_valid=int(valid[19625:].sum()),focus_n=n-19625,
             focus_shift=int((shift[19625:]>1e-6).sum()),
             focus_top_changed=int((ui['macro'][19625:].argmax(1)!=base['macro'][19625:].argmax(1)).sum()),
             source_sha256=SHA,frames=n,detected=sum(r['detected'] for r in f),
             valid=int(valid.sum()),held=sum(r['interpolated'] for r in f),
             invalid_ui_numeric=int(np.isfinite(ui['actions'][~valid,0]).sum()),
             invalid_flow=sum(not valid[i] and r['flow_mean'] is not None for i,r in enumerate(f)),
             main_valid_frames=len(main_faces),main_x_match=len(hits),main_x_ids=len(counts),
             main_ids=len(pids),cross_thirds=sum(len(v)>1 for v in pids.values()),
             macro_updates=sum(bool(r['macro_top1']) for r in f),
             macro_shift_frames=int((shift>1e-6).sum()),shift_stats=stats(shift),
             macro_top_changed=int((ui['macro'].argmax(1)!=base['macro'].argmax(1)).sum()),
             body_samples=len(obs),pose_nonnull=sum(r['torso_lean_deg'] is not None for r in obs),
             hand_hits=sum(bool(r['hand_count']) for r in obs),hand_speed=sum(r['hand_motion_speed_max'] is not None for r in b),
             flow_corr={k:round(float(np.corrcoef(flow[1:], change(k)[1:])[0,1]),3) for k in ('yaw','bbox_x0','blur_laplacian')},
             atoms=len(e),clusters=len(g),detectors=Counter(r['detector_id'] for r in e),
             events=Counter(r['event_type'] for r in e),duration=stats(durations),zero=durations.count(0),
             cluster_duration=stats([r['end_sec']-r['start_sec'] for r in spans]),
             near=Counter(r['event_type'] for r in near),single=sum(len(x)==1 for x in mods),
             speech_only=mods.count(['speech']),multi_head=sum('head_motion' in x and len(x)>1 for x in mods),
             flow_head=sum('head_motion' in x and 'optical_flow' in x for x in mods),
             flow_clusters=sum('optical_flow' in x for x in mods),
             apex_position=Counter(side(r) for r in vis),global_speech=Counter(str(r['speaking_during_event']) for r in vis),
             person_known=sum((lookup[r['person_id'],r['apex_frame']] or {}).get('raw_person_speech_mask') is not None for r in vis),
             occlusion=Counter(str((lookup[r['person_id'],r['apex_frame']] or {}).get('raw_face_occluded')) for r in vis),
             multi_atom=sum(len(c['atomic_event_ids'])>1 for c in g),
             refs=len(refs),bad_refs=sum(not (args.root/a['uri']).is_file() or digest(args.root/a['uri'])!=a['checksum'] for a in refs),
             routes=Counter(r['final_review_status'] for r in rows(args.root/'stage3/routing_decisions.jsonl')))
    (out/'metrics.json').write_text(json.dumps(m,indent=2,ensure_ascii=False))
    transcript = list(rows(args.asr)) if args.asr else []
    with (out/'samples.csv').open('w') as stream, (HERE/'windows.tsv').open() as windows:
        w = csv.writer(stream)
        w.writerow('id start end anchor observation expectation status invalid_frames peak_blink peak_smile peak_jaw peak_press peak_flow ui_blink_anchor ui_neutral_anchor touch_samples clusters atomic_types asr_unknown'.split())
        for j, r in enumerate(csv.DictReader(windows,delimiter='\t'),1):
            i = round(float(r['anchor'])*25)
            lo = max(i-35,0)
            start,end = lo/25,(lo+75)/25
            if args.clips:
                subprocess.run(['ffmpeg','-loglevel','error','-ss',str(start),'-i',str(src),'-t','3','-c:v','libx264','-preset','veryfast','-crf','15','-c:a','aac',str(out/f'{j:02}.mp4')],check=True)
            cs = [c['cluster_id'] for c,d in zip(g,spans) if d['start_sec']<end and d['end_sec']>=start]
            types = Counter(a['event_type'] for a in e if a['onset_sec']<end and a['offset_sec']>=start)
            peaks = []
            for k in ('blink','smile','jaw','press'):
                values = [a['actions'][k] for a in f[lo:lo+75] if a['actions'].get(k) is not None]
                peaks.append(round(max(values),3) if values else None)
            w.writerow([j,start,end,*r.values(),'pending',sum(~valid[lo:lo+75]),*peaks,round(max(flow[lo:lo+75]),3),
                        round(ui['actions'][i,2],3),round(ui['macro'][i,0],3),
                        sum(a['hand_touching_face'] or 0 for a in b[lo:lo+75] if a['observed']),
                        '|'.join(cs),dict(types),'|'.join(x['text'] for x in transcript if x['start']<end and x['end']>start)])


if __name__ == '__main__':
    main()
