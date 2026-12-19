"""Compare two immutable V3 run folders on their shared original-frame window."""
import argparse
import json
from collections import Counter
from pathlib import Path


def read(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def event_summary(root):
    p=Path(root)/'stage2/atomic_events.jsonl'
    events=read(p)
    return events,Counter(e['metric'] for e in events),Counter(e['role'] for e in events)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('before',type=Path);ap.add_argument('after',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    left=read(a.before/'stage1/features.jsonl');right=read(a.after/'stage1/features.jsonl')
    li={x['frame']:x for x in left};ri={x['frame']:x for x in right}
    shared=sorted(li.keys()&ri.keys())
    if not shared:raise SystemExit('no shared frames')
    if any(li[i]['pts']!=ri[i]['pts'] or li[i]['person_id']!=ri[i]['person_id'] for i in shared):
        raise SystemExit('PTS/person mismatch on shared frames')
    old,new=[event_summary(x) for x in (a.before,a.after)]
    old_ids={e['id'] for e in old[0]};new_ids={e['id'] for e in new[0]}
    oldhands={x['frame']:x for x in read(a.before/'body/hands.jsonl')}
    newhands={x['frame']:x for x in read(a.after/'body/hands.jsonl')}
    added=[]
    for i in shared:
        for side,h in newhands.get(i,{}).get('hands',{}).items():
            oldh=oldhands.get(i,{}).get('hands',{}).get(side,{})
            if h.get('speed') is not None and oldh.get('speed') is None:
                added.append(dict(frame=i,pts=ri[i]['pts'],side=side,speed=h['speed'],interval=h.get('speed_interval')))
    report=dict(before=str(a.before),after=str(a.after),shared_frames=len(shared),
      before_valid=sum(bool(li[i]['valid']) for i in shared),after_valid=sum(bool(ri[i]['valid']) for i in shared),
      before_speed_frames=sum(li[i]['hand_speed'] is not None for i in shared),
      after_speed_frames=sum(ri[i]['hand_speed'] is not None for i in shared),
      added_speed_observations=added,
      before_atoms=len(old[0]),after_atoms=len(new[0]),added_event_ids=sorted(new_ids-old_ids),removed_event_ids=sorted(old_ids-new_ids),
      before_metric_counts=dict(old[1]),after_metric_counts=dict(new[1]),
      before_roles=dict(old[2]),after_roles=dict(new[2]),
      note='Automated pipeline comparison only. No human labels, precision or recall inferred.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('added_speed_observations','note')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
