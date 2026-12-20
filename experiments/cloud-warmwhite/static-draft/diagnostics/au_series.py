"""Turn source-bound AU observations into exact display samples with explicit nulls."""
import argparse
import hashlib
import json
import math
from zipfile import ZipFile


def _keyed(rows, name):
    by_frame = {}
    for row in rows:
        n, pts = row["source_frame"], row["pts_sec"]
        if (type(n) is not int or n < 0 or type(pts) not in (float, int)
                or not math.isfinite(pts) or pts < 0 or n in by_frame):
            raise ValueError(f"{name}: invalid clock or duplicate source frame")
        by_frame[n] = row
    return by_frame


def make_series(expected, availability, measurements, actor, shot):
    """Expected frames are the decoded source-PTS table, not a synthetic time grid."""
    clock = _keyed((r for r in expected if r["shot_id"] == shot), "expected")
    if not clock:
        raise ValueError("requested shot has no expected source clock")
    ns = sorted(clock)
    if any(clock[a]["pts_sec"] >= clock[b]["pts_sec"] for a,b in zip(ns,ns[1:])):
        raise ValueError("expected PTS are not strictly increasing")

    def selected(rows):
        return (r for r in rows if (r.get("actor_id"),r.get("shot_id")) == (actor,shot))
    aud = _keyed(selected(availability), "availability")
    val = _keyed(selected(measurements), "measurements")
    for rows in (aud,val):
        if set(rows) - set(clock):
            raise ValueError("actor data outside same-shot expected frame table")
        if any(row["pts_sec"] != clock[n]["pts_sec"] for n,row in rows.items()):
            raise ValueError("observation and source PTS mismatch")
    if set(val) != {n for n,r in aud.items() if r["status"] == "measured"}:
        raise ValueError("measured rows disagree with availability; no inferred AU")

    out=[]
    prev_valid=None
    for n in ns:
        r=clock[n]
        status=(aud[n]["status"] if n in aud else
                "no_face_detected" if r.get("faces")==0 else "no_same_actor_observation")
        values=None
        joined=False
        if n in val:
            values=val[n]["intensity_0_to_5"]
            if (not isinstance(values,dict) or not values
                    or any(type(x) not in (int,float) or not 0 <= x <= 5
                           for x in values.values())):
                raise ValueError("invalid measured AU intensity")
            joined=prev_valid==n-1
            prev_valid=n
        else:
            # A line graph must terminate at holes instead of connecting to the next value.
            prev_valid=None
        out.append({"actor_id":actor,"shot_id":shot,"source_frame":n,"pts_sec":r["pts_sec"],
                    "status":status,"intensity_0_to_5":values,"join_previous":joined})
    return out


def from_bundle(path, actor, shot):
    with ZipFile(path) as z:
        file_sums={name.removeprefix("./"):digest for digest,name in
                    (line.split(maxsplit=1) for line in z.read("SHA256SUMS.txt").decode().splitlines())}
        def read(name, lines=False):
            payload=z.read(name)
            if file_sums.get(name)!=hashlib.sha256(payload).hexdigest():
                raise ValueError("archive hash mismatch: "+name)
            return [json.loads(l) for l in payload.splitlines() if l] if lines else json.loads(payload)
        src=read("qc/source.source.json")["derived_sha256"]
        stage=read("aus/scoped-stage1-manifest.json")["data_version"]["source_sha256"]
        m=read("aus/manifest.json")["face_au"]
        files=("aus/requested_frames.jsonl","aus/face_au_availability.jsonl","aus/face_au.jsonl")
        if not (m["source_sha256"]==src==stage and m["output_sha256"]==file_sums[files[2]]
                and m["availability"]["sha256"]==file_sums[files[1]]):
            raise ValueError("AU/availability/source not bound")
        return make_series(*(read(f,True) for f in files),actor,shot)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument("--actor",required=True)
    p.add_argument("--shot",required=True,type=int)
    args=p.parse_args()
    for row in from_bundle(args.bundle,args.actor,args.shot):
        print(json.dumps(row,allow_nan=False,ensure_ascii=False))
