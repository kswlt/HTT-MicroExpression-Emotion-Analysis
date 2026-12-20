"""Assemble fresh person-level Huang evidence and archived global audio without merging identities."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from behavior_engine.v4.fusion42 import build


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("features",type=Path)
    p.add_argument("fresh_au",type=Path)
    p.add_argument("prior_global_audio",type=Path)
    p.add_argument("pose",type=Path)
    p.add_argument("out",type=Path)
    ns=p.parse_args()
    source=digest(ns.video)
    stage=json.loads(ns.features.with_name("manifest.json").read_text())
    fresh=json.loads((ns.fresh_au/"manifest.json").read_text())
    old=json.loads((ns.prior_global_audio/"manifest.json").read_text())
    assert stage["data_version"]["source_sha256"]==source
    assert fresh["input_sha256"]==digest(ns.features), "Fresh V4 data was not based on these Stage 1 features"
    assert fresh["face_au"]["source_sha256"]==source
    assert fresh["face_au"]["output_sha256"]==digest(ns.fresh_au/"face_au.jsonl")
    assert old["source_sha256"]==source, "Archival audio inference was not based on this source"
    src=ns.video.with_suffix(".source.json")
    assert json.loads(src.read_text())["derived_sha256"]==source
    audit_name="face_au_availability.jsonl"
    assert fresh["face_au"]["availability"]["sha256"]==digest(ns.fresh_au/audit_name)
    handoff=ns.out.with_name(ns.out.name+"-input")
    handoff.mkdir(parents=True,exist_ok=False)
    for name in (audit_name,"face_au.jsonl","observations.jsonl","hand_tracks.jsonl"):
        copyfile(ns.fresh_au/name,handoff/name)
    for name in ("audio_turns.jsonl","global_speech.jsonl"):
        copyfile(ns.prior_global_audio/name,handoff/name)
    copyfile(src,handoff/"source.source.json")
    fresh["audio"]=old["audio"]
    fresh["audio_provenance"]={
        "notes":"Previous source-matched global ASR/VAD; audio is not associated with face or pose tracks",
        "analysis_manifest_sha256":digest(ns.prior_global_audio/"manifest.json"),
        "audio_turns_sha256":digest(handoff/"audio_turns.jsonl"),
        "global_speech_sha256":digest(handoff/"global_speech.jsonl")}
    (handoff/"manifest.json").write_text(json.dumps(fresh,indent=2,ensure_ascii=False))
    build(ns.video,handoff,ns.out,features=ns.features,pose_path=ns.pose)
    copyfile(handoff/audit_name,ns.out/audit_name)


if __name__=="__main__":
    main()
