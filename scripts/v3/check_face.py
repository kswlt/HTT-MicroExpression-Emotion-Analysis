"""Verify correspondence with frozen left-seat observations (not identity ground truth)."""
from collections import Counter
from pathlib import Path
import json
import sys

base, run = map(Path,sys.argv[1:])
old = list(map(json.loads,(base/"stage1/target_focus.jsonl").open()))
rows = list(map(json.loads,(run/"face/observations.jsonl").open()))
print(Counter(r["state"] for r in rows))
errors = []
for r in rows:
    a = old[r["frame"]]
    assert r["pts"] == a["pts_sec"]
    if r["quality_ok"]:
        if not a["bbox_x0"] <= (r["box"][0]+r["box"][2])/2 <= a["bbox_x1"]:
            errors.append(r["frame"])
        assert r["person_id"]=="target_focus"
    if r["pts"] in (796.6,849.36):
        print(r["pts"],r["box"],r["actions"]["browDown"])
print("horizontal mismatches",len(errors))
assert not errors
