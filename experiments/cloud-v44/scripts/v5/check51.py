"""Counterfactuals use in-memory arrays only. Never replace production event files."""
from copy import deepcopy
from itertools import product
from collections import Counter
import json
import numpy as np
from .portrait import config,prepare,measure,out_dir
from .cut51 import compile_edit

def verify():
    c=config();d,b=prepare(c)
    def replay(result):
        return next(x for x in compile_edit(c,d,result)["blocks"] if x["id"]=="replay")
    def target(result):
        return next((x for x in result["smiles"] if x["start"]<=1313<=x["end"]),{})
    result=measure(d,b,c)
    orig=target(result)
    comparison=next(x for x in compile_edit(c,d,result)["blocks"] if x["kind"]=="compare")
    ids=comparison["right_frames"]
    assert len(ids)==comparison["out_end"]-comparison["out_start"]
    assert ids[len(ids)//2]==comparison["right"] and d.qok[ids].all()
    assert len(set(d.shot[ids]))==1 and set(np.diff(ids))=={0,1}
    assert np.allclose(d.fer_display[ids].sum(axis=1),1,atol=.001)
    assert d.fer_names==["anger","disgust","fear","happiness","neutral","sadness","surprise"]
    assert orig["lag_frames"]==21 and orig["end"]==1315
    assert all(len(set(d.shot[x["start"]:x["end"]+1]))==1 for x in result["smiles"]+result["eyes"])
    later=next(x for x in result["smiles"] if x["start"]==1316)
    assert later["lag_frames"] is None and later["left_limited"]
    assert [v["label"] for v in orig["readings"]]==["苦笑感","尴尬","无奈"]
    isolated=deepcopy(c)
    isolated["analysis"]["known_dialogue"]=[u for u in isolated["analysis"]["known_dialogue"] if u["kind"]!="self_description"]
    assert len(target(measure(d,b,isolated))["readings"])==1
    report={"ablation":{}}
    for k in ["press","browDown","blink","smile","fer","context","missing","postcut"]:
        alt=deepcopy(d);cc=deepcopy(c)
        if k=="context": cc["analysis"]["known_questions"]=[]
        elif k=="missing":
            alt.valid[1311:1314]=False;alt.qok[1311:1314]=False
        elif k=="postcut": alt.a["press"][1316:1365]=0
        elif k=="fer":alt.fer_display[:]=0
        else:alt.a[k][1254:1316]=0
        rr=measure(alt,b,cc);x=target(rr);card=replay(rr)
        if k in ("postcut","fer"):
            assert x==orig and card==replay(result)
        else:
            assert not x.get("reading") and not any(word in str(card) for word in ("苦笑","尴尬","无奈")),(k,x,card["beats"])
        if k=="press":
            assert x["label"]!=orig["label"] and "先降后升" not in card["copy"]["headline"]
        if k=="missing":
            assert not any(y["start"]<=1311<=y["end"] for y in rr["smiles"])
        report["ablation"][k]=[x.get("label"),x.get("reading")]
    trials=[]
    for window,threshold,pressure in product([5,7,9,11],[.06,.08,.10,.12],[.8,1.,1.2,1.5]):
        cc=deepcopy(c)
        cc["thresholds"]["smoothing"]["window"]=window
        cc["thresholds"]["smile"]["onset"]=threshold
        cc["portrait"]["press_z"]=pressure
        x=target(measure(d,b,cc))
        trials.append([window,threshold,pressure,x.get("lag_frames"),x.get("reading")])
    report.update(sensitivity=trials,n=len(trials),lag_frames=dict(Counter(x[3] for x in trials)),
        readings=dict(Counter(x[4] or "未区分" for x in trials)))
    print({k:v for k,v in report.items() if k!="sensitivity"})
    (out_dir(c)/"sensitivity.json").write_text(json.dumps(report,ensure_ascii=False,indent=1),encoding="utf8")
if __name__=="__main__":verify()
