"""Directly observable cues and optional adapters; no psychological labels."""
from collections import Counter
import cv2 as cv
from .store import PID, check_links, dump, lines, sha, write
from ..core.schemas import (AtomicEvent,EventCluster,TimeRange,EvidenceRef,EvidencePack,
    ReasonerInput, ReasonerOutput, ContextBundle,TranscriptSegment,Observation,CounterEvidence,Assessment)
from ..stage3.codex_bridge import CodexBridge

LABELS={"blink":"眼裂变窄","jaw":"下颌张开","smile":"嘴角上扬","press":"双唇压紧",
        "browDown":"眉部下移","browUp":"眉部上移","pitch":"头部俯仰","roll":"头部侧倾",
        "yaw":"头部转向","flow":"局部运动","left_proximity":"左手靠近本人脸部投影",
        "right_proximity":"右手靠近本人脸部投影","hand_speed":"手部移动","speech_pause":"全局语音间隔",
        "torso_lean_deg":"躯干侧倾","arm_span_ratio":"双腕间距变化"}


def context(e,segments):
    return [t for t in segments if t["window"]==e["window"] and t["end"]>e["onset_sec"]-3
            and t["start"]<e["offset_sec"]+3]


def reasons(e,r,near):
    issues=[]
    if not e["complete"]:
        issues.append("边界不完整，不能确认恢复时刻")
    if e["role"]=="confounded":
        issues.append("伴随头动、眼部变化或语音，局部证据不足")
    if e["modality"]=="hand":
        issues.append("二维接近或投影重叠不能证明物理接触" if "proximity" in e["metric"] else "检查可见手腕和跨帧关联")
    if e["modality"]=="audio":
        if any(t["start"]<e["offset_sec"] and t["end"]>e["onset_sec"] for t in near):
            issues.append("与自动转录区间重叠，须听审")
    elif r["voice"] and e["metric"] in {"jaw","smile","press"}:
        issues.append("同期有语音，可能含发音动作，说话人未确认")
    if e["interaction_cue"]:
        issues.append("附近人物朝向同时变化的线索，不能确认回应关系")
    if e["metric"]=="blink":
        issues.append("可能为自然眨眼、笑时眯眼或低头")
    if e["metric"]=="flow":
        issues.append("光流可能含头动残差与压缩扰动")
    return issues


def evidence(store,d,atoms,idx):
    images=d/"images"
    images.mkdir(exist_ok=True)
    wanted=set()
    slots={}
    for e in atoms:
        stages={k:e[k] for k in ("onset","apex","offset")}
        for k,boundary,sign in [("before","onset",-1),("after","offset",1)]:
            i=e[boundary]+sign*round(.4*store.fps)
            if i in idx and idx[i]["window"]==e["window"]:
                stages[k]=i
        slots[e["id"]]=stages
        wanted.update(stages.values())
    refs={}
    for _,i,img in store.frames():
        if i not in wanted:
            continue
        path=images/f"{i:06}.jpg"
        if not cv.imwrite(str(path),img,[cv.IMWRITE_JPEG_QUALITY,91]):
            raise IOError(path)
        refs[i]=dict(frame=i,pts=store.pts[i],box=idx[i]["box"],sha256=sha(path),
                     uri=str(path.relative_to(store.root)))
    return {key:{stage:refs[i] for stage,i in stages.items()} for key,stages in slots.items()}


def payload(e,pack,segments):
    tr=TimeRange(e["onset_sec"],e["offset_sec"])
    atom=AtomicEvent(e["id"],e["person_id"],e["window"],e["modality"],e["metric"],
        e["onset_sec"],e["detector"],e["onset"],e["apex_sec"],e["offset_sec"],e["apex"],e["offset"],
        e["complete"],e["multi_peak"],features=e,feature_refs=["stage1/features.jsonl"],schema_version="3.0")
    c=EventCluster(e["id"],[e["id"]],tr,[e["person_id"]],summary=LABELS[e["metric"]],schema_version="3.0")
    refs=[EvidenceRef(k,"image",a["uri"],TimeRange(a["pts"],a["pts"]),a["sha256"],a)
          for k,a in pack.items()]
    p=EvidencePack(e["id"],e["id"],l0_micro=refs,schema_version="3.0")
    bundle=ContextBundle(e["id"],tr,dialogue_windows=[
        TranscriptSegment(str(t["id"]),t["start"],t["end"],t["text"]) for t in segments])
    return ReasonerInput(c,[atom],p,bundle,data_version=dict(schema_version="3.0",features=e["version"])).validate()


def stage3(store,plugin=None):
    def run(d,version):
        rows=list(lines(store.root/"stage1/features.jsonl"))
        idx={r["frame"]:r for r in rows}
        atoms=list(lines(store.root/"stage2/atomic_events.jsonl"))
        check_links(rows,atoms)
        segments=list(lines(store.root/"audio/transcript.jsonl"))
        packs=evidence(store,d,atoms,idx)
        queue=CodexBridge(d/"review_queue",store.root)
        edges=[]
        results=[]
        tasks=0
        for n,e in enumerate(atoms):
            near=context(e,segments)
            r=idx[e["apex"]]
            issues=reasons(e,r,near)
            label=LABELS[e["metric"]]
            text=f"{label} · 峰值 {e['peak']:.3f}，基线 {e['baseline']:.3f}"
            if e["modality"]=="audio":
                text=f"全局语音间隔约 {e['offset_sec']-e['onset_sec']+1/store.fps:.2f} 秒"
            if "proximity" in e["metric"]:
                side="左手" if e["metric"].startswith("left_") else "右手"
                text=(f"{side}与本人脸框投影重叠，接触待核" if e["peak"]==2
                      else f"{side}靠近本人脸框投影")
            priority=(e["interaction_cue"] or "proximity" in e["metric"] or
                      (e["modality"]=="audio" and issues) or
                      (e["role"]=="candidate" and e["multi_peak"] and e["metric"]=="smile") or
                      (e["role"]=="confounded" and e["metric"]=="browDown"))
            for prev in reversed(atoms[:n]):
                if prev["window"]!=e["window"]:
                    break
                if prev["offset_sec"]+.8>=e["onset_sec"]:
                    edges.append(dict(source=prev["id"],target=e["id"],
                        relation="overlap" if prev["offset"]>=e["onset"] else "before",
                        same_lane=prev["person_id"]==e["person_id"]))
            links=[t["id"] for t in near if t["start"]<=e["offset_sec"] and t["end"]>e["onset_sec"]]
            results.append(dict(id=e["id"],version=e["version"],observation=text,role=e["role"],
                    same_time_transcript=links,context=[t["id"] for t in near],counter_evidence=issues,
                    status="pending" if priority else "rule_only",quality=e["quality"],
                    evidence=packs[e["id"]],interpretation="候选待核" if issues else "仅记录变化"))
            if priority:
                pl=payload(e,packs[e["id"]],near)
                rule=ReasonerOutput(e["id"],"v3.rules",observations=[Observation(text,["apex"],[e["apex_sec"]])],
                    assessments=[Assessment(label,"动作候选，待复核",evidence_refs=["apex"])],
                    counter_evidence=[CounterEvidence(msg,["apex"]) for msg in issues],metadata={"atom":e})
                queue.export_task(pl.cluster,pl.atomic_events,pl.evidence_pack,pl.context_bundle,
                                  rule,pl.data_version,issues or ["多峰动作"])
                tasks+=1
                if plugin is not None:
                    results[-1]["optional_review"]=plugin.reason(pl).validate().to_dict()
        dump(d/"assessments.jsonl",results)
        dump(d/"edges.jsonl",edges)
        write(d/"summary.json",dict(tasks=tasks,images=len(list((d/"images").glob("*.jpg"))),edges=len(edges),
                                     statuses=Counter(r["status"] for r in results)))
    return store.stage("stage3",["stage2","audio","stage1"],dict(plugin=getattr(plugin,"name",None)),
                       ["behavior_engine/v3/review.py","behavior_engine/stage3/codex_bridge/queue.py"],run)
