"""Report assembly. Keep source-specific editorial decisions separate from candidates."""
import json,wave
from pathlib import Path
import numpy as np
from ..v3.store import write,read,lines,sha,digest
from .editorial import CUTS,verify_review
from .acquire import PEOPLE
from .graph import stats

REVIEWS=[
 (730,750,"问答之间有信息增量","问题从作品安排转到能否透露细节，回答先限定未公布，再给出现代戏等局部信息。",
  "李艺彤转头和问句重叠。","混音中不能根据转头认定提问者。","这可以是提问、听人提问或看向另一人。"),
 (782.4,785.8,"两人都有嘴角上提，先后差只有一个采样步长","话题是想自己做一档喜欢的综艺。两人的面部动作有一段重叠，适合描述为共同出现的笑容。",
  "两路 AU12 和嘴角系数分别高于个人中位数，两个时序模型都支持笑容。","两人的脸没有同时明确转向对方。","共同听见一句话、面向镜头的表达与互相回应都能产生这样的时序。"),
 (800,807.68,"第一次抬腕前，中间和右侧已有互动","李艺彤先把手移到持牌人手边，随后低头。黄婷婷转头、抬左手到耳旁，手带过头发，再放下。",
  "李艺彤在 13:26.40 仍低头，13:27.20 抬头朝前，黄婷婷此时向右转。","头发与肩部的投影接近，无法核实触碰。李艺彤没有清晰地转向左侧。","手边动作告一段落、面对镜头或对话转换，都能解释抬头。"),
 (808.4,814.32,"第二次整理后，右侧再次靠近","黄婷婷第二次抬起同一只手，李艺彤双手逐渐放低。持牌人随后向中间俯身，李艺彤又转向她。",
  "两个抬腕段各有独立手点，且都靠近耳侧。右侧俯身可由宽画面和纹理左移共同复查。","后续互动仍然存在，手放低无法证明收到提醒。","两次相似的顺发动作支持普通整理。多人围绕道具和话题互动也是解释。"),
 (811.6,824.66,"区分游戏与节目设想，比认定回避更有依据","自动转录先提到恋爱游戏，随后区分其他类型的综艺，并给出豪华游轮的例子。",
  "黄婷婷在话题转换处短暂露出笑容，李艺彤从右侧转回。","没有可靠的说话人归属，无法把前后两句当作同一人的改口。","可能是在澄清节目的类别，也可能是顺着玩笑把话题拉回原设想。"),
 (845.9,876.94,"自我评价与后续计划相容","自评演技不足与愿意从配角或客串练起，可以同时成立。提到撒谎脸红是举例，不能据此判断当下言论真假。",
  "黄婷婷嘴角在 14:08.40 至 14:12.20 上提，和混音中自我贬低的措辞重叠。","语气归属不明，笑容缺少可区分苦笑、尴尬或普通笑的独立标注。","可能是自我调侃、听到别人说话时微笑，或口型动作与笑容叠加。")]

def sound_evidence(out,g,tracks):
    with wave.open(str(out/"global_audio/audio/mono.wav")) as w:
        assert w.getframerate()==16000 and w.getnchannels()==1
        pcm=np.frombuffer(w.readframes(w.getnframes()),"<i2").astype(float)/32768
    results=[]
    for t in g["asr"]:
        a,b=t["start"],t["end"]
        z=pcm[round(a*16000):round(b*16000)]
        f0=[]
        for j in range(0,len(z)-800,640):
            y=z[j:j+800]
            if np.mean(y*y)<1e-6:continue
            y=(y-y.mean())*np.hanning(len(y))
            corr=np.correlate(y,y,"full")[799:]
            peak=40+int(corr[40:201].argmax())
            if corr[0]>0 and corr[peak]>.55*corr[0]:f0.append(16000/peak)
        candidates={}
        for pid in PEOPLE:
            arr=[x for x in tracks[pid] if a<=x["pts"]<b]
            candidates[pid]=dict(lip_energy_r=stats([x.get("lip_energy_corr") for x in arr]),
                av_frames=sum(x["av_candidate"] for x in arr),matched_voice=None,person_pitch_hz=None)
        results.append(dict(asr_id=t["id"],start=a,end=b,mix_pitch_candidate_hz=stats(f0),
            rms_db=round(10*np.log10(np.mean(z*z)),2) if len(z) and z.any() else None,
            tracks=candidates,speaker="unknown",overlap_or_interruption="unknown"))
    return results

def deliver(s,out,external,validation):
    out=Path(out)
    g=verify_review(s)
    models=read(s.root/"reason/drafts.json")
    tracks={p:list(lines(s.root/"joined"/(p+".jsonl"))) for p in g["roles"]}
    reviews=[]
    for i,(a,b,title,obs,support,counter,alternative) in enumerate(REVIEWS):
        reviews.append(dict(source="Codex frame review and uncorrected ASR",start=a,end=b,title=title,
            observation=obs,support=support,counterevidence=counter,alternatives=alternative,
            node_ids=[x["id"] for x in g["nodes"] if x["end"]>=a and x["start"]<=b],
            asr_ids=[x["id"] for x in g["asr"] if a<x["end"] and b>x["start"]],
            draft_task=i,approved_as_ground_truth=False))
    g.update(editorial=reviews,samples=validation,external=external,frame_tracks=tracks,
        audio_evidence=sound_evidence(out,g,tracks),unverified_model_drafts=models,
        streams={p:"pair/joined/"+p+".jsonl" for p in tracks},source_clock="25 fps, frame=round(original_seconds*25)",
        lineage={p:read(out/p/"deep/manifest.json") for p in PEOPLE},
        interpretation_limits=["unknown speaker","fixed seats only","no verified gaze target","no direct response or intent confirmed"])
    # Missing hand landmarks and changes in posture are kept separate on both tracks.
    for pid in PEOPLE:
        ps=list(lines(out/pid/"posture/body.jsonl"))
        for p in ps:
            for x in p["hands"].values():
                x.pop("landmarks",None)
        g["windows"]["1"]["tracks"][pid]["pose_hand_records"]=[r for r in ps if r["window"]==1]
        g["windows"]["0"]["tracks"][pid]["pose_hand_records"]=[r for r in ps if r["window"]==0]
    write(out/"interaction.json",g)
    w=g["windows"]["1"]
    def table(w):
        text=["| 人物 | 人脸 | 专业 AU | 双时序窗口 | 两模型首类分歧 | 虹膜 | 有效光流 | 姿态 | 独立手点 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for pid,x in w["tracks"].items():
            a=x["coverage"]
            text.append(f'| {g["roles"][pid]} | {a["face"]}/{a["frames"]} | {a["AU"]} | {a["dynamic"]}/{a["dynamic_total"]} | {a["disagree"]} | {a["iris"]} | {a["flow"]} | {a["pose"]}/{a["pose_n"]} | {a["hands"]} |')
        return "\n".join(text)
    def clock(t):return f"{int(t//60):02d}:{t%60:05.2f}"
    text=["# 卡黄双人互动复核 · 三人访谈", "原片 12:50.00–14:38.68，样片 13:15–13:45。左、中、右按本镜头座位绑定。原声保留，语境取自 faster-whisper 自动转录，未亲耳核听。姓名沿用用户提供的标注。",
          "**最有区分力的细节是顺序。** 李艺彤在黄婷婷第一次抬腕前就看向右侧，之后一度抬头朝前，第二次抬腕后又转向持牌人。现有证据不能确认头发接触、故意提醒或吃醋。",
          "## 动作、语境与其他读法"]
    for a in reviews[1:]:
        text.extend([f'### {clock(a["start"])}–{clock(a["end"])}　{a["title"]}',a["observation"]+a["support"],
                     "**复核边界**　"+a["counterevidence"]+a["alternatives"]])
    text+=["## 时间与人物的交叉检查",
           "两人的嘴角上提候选分别起于 13:02.40 和 13:02.80，区间重叠 2.20 秒。每窗 16 帧，步长 0.40 秒，起点差等于一步，无法据此确定响应方向。候选需要两个模型共同支持，并且 AU12 和嘴角系数高于各自中位数。",
           "黄婷婷左腕超过肩线的采样区间为 13:24.80–13:26.00、13:28.40–13:29.00，离耳最近的观测分别为 13:25.40、13:28.80。每段都有 4 个独立手点帧。5 Hz 姿态不能确定首个动作帧。李艺彤头部中心的纵坐标从 13:26.40 的约 295 像素升至 13:27.20 的约 221 像素。后一个时点距首次抬腕最近耳样本 1.8 秒，仅为两次取样的间隔。",
           "持牌人低头时面部缺测。相对 13:29.32，13:30.56 的头部纹理约左移 213 像素。李艺彤在 13:30.40 至 13:31.60 的头部偏航估计由约 15° 增至约 56°，后者是侧脸粗估。13:33.40 两人头都朝画面右侧。",
           f'主段共有 {w["both_right"]} 帧同时朝画面右侧的方向候选。达到持续门槛的相向候选有 {sum(n["kind"]=="facing_candidate" and n["window"]==1 for n in g["nodes"])} 段。方向由偏航与虹膜偏移估计，遮挡、侧脸和眨眼会影响可见性，不能据此排除短暂对视。',
           "## 覆盖与质量",table(w),
           "人脸、AU、虹膜与光流按原片帧数统计，腕点与姿态按 5 Hz 统计。独立手点列为至少检出一只手的采样帧。两人的 AU12 个人中位数分别约 0.076、0.114，均为模型尺度。不以跨人绝对差比较笑容强度。关闭缺测补值。中间人物原姿态主路有效 478 帧，独立区域复测补充 59 帧，其中 22 帧缺少同步头部核验。手点需警惕中右人物双手交叠时的归属。",
           "## 语音与模型复核",
           "主段共 39 段 ASR 和 13 段 Silero 语音区间。13:30.192–13:31.984 是全局语音检测间隙，下一条 ASR 从 13:31.60 开始，两者相差 0.384 秒。不能据此认定某个人停顿或打断。JSON 为每段保留混音响度、基频候选与两条口型相关记录。没有可证实的分人声轨，个人声音、打断和直接回应均为未知。",
           "Qwen3 4B 读取结构化证据，Qwen3-VL 8B 同时看三联原帧。两者各复核 6 组，8B 能复述转向先后，但将留出段的转头当作发言线索，把话题澄清解释成回避，又把笑容解释为苦笑。这些推断证据不足，保留在未验收草稿。报告与样片短句是 Codex 原片复核。没有把模型输出当人工真值。",
           "## 留出检查", "同节目 12:10–12:30 与主段独立计算基线。"+reviews[0]["observation"]+reviews[0]["counterevidence"],table(g["windows"]["0"]),
           "另用 [Intel 双人头姿样本](https://github.com/intel-iot-devkit/sample-videos/blob/master/head-pose-face-detection-female-and-male.mp4) 的 18–26 秒和 72–80 秒做跨视频检查，按匿名座位分轨。12 Hz 的 16 帧窗口更长，只检查可用性。"+
           " ".join(f'{p} 人脸 {v["face"]}/192，AU {v["AU"]}，双模型有效窗 {v["valid_slots"]}/34，独立手点 {v["hands"]} 帧。' for p,v in external.items())+
           "不能据此验证自然对话、跨镜身份或手部精度。",
           "## 成片验收","横版和竖版各 750 帧，H.264/AAC，全帧解码通过。音轨按 16 kHz 解码，1、10、20、27 秒处对齐复测见 validation.json。模型原始值和图谱均保存在本次独立目录。所有指标为观测覆盖或一致性，准确率、误报率和漏报率未验证。"]
    (out/"REPORT.md").write_text("\n\n".join(text)+"\n")
    print("interaction",sha(out/"interaction.json"))
