"""Codex frame review of the named fixed shot. Never read by perception or event detection."""
from ..v3.store import read,lines
SOURCE="82fc46e274fef2cf590fbe34210bbe1571601ca872212d6d7bac43c8c572da8e"
START,END=795,825
# Paraphrases for reviewed ASR text only. Silence and uncovered frames remain uncaptioned.
PARAPHRASES=[
    ("住豪宅","体验富人生活的节目"),("对 然后","接着聊节目设想"),
    ("我一直想去","想参加这样的节目"),("我早就希望","让普通女孩体验豪华生活"),
    ("如果你想体验","设想一段恋爱体验"),("玩我们的游戏","提到一款恋爱游戏"),
    ("对,就是","想尝试其他类型的综艺"),("例如豪华","举例说到豪华游轮"),("好,OK","回应这个设想")]

def caption(g,t):
    for a in g["asr"]:
        if a["start"]<=t<a["end"]:
            return next((s for prefix,s in PARAPHRASES if a["text"].startswith(prefix)),None)
    return None
# Each observation describes its interval, not every frame in it.
CUTS=[
 (795,"黄婷婷在笑，李艺彤转过身","李艺彤先朝向持牌人，随后转回正面。","露齿，嘴角上提","从侧身转回正面","体验富人生活的综艺",1),
 (800,"先看李艺彤的手","她转向持牌人，两人的手在画面里交叠。","双手停在身前","双手移向右侧","让嘉宾体验豪华生活",2),
 (804.4,"第一次，手从耳边带过头发","黄婷婷抬手时，李艺彤已经低头看向手边。","左腕高过肩线","低头，手仍在身前","话题转向恋爱体验",2),
 (806.8,"黄向右看，李抬头","两人没有清晰的对视证据。","头转向右侧","抬头朝前","恋爱体验的设想",2),
 (808.4,"第二次，她又抬起同一只手","黄婷婷再次整理耳侧头发，李艺彤双手放低。","再次抬起左腕","双手向下收回","恋爱体验的设想",3),
 (810.04,"右侧的人又靠近了","持牌人向中间俯身，李艺彤随后转向她。","手落到肩前","向持牌人转头","提到一款恋爱游戏",3),
 (812.44,"两人都朝右侧转头","黄婷婷和李艺彤朝向同一侧，视线落点不明。","向右转，嘴唇开合","头仍朝右侧","游戏与综艺的区别",4),
 (814.44,"笑容又出现了","黄婷婷嘴角短暂上提，李艺彤转回正面。","嘴角上提后回落","从右侧转回正面","想尝试其他类型的综艺",4),
 (818,"话题回到节目设想","对话区分了游戏和综艺，随后又举了例子。","头部朝前","头部朝前","想自己设计综艺",4),
 (822,"两次整理头发之后","李艺彤又转向过持牌人，互动并未就此结束。","回看  13:25 与 13:28","回看  13:31","举例说到豪华游轮",4)]
def verify_review(s):
    g=read(s.root/"graph/interaction.json")
    drafts=read(s.root/"reason/drafts.json")
    if g["source"]["sha256"]!=SOURCE:raise ValueError("review is only for the selected source")
    for model in ("text4","joint8"):
        if {r["task"] for r in drafts if r["model"]==model and r["finish"]=="stop"}!=set(range(6)):
            raise ValueError("review incomplete")
    clip=[e for e in g["nodes"] if START<=e["peak"]<END]
    if not all(any(e["person"]==p and e["kind"]==k and abs(e["peak"]-t)<.25 for e in clip)
               for p,k,t in [("huang","wrist_left",805.4),("huang","wrist_left",808.8),("right","leftward_texture",810.56),
                           ("huang","corner_support",796.64),("li","look_R",811.36)]):
        raise ValueError("review no longer matches measured evidence")
    return g
