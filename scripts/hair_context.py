"""Wide three-person review. Preserve original numeric samples independently of bar motion."""
from scripts import hair_dashboard as hd
from scripts import render_v2_ui as ui
from behavior_engine.v3.render import put, clock, PINK, MUTED, TEAL, VIOLET
import cv2 as cv

SCENES = [
 (19775,"两人转向彼此","李艺彤转向右侧，双手合住对方伸来的手。","两人之间垂着细线。手部接触可见，关系亲疏不能从中读出。"),
 (19900,"先转回正面","李艺彤先把头转回前方，手还在两人之间。","此时黄婷婷还没拨发。朝前看和松手并不总是同时发生。"),
 (19980,"手又靠拢","中右两人的手短暂错开，随后又靠在一起。","右侧人物一手拿牌，另一手和李艺彤的手之间能看到细线。"),
 (20028,"黄婷婷侧看","黄婷婷短暂看向右边，很快转回前方。","能看清方向，看不清她是在看谁，或是否留意到两人的手。"),
 (20077,"中间低头","李艺彤再次转向右侧，低头看两人手边的线。","黄婷婷此时大致朝前。自动转录有“就交给你了”，说话人未确认。"),
 (20106,"屈肘拨发","黄婷婷抬起左前臂，手从耳边向后拨发。","中右两人的手还在一起。黄婷婷随后低头，未见持续盯着对方。"),
 (20150,"发梢靠近肩线","发梢向李艺彤肩旁摆去，画面看不清是否碰到。","李艺彤仍低头，两人的手一起下移，没立即松开或缩肩。"),
 (20176,"抬头后才松手","李艺彤抬头，约 13:27.8 两手分开。","黄婷婷侧看中间。动作次序符合猜想，但不证明是提醒。"),
 (20210,"第二次顺发","黄婷婷再次抬手，这次把发束顺回自己肩前。","第一次向后拨，第二次向前理，两次都像在整理头发。"),
 (20245,"右侧再次靠近","右侧人物抬起前臂，俯身靠向李艺彤肩旁。","能看到手臂与肩线重叠，无法确定是否压在肩上。"),
 (20276,"李艺彤又看向她","李艺彤转头看向右侧，未见持续拉开距离。","两人又有互动。仅凭短暂松手，不能认定黄婷婷吃醋或有意提醒。")
]


def sample(screen, i):
    r = screen.rows.get(i)
    s = screen.samples.get(i)
    if r and r["valid"] and s and s["valid"] and s["body_sample"] and i-s["frame"]<5 and s["macro"]:
        return s


def band(out, screen, i):
    s = sample(screen,i)
    prev = sample(screen,s["frame"]-1) if s else None
    # Only soften the leading edge of a contiguous sample. Text is always the actual value.
    age = i-s["frame"] if s else 0
    alpha = min(1,(age+1)/3)
    put(out,"宏表情外观   /   黄婷婷",529,34,23,PINK,True)
    put(out,"HSE-B2   可见表情估计 · 未校准   |   数字为采样值，条长渐变",817,34,20,MUTED)
    put(out,clock(s["pts"])+" 采样 · 短时保持" if s else "低质 / 缺测",1878,34,21,TEAL if s else PINK,True,right=True)
    for j,(k,name) in enumerate(ui.MACRO_ROWS):
        x=530+195*j
        put(out,name,x,82,25,bold=True)
        put(out,f'{s["macro"][k]:.1%}' if s else "缺测",x+164,82,24,PINK if s else MUTED,True,right=True)
        cv.rectangle(out,(x,109),(x+164,120),ui._bgr(ui.TRACK_PINK),-1)
        if s:
            v=s["macro"][k]
            if prev and s["frame"]-prev["frame"]==5:
                v=alpha*v+(1-alpha)*prev["macro"][k]
            w=round(164*v)
            if w:
                cv.rectangle(out,(x,109),(x+w-1,120),ui._bgr(ui.PINK),-1)


def draw(screen, base, i, raw, plan):
    _,title,first,second=next(row for row in reversed(SCENES) if i>=row[0])
    # Reuse the original measurements, curves and crops. Only move their display regions.
    src=hd.draw(screen,base,i,raw,{"scenes":[(0,title)]})
    out=src.copy()
    out[:]=ui._bgr(ui.BG)
    out[12:1068,12:495]=255
    out[:202,:500]=src[:202,:500]
    out[210:248,:500]=src[204:242,:500]
    for j in range(8):
        y=253+34*j
        dst=270+45*j
        out[dst-15:dst+16,:500]=src[y-15:y+16,:500]
    out[613:650,:500]=src[512:549,:500]
    for j in range(6):
        y=563+32*j
        dst=671+40*j
        out[dst-14:dst+16,:500]=src[y-14:y+16,:500]
    put(out,"头肩为投影指标 · 腕距和手速以肩宽为单位",36,911,18,MUTED)
    for x,y,name in [(26,836,"眼部"),(264,946,"嘴部")]:
        put(out,name,x,947,18,VIOLET)
        if screen.rows[i]["valid"]:
            out[967:1047,x:x+218]=cv.resize(src[y:y+92,1624:1878],(218,80))
        else:
            put(out,"不可用",x+75,1006,21,MUTED)
    out[10:140,510:1902]=255
    band(out,screen,i)
    out[150:933,510:1902]=src[18:801,510:1902]
    out[945:1069,510:1902]=255
    for y,tag,line,color in [(978,"画面",first,VIOLET),(1035,"对照",second,TEAL)]:
        put(out,tag,537,y,28,color,True)
        put(out,line,644,y,31,bold=True,limit=1230)
    return out


if __name__=="__main__":
    raise SystemExit(hd.main(draw, SCENES[0][0], "5500k"))
