"""Build an offline, read-only comparison index next to the local audit outputs."""
import csv
import json
import sys
from html import escape
from pathlib import Path

root = Path(sys.argv[1])
points = Path(__file__).with_name('review.tsv')
with (root/'review/frames.csv').open() as file:
    frames = {int(r['frame']): r for r in csv.DictReader(file)}
with (root/'review/events.csv').open() as file:
    events = list(csv.DictReader(file))
with (root/'focus/asr.jsonl').open() as file:
    segments = list(map(json.loads, file))


def clock(t):
    return f'{int(t)//60:02}:{t%60:05.2f}'


def jump(t):
    return f'<button onclick="seek({t})">{clock(t)} ▶</button>'


parts = ['''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>左侧人物复核 · 13:05 至片尾</title>
<style>
body{margin:auto;max-width:1080px;background:#f7f5fc;color:#29253c;padding:2%;font:16px/1.65 sans-serif}
h1,h2{color:#533d86}section,details{background:white;padding:1em;margin:1em 0;border-radius:15px}
button,a{color:#5b3899}button{border:0;border-radius:9px;background:#ece6fa;padding:9px;cursor:pointer}
video,img{width:100%;display:block}video{max-height:62vh;background:black}
small{color:#625879}summary{cursor:pointer;font-weight:bold}p{margin:.45em 0}
</style><h1>左侧人物复核 · 13:05 至片尾</h1>
<p>93.68 秒 · 17 组对照 · 39 个原子事件 · 18 个候选簇。全部观察待人工确认。</p>
<video controls id="video" preload="metadata" src="focus/13m05.mp4"></video>
<script>function seek(t){const v=document.querySelector("video");v.currentTime=t-785;
v.scrollIntoView({block:"center"});v.play()}</script>
<p>按钮使用原片时码，播放器从选段零点计时。点击图片可放大。上排为原片和 V2 成片，下排为连续九帧，黄字是原片秒数。</p>
<a href="review/frames.csv">逐帧数据</a>　<a href="review/events.csv">事件表</a>　
<a href="baseline/samples.csv">全片样本</a>　<a href="#samples">20 个短片</a>
<details><summary>离线转录 · 说话人均为 unknown · 文字和边界待听审</summary>''']
for s in segments:
    parts.append(f'<p>{jump(s["start"])} 至 {clock(s["end"])}　{escape(s["text"])}</p>')
parts.append('</details><details><summary>全部候选 · 按原子事件查看</summary>')
for e in events:
    parts.append(f'<p>{jump(float(e["apex"]))}　{escape(e["cluster"])}　{escape(e["pid"])}　{escape(e["type"])}</p>')
parts.append('</details>')
for item in csv.DictReader(points.open(), delimiter='\t'):
    t = float(item['pts'])
    r = frames[round(t*25)]
    path = f'review/{t:.2f}.jpg'
    assert (root/path).exists()
    parts.append(f'''<section>{jump(t)}　<b>{item["observation"]}</b>
<p>{item["expected"]}</p><a href="{path}"><img loading="lazy" src="{path}" alt="{item["observation"]}"></a>
<p>专项原始系数　闭眼 {r["blink"]}　嘴角 {r["smile"]}　压眉 {r["browDown"]}　质量{'通过' if r["quality"]=="1" else '未通过，仅供排错'}</p>
<small>该帧覆盖的全局候选　{escape(r["clusters"]) or "无"}　·　
<a href="review/{t:.2f}_ui.jpg">查看完整 UI</a></small></section>''')
parts.append('<h2 id="samples">全片样本 · 每段 3 秒</h2>')
with (root/'baseline/samples.csv').open() as file:
    for r in csv.DictReader(file):
        parts.append(f'''<p><a href="replay/{int(r["id"]):02}.mp4">{clock(float(r["start"]))}　
{escape(r["observation"])}</a>　{escape(r["clusters"]) or "无候选"}</p>''')
with (root/'index.html').open('x') as file:
    file.write('\n'.join(parts)+'</html>')
