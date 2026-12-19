"""Standalone HTML timeline report with video seek, curves, pose overlay, review UI and annotations."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any


def _json_for_script(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")


def build_html_report(timeline: dict[str, Any], out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    vmeta = timeline.get("video_meta") or {}
    source = vmeta.get("source_path") or ""
    try:
        video_src = os.path.relpath(source, out.parent) if source else ""
    except Exception:
        video_src = source
    data = dict(timeline)
    data["_video_rel_src"] = video_src
    data_json = _json_for_script(data)
    title = html.escape(f"Behavior Engine V2 · {timeline.get('video_name', '')}")
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: dark; --bg:#14121b; --panel:#1e1a29; --ink:#ece8f5; --muted:#a99fc0; --accent:#8f7cff; --warn:#ffb86b; --ok:#65d6a6; --bad:#ff6b8a; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; font-family: system-ui,-apple-system,"Segoe UI",sans-serif; background:var(--bg); color:var(--ink); }}
header {{ padding:14px 20px; border-bottom:1px solid #352e48; background:#191522; position:sticky; top:0; z-index:5; }}
header h1 {{ margin:0 0 4px; font-size:18px; }}
header .meta {{ color:var(--muted); font-size:12px; }}
.wrap {{ display:grid; grid-template-columns: minmax(420px, 1.35fr) minmax(340px, 1fr); gap:14px; padding:14px; }}
.panel {{ background:var(--panel); border:1px solid #342d47; border-radius:10px; padding:12px; }}
.video-box {{ position:relative; }}
video {{ width:100%; max-height:58vh; background:#000; border-radius:8px; display:block; }}
#poseCanvas {{ position:absolute; left:0; top:0; pointer-events:none; }}
.controls {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin:8px 0; font-size:12px; color:var(--muted); }}
button, select, textarea, input[type=text] {{ background:#272138; color:var(--ink); border:1px solid #463b61; border-radius:6px; padding:5px 8px; font-size:12px; }}
button {{ cursor:pointer; }} button:hover {{ border-color:var(--accent); }}
h2 {{ font-size:15px; margin:0 0 8px; }} h3 {{ font-size:13px; margin:10px 0 6px; color:#d8cff2; }}
.event {{ border:1px solid #3a3150; border-radius:8px; padding:8px; margin-bottom:8px; cursor:pointer; }}
.event:hover {{ border-color:var(--accent); }} .event.active {{ border-color:var(--warn); }}
.badge {{ display:inline-block; padding:1px 6px; border-radius:999px; font-size:11px; border:1px solid #51456e; margin-right:4px; }}
.st-confirmed,.st-probable {{ color:var(--ok); }} .st-uncertain {{ color:var(--warn); }} .st-artifact,.st-rejected {{ color:var(--bad); }}
.small {{ font-size:11px; color:var(--muted); }}
table {{ width:100%; border-collapse:collapse; font-size:11px; }} th,td {{ border-bottom:1px solid #332b47; padding:4px; text-align:left; vertical-align:top; }}
canvas {{ width:100%; height:170px; background:#171320; border:1px solid #332b47; border-radius:6px; }}
.lane {{ display:flex; align-items:center; gap:6px; font-size:11px; margin:3px 0; }}
.lane-name {{ width:110px; color:var(--muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.lane-track {{ position:relative; flex:1; height:18px; background:#171320; border-radius:4px; overflow:hidden; }}
.lane-ev {{ position:absolute; top:3px; height:12px; background:var(--accent); border-radius:2px; min-width:3px; opacity:.85; }}
.ev-list {{ max-height:32vh; overflow:auto; padding-right:4px; }}
.split {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
img.thumb {{ max-width:100%; border-radius:6px; margin-top:6px; border:1px solid #3a3150; }}
.transcript-item {{ padding:5px; border-bottom:1px solid #302942; cursor:pointer; font-size:12px; }}
.transcript-item:hover {{ background:#28213a; }}
details {{ margin:5px 0; }} summary {{ cursor:pointer; color:#cfc4ea; }}
@media(max-width:1000px) {{ .wrap {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="meta">真实 PTS 时间轴 · 状态：confirmed / probable / uncertain / artifact / rejected · 禁止心理概率与因果断言</div>
</header>
<div class="wrap">
  <div class="panel">
    <div class="video-box">
      <video id="video" controls preload="metadata" src="{html.escape(video_src)}"></video>
      <canvas id="poseCanvas"></canvas>
    </div>
    <div class="controls">
      <span>当前时间：<b id="curTime">0.00s</b></span>
      <label>本地视频：<input type="file" id="videoFile" accept="video/*"></label>
      <span class="small">同目录相对路径不可用时用本地文件选择（不上传）</span>
    </div>
    <h2>时间线事件簇</h2>
    <div id="events" class="ev-list"></div>
    <h3>人物轨道</h3>
    <div id="lanes"></div>
    <h3>对话文本同步</h3>
    <div id="transcript" style="max-height:16vh;overflow:auto"></div>
  </div>
  <div class="panel">
    <h2>事件详情与复核</h2>
    <div id="detail" class="small">点击左侧事件查看证据、观测、评估、反证与人工标注。</div>
    <h3>曲线</h3>
    <select id="curveSelect"></select>
    <canvas id="curveCanvas" width="900" height="170"></canvas>
    <h3>声音特征</h3>
    <canvas id="audioCanvas" width="900" height="150"></canvas>
    <h3>外部复核对比 / 审核队列</h3>
    <div id="review"></div>
    <h3>人工标注与纠错</h3>
    <div class="controls">
      <button id="exportAnn">导出标注 JSON</button>
      <span class="small">标注仅保存在浏览器 localStorage，不上传。</span>
    </div>
  </div>
</div>
<script>
const DATA = {data_json};
const video = document.getElementById('video');
const poseCanvas = document.getElementById('poseCanvas');
const annotationsKey = 'be_v2_annotations';
let annotations = JSON.parse(localStorage.getItem(annotationsKey) || '{{}}');
let activeCluster = null;
const clusters = DATA.event_clusters || [];
const atomic = DATA.atomic_events || [];
const assessments = DATA.assessments || [];
const outputs = DATA.reasoner_outputs || [];
const routing = DATA.routing_decisions || [];
const packs = Object.fromEntries((DATA.evidence_packs || []).map(p => [p.pack_id, p]));
const statusOf = cid => {{ const a = assessments.find(x => x.cluster_id === cid); return a ? a.status : 'unassessed'; }};
const outOf = cid => outputs.find(x => x.cluster_id === cid) || {{}};
const routeOf = cid => (routing.find(x => x.cluster_id === cid) || {{}}).route || '-';
const fmt = t => {{ t = Number(t||0); const m = Math.floor(t/60); return String(m).padStart(2,'0')+':'+(t-m*60).toFixed(2).padStart(5,'0'); }};
function seek(t) {{ video.currentTime = Math.max(0, Number(t)||0); video.play().catch(()=>{{}}); }}
video.addEventListener('timeupdate', () => {{
  document.getElementById('curTime').textContent = (video.currentTime||0).toFixed(2)+'s';
  drawPose(video.currentTime||0);
}});
document.getElementById('videoFile').addEventListener('change', e => {{
  const f = e.target.files[0]; if (!f) return; video.src = URL.createObjectURL(f);
}});
function renderEvents() {{
  const box = document.getElementById('events');
  if (!clusters.length) {{ box.innerHTML = '<div class="small">未检出事件簇</div>'; return; }}
  box.innerHTML = clusters.map(c => {{
    const tr = c.time_range || {{}}; const status = statusOf(c.cluster_id);
    const a = assessments.find(x => x.cluster_id === c.cluster_id) || {{}};
    return `<div class="event" data-cid="${{c.cluster_id}}" onclick="showCluster('${{c.cluster_id}}', true)">
      <div><b>${{fmt(tr.start_sec)}}</b> · ${{c.cluster_id}} <span class="badge st-${{status}}">${{status}}</span>
      <span class="badge">${{(c.mismatch_flag?'mismatch':'no-mismatch')}}</span>
      <span class="badge">${{routeOf(c.cluster_id)}}</span></div>
      <div class="small">${{(c.person_ids||[]).join(', ')||'unknown'}} · ${{(a.label||'')}}</div>
    </div>`;
  }}).join('');
}}
function showCluster(cid, jump) {{
  activeCluster = cid;
  document.querySelectorAll('.event').forEach(el => el.classList.toggle('active', el.dataset.cid === cid));
  const c = clusters.find(x => x.cluster_id === cid); if (!c) return;
  const tr = c.time_range || {{}};
  if (jump) seek(tr.start_sec);
  const evs = atomic.filter(e => (c.atomic_event_ids||[]).includes(e.event_id));
  const ass = assessments.filter(a => a.cluster_id === cid);
  const out = outOf(cid); const pack = packs[c.pack_id] || packs[c.evidence_pack_id] || {{}};
  const eq = out.evidence_quality || {{}};
  const refs = [].concat(pack.l0_micro||[], pack.l1_behavior||[], pack.l2_context||[], pack.l3_global||[]);
  const imgs = refs.filter(r => r.kind === 'image').slice(0,8).map(r => `<div class="small">${{r.ref_id}}</div><img class="thumb" src="../${{r.uri}}" alt="${{r.ref_id}}">`).join('');
  const links = refs.map(r => `<a style="color:#9d8bff" href="../${{r.uri}}" target="_blank">${{r.kind}}:${{r.ref_id}}</a>`).join(' · ');
  const ann = annotations[cid] || {{status: statusOf(cid), note: ''}};
  const opts = ['confirmed','probable','uncertain','artifact','rejected'].map(s => `<option ${{s===ann.status?'selected':''}}>${{s}}</option>`).join('');
  document.getElementById('detail').innerHTML = `
    <div><b>${{cid}}</b> · ${{fmt(tr.start_sec)}}–${{fmt(tr.end_sec)}}s · 人物 ${{(c.person_ids||[]).join(',')||'unknown'}} · 镜头 ${{(c.shot_ids||[]).join(',')}}</div>
    <div class="small">状态：<span class="st-${{statusOf(cid)}}">${{statusOf(cid)}}</span> · 复核：${{out.review_status||'-'}} · 路由：${{routeOf(cid)}}</div>
    <div class="small">证据质量：score=${{eq.score ?? '-'}}；coverage=${{JSON.stringify(eq.coverage||{{}})}}；missing=${{(eq.missing_modalities||[]).join(',')||'-'}}</div>
    <details open><summary>直接观测 / 评估 / 反证</summary>
      ${{(out.observations||[]).map(o => `<div class="small">• ${{o.text}}</div>`).join('')}}
      ${{ass.map(a => `<div style="margin-top:5px"><b>${{a.status}} / ${{a.label}}</b>：${{a.explanation}}</div><div class="small">其他解释：${{(a.alternative_explanations||[]).join('；')}}</div>`).join('')}}
      ${{(out.counter_evidence||[]).map(c => `<div class="small">反证：${{c.description}} → ${{c.alternative_explanation}}</div>`).join('')}}
    </details>
    <details><summary>原子事件（${{evs.length}}）</summary>
      <table><tr><th>id</th><th>person</th><th>modality</th><th>type</th><th>onset</th><th>apex</th><th>offset</th><th>complete</th></tr>
      ${{evs.map(e => `<tr><td>${{e.event_id}}</td><td>${{e.person_id}}</td><td>${{e.modality}}</td><td>${{e.event_type}}</td><td>${{e.onset_sec}}</td><td>${{e.apex_sec}}</td><td>${{e.offset_sec}}</td><td>${{e.complete_shape}}</td></tr>`).join('')}}</table>
    </details>
    <div class="small" style="margin-top:6px">证据链接：${{links}}</div>
    ${{imgs}}
    <div style="margin-top:8px"><b>人工标注</b></div>
    <div class="controls"><select id="annStatus">${{opts}}</select><textarea id="annNote" rows="2" style="flex:1" placeholder="复核备注/纠错">${{ann.note||''}}</textarea><button onclick="saveAnn('${{cid}}')">保存</button></div>
  `;
}}
function saveAnn(cid) {{
  annotations[cid] = {{status: document.getElementById('annStatus').value, note: document.getElementById('annNote').value, updated_at: new Date().toISOString()}};
  localStorage.setItem(annotationsKey, JSON.stringify(annotations));
  alert('已保存到本地浏览器');
}}
document.getElementById('exportAnn').onclick = () => {{
  const blob = new Blob([JSON.stringify({{annotations, exported_at:new Date().toISOString()}}, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'annotations.json'; a.click();
}};
function renderLanes() {{
  const dur = Number((DATA.video_meta||{{}}).duration_sec) || 1;
  document.getElementById('lanes').innerHTML = (DATA.person_lanes||[]).map(l => {{
    const bars = (l.events||[]).map(e => {{
      const s = Number(e.onset_sec||0), en = Number(e.offset_sec ?? e.apex_sec ?? e.onset_sec ?? s);
      const left = Math.max(0, Math.min(100, s/dur*100)); const width = Math.max(0.3, Math.min(100-left, (Math.max(en-s,0.05))/dur*100));
      return `<div class="lane-ev" title="${{e.event_id}} ${{e.event_type}}" style="left:${{left}}%;width:${{width}}%" onclick="showCluster('${{e.cluster_id}}', true)"></div>`;
    }}).join('');
    return `<div class="lane"><div class="lane-name">${{l.person_id}}</div><div class="lane-track">${{bars}}</div></div>`;
  }}).join('') || '<div class="small">无人物轨道数据</div>';
}}
function renderTranscript() {{
  const box = document.getElementById('transcript');
  const tr = DATA.transcript || [];
  if (!tr.length) {{ box.innerHTML = '<div class="small">无可用转录（ASR 未启用或模型不可用）</div>'; return; }}
  box.innerHTML = tr.map(s => `<div class="transcript-item" onclick="seek(${{s.start_sec}})">[${{fmt(s.start_sec)}}] ${{s.speaker_id||'unknown'}}: ${{s.text}}</div>`).join('');
}}
function drawSeries(canvasId, dataObj, key, color) {{
  const canvas = document.getElementById(canvasId); const ctx = canvas.getContext('2d');
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.fillStyle='#171320'; ctx.fillRect(0,0,canvas.width,canvas.height);
  if (!dataObj || !dataObj.times || !dataObj.times.length) {{ ctx.fillStyle='#a99fc0'; ctx.font='12px sans-serif'; ctx.fillText('无可用数据',12,22); return; }}
  const times = dataObj.times; const vals = (dataObj.series||{{}})[key];
  if (!vals || !vals.some(v => v !== null)) {{ ctx.fillStyle='#a99fc0'; ctx.font='12px sans-serif'; ctx.fillText('该指标无数据',12,22); return; }}
  const nums = vals.filter(v => v !== null && isFinite(v)); let mn = Math.min(...nums), mx = Math.max(...nums); if (mn===mx) {{ mn-=1; mx+=1; }}
  const W = canvas.width, H = canvas.height, pad=22;
  ctx.strokeStyle='#8f7cff'; ctx.lineWidth=1.5; ctx.beginPath(); let started=false;
  vals.forEach((v,i) => {{
    if (v===null || !isFinite(v)) {{ started=false; return; }}
    const x = pad + (times[i]-times[0])/Math.max(times[times.length-1]-times[0],1e-6)*(W-pad*2);
    const y = H-pad - (v-mn)/(mx-mn)*(H-pad*2);
    if (!started) {{ ctx.moveTo(x,y); started=true; }} else ctx.lineTo(x,y);
  }}); ctx.stroke();
  ctx.fillStyle='#a99fc0'; ctx.font='11px sans-serif'; ctx.fillText(`${{key}}  [${{mn.toFixed(3)}}, ${{mx.toFixed(3)}}]`, pad, 14);
  // event markers
  ctx.strokeStyle='rgba(255,184,107,.55)';
  clusters.forEach(c => {{ const t=Number((c.time_range||{{}}).start_sec||0); const x = pad + (t-times[0])/Math.max(times[times.length-1]-times[0],1e-6)*(W-pad*2); ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,H); ctx.stroke(); }});
}}
function setupCurves() {{
  const sel = document.getElementById('curveSelect');
  const keys = Object.keys((DATA.curves||{{}}).series || {{}});
  sel.innerHTML = keys.map(k => `<option>${{k}}</option>`).join('') || '<option value="">无</option>';
  sel.onchange = () => drawSeries('curveCanvas', DATA.curves, sel.value);
  if (keys.length) drawSeries('curveCanvas', DATA.curves, keys[0]);
  const aKeys = Object.keys((DATA.audio_curve||{{}}).series || {{}});
  drawSeries('audioCanvas', DATA.audio_curve, aKeys[0] || 'rms_db');
}}
function drawPose(t) {{
  const frames = DATA.pose_frames || []; const ctx = poseCanvas.getContext('2d');
  if (!video.videoWidth || !frames.length) {{ poseCanvas.width=0; poseCanvas.height=0; return; }}
  let best=null, bd=1e9; for (const f of frames) {{ const d=Math.abs(Number(f.pts_sec||0)-t); if (d<bd) {{bd=d; best=f;}} }}
  if (!best || bd > 0.35) {{ poseCanvas.width=0; poseCanvas.height=0; return; }}
  const rect = video.getBoundingClientRect(); poseCanvas.width=rect.width; poseCanvas.height=rect.height;
  const meta = DATA.video_meta || {{}}; const sx = rect.width / (meta.width||rect.width), sy = rect.height / (meta.height||rect.height);
  ctx.clearRect(0,0,poseCanvas.width,poseCanvas.height);
  ctx.fillStyle='#65d6a6';
  Object.values(best.keypoints||{{}}).forEach(k => {{ const x=k[0]*sx, y=k[1]*sy, v=k[3]??1; if (v<0.2) return; ctx.beginPath(); ctx.arc(x,y,3,0,Math.PI*2); ctx.fill(); }});
}}
function renderReview() {{
  const box = document.getElementById('review');
  const comps = DATA.review_comparisons || [];
  const queue = DATA.review_queue || [];
  let html = '';
  if (!queue.length && !comps.length) html = '<div class="small">review_queue 为空</div>';
  queue.forEach(q => {{ html += `<div class="small">队列：${{q.task_id}} · ${{q.status}} ${{q.errors?('· '+JSON.stringify(q.errors)):''}}</div>`; }});
  comps.forEach(c => {{
    const localA = ((c.local_analysis_result||{{}}).assessments||[])[0] || {{}};
    const extA = ((c.external_result||{{}}).assessments||[])[0] || {{}};
    html += `<div class="small" style="margin-top:5px"><b>${{c.event_id}}</b> 本地规则：${{localA.status||'-'}}/${{localA.label||'-'}} ↔ 外部复核：${{extA.status||'-'}}/${{extA.label||'-'}}</div>`;
  }});
  box.innerHTML = html;
}}
renderEvents(); renderLanes(); renderTranscript(); setupCurves(); renderReview();
if (clusters.length) showCluster(clusters[0].cluster_id, false);
window.addEventListener('resize', () => drawPose(video.currentTime||0));
</script>
</body>
</html>
"""
    out.write_text(html_text, encoding="utf-8")
    return out
