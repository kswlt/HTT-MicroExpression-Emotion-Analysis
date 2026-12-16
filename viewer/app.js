'use strict';
const $=id=>document.getElementById(id),v=$('v'),layer=$('layer'),ctx=layer.getContext('2d'),chart=$('chart'),g=chart.getContext('2d'),modal=$('modal'),body=$('content');
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const get=async(path,t='json')=>{const r=await fetch(path);if(!r.ok)throw Error(path);return r[t]()};
const clamp=(x,l,h)=>Math.min(h,Math.max(l,x)),fmt=(x,n=3)=>Number.isFinite(x)?x.toFixed(n):'—',clock=x=>String(Math.floor(x/60)).padStart(2,'0')+':'+(x%60).toFixed(3).padStart(6,'0');
const tracks=[['browUp','抬眉','#c29afe'],['blink','合眼','#61b5ff'],['smile','嘴角上提','#58e0cb'],['yaw','头部偏航 °','#ffbe71'],['flow','光流 px/f','#ff829e'],['ear','眼裂比','#60c1ff'],['jaw','下颌张开','#70dfae'],['press','压唇','#79e3d9'],['browDown','压眉','#c296fb'],['flowMouth','口部光流','#ef849a'],['roll','侧倾 °','#ffbf87'],['pitch','俯仰 °','#e5ac72'],['speed','点速 px/s','#e285d4'],['asym','嘴角左右差','#8dc5ee'],['browGap','眉间距比','#d5a0ff'],['squint','眼周收紧','#75b1fa']];
const visible=new Set(tracks.slice(0,5).map(t=>t[0]));
let M,A,pts,R,mesh,E,fps,N,F=-1,idx=-1,region=0,origin=0,span,selection=null,selecting=false,loop=false,drag=null,plotW,plotH,left,scale,rows,limits={},manual=false;
function xyz(i,j){let p=1434*i+3*j;return [pts[p],pts[p+1]]}
function drawVideo(){
 if(F<0||v.readyState<2)return;
 let ok=A[F].valid,b=region&&ok,w=M.W,h=M.H,x=0,y=0;
 if(b){
  const ids=[[],[10,152,234,454],[70,107,300,336],[33,263,159,386,145,374],[61,291,13,14]][region];
  const xx=ids.map(i=>xyz(F,i)[0]),yy=ids.map(i=>xyz(F,i)[1]);
  const avg=t=>(Math.max(...t)+Math.min(...t))/2;
  w=Math.min(w,Math.max(A[F].facePx*[0,4.05,1.85,1.75,1.23][region],(Math.max(...yy)-Math.min(...yy))*M.W/M.H*1.15));h=w*M.H/M.W;
  x=clamp(avg(xx)-w/2,0,M.W-w);y=clamp(avg(yy)-h/2,0,M.H-h)
 }
 ctx.setTransform(M.W/w,0,0,M.H/h,-x*M.W/w,-y*M.H/h);ctx.drawImage(v,0,0,M.W,M.H);
 $('lost').textContent=ok||(!region&&!['points','mesh','axis'].some(k=>$(k).checked))?'':(A[F].shot<0?'非目标镜头 · 显示原片':'检测中断 · 不补点');
 if(!ok)return;
 if($('mesh').checked){
  ctx.beginPath();for(const [i,j] of mesh){ctx.moveTo(...xyz(F,i));ctx.lineTo(...xyz(F,j))}
  ctx.lineWidth=.72*w/M.W;ctx.strokeStyle='rgba(91,255,227,.54)';ctx.stroke()
 }
 if($('points').checked){ctx.fillStyle='#64ffe5';let size=Math.max(1.1,2.6*w/M.W);
 for(let i=0;i<478;i++){let [a,c]=xyz(F,i);ctx.fillRect(a-size/2,c-size/2,size,size)}}
 if($('axis').checked){
 let [a,c]=xyz(F,1);for(let j=0;j<3;j++){let l=F*9+j,s=A[F].facePx*.85;ctx.strokeStyle=['#ff635e','#8bfd6c','#4aabff'][j];ctx.beginPath();ctx.moveTo(a,c);ctx.lineTo(a+R[l]*s,c-R[l+3]*s);ctx.lineWidth=3*w/M.W;ctx.stroke()}}
}
function show(j){
 idx=(j+E.length)%E.length;let e=E[idx],k=e.key;
 $('list').textContent='事件 '+(idx+1)+' / '+E.length+'  ☷';
 $('detail').innerHTML='<div class="row"><span class="tag">'+e.id+'　'+esc(e.area)+'</span><i></i><span class="quality">证据 · '+esc(e.quality)+'</span></div><h2>'+esc(e.title)+'</h2><p>'+esc(e.observation)+'</p><div class="insight">'+esc(e.context)+'</div><div class="numbers">'+
 [['峰值时间',fmt(e.peak)+'s'],['持续时长',fmt(e.duration)+'s'],[M.labels[k]+'峰值',fmt(e.stages[2][k])],['个人基线',fmt(M.baseline[k],M.baseline[k]<.001&&M.baseline[k]>0?6:3)]].map(([a,b])=>'<div><small>'+a+'</small><b>'+b+'</b></div>').join('')+'</div>'+
 '<div class="dim">动作区间 '+fmt(e.start)+' – '+fmt(e.end)+' s　相对动作前 '+(e.delta>0?'+':'')+fmt(e.delta)+'　'+(e.missing?'缺测 '+e.missing+' 帧':'')+'</div><div class="row evidence"><b>五帧对照</b><i></i><button class="small" id="compare">数据对比</button><button class="small" id="slow">▷ ¼ 速回放</button></div><div class="strip">'+
 e.frames.map((f,i)=>'<button data-frame="'+f+'" title="跳至 F'+f+'"><img src="keyframes/'+e.id+'_'+f+'_face.jpg"><span>'+['动作前','开始','峰值','结束','动作后'][i]+'<br>'+fmt(f/fps,3)+'</span></button>').join('')+'</div><p class="dim">复核限制　'+esc(e.limit)+'</p>';
 $('detail').scrollTop=0;
 for(let el of $('detail').querySelectorAll('[data-frame]'))el.onclick=()=>jump(+el.dataset.frame);
 $('compare').onclick=()=>compare(e);$('slow').onclick=()=>pop('局部慢放 · '+e.id,'<video autoplay muted loop controls src="clips/'+e.id+'_slow.mp4"></video><p>保留原帧顺序，静音 ¼ 速。<a href="clips/'+e.id+'.mp4" target="_blank">打开原速有声片段 ↗</a></p>');
}
function compare(e){
 pop(e.title+' · 五帧数据','<img src="keyframes/'+e.id+'.jpg"><table><tr><th>点击看原帧</th>'+e.frames.map(f=>'<th><a href="keyframes/'+e.id+'_'+f+'.png" target="_blank">F'+f+'</a></th>').join('')+'<th>基线</th></tr>'+
 Object.keys(M.labels).map(k=>'<tr><td>'+M.labels[k]+'</td>'+[...e.stages,M.baseline].map(row=>'<td class="mono">'+fmt(row[k])+'</td>').join('')+'</tr>').join('')+'</table><p>顺序为动作前、开始、峰值、结束、动作后。光流为对齐像素/帧，角度单位为度。</p>')
}
function pop(title,html){v.pause();$('dialogTitle').textContent=title;body.innerHTML=html;body.scrollTop=0;modal.showModal()}
modal.onclose=()=>body.replaceChildren();$('close').onclick=()=>modal.close();
function choose(j){show(j);jump(E[idx].frames[2]);history.replaceState(null,'','#'+E[idx].id)}
window.addEventListener('hashchange',()=>{const i=E.findIndex(e=>e.id===location.hash.slice(1));if(i>=0)choose(i)});
function sync(f,force=false){
 f=clamp(f,0,N-1);if(f===F&&!force)return;
 F=f;if(F<origin||F>=origin+span)origin=clamp(F-span*.26,0,N-span);
 if(document.activeElement!==$('frame'))$('frame').value=F;
 $('time').textContent=clock(F/fps);
 let sub=M.subtitles.filter(x=>x[0]<=F/fps+.0005).at(-1);
 $('speaker').textContent=sub?.[1]||'原片';$('words').textContent=sub?.[2]||'';
 $('shot').textContent=M.shots[A[F].shot]?.[6]||'非目标镜头';
 const j=E.findIndex(e=>F>=e.frames[0]&&F<=e.frames[4]);
 if(j>=0&&j!==idx)show(j);
 $('list').title=j<0?'当前帧在重点事件外，报告保留上次选择':'查看事件目录';
 let live=$('live');if(!live){live=document.createElement('span');live.id='live';live.className='dim';$('list').parentElement.children[1].before(live)}
 live.textContent=j>=0?'当前事件':'已选事件';
 drawVideo();paint()
}
function jump(f){
 v.pause();f=clamp(Math.round(f),0,N-1);if(loop&&(f<selection[0]||f>selection[1]))toggleLoop(false);
 v.currentTime=(f+.2)/fps;sync(f,true)
}
function play(){if(v.paused){if(F>=N-1)jump(0);if(loop&&(F<selection[0]||F>=selection[1]))jump(selection[0]);v.play()}else v.pause()}
function tick(t,meta){
 if(!v.paused&&!v.seeking){
 let f=Math.round(meta.mediaTime*fps);
 if(loop&&f>selection[1])v.currentTime=(selection[0]+.2)/fps;else sync(f,true)}
 v.requestVideoFrameCallback(tick)
}
const curRows=()=>tracks.filter(t=>visible.has(t[0]));
function resize(){
 rows=curRows();plotW=chart.clientWidth;left=plotW<700?107:150;plotH=85+rows.length*32;
 const ratio=window.devicePixelRatio||1;chart.width=plotW*ratio;chart.height=plotH*ratio;chart.style.height=plotH+'px';g.setTransform(ratio,0,0,ratio,0,0);paint()
}
const px=f=>left+(f-origin)*scale,at=x=>clamp(Math.round((x-left)/scale+origin),0,N-1);
function paint(){
 if(!plotW||F<0)return;
 scale=(plotW-left-12)/span;
 const line=(x,y,x1,y1,c,w=1)=>{g.strokeStyle=c;g.lineWidth=w;g.beginPath();g.moveTo(x,y);g.lineTo(x1,y1);g.stroke()};
 const rect=(x,y,w,h,c)=>{g.fillStyle=c;g.fillRect(x,y,w,h)};
 const txt=(s,x,y,c='#95a5bb',font='12px "Microsoft YaHei"')=>{g.font=font;g.fillStyle=c;g.fillText(s,x,y)};
 g.clearRect(0,0,plotW,plotH);g.save();g.beginPath();g.rect(left,0,plotW-left,plotH);g.clip();
 for(let [s,e] of M.shots)rect(px(s),24,(e-s)*scale,plotH-24,'#151f2d');
 for(let [s,e] of M.stable)rect(px(s),23,(e-s)*scale,2,'#60bda6');
 let step=[.0333333333,.1,.2,.5,1,2,5,10,15,30,60,120,300,600].find(i=>i*fps*scale>64)||1200;
 for(let t=Math.ceil(origin/fps/step)*step;t<(origin+span)/fps;t+=step){let x=px(t*fps);line(x,21,x,plotH,'#273244');txt(t.toFixed(step<.1?2:step<1?1:0)+'s',x+3,15,undefined,'11px Consolas')}
 M.subtitles.forEach(([t,who,s],i)=>{let x=px(t*fps),w=px((M.subtitles[i+1]?.[0]??N/fps)*fps)-x-2;
 if(w<1||x+w<left||x>plotW)return;rect(x,29,w,20,'#253448');g.save();g.beginPath();g.rect(x,29,w,20);g.clip();txt(s,x+4,43,'#b2bfd1','11px "Microsoft YaHei"');g.restore()});
 rows.forEach(([k,label,color],j)=>{
 let y=52+j*32,[lo,hi]=limits[k];let yp=n=>y+27-22*(n-lo)/(hi-lo||1);
 line(left,y+31,plotW,y+31,'#253041');g.beginPath();g.strokeStyle=color;g.lineWidth=1.35;
 let prev=-2;
 for(let i=Math.max(0,Math.floor(origin)-1);i<Math.min(N,Math.ceil(origin+span)+1);i++){
 let value=A[i][k];if(!Number.isFinite(value)){prev=-2;continue}
 if(i===prev+1&&A[prev].shot===A[i].shot)g.lineTo(px(i),yp(value));else g.moveTo(px(i),yp(value));prev=i}
 g.stroke();if(Number.isFinite(A[F][k])){g.fillStyle=color;g.beginPath();g.arc(px(F),yp(A[F][k]),3,0,Math.PI*2);g.fill()}
 });
 let y=plotH-18;
 for(let c of M.candidates)rect(px(c.f)-1,y+5,2,8,'#91a5c6');
 E.forEach((e,i)=>{let x=px(e.frames[2]);rect(px(e.frames[1]),y-9,e.duration*fps*scale,11,'#634b2e');g.save();g.translate(x,y-3);g.rotate(Math.PI/4);rect(-4,-4,8,8,i===idx?'#fff':'#ffc374');g.restore()});
 if(selection)rect(px(selection[0]),22,(selection[1]-selection[0]+1)*scale,plotH,'#52dcca23');
 line(px(F),1,px(F),plotH,'#e5f9ff',1.2);rect(px(F)-4,0,8,5,'#e5f9ff');g.restore();
 line(left-5,0,left-5,plotH,'#2b3546');txt('源时间',13,16);txt('对话字幕',13,43);
 rows.forEach(([k,label,color],j)=>{let y=72+j*32;txt(label,12,y,color,left<120?'10px sans-serif':'12px "Microsoft YaHei"');g.textAlign='right';txt(fmt(A[F][k],left<120?2:3),left-12,y,color,left<120?'10px Consolas':'12px Consolas');g.textAlign='left'});
 txt('事件 / 候选',12,plotH-11,'#efc48a');
 $('factor').textContent=fmt(N/span,span===N?0:1)+'×';
 $('range').textContent=selection?fmt(selection[0]/fps)+' – '+fmt(selection[1]/fps)+' s':'';
}

function zoom(factor,pivot=F){
 let was=span;span=clamp(span/factor,Math.min(12,N),N);origin=clamp(pivot-(pivot-origin)*span/was,0,N-span);paint()
}
function toggleLoop(b){loop=b;$('loop').classList.toggle('on',b)}
function nearest(a,x,frame){return a.reduce((p,c)=>Math.abs(px(frame(c))-x)<Math.abs(px(frame(p))-x)?c:p)}
function hit(x,y){
 if(x<left||y<plotH-33)return null;
 let event=y<plotH-14,arr=event?E:M.candidates;
 if(!arr.length)return null;
 let key=c=>event?c.frames[2]:c.f,c=nearest(arr,x,key);
 return Math.abs(px(key(c))-x)<9?c:null
}
chart.oncontextmenu=e=>e.preventDefault();
chart.onpointerdown=e=>{
 let x=e.offsetX,y=e.offsetY;
 if(x<left)return;
 const sel=e.shiftKey||selecting,pan=e.button===2||e.altKey;
 let c=hit(x,y);if(c&&!sel&&!pan){if(c.frames)choose(E.indexOf(c));else jump(c.f);return}
 v.pause();chart.setPointerCapture(e.pointerId);drag={x,f:at(x),origin,sel,pan};
 if(sel){toggleLoop(false);selection=[at(x),at(x)];$('loop').hidden=false;paint()}else if(!pan)jump(at(x))
};
chart.onpointermove=e=>{
 let x=e.offsetX,y=e.offsetY,f=at(x),tip=$('tip');
 if(drag){tip.hidden=true;
 if(drag.pan){origin=clamp(drag.origin+(drag.x-x)/scale,0,N-span);paint()}
 else if(drag.sel){selection=[Math.min(f,drag.f),Math.max(f,drag.f)];paint()}else jump(f);return}
 if(x<left){tip.hidden=true;return}
 let j=Math.floor((y-52)/32),c=hit(x,y);
 tip.textContent=c?(c.title||M.labels[c.k]+'候选 '+fmt(c.value))+' · '+fmt(c.peak??c.time)+' s':
 'F'+f+'　'+clock(f/fps)+(rows[j]?'　'+rows[j][1]+' '+fmt(A[f][rows[j][0]]):'');
 tip.hidden=false;tip.style.left=clamp(x+9,0,plotW-tip.offsetWidth-8)+'px';tip.style.top=Math.max(0,y-38)+'px';
};
chart.onpointerleave=()=>$('tip').hidden=true;
chart.onpointerup=chart.onpointercancel=()=>{if(drag?.sel){selecting=false;$('select').classList.remove('on')}drag=null};
chart.onwheel=e=>{e.preventDefault();zoom(e.deltaY>0?.8:1.25,at(e.offsetX))};
function buttons(id,fun){let a=[...$(id).children];a.forEach((b,i)=>b.onclick=()=>{a.forEach(x=>x.classList.toggle('on',x===b));fun(i);drawVideo()})}
function bind(){
 buttons('modes',i=>{for(let k of ['points','mesh','axis'])$(k).checked=!!i&&k!=='mesh';if(!i)$('zoom').children[0].click()});
 buttons('zoom',i=>region=i);
 for(let k of ['points','mesh','axis'])$(k).onchange=()=>{
 let on=['points','mesh','axis'].some(k=>$(k).checked);
 [...$('modes').children].forEach((b,i)=>b.classList.toggle('on',i===+on));drawVideo()};
 $('prev').onclick=()=>jump(F-1);$('next').onclick=()=>jump(F+1);
 $('play').onclick=layer.onclick=play;$('rate').onchange=()=>v.playbackRate=parseFloat($('rate').value);
 $('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('screen').requestFullscreen();
 $('frame').onchange=()=>{let f=+$('frame').value;$('frame').blur();jump(f)};
 $('frame').onkeydown=e=>{if(e.key==='Enter')$('frame').blur()};
 $('plus').onclick=()=>zoom(2);$('minus').onclick=()=>zoom(.5);
 $('select').onclick=()=>{selecting=!selecting;$('select').classList.toggle('on',selecting)};
 $('loop').onclick=()=>{toggleLoop(!loop);if(loop){jump(selection[0]);v.play()}};
 $('reset').onclick=()=>{toggleLoop(false);selection=null;selecting=false;$('select').classList.remove('on');$('loop').hidden=true;span=N;origin=0;paint()};
 $('list').onclick=()=>{pop('重点事件 · 点击定位峰值',E.map((e,i)=>'<button class="entry" data-i="'+i+'"><img class="thumb" src="keyframes/'+e.id+'_'+e.frames[2]+'_face.jpg"><span class="tag">'+e.id+'</span><b>'+esc(e.title)+'</b><i></i><span class="mono">'+clock(e.peak)+'</span><small>'+esc(e.quality)+'</small></button>').join(''));
 for(let b of body.querySelectorAll('button'))b.onclick=()=>{modal.close();choose(+b.dataset.i)}};
 $('back').onclick=()=>choose(idx-1);$('forward').onclick=()=>choose(idx+1);
 $('cands').onclick=()=>{pop('算法候选 · '+M.candidates.length+' 个峰','<p>按片内分布筛选，可能重叠，收眼也可能来自下视或笑容。点击行查看原片。</p><table><tr><th>区域指标</th><th>帧</th><th>峰值时间 s</th><th>持续 s</th><th>峰值</th></tr>'+M.candidates.map(c=>'<tr class="click" data-f="'+c.f+'"><td>'+M.labels[c.k]+'</td><td>'+c.f+'</td><td>'+fmt(c.time)+'</td><td>'+fmt(c.duration)+'</td><td>'+fmt(c.value)+'</td></tr>').join('')+'</table>');
 for(let tr of body.querySelectorAll('[data-f]'))tr.onclick=()=>{modal.close();jump(+tr.dataset.f)}};
 $('tracks').onclick=()=>{pop('曲线设置 · 各轨独立量程','<p>点击勾选要对照的轨道。数值为原始算法测量，未跨缺口连线。顶部青色短线标出个人基线取样窗。</p>'+tracks.map(([k,label,c])=>'<label class="entry"><input type="checkbox" value="'+k+'" '+(visible.has(k)?'checked':'')+'><span style="color:'+c+'">'+label+'</span><i></i><span class="mono">'+limits[k].map(x=>fmt(x)).join(' … ')+'</span></label>').join(''));
 for(let b of body.querySelectorAll('input'))b.onchange=()=>{if(b.checked)visible.add(b.value);else visible.delete(b.value);resize()}};
 $('about').onclick=()=>pop('背景与方法 · '+esc(M.title),'<h2>片段解读</h2><p class="insight">'+esc(M.summary)+'</p>'+M.context.map(t=>'<p>'+esc(t)+'</p>').join('')+'<h2>测量说明</h2><p>原片经本地解码，按音频、字幕与连续帧复核。目标镜头 '+M.eligible+' 帧，成功检出 '+M.valid+' 帧。MediaPipe 逐帧测量 478 点和 52 通道。基线取低运动窗口的中位数。曲线各自缩放，局部光流为眼角对齐后的位移。转头、眼镜、字幕和发音都可能改变估计。</p><a href="report.md" target="_blank">详细报告与计算口径 ↗</a>');
 $('snapshot').onclick=()=>{
 v.pause();const r=A[F];
 pop('单帧测量 · F'+F+'　'+clock(F/fps),r.valid?'<p>前半为派生特征，_neutral 至 noseSneerRight 为 52 个模型通道。空值显示为横线。</p><table><tr><th>测量项</th><th>当前值</th><th>个人基线</th></tr>'+Object.keys(r).slice(4).map(k=>'<tr><td>'+(M.labels[k]||'')+'　'+esc(k)+'</td><td class="mono">'+fmt(r[k],6)+'</td><td class="mono">'+fmt(M.baseline[k],6)+'</td></tr>').join('')+'</table>':'<p>该帧没有目标面部测量值。</p>')};
 $('files').onclick=()=>pop('本地文件 · 点击保存',['report.md','analysis.json','events.json','candidates.json','metrics.csv','annotated.mp4','xyz.bin','rotation.bin','source.mp4'].map(k=>'<a class="file" href="'+k+'" download>'+k+'　↓</a>').join(''));
 document.onkeydown=e=>{if(modal.open||['INPUT','SELECT'].includes(e.target.tagName))return;
 if(e.key===' '){e.preventDefault();play()}else if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();jump(F+(e.key==='ArrowRight'?1:-1))}};
 v.onplay=()=>$('play').textContent='Ⅱ';v.onpause=()=>$('play').textContent='▶';v.onseeked=()=>{sync(Math.floor(v.currentTime*fps+.001),true)};
 v.onended=()=>sync(N-1,true);
 if(v.requestVideoFrameCallback)v.requestVideoFrameCallback(tick);else v.ontimeupdate=()=>sync(Math.floor(v.currentTime*fps),true);
 new ResizeObserver(resize).observe(chart.parentElement);
}
async function start(){
 if(location.protocol==='file:')throw Error('请通过本地 HTTP 服务打开');
 let csv;[M,csv,pts,R,mesh]=await Promise.all([get('analysis.json'),get('metrics.csv','text'),get('xyz.bin','arrayBuffer'),get('rotation.bin','arrayBuffer'),get('mesh.json')]);
 pts=new Float32Array(pts);R=new Float32Array(R);N=span=M.n;fps=M.fps;E=M.events;
 let lines=csv.trim().split(/\r?\n/),keys=lines.shift().split(',');
 A=lines.map(line=>Object.fromEntries(line.split(',').map((s,i)=>[keys[i],s===''?null:+s])));
 for(let [k] of tracks){let lo=0,hi=0;for(let r of A)if(Number.isFinite(r[k])){lo=Math.min(lo,r[k]);hi=Math.max(hi,r[k])}limits[k]=[lo,hi]}
 layer.width=M.W;layer.height=M.H;$('screen').style.aspectRatio=M.W+'/'+M.H;
 $('frame').max=N-1;$('duration').textContent='/ '+clock(N/fps);$('subject').textContent=M.title;
 $('meta').textContent=M.W+'×'+M.H+'  ·  '+Number(fps.toFixed(3))+' FPS  ·  '+N+' 帧';
 $('health').textContent='本地分析 · '+M.valid+' 有效帧';$('cands').textContent='候选峰 '+M.candidates.length;
 if(v.readyState<1)await new Promise((r,j)=>{v.onloadedmetadata=r;v.onerror=j});
 bind();resize();const deep=E.findIndex(e=>e.id===location.hash.slice(1));choose(deep>=0?deep:M.focus??0)
}
start().catch(e=>{$('health').textContent='载入失败 '+e;console.error(e)});

