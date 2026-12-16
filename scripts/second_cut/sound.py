"""Original interview audio and four short instrumental bridges for speech-free replays."""
from pathlib import Path
import subprocess
import numpy as np
from scipy.io import wavfile
from scipy.signal import sosfilt,butter,fftconvolve
from edit import cuts,subs
S=48000;K=S//30
wav=Path('tmp/voice.wav')
if not wav.exists():
 subprocess.run(['ffmpeg','-loglevel','error','-y','-i','input/42985851554-1-192.mp4','-vn','-ac','1','-ar','48000',str(wav)],check=True)
sr,voice=wavfile.read(wav)
assert sr==S
voice=sosfilt(butter(2,56,fs=S,btype='highpass',output='sos'),voice.astype(float)/32768)
seq=[
 [(0,50,.50),(.06,57,.34),(.18,64,.32),(.69,69,.46),(1.54,66,.42),(2.54,64,.39),(2.62,57,.21)],
 [(0,47,.44),(.08,54,.34),(.16,62,.38),(.72,69,.43),(1.63,66,.36),(2.29,64,.31),(2.94,61,.34)],
 [(0,43,.49),(.06,50,.28),(.22,59,.29),(.55,66,.37),(1.28,62,.45),(2.28,57,.34),(3.20,59,.24)],
 [(0,45,.38),(.20,52,.26),(.32,61,.32),(.61,64,.33),(1.30,62,.52),(1.34,50,.45),(1.43,57,.35),(2.07,66,.29),(2.52,69,.23)]]
seq.append([(0,50,.46),(.08,57,.27),(.25,66,.26),(.78,64,.26),(1.57,61,.26),
           (2.4,47,.38),(2.56,54,.21),(2.72,62,.25),(3.31,66,.30),(3.98,69,.26),
           (4.88,43,.40),(5.05,50,.28),(5.3,59,.26),(6.1,62,.26),(6.86,64,.24),
           (7.33,45,.38),(7.47,52,.20),(7.6,61,.26),(8.1,64,.23)])
rng=np.random.default_rng(119)
def bridge(n,j):
 mix=np.zeros(n)
 for t,midi,g in seq[j-1]:
  k=round(t*S)
  f=440*2**((midi-69)/12)
  tt=np.arange(n-k)/S
  note=0
  for h,amp in enumerate([1,.46,.21,.08,.032,.012],start=1):
   phase=2*np.pi*h*f*(1+.00012*h*h)*tt
   tone=np.sin(phase)+.42*np.sin(phase*1.0018)
   note+=amp*tone*np.exp(-tt*(.77+.42*h+f/1400))
  mix[k:]+=g*note*(1-np.exp(-tt/.012))
 tail=np.arange(int(S*2.8))/S
 ir=sosfilt(butter(2,2450,fs=S,output='sos'),rng.normal(size=len(tail)))*np.exp(-2.7*tail)
 ir[:1100]=0;ir/=np.sqrt(np.sum(ir*ir))
 room=fftconvolve(mix,ir)[:n]
 mix=mix+.13*room
 mix*=.046/np.sqrt(np.mean(mix*mix))
 mix[-S:]*=np.linspace(1,0,S)**1.2
 return mix
def tc(t):
 m=round(t*1000)
 return f'00:{m//60000:02d}:{m//1000%60:02d},{m%1000:03d}'
audio=[];cc=[];offset=0
for a,b,r,j in cuts:
 n=(b-a)*r*K
 if not j:
  x=voice[a*K:b*K].copy()
  ns=min(int((.012 if a else .003)*S),len(x))
  x[:ns]*=np.linspace(0,1,ns)
  ns=int((.19 if b==1993 else .026)*S)
  x[-ns:]*=np.linspace(1,0,ns)
  for l,(t,who,st) in enumerate(subs):
   if not st or t<a/30 or t>=b/30:continue
   e=min(b/30,subs[l+1][0] if l+1<len(subs) else b/30)
   cc.append(f'{len(cc)+1}\n{tc(offset/S+t-a/30)} --> {tc(offset/S+e-a/30)}\n{who}　{st}\n')
 else:
  x=bridge(n,j)
 audio.append(x);offset+=n
full=np.concatenate(audio)
full=.955*np.tanh(full*1.09)
wavfile.write('tmp/v2score.wav',S,np.int16(full*32767))
Path('publish/V2/原声字幕.srt').write_text('\n'.join(cc),encoding='utf-8-sig')
if __name__=='__main__' and 'mux' in __import__('sys').argv:
 subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i','tmp/v2visual.mp4','-i','tmp/v2score.wav','-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart','-metadata','title=黄婷婷｜说完“对”，为什么又说“也不是”？','publish/V2/黄婷婷_微表情细读_第二季.mp4'],check=True)

