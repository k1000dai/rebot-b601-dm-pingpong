import sys, numpy as np
sys.path.insert(0,'scripts')
from j4_oscillation_experiment import sequence, J
def seg_bounds(amp):
  seq=sequence(amp); st=np.cumsum([0]+[d for _,d,_ in seq]); return [(n,st[i],st[i+1]) for i,(n,_,_) in enumerate(seq)]
def analyze(path, amp=0.1, t_off=None):
  z=np.load(path); t=z['t']; q=z['q'][:,J]; dq=z['dq'][:,J]; tg=z['target'][:,J]
  if t_off is None: t_off=0
  out={}
  for n,a,b in seg_bounds(amp):
    m=(t>=a+t_off)&(t<b+t_off)
    if m.sum()<5: continue
    qq=q[m]-np.mean(q[m]); 
    sp=np.abs(np.fft.rfft(qq*np.hanning(len(qq)))); fr=np.fft.rfftfreq(len(qq),np.median(np.diff(t[m])))
    pk=fr[np.argmax(sp[1:])+1]
    out[n]=(np.ptp(q[m])*1000, dq[m].std(), np.abs(dq[m]).max(), pk, np.median(np.diff(t[m]))*1e3)
  return out
for p in sys.argv[1:]:
  print(p)
  for n,(ptp,sd,mx,pk,dt) in analyze(p).items():
    print('  %-8s q ptp %6.1f mrad | dq std %5.2f max %5.2f rad/s | q spectrum peak %5.1f Hz | sample dt %.1f ms'%(n,ptp,sd,mx,pk,dt))
