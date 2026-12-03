import sys, numpy as np
from scipy import signal
d=sys.argv[1]; fs=2000
b,a=signal.butter(4,[20,450],btype='band',fs=fs); bn,an=signal.iirnotch(60,30,fs)
def clean(s): return signal.filtfilt(bn,an,signal.filtfilt(b,a,s))
def env(s,w=0.1):
    n=int(w*fs); return np.sqrt(np.convolve(s**2,np.ones(n)/n,'same'))
allb={}
for n in ["Test1","Test1Fingers"]:
    y=np.loadtxt(f"{d}/{n}.data"); c1,c2=clean(y[:,0]),clean(y[:,1])
    e1,e2=env(c1),env(c2); E=e1+e2
    base=E[int(1*fs):int(8*fs)]; thr=np.median(base)+6*np.std(base)
    print(f"== {n}: baseline RMS ch1 {np.median(e1[2000:16000]):.3f} ch2 {np.median(e2[2000:16000]):.3f}, thr {thr:.3f}")
    act=E>thr
    # merge gaps <150ms, drop <150ms
    idx=np.flatnonzero(np.diff(np.r_[0,act.astype(int),0]))
    segs=list(zip(idx[::2],idx[1::2])); m=[]
    for s,e in segs:
        if m and s-m[-1][1]<0.15*fs: m[-1]=(m[-1][0],e)
        else: m.append((s,e))
    m=[(s,e) for s,e in m if e-s>=0.15*fs]
    rows=[]
    for s,e in m:
        a1,a2=c1[s:e],c2[s:e]
        def mf(z):
            f,P=signal.welch(z,fs,nperseg=min(512,len(z))); c=np.cumsum(P)/P.sum(); return f[np.searchsorted(c,.5)]
        # onset lag: first crossing per channel
        t1=np.argmax(e1[s:e]>thr/2); t2=np.argmax(e2[s:e]>thr/2)
        r=dict(start=s/fs,dur=(e-s)/fs,rms1=np.sqrt(np.mean(a1**2)),rms2=np.sqrt(np.mean(a2**2)),
               mf1=mf(a1),mf2=mf(a2),lag_ms=(t2-t1)/fs*1000,corr=np.corrcoef(e1[s:e],e2[s:e])[0,1])
        r['ratio']=r['rms2']/r['rms1']; rows.append(r)
        print(" t={start:5.2f}s dur={dur:4.2f}s rms1={rms1:.3f} rms2={rms2:.3f} ratio={ratio:.2f} mf1={mf1:5.1f} mf2={mf2:5.1f} lag={lag_ms:+5.0f}ms envcorr={corr:.2f}".format(**r))
    allb[n]=rows
    act_frac=sum(e-s for s,e in m)/len(E); print(f" bursts {len(m)}, active {act_frac:.0%}, SNR ch1 {np.mean([r['rms1'] for r in rows])/np.median(e1[2000:16000]):.1f}x ch2 {np.mean([r['rms2'] for r in rows])/np.median(e2[2000:16000]):.1f}x")
    for k in ['dur','rms1','rms2','ratio','mf1','mf2']:
        v=np.array([r[k] for r in rows]); print(f"  {k}: mean {v.mean():.3f} CV {v.std()/v.mean():.0%}")
    # fatigue: mf trend
    t=np.array([r['start'] for r in rows]); 
    for k in ['mf1','mf2','rms2']:
        v=np.array([r[k] for r in rows]); print(f"  trend {k} slope/burst {np.polyfit(np.arange(len(v)),v,1)[0]:+.3f}, r={np.corrcoef(np.arange(len(v)),v)[0,1]:+.2f}")
import pickle; pickle.dump(allb,open(sys.argv[2],'wb'))
