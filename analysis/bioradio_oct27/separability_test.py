import sys, numpy as np
from scipy import signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, cross_val_score
d=sys.argv[1]; fs=2000
b,a=signal.butter(4,[20,450],btype='band',fs=fs); bn,an=signal.iirnotch(60,30,fs)
clean=lambda s: signal.filtfilt(bn,an,signal.filtfilt(b,a,s))
W,S=int(.2*fs),int(.1*fs)
def feats(w):
    out=[]
    for c in w.T:
        mav=np.mean(np.abs(c)); wl=np.sum(np.abs(np.diff(c))); th=0.01
        zc=np.sum((c[:-1]*c[1:]<0)&(np.abs(np.diff(c))>th)); d1=np.diff(c)
        ssc=np.sum((d1[:-1]*d1[1:]<0)&((np.abs(d1[:-1])>th)|(np.abs(d1[1:])>th)))
        out+= [np.log(mav),np.log(wl),zc,ssc]
    return out
X=[];rec=[];t=[];act=[]
for ri,n in enumerate(["Test1","Test1Fingers"]):
    y=np.loadtxt(f"{d}/{n}.data"); c=np.c_[clean(y[:,0]),clean(y[:,1])]
    r=[np.sqrt(np.mean(c[i:i+W]**2)) for i in range(0,len(c)-W,S)]
    base=np.median(r[10:80]); 
    for k,i in enumerate(range(0,len(c)-W,S)):
        w=c[i:i+W]; X.append(feats(w)); rec.append(ri); t.append(i/fs); act.append(r[k]>4*base)
X=np.array(X);rec=np.array(rec);t=np.array(t);act=np.array(act)
print("windows",len(X),"active",act.sum())
# 1) unsupervised rest vs active
Z=StandardScaler().fit_transform(X)
km=KMeans(2,n_init=10,random_state=0).fit_predict(Z)
agree=max(np.mean(km==act),np.mean(km!=act)); print(f"kmeans 2 clusters agree with rest/active threshold: {agree:.0%}")
# 2) Test1 vs Fingers among active windows, blocked CV (1s blocks)
m=act; g=(rec*1000+(t//2)).astype(int)
for name,cols in [("all 8 feats",slice(None)),("amplitude only (MAV,WL)",[0,1,4,5]),("freq only (ZC,SSC)",[2,3,6,7])]:
    s=cross_val_score(LDA(),X[m][:,cols],rec[m],groups=g[m],cv=GroupKFold(5))
    print(f"Test1-vs-Fingers active windows, {name}: {s.mean():.0%} (+/-{s.std():.0%}), chance {max(rec[m].mean(),1-rec[m].mean()):.0%}")
# 3) Fingers bursts: cluster active windows into 2 by ch2/ch1 ratio
f=(rec==1)&act
ratio=X[f,4]-X[f,0]  # log mav2 - log mav1
km2=KMeans(2,n_init=10,random_state=0).fit(ratio.reshape(-1,1))
cent=np.exp(km2.cluster_centers_.ravel()); print("Fingers active windows ch2/ch1 MAV ratio clusters:",np.round(cent,2), np.bincount(km2.labels_))
from sklearn.metrics import silhouette_score
print("silhouette",round(silhouette_score(ratio.reshape(-1,1),km2.labels_),2))
for tt,l in zip(t[f],km2.labels_): pass
# timeline of cluster per second
tl={}
for tt,l in zip(t[f],km2.labels_): tl.setdefault(int(tt),[]).append(l)
print({k:round(float(np.mean(v)),2) for k,v in tl.items()})
np.savez(sys.argv[2],X=X,rec=rec,t=t,act=act)
