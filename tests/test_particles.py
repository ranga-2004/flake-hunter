"""Particles with known places and sizes on a realistic wafer: uneven light, lens blur, camera noise."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import time
import cv2, numpy as np, particles as P
SS=6
def scene(rng,bg=(111,61,65),W=1600,H=1200,n=120,noise=2.5,blur=1.0,dmin=1.5,dmax=24,weak=12,strong=60):
    img=np.ones((H,W,3),np.float32)*np.float32(bg); T=[]
    for _ in range(n*20):
        if len(T)>=n: break
        d=float(np.exp(rng.uniform(np.log(dmin),np.log(dmax)))); x,y=rng.uniform(30,W-30),rng.uniform(30,H-30)
        if any(np.hypot(x-a,y-b)<(d+c)/2+14 for a,b,c,_ in T): continue
        c=rng.uniform(weak,strong)*(-1 if rng.random()<.7 else 1); r=int(d/2)+4; x0,y0=int(x)-r,int(y)-r; m=np.zeros(((2*r+1)*SS,)*2,np.float32)
        cv2.circle(m,(int((x-x0+.5)*SS),int((y-y0+.5)*SS)),max(1,int(round(d/2*SS))),1,-1); m=cv2.resize(m,(2*r+1,2*r+1),interpolation=cv2.INTER_AREA)
        img[y0:y0+2*r+1,x0:x0+2*r+1]+=m[...,None]*c*np.float32([.8,1,.95]); T.append((x,y,d,c))
    img=cv2.GaussianBlur(img,(0,0),blur); yy,xx=np.mgrid[0:H,0:W]; img*=(1-.14*(((xx-W/2)/(W/2))**2+((yy-H/2)/(H/2))**2)/2)[...,None]
    return np.clip(img+rng.normal(0,noise,img.shape),0,255).astype(np.uint8),T
def match(T,F):
    used=set(); hit=[]
    for x,y,d,c in T:
        j=min((k for k in range(len(F)) if k not in used),key=lambda k:np.hypot(F[k].x-x,F[k].y-y),default=None)
        if j is not None and np.hypot(F[j].x-x,F[j].y-y)<d/2+3: used.add(j); hit.append((d,c,F[j].d_px))
        else: hit.append((d,c,None))
    return hit,len(F)-len(used)
if __name__=="__main__":
    for name,k in (("purple wafer",{}),("blue wafer",dict(bg=(155,70,31))),("dim and noisy",dict(bg=(70,40,42),noise=4)),("slightly out of focus",dict(blur=2.0))):
        rng=np.random.default_rng(2); A=[];false=0;t=0;area=0
        for _ in range(4): im,T=scene(rng,**k); s=time.time(); F,_,a=P.find_particles(im); t+=time.time()-s; h,f=match(T,F); A+=h; false+=f; area+=a
        line=[]
        for lo,hi in ((1.5,3),(3,6),(6,12),(12,24)):
            g=[a for a in A if lo<=a[0]<hi]; got=[a for a in g if a[2]]; line.append(f"{lo}-{hi}px: {100*len(got)/len(g):3.0f}% found, size x{np.median([a[2]/a[0] for a in got]):.2f}")
        print(f"{name:22s} "+" | ".join(line)+f" | false {false} in {area/1e6:.1f} Mpx | {t/4:.1f}s each")
    rng=np.random.default_rng(9); f=sum(len(P.find_particles(scene(rng,n=0)[0])[0]) for _ in range(6)); print("empty wafers: false particles",f,"in 6 photos")
    print()
    rng=np.random.default_rng(0)
    def wafer(rate,patchy,fields=12,area=1.0):
        s=P.Sample("w",1.0)
        for _ in range(fields): lam=rate*area*(rng.gamma(1/patchy,patchy) if patchy else 1); s.fields.append(([5.0]*rng.poisson(lam),area))
        return s
    for name,ra,ratio,patchy in (("same dust level",5,1,0),("3x more, random",3,3,0),("3x more, few specks",.5,3,0),("same, patchy",5,1,.4),("3x more, patchy",4,3,.4)):
        inside=said=0; n=400; W=[]
        for _ in range(n):
            a,b=wafer(ra,patchy),wafer(ra*ratio,patchy); r=P.compare(a,b); inside+=r["low"]<=ratio<=r["high"]; said+=r["clear"]; W.append(r["ratio"])
        print(f"{name:22s} true ratio inside the range {100*inside/n:4.0f}% | called a clear difference {100*said/n:4.0f}% | typical answer {np.median(W):.2f}x")
