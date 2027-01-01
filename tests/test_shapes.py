"""Flakes of known size and shape, photographed like real ones (blur, noise, uneven light), found by the detector and measured."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import tempfile, time
import cv2, numpy as np, flake_hunter as fh, shapes as S
BG={"purple":(111,61,65),"blue":(155,70,31)}; SS=4
def blob(rng,r):
    t=np.linspace(0,2*np.pi,200,endpoint=False); q=r*(1+sum(rng.uniform(.05,.16)*np.cos(k*t+rng.uniform(0,6.3)) for k in (2,3,5))); return np.column_stack([q*np.cos(t),q*np.sin(t)])
def make(rng,kind,size):
    L=size; 
    if kind=="square": W=L*rng.uniform(.88,1); P=np.array([[0,0],[L,0],[L,W],[0,W]]); E=L
    elif kind=="rectangle": W=L*rng.uniform(.3,.7); P=np.array([[0,0],[L,0],[L,W],[0,W]]); E=L
    elif kind=="ribbon":                                                     # two parallel edges, ragged ends
        W=L*rng.uniform(.3,.6); m=7; e=lambda x0,s: [(x0+s*rng.uniform(.02,.2)*L,y) for y in np.linspace(0,W,m)[1:-1]]; r=e(L,1); l=e(0,-1); P=np.array([(0,0),(L,0),*r,(L,W),(0,W),*l[::-1]]); E=L
    elif kind=="one edge":                                                   # one straight side, the rest curved
        t=np.linspace(0,np.pi,60); h=L*rng.uniform(.45,.8); P=np.column_stack([L/2+L/2*np.cos(t)*(1+.12*np.sin(3*t)),h*np.sin(t)*(1+.15*np.sin(2*t+1))]); P=np.vstack([P,[[0,0],[L,0]]]); E=L
    else: P=blob(rng,L/2); E=0
    a=rng.uniform(0,2*np.pi); P=(P-P.mean(0))@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]); return P,E,(W if kind in("square","rectangle","ribbon") else 0)
def scene(rng,bg,kinds,size,blur=1.0,noise=2.5,contrast=None):
    H,W=900,1400; img=np.ones((H,W,3),np.float32)*np.float32(bg); T=[]
    for i,k in enumerate(kinds):
        cx,cy=140+(i%5)*280+rng.uniform(-15,15),150+(i//5)*300+rng.uniform(-15,15); P,E,w=make(rng,k,size); Q=P+[cx,cy]; m=np.zeros((240*SS,240*SS),np.uint8); x0,y0=int(cx)-120,int(cy)-120
        cv2.fillPoly(m,[np.rint((Q-[x0,y0]+.5)*SS*16).astype(np.int32)],255,cv2.LINE_AA,4); m=cv2.resize(m,(240,240),interpolation=cv2.INTER_AREA).astype(np.float32)/255; c=np.float32(contrast or (-14,-16,-12))*rng.uniform(.9,1.6)
        x1,y1=max(0,x0),max(0,y0); sl=m[y1-y0:min(H,y0+240)-y0,x1-x0:min(W,x0+240)-x0]; img[y1:y1+sl.shape[0],x1:x1+sl.shape[1]]+=sl[...,None]*c; T.append((k,Q.mean(0),abs(cv2.contourArea(Q.astype(np.float32))),E,w))
    yy,xx=np.mgrid[0:H,0:W]; img=cv2.GaussianBlur(img,(0,0),blur)*(1-.1*(((xx-W/2)/(W/2))**2+((yy-H/2)/(H/2))**2)/2)[...,None]; return np.clip(img+rng.normal(0,noise,img.shape),0,255).astype(np.uint8),T
if __name__=="__main__":
    K=["square","rectangle","ribbon","one edge","curved"]; pl=fh.FlakeHunterPipeline(fh.DetectionConfig(min_flake_area=80),tempfile.mkdtemp()); rng=np.random.default_rng(0)
    for size in (20,40,90):
        for name,kw in (("purple",dict(bg=BG["purple"])),("blue, out of focus",dict(bg=BG["blue"],blur=1.8))):
            R={k:[] for k in K}; A=[];ER=[];GW=[]; lost=0; ms=[]
            for _ in range(5):
                im,T=scene(rng,kinds=K*3,size=size,**kw); pl.process_frame(im); F=pl._last_flakes
                for k,c,a,E,w in T:
                    f=next((f for f in F if cv2.pointPolygonTest(f.contour,tuple(map(float,c)),True)>-3),None)
                    if f is None: lost+=1; continue
                    t=time.time(); s=S.measure(im,f.contour); ms.append(time.time()-t); A.append(s.area/a); R[k].append((s.straight>=.7*E if E else s.straight>=.7*size, s.pair is not None and s.pair[2]>=.6*(E or size), s.kind))
                    if E: ER.append(s.straight/E)
                    if w and s.pair and k!="square": GW.append(s.pair[3]/w if k=="ribbon" or abs(s.pair[3]/w-1)<.5 else np.nan)
            f=lambda k,i: f"{100*np.mean([bool(r[i]) for r in R[k]]):.0f}%" if R[k] else "-"; kind=lambda k,w: f"{100*np.mean([r[2] in w for r in R[k]]):.0f}%"
            print(f"{size:3d} px {name:19s} lost {lost:2d} | area x{np.median(A):.2f} ({np.percentile(A,10):.2f}-{np.percentile(A,90):.2f}) edge x{np.median(ER):.2f} gap x{np.nanmedian(GW):.2f} | long straight edge: "+", ".join(f"{k} {f(k,0)}" for k in K)+" | parallel: "+", ".join(f"{k} {f(k,1)}" for k in K)+f" | box: square {kind('square',('square','rectangle'))} rect {kind('rectangle',('square','rectangle'))} ribbon {kind('ribbon',('square','rectangle'))} one {kind('one edge',('square','rectangle'))} curved {kind('curved',('square','rectangle'))} | {1000*np.median(ms):.0f} ms")
