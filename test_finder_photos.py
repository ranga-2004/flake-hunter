"""
Find turned, zoomed, blurred, dim and dusty views on a map made of real graphene photos, and reject views of
a different wafer. The photos are turned by the computer; this is not a wafer that was really put back.
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import time
import cv2, numpy as np
from wafer import WaferFinder
folder=next((p for p in (ROOT.parent/"2DMatGMM-main",ROOT.parent/"2DMatGMM",ROOT/"2DMatGMM-main",Path(os.environ.get("LOCALAPPDATA","."))/"Programs"/"2DMatGMM-main") if (p/"demo"/"images").is_dir()),None)
if folder is None: sys.exit("Needs the example photos of 2DMatGMM: download github.com/Jaluus/2DMatGMM and unzip it next to this folder.")
ims=[cv2.imread(str(f)) for f in sorted((folder/"demo"/"images").glob("*.jpg"))]; mk=lambda L: cv2.vconcat([cv2.hconcat(L[:2]),cv2.hconcat(L[2:])])
A,Z=mk([ims[i] for i in (0,2,4,6)]),mk([ims[i] for i in (1,3,5,7)])
def view(chip,rng,ang,scale=1.0,W=960,H=720):
    H0,W0=chip.shape[:2]; r=int(np.hypot(W,H)/2/scale)+5; cx,cy=rng.integers(r,W0-r),rng.integers(r,H0-r)
    M=cv2.getRotationMatrix2D((float(cx),float(cy)),ang,scale); M[:,2]+=[W/2-cx,H/2-cy]
    v=cv2.warpAffine(chip,M,(W,H),flags=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    yy,xx=np.mgrid[0:H,0:W]; vig=1-.12*(((xx-W/2)/(W/2))**2+((yy-H/2)/(H/2))**2)/2                    # lamp stays put while the wafer turns
    v=np.clip(v*vig[...,None]*rng.uniform(.9,1.1)+rng.normal(0,3,v.shape),0,255).astype(np.uint8)
    return v,M,(cx,cy)
t=time.time(); F=WaferFinder(A); print("map",A.shape[1],"x",A.shape[0],"|",len(F.xy),"points in %.1fs"%(time.time()-t))
def spoil(v,rng,blur,gain,noise,dust):
    v=cv2.GaussianBlur(v,(0,0),blur) if blur else v; v=v.astype(np.float32)*gain*rng.uniform(.95,1.05,3)
    for _ in range(dust): cv2.circle(v,(int(rng.integers(0,v.shape[1])),int(rng.integers(0,v.shape[0]))),int(rng.integers(2,9)),(20,20,25),-1)
    return np.clip(v+rng.normal(0,noise,v.shape),0,255).astype(np.uint8)
def test(name,src,want,scale=1.0,n=30,**k):
    rng=np.random.default_rng(5); ok=wrong=0; P=[]; T=[]; Q=[]
    for i in range(n):
        v,M,c=view(src,rng,float(rng.uniform(0,360)),scale); v=spoil(v,rng,**k); t=time.time(); r=F.find(cv2.cvtColor(v,cv2.COLOR_BGR2GRAY)); T.append(time.time()-t)
        if r is None: continue
        p=r["T"]@[480,360,1]; e=np.hypot(p[0]-c[0],p[1]-c[1]); Q.append(r["match"])
        if want and e<40: ok+=1; P.append(e)
        else: wrong+=1
    print(f"{name:46s} found {ok:2d}/{n}  wrong {wrong}  error {np.median(P) if P else 0:.1f} px  {1000*np.median(T):.0f} ms  match {min(Q) if Q else 0:.2f}-{max(Q) if Q else 0:.2f}")
base=dict(blur=0,gain=1,noise=3,dust=0)
test("same conditions",A,True,**base); test("slightly out of focus (blur 1.5)",A,True,**{**base,"blur":1.5}); test("clearly out of focus (blur 3)",A,True,**{**base,"blur":3})
test("lamp 35% dimmer, noisier",A,True,**{**base,"gain":.65,"noise":6}); test("40 new dust spots",A,True,**{**base,"dust":40})
test("zoomed in 1.25x",A,True,scale=1.25,**base); test("zoomed out 0.8x",A,True,scale=.8,**base); test("all of it: blur 1.5, dim, noisy, 40 dust",A,True,blur=1.5,gain=.7,noise=6,dust=40)
test("A DIFFERENT WAFER (should find nothing)",Z,False,n=110,**base)
