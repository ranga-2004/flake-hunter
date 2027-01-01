"""
Scan once, bookmark, save, close. Later: open the wafer, put it back any way round, go to each flake.
Uses the simulated microscope of Demo mode. Pass angles to try, e.g.  py tests/test_saved_wafer.py 0 90 137
"""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import math, tempfile, time
os.environ["QT_QPA_PLATFORM"]="offscreen"; 
import numpy as np, mosaic_builder as mb, stage_control as stg
from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtTest import QTest
QMessageBox.question=staticmethod(lambda *a,**k: QMessageBox.StandardButton.Yes); QMessageBox.warning=staticmethod(lambda *a,**k: print("WARN",a[2]))
app=QApplication(sys.argv); TMP=tempfile.mkdtemp(); W=os.path.join(TMP,"my wafer.wafer")
def wait(c,t):
    e=time.time()+t
    while time.time()<e and not c(): QTest.qWait(30)
    return c()
def window():
    w=mb.MainWindow(os.path.join(TMP,"s"),{"kind":"sim"}); w.resize(1440,900); w.show(); wait(lambda: w.last_frame is not None,5); return w
# --- day 1: scan, detect, bookmark, save ---
win=window(); sim,st=win.sim,win.stage; st.speed=1e6; world=sim.world
A=(1000/(sim.um_world*sim.s))*np.array([[np.cos(sim.rot),np.sin(sim.rot)],[-np.sin(sim.rot),np.cos(sim.rot)]])@np.diag([1,-1]); win.scan_tab.A=A; last=None
for p in stg.plan_grid((0.3,0.3),(sim.w_mm-.3,sim.h_mm-.3),A,(sim.fw,sim.fh),0.30)[0]:
    st.move_to(*p); f=sim.render(); win.canvas.add_frame(f,hint=None if last is None else A@(np.array(p)-last),stage_xy=p); last=np.array(p)
ht=win.hunt_tab; ht._run_detection(); pick=sorted(ht._flakes,key=lambda f:f.centroid)[4::9][:8]
for f in pick: ht.toggle_bookmark(f)
# where each bookmarked flake really is on the chip (chip pixels), from the scan's own stage positions
nav=win.nav_tab; to_mm=nav._map_fn(True); ox,oy=win.canvas.get_offset(); chip={}
for f in pick:
    x,y=to_mm(f.centroid[0]+ox,f.centroid[1]+oy); chip[f.flake_id]=np.array([x*1000/sim.um_world,(sim.h_mm-y)*1000/sim.um_world])
t=time.time(); assert ht.save_wafer(W); print(f"day 1: {win.canvas.frame_count} tiles, {len(ht._flakes)} flakes, {len(ht._bookmarks)} bookmarks | saved {os.path.getsize(W)/1e6:.0f} MB in {time.time()-t:.1f}s |",win.windowTitle())
n0=len(ht._flakes); win.close()
# --- day 2: new session, wafer put back turned ---
rng=np.random.default_rng(3); tot=good=0; T=[]
for ang in [float(x) for x in sys.argv[1:]] or (0,3,48,90,137,180,221,315):
    win=window(); sim,st=win.sim,win.stage; st.speed=40; ht,nav=win.hunt_tab,win.nav_tab; sim.put_back(ang,float(rng.uniform(-.3,.3)),float(rng.uniform(-.3,.3)))
    st.move_to(sim.w_mm/2+float(rng.uniform(-.6,.6)),sim.h_mm/2+float(rng.uniform(-.5,.5))); wait(st.is_idle,5); QTest.qWait(150)
    t=time.time(); assert ht.open_wafer(W); assert win.tabs.currentWidget() is nav
    found=wait(lambda: nav._state=="LOCKED",12); dt=time.time()-t; hops=0
    while not found and hops<6:                                   # nothing to see here: move on, as a person would
        st.move_to(sim.w_mm/2+float(rng.uniform(-1.2,1.2)),sim.h_mm/2+float(rng.uniform(-1,1))); hops+=1; found=wait(lambda: nav._state=="LOCKED",4)
    if not found: print(f"turned {ang:3.0f}: NOT FOUND"); win.close(); continue
    T.append(dt); assert len(ht._flakes)==n0 and [b.flake_id for b in ht._bookmarks]==[f.flake_id for f in pick]
    if win.scan_tab.A is None: print("no calibration")
    ok=0
    for i,g in enumerate(nav._targets()):
        nav._idx=i; nav.btn_drive.click(); QTest.qWait(60); wait(st.is_idle,8); fw,fh=win.canvas.frame_wh and (sim.fw,sim.fh)
        wait(lambda: nav._state=="LOCKED" and math.hypot(g["mx"]-nav._pos[0]-fw/2,g["my"]-nav._pos[1]-fh/2)<nav.ARRIVED_PX,2.5)
        # is the right flake really in the middle of the live view? (checked on the chip itself)
        x,y=st.position(); v=np.array([x*1000/sim.um_world,(sim.h_mm-y)*1000/sim.um_world,1.0]); c=(np.linalg.inv(sim._place)@v)[:2]
        e=np.hypot(*(c-chip[g["flake_id"]]))/sim.s; ok+= e < nav.ARRIVED_PX
        if e>=nav.ARRIVED_PX: print(f"   MISS #{i} {g['thickness_class']}: {e:.0f} px off, state {nav._state}, stage {np.round(st.position(),2)} of {sim.w_mm}x{sim.h_mm}, live pair {nav._live_pair}, map says", None if nav._pos is None else round(math.hypot(g["mx"]-nav._pos[0]-fw/2,g["my"]-nav._pos[1]-fh/2)), win._sb.currentMessage()[:90])
    tot+=len(pick); good+=ok; print(f"turned {ang:3.0f} deg: found in {dt:.1f}s{' after moving '+str(hops)+'x' if hops else ''} | drove to the right flake {ok}/{len(pick)} | {win._sb.currentMessage()[:0]}{'map turned' if win.canvas.base is not None else 'map as it was'}")
    win.close()
print(f"TOTAL: right flake in view {good}/{tot}; time to find the wafer: median {np.median(T):.1f}s, slowest {max(T):.1f}s")
