"""
Scan a whole simulated 1-inch wafer, save it, put it back turned, find it and drive to the bookmarked flakes.
"""
import os, sys, math, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
os.environ["QT_QPA_PLATFORM"]="offscreen"
import numpy as np, cv2, mosaic_builder as mb, stage_control as stg, wafer as wf
from collections import Counter
from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtTest import QTest
asked=[]; QMessageBox.question=staticmethod(lambda *a,**k: (asked.append(a[1]), QMessageBox.StandardButton.Yes)[1]); QMessageBox.warning=staticmethod(lambda *a,**k: print("WARN",a[2])); QMessageBox.information=staticmethod(lambda *a,**k: None)
app=QApplication(sys.argv); TMP=tempfile.mkdtemp(); P=os.path.join(TMP,"round.wafer")
def ok(n,c,m=""): print(("PASS " if c else "FAIL ")+n,m)
def wait(c,t):
    e=time.time()+t
    while time.time()<e and not c(): QTest.qWait(30)
    return c()
t0=time.time(); win=mb.MainWindow(os.path.join(TMP,"s"),{"kind":"sim","round":True}); win.resize(1440,860); win.show(); sim,st=win.sim,win.stage; sc,ht,nav=win.scan_tab,win.hunt_tab,win.nav_tab; wait(lambda: win.last_frame is not None,8); print("wafer made in %.1fs, %.0f MB"%(time.time()-t0,sim.world.nbytes/1e6))
st.move_to(sim.w_mm/2+1,sim.h_mm/2+.6); wait(st.is_idle,5); QTest.qWait(200); sc.btn_cal.click(); wait(lambda: sc._state=="idle",40); ok("calibrates at low zoom",sc.A is not None,sc.lbl_cal.text())
sc.cmb_shape.setCurrentIndex(1); c=sim.w_mm/2
for a in (20,140,250): st.move_to(c+12.7*math.cos(math.radians(a)),c+12.7*math.sin(math.radians(a))); wait(st.is_idle,5); sc.btn_a.click()
ok("three edge points give the size",abs(2*sc.disc_mm[2]-25.4)<.05,sc.lbl_b.text()); print("   plan:",sc.lbl_plan.text().replace("\n"," | ")); st.speed=60; sc.spn_settle.setValue(60)
t=time.time(); sc.btn_run.click(); fin=wait(lambda: sc._state=="idle",170); print("   scan",fin,sc.lbl_run.text(),"%.0fs"%(time.time()-t),win.canvas.get_mosaic().shape)
# is every tile where it belongs?
H=win.canvas._H_abs; S=win.canvas._stage_xy; M=stg.fit_affine([s for s in S],[h[:2,2]+[480,360] for h in H]); e=[np.hypot(*(M@[*s,1]-h[:2,2]-[480,360])) for s,h in zip(S,H)]; ok("tiles placed",len(H)==len(sc._plan) and max(e)<12,f"{len(H)} tiles, worst {max(e):.1f} px off")
win.tabs.setCurrentWidget(ht); QTest.qWait(50); (ht._flakes or ht._run_detection()); x,y,r,mm=win.canvas.disc; ox,oy=win.canvas.get_offset(); far=[f for f in ht._flakes if math.hypot(f.centroid[0]+ox-x,f.centroid[1]+oy-y)>r]
ok("finds flakes, and nothing beside the wafer",len(ht._flakes)>120 and not far,f"{len(ht._flakes)} {dict(Counter(f.thickness_class for f in ht._flakes))}; rim: {sum(math.hypot(f.centroid[0]+ox-x,f.centroid[1]+oy-y)>r-12 for f in ht._flakes)}")
pick=sorted(ht._flakes,key=lambda f:-f.area)[3:60:8]; [ht.toggle_bookmark(f) for f in pick]; to=nav._map_fn(True); chip={}; D=[]
for f in pick:
    s=np.array(to(f.centroid[0]+ox,f.centroid[1]+oy)); chip[f.flake_id]=np.array([s[0]*1000/sim.um_world,(sim.h_mm-s[1])*1000/sim.um_world]); q=np.array(win.canvas.from_centre(f.centroid[0]+ox,f.centroid[1]+oy)); D.append(abs(np.hypot(*q)-np.hypot(*(s-[c,c]))))
ok("distance from the wafer's centre is right",max(D)<.05,f"worst {1000*max(D):.0f} µm off"); before={p["flake_id"]:win.canvas.from_centre(p["mx"],p["my"]) for p in win.canvas.flake_pins}
ht.save_wafer(P); ht.dirty=False; win.close()
win=mb.MainWindow(os.path.join(TMP,"s"),{"kind":"sim","round":True}); win.resize(1440,860); win.show(); sim,st=win.sim,win.stage; st.speed=60; ht,nav=win.hunt_tab,win.nav_tab; sim.put_back(205,.6,-.4); st.move_to(c+2,c-1); wait(lambda: win.last_frame is not None,8); QTest.qWait(300); ht.open_wafer(P)
t=time.time(); f=wait(lambda: nav._state=="LOCKED",25); h=0
while not f and h<5: h+=1; st.move_to(c+3*math.cos(h*1.3),c+3*math.sin(h*1.3)); f=wait(lambda: nav._state=="LOCKED",6)
ok("found again, turned by 205 degrees",f,"%.1fs, moved %d times"%(time.time()-t,h)); after={p["flake_id"]:win.canvas.from_centre(p["mx"],p["my"]) for p in win.canvas.flake_pins}; ok("positions from the centre don't change when the map turns",set(before)==set(after) and max(math.dist(before[k],after[k]) for k in before)<.02,f"worst {1000*max(math.dist(before[k],after[k]) for k in before):.0f} µm over {len(before)} flakes")
good=0
for i,g in enumerate(nav._targets()):
    nav._idx=i; nav.btn_drive.click(); QTest.qWait(60); wait(st.is_idle,8); wait(lambda: nav._state=="LOCKED" and math.hypot(g["mx"]-nav._pos[0]-480,g["my"]-nav._pos[1]-360)<60,2.5); x,y=st.position(); v=np.linalg.inv(sim._place)@[x*1000/sim.um_world,(sim.h_mm-y)*1000/sim.um_world,1]; good+=np.hypot(*(v[:2]-chip[g["flake_id"]]))<60
ok("drives to the right flakes",good==len(pick),f"{good}/{len(pick)}"); nav._show(nav._targets()); QTest.qWait(300); ht.dirty=False; win.close()
