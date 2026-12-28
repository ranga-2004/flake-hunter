"""
mosaic_builder.py  v5 — Flake Hunter GUI (PyQt6)
================================================
Run:
    py mosaic_builder.py               # or double-click RUN.bat

Workflow:
    1. Pick an image source: a screen region (LCmicroscope or any viewer),
       a USB camera, the Demo (simulated microscope + motorised stage), or
       Images only (open photos / tiles from disk).
    2. Build a mosaic: MAP (move the stage by hand; Space or Auto-add) or
       AUTO SCAN (motorised stage: calibrate, set two corners, Start).
    3. HUNT FLAKES: detect, click flakes to bookmark them, save targets.
    4. NAVIGATE: arrow to each bookmark, or drive a motorised stage there.

Files: mosaic_builder.py (GUI), flake_hunter.py (detection engines),
       stage_control.py (stage drivers + demo simulator),
       flake_dl.py (train / evaluate / export the deep-learning detector) — keep them together.

Install:
    py -m pip install PyQt6 opencv-python numpy dxcam pyserial
    (dxcam: screen capture · pyserial: GRBL stage — both optional)
"""

from __future__ import annotations
import os, sys, cv2, numpy as np, json, csv, time, argparse
from pathlib import Path
from datetime import datetime
from typing import Optional
from dataclasses import dataclass

# ── Qt ────────────────────────────────────────────────────────────────────────
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QHBoxLayout, QVBoxLayout, QGridLayout, QGroupBox, QStatusBar,
    QFileDialog, QMessageBox, QSlider, QCheckBox, QSplitter,
    QScrollArea, QProgressBar, QToolBar, QTabWidget, QFrame,
    QSizePolicy, QSpacerItem, QComboBox, QSpinBox,
)
from PyQt6.QtCore  import Qt, QTimer, QThread, pyqtSignal, QSize
from PyQt6.QtGui   import (QIcon, QImage, QPixmap, QAction, QFont, QColor,
                            QPainter, QPen, QGuiApplication)

# ── Detection ─────────────────────────────────────────────────────────────────
try:
    from flake_hunter import (
        DetectionConfig, FlakeHunterPipeline, FlakeSegmenter,
        draw_flake_overlay, Flake, THICKNESS_COLORS, GmmEngine, OnnxSegmenter,
    )
    _HUNTER_OK = True
except ImportError:
    _HUNTER_OK = False
    print("[Warning] flake_hunter.py not found — detection disabled.")

# ── Motorised stage + demo simulator (optional module) ──────────────────────────
try:
    import stage_control as stg
    _STAGE_OK = True
except ImportError:
    stg = None
    _STAGE_OK = False
    print("[Warning] stage_control.py not found — Auto Scan and Demo mode disabled.")

VERSION = "5.7"          # shown in the window title
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


CLASS_ORDER=["1L","2L","3L","4L","5L","monolayer","thin","thick","bulk"]          # thinnest first


def badge(cls: str) -> str:
    """The class name on its own colour, as HTML, matching the labels on the map."""
    b,g,r=(THICKNESS_COLORS.get(cls,(150,150,150)) if _HUNTER_OK else (150,150,150)); dark=b+g+r<300
    return (f"<span style='background-color:#{r:02x}{g:02x}{b:02x}; color:{'#ffffff' if dark else '#101010'};'>"
            f"<b>&nbsp;{cls}&nbsp;</b></span>")


def find_gmm_repo() -> Optional[str]:
    """A 2DMatGMM download in the usual places, so the app needn't ask for it."""
    here=Path(__file__).resolve().parent; roots=[here.parent, here.parent.parent, here]
    if os.environ.get("LOCALAPPDATA"): roots.append(Path(os.environ["LOCALAPPDATA"])/"Programs")
    for r in roots:
        for n in ("2DMatGMM-main","2DMatGMM"):
            if (r/n/"GMMDetector").is_dir(): return str(r/n)
    return None


def imread_any(path) -> Optional[np.ndarray]:
    """cv2.imread that also works for non-ASCII Windows paths; returns BGR uint8."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


# ── Screen capture — dxcam (GPU, fast) preferred, mss as fallback ─────────────
try:
    import dxcam as _dxcam
    _DXCAM_OK = True
except ImportError:
    _DXCAM_OK = False

try:
    import mss as _mss
    _MSS_OK = True
except ImportError:
    _MSS_OK = False

_CAPTURE_OK = _DXCAM_OK or _MSS_OK


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class MosaicConfig:
    max_mosaic_dim:       int   = 10000   # cap on canvas width/height (memory guard)
    orb_n_features:       int   = 4000
    min_match_count:      int   = 10
    ransac_reproj_thr:    float = 3.5
    min_shift_px:         float = 20.0
    use_phase_fallback:   bool  = True
    phase_max_shift_frac: float = 0.90    # max |shift| per axis, as a fraction of the frame
    phase_min_overlap:    float = 0.10    # min overlap area (fraction of frame) for a phase match
    phase_min_ncc:        float = 0.20    # min normalised correlation on the overlap to accept
    motion_threshold:     float = 8.0
    still_frames_needed:  int   = 3
    motion_border_frac:   float = 0.10
    auto_add_interval_s:  float = 3.5
    overlap_hint_frac:    float = 0.35
    pyramid_levels:       int   = 4
    canvas_margin_px:     int   = 64


# ══════════════════════════════════════════════════════════════════════════════
# FRAME REGISTRAR
# ══════════════════════════════════════════════════════════════════════════════

def robust_clip(x: np.ndarray, k: float = 4.0) -> np.ndarray:
    """Clip a zero-mean float image to ±k robust standard deviations (in place)."""
    s = 1.4826 * float(np.median(np.abs(x[::2, ::2]))) + 1e-6
    return np.clip(x, -k*s, k*s, out=x)


class FrameRegistrar:
    """
    Registration for a translating microscope stage.

    orb()   – ORB features vs. the mosaic around the previous frame, fitted with a
              similarity transform (translation + tiny rotation; no perspective,
              which a stage move can't produce and which warps tiles when fitted).
    phase() – fallback for low-texture substrate: phase correlation vs. the
              previous frame. Every candidate shift is checked with normalised
              cross-correlation on the real overlap, so fixed-pattern artefacts
              (vignetting, sensor dust) can't win.
    """
    def __init__(self, cfg: MosaicConfig):
        self.cfg     = cfg
        self.orb_det = cv2.ORB_create(nfeatures=cfg.orb_n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    @staticmethod
    def _sane(A) -> bool:
        if A is None or not np.all(np.isfinite(A)): return False
        s = np.hypot(A[0,0], A[1,0])                       # magnification is fixed
        if not (0.95 < s < 1.05): return False
        if abs(np.degrees(np.arctan2(A[1,0], A[0,0]))) > 5.0: return False
        return True

    def orb(self, ref_gray, new_gray):
        """3x3 transform new-frame px -> ref px, or None."""
        kp1,des1 = self.orb_det.detectAndCompute(ref_gray, None)
        kp2,des2 = self.orb_det.detectAndCompute(new_gray, None)
        if des1 is None or des2 is None: return None
        if len(kp1) < self.cfg.min_match_count or len(kp2) < self.cfg.min_match_count: return None
        raw  = self.matcher.knnMatch(des2, des1, k=2)
        good = [p[0] for p in raw if len(p) == 2 and p[0].distance < 0.75*p[1].distance]
        if len(good) < self.cfg.min_match_count: return None
        src = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=self.cfg.ransac_reproj_thr)
        if A is None or inl is None or int(inl.sum()) < self.cfg.min_match_count: return None
        if not self._sane(A): return None
        # A stage move is a pure translation in the image: use the inliers' median
        # displacement (more accurate than letting rotation/scale absorb noise).
        k = inl.ravel().astype(bool)
        t = np.median(dst.reshape(-1,2)[k] - src.reshape(-1,2)[k], axis=0)
        H = np.eye(3, dtype=np.float64); H[0,2], H[1,2] = float(t[0]), float(t[1])
        return H

    _tapers: dict = {}

    @classmethod
    def _taper(cls, h, w, m=24):
        """1 inside, cosine fall-off to 0 over m px at the borders."""
        key = (h, w, m)
        if key not in cls._tapers:
            def ramp(n):
                r = np.ones(n, np.float32); k = min(m, n // 4)
                if k > 0:
                    t = (0.5 - 0.5*np.cos(np.linspace(0, np.pi, k))).astype(np.float32)
                    r[:k] = t; r[-k:] = t[::-1]
                return r
            cls._tapers[key] = np.outer(ramp(h), ramp(w))
        return cls._tapers[key]

    @classmethod
    def _bandpass(cls, g):
        # The taper matters: a vignetted frame has its steepest brightness slope at the
        # border, and the band-pass turns that into a border pattern identical in every
        # frame — which correlates at zero shift (false "no movement" / false matches).
        # Clipping at a few robust sigmas stops one high-contrast object (a bulk
        # flake) from dominating the correlation, so many small features decide.
        g  = g.astype(np.float32)
        bp = cv2.GaussianBlur(g, (0,0), 1.0) - cv2.GaussianBlur(g, (0,0), 12.0)
        return bp * cls._taper(*bp.shape)

    @staticmethod
    def _ncc(a, b):
        a = a - a.mean(); b = b - b.mean()
        d = float(np.sqrt(float((a*a).sum()) * float((b*b).sum())))
        return float((a*b).sum()) / d if d > 0 else -1.0

    def phase(self, prev_gray, new_gray, robust=False):
        """
        Shift (dx, dy) such that new-frame pixel p sits at p + (dx, dy) in the
        previous frame, or None if no candidate is convincing.
        robust=True verifies on contrast-clipped images, so one high-contrast object
        that happens to line up can't pass (used for the navigator's global search,
        which tests many unrelated places).
        """
        if not self.cfg.use_phase_fallback or prev_gray.shape != new_gray.shape:
            return None
        h, w = new_gray.shape[:2]
        a = self._bandpass(prev_gray); b = self._bandpass(new_gray)
        av, bv = (robust_clip(a.copy()), robust_clip(b.copy())) if robust else (a, b)
        R = np.fft.rfft2(a) * np.conj(np.fft.rfft2(b))
        R /= np.abs(R) + 1e-9
        r = np.fft.irfft2(R, s=(h, w))
        # top peaks of the correlation surface (non-maximum suppression)
        peaks = []
        for _ in range(8):
            py, px = np.unravel_index(int(np.argmax(r)), r.shape)
            peaks.append((int(py), int(px)))
            r[np.arange(py-4, py+5)[:,None] % h, np.arange(px-4, px+5)[None,:] % w] = -np.inf
        ms = self.cfg.phase_max_shift_frac
        min_area = self.cfg.phase_min_overlap * h * w
        best = None
        for py, px in peaks:                       # each peak is ambiguous mod (w, h)
            for dy in {py, py - h}:
                for dx in {px, px - w}:
                    if abs(dx) > ms*w or abs(dy) > ms*h: continue
                    x0, x1 = max(0, dx), min(w, w + dx)
                    y0, y1 = max(0, dy), min(h, h + dy)
                    if (x1-x0)*(y1-y0) < min_area: continue
                    pa = av[y0:y1:2, x0:x1:2]
                    pb = bv[y0-dy:y1-dy:2, x0-dx:x1-dx:2]
                    c = self._ncc(pa, pb)
                    if best is None or c > best[0]: best = (c, dx, dy)
        if best is None or best[0] < self.cfg.phase_min_ncc:
            return None
        return float(best[1]), float(best[2])


# ══════════════════════════════════════════════════════════════════════════════
# LAPLACIAN PYRAMID BLEND
# ══════════════════════════════════════════════════════════════════════════════

def _gpyr(img, n):
    p = [img.astype(np.float32)]
    for _ in range(n-1): p.append(cv2.pyrDown(p[-1]))
    return p

def _lpyr(img, n):
    gp = _gpyr(img, n); lp = []
    for i in range(n-1):
        ex = cv2.pyrUp(gp[i+1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
        lp.append(gp[i] - ex)
    lp.append(gp[-1]); return lp

def _recon(lp):
    r = lp[-1]
    for i in range(len(lp)-2, -1, -1):
        r = cv2.pyrUp(r, dstsize=(lp[i].shape[1], lp[i].shape[0])) + lp[i]
    return r

def pyr_blend(src, dst, mask, levels=4):
    def _3(x): return x[:,:,np.newaxis] if x.ndim==2 else x
    src=_3(src.astype(np.float32)); dst=_3(dst.astype(np.float32)); mask=_3(mask.astype(np.float32))
    ls=_lpyr(src,levels); ld=_lpyr(dst,levels); gm=_gpyr(mask,levels)
    bl=[]
    for ls_i,ld_i,gm_i in zip(ls,ld,gm):
        ls_i=_3(ls_i); ld_i=_3(ld_i); gm_i=_3(gm_i)
        c=ls_i.shape[2]
        gm3 = np.repeat(gm_i,c,axis=2) if gm_i.shape[2]==1 else gm_i
        bl.append(ls_i*gm3 + ld_i*(1-gm3))
    return np.clip(_recon(bl),0,255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
# MOSAIC CANVAS
# ══════════════════════════════════════════════════════════════════════════════

class MosaicCanvas:
    def __init__(self, cfg: MosaicConfig):
        self.cfg  = cfg
        self._reg = FrameRegistrar(cfg)
        self.flake_pins: list[dict] = []
        self._reset_state()

    def _reset_state(self):
        self._mosaic: Optional[np.ndarray] = None
        self._canvas_h = self._canvas_w = 0
        self._H_abs:  list[np.ndarray] = []
        self._corners: list[np.ndarray] = []
        self._last_gray: Optional[np.ndarray] = None   # previous accepted frame (phase reference)
        self._stage_xy: list = []       # stage position (mm) of each frame, or None (manual capture)
        self.frame_wh: Optional[tuple[int, int]] = None
        self._n = 0
        self.flake_pins = []

    def reset(self): self._reset_state()

    @property
    def frame_count(self): return self._n

    @staticmethod
    def _quad(H, fw, fh):
        c = np.float32([[0,0],[fw,0],[fw,fh],[0,fh]]).reshape(-1,1,2)
        return cv2.perspectiveTransform(c, H).reshape(-1,2)

    def load_image(self, img: np.ndarray):
        """Use one image (an uploaded photo or a saved mosaic) as the whole mosaic."""
        self._reset_state()
        return self.add_frame(img)

    def add_frame(self, frame: np.ndarray, hint=None, stage_xy=None) -> tuple[bool, str]:
        """
        hint: expected view displacement (dx, dy) in px from the previous frame, e.g.
        from a motorised stage. Registration is checked against it, and the frame is
        placed by the hint alone if registration fails — so stage scans leave no gaps.
        """
        ng   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fh,fw = frame.shape[:2]

        if self._mosaic is None:
            # Start with one frame of room on every side; the canvas grows on demand.
            cap = max(self.cfg.max_mosaic_dim, fw, fh)
            cw  = min(3*fw + 2*self.cfg.canvas_margin_px, cap)
            ch  = min(3*fh + 2*self.cfg.canvas_margin_px, cap)
            self._mosaic   = np.zeros((ch,cw,3),dtype=np.uint8)
            self._canvas_h = ch; self._canvas_w = cw
            H0 = np.eye(3,dtype=np.float64); H0[0,2]=(cw-fw)//2; H0[1,2]=(ch-fh)//2
            self._H_abs.append(H0); self._stage_xy.append(stage_xy)
            self._blit(frame, H0, first=True)
            self._last_gray = ng; self._n=1; self.frame_wh=(fw,fh)
            return True, "init"

        H_prev = self._H_abs[-1]
        H_hint = None
        if hint is not None:
            S = np.eye(3,dtype=np.float64); S[0,2], S[1,2] = float(hint[0]), float(hint[1])
            H_hint = H_prev @ S
        H_abs, method = None, "failed"

        # 1) ORB against the mosaic around the expected position
        Hc = H_hint if H_hint is not None else H_prev
        tx,ty  = Hc[0,2], Hc[1,2]
        cx = max(0, int(tx)-fw); cy = max(0, int(ty)-fh)
        cx2= min(self._canvas_w, cx+3*fw); cy2=min(self._canvas_h, cy+3*fh)
        crop = self._mosaic[cy:cy2, cx:cx2] if cx2>cx and cy2>cy else self._mosaic[:0,:0]
        if crop.size:
            cg = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if cv2.countNonZero(cg) >= 1000:
                H_rel = self._reg.orb(cg, ng)
                if H_rel is not None:
                    T = np.eye(3,dtype=np.float64); T[0,2]=cx; T[1,2]=cy
                    H_abs, method = T @ H_rel, "orb"

        # 2) Fallback: phase correlation against the previous frame
        if H_abs is None and self._last_gray is not None:
            t = self._reg.phase(self._last_gray, ng)
            if t is not None:
                S = np.eye(3,dtype=np.float64); S[0,2], S[1,2] = t
                H_abs, method = H_prev @ S, "phase"

        # 3) With a stage hint: reject registrations that disagree, place by the hint
        if H_hint is not None:
            tol = 0.25 * min(fw, fh)
            if H_abs is None or np.hypot(*(self._quad(H_abs,fw,fh).mean(0)
                                           - self._quad(H_hint,fw,fh).mean(0))) > tol:
                H_abs, method = H_hint, "stage"

        if H_abs is None: return False, "failed"

        # Duplicate = the view hasn't moved since the last accepted frame
        d = self._quad(H_abs, fw, fh).mean(axis=0) - self._quad(H_prev, fw, fh).mean(axis=0)
        if np.hypot(*d) < self.cfg.min_shift_px:
            return False, "duplicate"

        shift = self._grow_to_fit(self._quad(H_abs, fw, fh), fw, fh)
        if shift is None: return False, "canvas_full"
        if shift != (0, 0):
            S = np.eye(3,dtype=np.float64); S[0,2], S[1,2] = shift
            H_abs = S @ H_abs

        self._H_abs.append(H_abs); self._stage_xy.append(stage_xy)
        self._blit(frame, H_abs)
        self._last_gray = ng; self._n+=1
        return True, method

    def _grow_to_fit(self, wc, fw, fh):
        """
        Pad the canvas so the quad wc (canvas coords) fits with a margin.
        Returns the (dx, dy) by which existing canvas coordinates moved, or
        None if the canvas would exceed max_mosaic_dim.
        """
        m = self.cfg.canvas_margin_px
        x0, y0 = wc.min(axis=0); x1, y1 = wc.max(axis=0)
        need = [int(np.ceil(m - x0)) if x0 < m else 0,                       # left
                int(np.ceil(m - y0)) if y0 < m else 0,                       # top
                int(np.ceil(x1 + m - self._canvas_w)) if x1 > self._canvas_w - m else 0,
                int(np.ceil(y1 + m - self._canvas_h)) if y1 > self._canvas_h - m else 0]
        if not any(need): return (0, 0)
        cap = max(self.cfg.max_mosaic_dim, fw, fh)
        # grow by at least one frame per side so we don't reallocate every frame
        chunk = [max(n, fw) if n else 0 for n in need[0::2]], [max(n, fh) if n else 0 for n in need[1::2]]
        l, r = chunk[0]; t, b = chunk[1]
        if self._canvas_w + l + r > cap or self._canvas_h + t + b > cap:
            l, t, r, b = need                                               # minimal growth
            if self._canvas_w + l + r > cap or self._canvas_h + t + b > cap:
                return None
        self._mosaic = cv2.copyMakeBorder(self._mosaic, t, b, l, r,
                                          cv2.BORDER_CONSTANT, value=(0,0,0))
        self._canvas_w += l + r; self._canvas_h += t + b
        if l or t:
            S = np.eye(3,dtype=np.float64); S[0,2]=l; S[1,2]=t
            self._H_abs   = [S @ H for H in self._H_abs]
            self._corners = [c + np.float32([l, t]) for c in self._corners]
            for pin in self.flake_pins:
                pin["mx"] += l; pin["my"] += t
        return (l, t)

    def _blit(self, frame, H, first=False):
        # Work only inside the new frame's bounding box (not the whole canvas).
        fh,fw = frame.shape[:2]
        wc = self._quad(H, fw, fh)
        self._corners.append(wc)
        x0 = max(0, int(np.floor(wc[:,0].min()))-2); y0 = max(0, int(np.floor(wc[:,1].min()))-2)
        x1 = min(self._canvas_w, int(np.ceil(wc[:,0].max()))+2)
        y1 = min(self._canvas_h, int(np.ceil(wc[:,1].max()))+2)
        if x1 <= x0 or y1 <= y0: return
        T  = np.eye(3,dtype=np.float64); T[0,2]=-x0; T[1,2]=-y0
        Hr = T @ H; size = (x1-x0, y1-y0)
        warped = cv2.warpPerspective(frame, Hr, size, flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT)
        wm = cv2.warpPerspective(np.full((fh,fw),255,np.uint8), Hr, size,
                                 flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        roi = self._mosaic[y0:y1, x0:x1]                    # view into the canvas
        if first:
            roi[wm>0] = warped[wm>0]; return
        em = (roi.max(axis=2)>0).astype(np.uint8)*255       # existing content
        ov = cv2.bitwise_and(wm, em)
        no = cv2.bitwise_and(wm, cv2.bitwise_not(em))
        roi[no>0] = warped[no>0]
        if cv2.countNonZero(ov) == 0: return
        ys,xs = np.where(ov>0)
        bx0,bx1 = max(0,xs.min()-4), min(roi.shape[1],xs.max()+5)
        by0,by1 = max(0,ys.min()-4), min(roi.shape[0],ys.max()+5)
        dn = cv2.distanceTransform(wm, cv2.DIST_L2, 3)
        de = cv2.distanceTransform(em, cv2.DIST_L2, 3)
        bw = (dn/(dn+de+1e-6))[by0:by1, bx0:bx1]
        sc = warped[by0:by1, bx0:bx1]
        dc = roi[by0:by1, bx0:bx1].copy()
        try:
            roi[by0:by1, bx0:bx1] = pyr_blend(sc, dc, bw, self.cfg.pyramid_levels)
        except Exception:
            bw3 = bw[:,:,np.newaxis]
            roi[by0:by1, bx0:bx1] = (sc*bw3 + dc*(1-bw3)).astype(np.uint8)

    def get_mosaic(self) -> np.ndarray:
        if self._mosaic is None: return np.zeros((200,400,3),np.uint8)
        if not self._corners: return self._mosaic.copy()
        pts = np.vstack(self._corners)
        x0=max(0,int(pts[:,0].min())-10); y0=max(0,int(pts[:,1].min())-10)
        x1=min(self._canvas_w,int(pts[:,0].max())+10)
        y1=min(self._canvas_h,int(pts[:,1].max())+10)
        return self._mosaic[y0:y1, x0:x1].copy()

    def get_offset(self) -> tuple[int,int]:
        if not self._corners: return 0,0
        pts = np.vstack(self._corners)
        return max(0,int(pts[:,0].min())-10), max(0,int(pts[:,1].min())-10)

    def draw_overlay(self, mosaic: np.ndarray, show_grid=True, pins=None) -> np.ndarray:
        out = mosaic.copy(); ox,oy = self.get_offset()
        k = max(1.0, max(out.shape[:2]) / 1500.0); t = max(1, int(round(k)))
        if show_grid:
            for c in self._corners:
                pts = (c - np.array([ox,oy])).astype(np.int32)
                cv2.polylines(out,[pts],True,(55,55,75),t)
        PAL=THICKNESS_COLORS if _HUNTER_OK else {}
        for pin in (self.flake_pins if pins is None else pins):
            col=PAL.get(pin.get("thickness_class",""), (200,200,200))
            mx=pin["mx"]-ox; my=pin["my"]-oy
            if 0<=mx<out.shape[1] and 0<=my<out.shape[0]:
                cv2.circle(out,(mx,my),int(7*k),col,-1)
                cv2.circle(out,(mx,my),int(9*k),(255,255,255),t)
                if pin.get("bookmarked"):
                    cv2.circle(out,(mx,my),int(14*k),(0,0,255),2*t)
        return out

    def project_flake(self, frame_idx, cx, cy, **meta):
        if frame_idx>=len(self._H_abs): return cx,cy
        H=self._H_abs[frame_idx]
        pm=cv2.perspectiveTransform(np.float32([[[cx,cy]]]),H)[0][0]
        pin={"frame_idx":frame_idx,"mx":int(pm[0]),"my":int(pm[1]),"cx_frame":cx,"cy_frame":cy}
        pin.update(meta); self.flake_pins.append(pin)
        return int(pm[0]),int(pm[1])


# ══════════════════════════════════════════════════════════════════════════════
# MOTION GUARD
# ══════════════════════════════════════════════════════════════════════════════

class MotionGuard:
    """
    'Still' needs both, for `hist` consecutive frames:
      • score: 95th-percentile frame difference < thr (catches focus/lighting changes)
      • shift: image displacement between frames, measured by phase correlation at
               1/4 scale, <= max_shift px. The difference score alone is blind to a
               stage move over bare substrate, where almost no pixel changes.
    """
    def __init__(self, thr=8.0, hist=3, bfrac=0.10, pct=95.0, max_shift=3.0):
        self._thr=thr; self._hn=hist; self._bf=bfrac; self._pct=pct; self._max_shift=max_shift
        self._prev=None; self._prev_small=None; self._h: list[bool]=[]
        self.last_score=0.0; self.last_shift: Optional[float]=None
        self._reg=FrameRegistrar(MosaicConfig())

    def _inner(self,g):
        if self._bf<=0: return g
        h,w=g.shape; dy,dx=max(1,int(h*self._bf)),max(1,int(w*self._bf))
        return g[dy:h-dy, dx:w-dx]

    def is_still(self,frame)->bool:
        g=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); i=self._inner(g)
        h,w=g.shape
        small=cv2.resize(g,(max(8,w//4),max(8,h//4)),interpolation=cv2.INTER_AREA)
        if self._prev is None:
            self._prev=g; self._prev_small=small; return False
        pi=self._inner(self._prev)
        if pi.shape!=i.shape: pi=cv2.resize(pi,(i.shape[1],i.shape[0]))
        s=float(np.percentile(cv2.absdiff(i[::2,::2],pi[::2,::2]),self._pct))
        shift=None
        if self._prev_small.shape==small.shape:
            t=self._reg.phase(self._prev_small, small)
            if t is not None: shift=4.0*float(np.hypot(*t))
        self.last_score=s; self.last_shift=shift
        self._h.append(s<self._thr and (shift is None or shift<=self._max_shift))
        if len(self._h)>self._hn: self._h.pop(0)
        self._prev=g; self._prev_small=small
        return len(self._h)==self._hn and all(self._h)


# ══════════════════════════════════════════════════════════════════════════════
# CAMERA THREAD
# ══════════════════════════════════════════════════════════════════════════════

class CameraThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    error       = pyqtSignal(str)

    def __init__(self, source, region=None, index=0, sim=None):
        """source: 'screen' (region of the desktop), 'camera' (OpenCV device index)
        or 'sim' (demo MicroscopeSimulator)."""
        super().__init__(); self.source=source; self.region=region
        self.index=index; self.sim=sim; self._run=True

    def run(self):
        if self.source=="camera": self._run_camera(); return
        if self.source=="sim":    self._run_sim();    return
        if not _CAPTURE_OK:
            self.error.emit(
                "No capture backend found.\n"
                "Run:  py -m pip install dxcam")
            return

        if _DXCAM_OK:
            self._run_dxcam()
        else:
            self._run_mss()

    def _run_dxcam(self):
        # dxcam captures directly from GPU framebuffer — no cursor, full res
        r = self.region  # {"left","top","width","height"}
        left   = r["left"]
        top    = r["top"]
        right  = r["left"] + r["width"]
        bottom = r["top"]  + r["height"]
        cam = _dxcam.create(output_color="BGR")
        cam.start(region=(left, top, right, bottom), target_fps=30)
        while self._run:
            frame = cam.get_latest_frame()
            if frame is not None:
                self.frame_ready.emit(np.ascontiguousarray(frame))
            self.msleep(10)
        cam.stop()
        del cam

    def _run_mss(self):
        sct = _mss.MSS()
        while self._run:
            try:
                img = sct.grab(self.region)
                f   = np.ascontiguousarray(np.array(img, np.uint8)[:, :, :3])
                self.frame_ready.emit(f)
            except Exception as e:
                self.error.emit(str(e))
            self.msleep(33)
        sct.close()

    def _run_camera(self):
        # Any camera Windows exposes (USB microscope camera, webcam, capture card)
        backends=([cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform.startswith("win")
                  else [cv2.CAP_ANY])
        cap=None
        for b in backends:
            c=cv2.VideoCapture(self.index, b)
            if c.isOpened(): cap=c; break
            c.release()
        if cap is None:
            self.error.emit(f"Cannot open camera {self.index} — try another index, or close "
                            "programs that are using it"); return
        fails=0
        while self._run:
            ok,f=cap.read()
            if ok and f is not None:
                fails=0
                if f.ndim==2: f=cv2.cvtColor(f,cv2.COLOR_GRAY2BGR)
                self.frame_ready.emit(np.ascontiguousarray(f[:,:,:3]))
            else:
                fails+=1
                if fails==100: self.error.emit(f"Camera {self.index} stopped sending frames")
                self.msleep(30)
        cap.release()

    def _run_sim(self):
        while self._run:
            t=time.time()
            self.frame_ready.emit(self.sim.render())
            self.msleep(max(1, int(66 - 1000*(time.time()-t))))      # ~15 fps

    def stop(self): self._run=False; self.wait()


# ══════════════════════════════════════════════════════════════════════════════
# DISPLAY HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _to_pixmap(img: np.ndarray) -> QPixmap:
    rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB); h,w=rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data,w,h,3*w,QImage.Format.Format_RGB888))


class ScaledLabel(QLabel):
    """QLabel that keeps a pixmap scaled to fit while preserving aspect ratio."""
    mouse_click = pyqtSignal(float, float)   # normalised (0-1, 0-1)

    def __init__(self, placeholder_text=""):
        super().__init__()
        self._pm    = None
        self._placeholder = placeholder_text
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(200,150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#04040a; border:1px solid #1a1a2e; border-radius:3px;")
        if placeholder_text:
            self.setText(placeholder_text)
            self.setStyleSheet(self.styleSheet()+"color:#303050;font-size:13px;")

    def set_image(self, img: np.ndarray):
        if img is None: return
        h, w = img.shape[:2]
        if max(h, w) > 2400:                     # clicks are normalised, so this is safe
            k = 2400.0 / max(h, w)
            img = cv2.resize(img, (max(1, int(w*k)), max(1, int(h*k))), interpolation=cv2.INTER_AREA)
        self._pm = _to_pixmap(img)
        if self._placeholder: self.setText("")
        self._refresh()

    def _refresh(self):
        if self._pm:
            self.setPixmap(self._pm.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self,e): super().resizeEvent(e); self._refresh()

    def mousePressEvent(self,e):
        if self._pm is None: return
        scaled=self._pm.scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)
        ox=(self.width()-scaled.width())//2
        oy=(self.height()-scaled.height())//2
        lx=e.position().x()-ox; ly=e.position().y()-oy
        if lx<0 or ly<0 or lx>scaled.width() or ly>scaled.height(): return
        self.mouse_click.emit(lx/scaled.width(), ly/scaled.height())


class LED(QLabel):
    def __init__(self): super().__init__(); self.setFixedSize(12,12); self.set("#303050")
    def set(self,c): self.setStyleSheet(f"background:{c};border-radius:6px;border:1px solid #20203a;")


# ══════════════════════════════════════════════════════════════════════════════
# STYLESHEET
# ══════════════════════════════════════════════════════════════════════════════

STYLE = """
* { font-family:'IBM Plex Mono','Consolas','Courier New',monospace; font-size:12px; }
QMainWindow,QWidget,QDialog { background:#0b0b12; color:#c8c8e0; }
QTabWidget::pane  { border:1px solid #1e1e32; background:#0b0b12; }
QTabBar::tab      { background:#0e0e18; color:#505080; padding:8px 28px;
                    border:1px solid #1a1a2e; border-bottom:none;
                    min-width:140px; font-size:13px; }
QTabBar::tab:selected  { background:#0b0b12; color:#a0a0e8;
                          border-top:2px solid #5050b8; }
QTabBar::tab:hover     { color:#c0c0ff; background:#12121e; }
QGroupBox { border:1px solid #1e1e32; border-radius:4px;
            margin-top:10px; padding-top:8px;
            color:#404070; font-size:11px; }
QGroupBox::title { subcontrol-origin:margin; left:10px; }
QPushButton { background:#131320; border:1px solid #2e2e50; border-radius:4px;
              padding:7px 16px; color:#9090c0; }
QPushButton:hover   { background:#1c1c30; border-color:#5050a0; color:#e0e0ff; }
QPushButton:pressed { background:#0a0a18; }
QPushButton:disabled{ color:#282840; border-color:#181828; }
QPushButton#blue  { background:#0e2040; border-color:#2060a0; color:#80c0ff; }
QPushButton#blue:hover  { background:#102850; }
QPushButton#green { background:#0a2010; border-color:#208040; color:#60e090; }
QPushButton#green:hover { background:#0e2818; }
QPushButton#red   { background:#200a10; border-color:#802030; color:#ff7090; }
QPushButton#red:hover   { background:#281018; }
QPushButton#amber { background:#201800; border-color:#806020; color:#ffc040; }
QPushButton#amber:hover { background:#282000; }
QStatusBar { background:#060610; color:#404070; border-top:1px solid #141428; font-size:11px; }
QSlider::groove:horizontal { height:3px; background:#1a1a2e; border-radius:2px; }
QSlider::handle:horizontal { background:#4040a0; width:13px; height:13px;
                              margin:-5px 0; border-radius:7px; }
QSlider::sub-page:horizontal { background:#303080; border-radius:2px; }
QCheckBox { spacing:6px; color:#8080b0; }
QCheckBox::indicator { width:13px; height:13px; border:1px solid #2e2e50;
                        border-radius:3px; background:#131320; }
QCheckBox::indicator:checked { background:#303080; border-color:#5050b0; }
QScrollArea,QScrollBar { background:#0b0b12; border:none; }
QScrollBar:vertical   { width:8px; }
QScrollBar::handle:vertical { background:#202040; border-radius:4px; }
QLabel#section { color:#5050a0; font-size:10px; padding:2px 0; }
"""


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — MAP
# ══════════════════════════════════════════════════════════════════════════════

class MapTab(QWidget):
    """Live feed + mosaic builder."""

    switch_to_hunt = pyqtSignal()   # emitted when user clicks "→ Hunt Flakes"

    def __init__(self, canvas: MosaicCanvas, cfg: MosaicConfig,
                 motion: MotionGuard, parent_win):
        super().__init__()
        self.canvas = canvas; self.cfg = cfg; self.motion = motion
        self.win    = parent_win
        self._auto       = False
        self._still_since= 0.0
        self._was_still  = False
        self._mosaic_dirty = True
        self._last_mosaic_img = None
        self._build()

    def _build(self):
        root = QHBoxLayout(self); root.setContentsMargins(10,10,10,10); root.setSpacing(10)

        # ── LEFT: live feed ────────────────────────────────────────────────────
        left = QVBoxLayout(); left.setSpacing(6)

        feed_grp = QGroupBox("  LIVE FEED")
        fl = QVBoxLayout(feed_grp); fl.setContentsMargins(4,8,4,4)
        self.vid = ScaledLabel("Waiting for screen region selection…")
        self.vid.setMinimumSize(320,200)
        fl.addWidget(self.vid)
        left.addWidget(feed_grp, stretch=3)

        # Status row
        sr = QHBoxLayout(); sr.setSpacing(8)
        self._led = LED()
        self._lbl_status = QLabel("—")
        self._lbl_frames = QLabel("Frames: 0")
        for w in [self._led, self._lbl_status, self._lbl_frames]: sr.addWidget(w)
        sr.addStretch(); left.addLayout(sr)

        # Controls
        cg = QGroupBox("  CAPTURE")
        cl = QGridLayout(cg); cl.setSpacing(6); cl.setContentsMargins(8,12,8,8)

        self.btn_add  = QPushButton("⊞  Add Frame  [Space]"); self.btn_add.setObjectName("blue")
        self.btn_auto = QPushButton("⏵  Auto-add: OFF  [A]"); self.btn_auto.setObjectName("green")
        self.btn_cal  = QPushButton("⟳  Calibrate SiO₂  [C]")
        self.btn_hunt = QPushButton("🔬  → Hunt Flakes  [H]"); self.btn_hunt.setObjectName("amber")

        self.btn_add.clicked.connect(self._add_manual)
        self.btn_auto.clicked.connect(self._toggle_auto)
        self.btn_cal.clicked.connect(self._calibrate)
        self.btn_hunt.clicked.connect(self._go_hunt)

        cl.addWidget(self.btn_add,  0,0); cl.addWidget(self.btn_auto, 0,1)
        cl.addWidget(self.btn_cal,  1,0); cl.addWidget(self.btn_hunt, 1,1)

        left.addWidget(cg)

        # Session
        sg = QGroupBox("  SESSION")
        sl = QGridLayout(sg); sl.setSpacing(6); sl.setContentsMargins(8,12,8,8)
        self.btn_save  = QPushButton("💾  Save Mosaic  [S]"); self.btn_save.setObjectName("blue")
        self.btn_reset = QPushButton("↺  Reset  [R]"); self.btn_reset.setObjectName("red")
        self.btn_save.clicked.connect(self.win.save_session)
        self.btn_reset.clicked.connect(lambda: self.win.reset_mosaic())
        sl.addWidget(self.btn_save,0,0); sl.addWidget(self.btn_reset,0,1)
        left.addWidget(sg)

        # Settings
        stg = QGroupBox("  SETTINGS")
        sll = QGridLayout(stg); sll.setSpacing(4); sll.setContentsMargins(8,12,8,8)

        def _slider(label, lo, hi, val, unit, on_change):
            lbl   = QLabel(label); lbl.setFixedWidth(130)
            sld   = QSlider(Qt.Orientation.Horizontal)
            sld.setRange(lo,hi); sld.setValue(val)
            show  = lambda v: f"{v/10:.1f} s" if unit=="s/10" else f"{v}{unit}"
            val_l = QLabel(show(val)); val_l.setFixedWidth(52)
            def _cb(v): val_l.setText(show(v)); on_change(v)
            sld.valueChanged.connect(_cb)
            return lbl, sld, val_l

        row=0
        for lbl,sld,vl in [
            _slider("Motion thr.", 2, 50, int(self.cfg.motion_threshold), "",
                    lambda v: (setattr(self.cfg,'motion_threshold',float(v)),
                               setattr(self.motion,'_thr',float(v)))),
            _slider("Auto interval", 10,120, int(self.cfg.auto_add_interval_s*10), "s/10",
                    lambda v: setattr(self.cfg,'auto_add_interval_s',v/10.0)),
            _slider("Min shift", 5, 120, int(self.cfg.min_shift_px), "px",
                    lambda v: setattr(self.cfg,'min_shift_px',float(v))),
        ]:
            sll.addWidget(lbl,row,0); sll.addWidget(sld,row,1); sll.addWidget(vl,row,2); row+=1

        self.chk_grid = QCheckBox("Show frame grid")
        self.chk_grid.setChecked(True)
        sll.addWidget(self.chk_grid, row, 0, 1, 3)
        left.addWidget(stg)

        root.addLayout(left, stretch=4)

        # ── RIGHT: mosaic map ──────────────────────────────────────────────────
        mg = QGroupBox("  MOSAIC MAP")
        ml = QVBoxLayout(mg); ml.setContentsMargins(4,8,4,4)
        self.mosaic_view = ScaledLabel("Add frames to start building the mosaic")
        self.mosaic_view.setMinimumSize(380,300)
        ml.addWidget(self.mosaic_view)

        # Hint label
        self._lbl_hint = QLabel(
            "SPACE = add frame    A = auto-add    C = calibrate SiO₂\n"
            "H = hunt flakes      S = save        R = reset")
        self._lbl_hint.setObjectName("section")
        self._lbl_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ml.addWidget(self._lbl_hint)

        root.addWidget(mg, stretch=6)

        # Mosaic refresh timer
        self._timer = QTimer(); self._timer.timeout.connect(self._refresh_mosaic)
        self._timer.start(400)

    # ── frame handling ─────────────────────────────────────────────────────────

    def on_frame(self, frame: np.ndarray):
        is_still = self.motion.is_still(frame)
        score    = self.motion.last_score
        thr      = self.cfg.motion_threshold

        self._led.set("#22c044" if is_still else "#c03020")
        sh = self.motion.last_shift
        sh_txt = "shift —" if sh is None else f"shift {sh:.0f}px"
        self._lbl_status.setText(
            f"{'STILL' if is_still else 'MOVING'}  {score:.1f}/{thr:.0f}  {sh_txt}")

        # Auto-add
        if self._auto:
            now=time.time()
            if not is_still:
                self._was_still=False; self._still_since=0.0
            else:
                if not self._was_still:
                    self._was_still=True; self._still_since=now
                elif now-self._still_since >= self.cfg.auto_add_interval_s:
                    self._still_since=now; self._do_add(frame)

        if not self.isVisible(): return                     # HUD only when this tab is shown
        # Draw live HUD
        d=frame.copy(); fh,fw=d.shape[:2]
        col=(30,200,60) if is_still else (40,120,220)
        cv2.rectangle(d,(0,0),(fw,34),(15,15,20),-1)
        cv2.putText(d,
            f"{'STILL' if is_still else 'MOVING'}  score={score:.1f}/{thr:.0f}  {sh_txt}  "
            f"frames={self.canvas.frame_count}  auto={'ON' if self._auto else 'OFF'}",
            (8,22),cv2.FONT_HERSHEY_SIMPLEX,0.46,col,1,lineType=cv2.LINE_AA)
        ov_h=int(fh*self.cfg.overlap_hint_frac)
        ov_buf=d.copy()
        cv2.rectangle(ov_buf,(0,0),(fw,ov_h),(40,200,100),-1)
        cv2.addWeighted(ov_buf,0.12,d,0.88,0,d)
        cv2.putText(d,"overlap zone",(8,ov_h-6),
                    cv2.FONT_HERSHEY_SIMPLEX,0.36,(200,200,200),1,lineType=cv2.LINE_AA)
        self.vid.set_image(d)

    def _do_add(self, frame=None):
        if frame is None: frame = self.win.last_frame
        if frame is None:
            self.win.status("No live view — start with a camera, screen or demo source "
                            "(or open images in Step 2)"); return
        ok, method = self.canvas.add_frame(frame)
        n = self.canvas.frame_count
        self._lbl_frames.setText(f"Frames: {n}")
        if ok:
            self.win.status(f"Frame {n} added [{method}] — move stage to next position")
            self._mosaic_dirty=True
        elif method=="duplicate":
            self.win.status("Duplicate skipped — move the stage more between captures")
        elif method=="failed":
            self.win.status("⚠ Registration failed — move back toward the last added frame "
                            "(≥35% overlap) and add again")
        elif method=="canvas_full":
            self.win.status("⚠ Mosaic reached its size limit — save, then Reset to start a new area")
        else:
            self.win.status(f"⚠ Skipped: {method}")

    def _add_manual(self): self._do_add()

    def _toggle_auto(self):
        self._auto=not self._auto
        self.btn_auto.setText("⏸  Auto-add: ON   [A]" if self._auto else "⏵  Auto-add: OFF  [A]")
        self.win.status("Auto-add ON — hold still at each stage position" if self._auto
                        else "Auto-add OFF — press Space to add frames manually")

    def _calibrate(self):
        if self.win.last_frame is None: self.win.status("No frame yet"); return
        if not _HUNTER_OK: return
        seg=self.win.detector.segmenter
        b,g,r=seg.calibrate_substrate(self.win.last_frame)
        thr=self.win.det_cfg.de_thresh_low
        msg=(f"SiO₂ calibrated: BGR=({b:.0f},{g:.0f},{r:.0f})  noise ΔE={seg.last_noise_de:.1f}  "
             f"corners ΔE={seg.last_corner_de:.1f}  (ΔE low = {thr:.0f})")
        if seg.last_noise_de >= thr:
            msg+="  ⚠ centre patch not clean or noisy — move to bare substrate and recalibrate"
        elif seg.last_corner_de >= thr and not self.win.det_cfg.local_background:
            msg+="  ⚠ uneven illumination ≥ ΔE low — expect false hits near tile edges"
        else:
            msg+="  — now run Detect All Flakes"
        self.win.status(msg)

    def _go_hunt(self):
        if self.canvas.frame_count==0:
            self.win.status("Add frames to the mosaic first, then hunt flakes"); return
        self.switch_to_hunt.emit()

    def _refresh_mosaic(self):
        if not self._mosaic_dirty: return
        m=self.canvas.get_mosaic()
        if not m.any(): return
        ann=self.canvas.draw_overlay(m, show_grid=self.chk_grid.isChecked())
        self._last_mosaic_img=ann
        self.mosaic_view.set_image(ann)
        self._mosaic_dirty=False

    def mark_dirty(self): self._mosaic_dirty=True

    # Key shortcuts forwarded from MainWindow
    def keypress(self, key):
        if key==Qt.Key.Key_Space:         self._add_manual()
        elif key==Qt.Key.Key_A:           self._toggle_auto()
        elif key==Qt.Key.Key_C:           self._calibrate()
        elif key==Qt.Key.Key_H:           self._go_hunt()
        elif key==Qt.Key.Key_S:           self.win.save_session()
        elif key==Qt.Key.Key_R:           self.win.reset_mosaic()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1B — AUTO SCAN (motorised stage)
# ══════════════════════════════════════════════════════════════════════════════

class ScanTab(QWidget):
    """
    Motorised mapping: put the view on two opposite corners of the chip, and the
    stage rasters between them, capturing a tile at each stop. Positions come from
    the stage, so a tile that can't be registered is still placed — no gaps.
    """
    STEPS_MM = (0.01, 0.05, 0.1, 0.5, 1.0)

    def __init__(self, canvas: MosaicCanvas, parent_win):
        super().__init__()
        self.canvas = canvas; self.win = parent_win
        self.A: Optional[np.ndarray] = None            # view px per mm of stage motion (2x2)
        self.corner_a = None; self.corner_b = None
        self._job = None; self._state = "idle"; self._queue = []; self._t = 0.0
        self._plan = []; self._done = 0; self._last_xy = None; self._counts = {}
        self._cal = None; self._last_prev = 0.0
        self._timer = QTimer(self); self._timer.timeout.connect(self._tick)
        self._pos_timer = QTimer(self); self._pos_timer.timeout.connect(self._update_pos)
        self._pos_timer.start(250)
        self._build()

    # ── UI ─────────────────────────────────────────────────────────────────────

    def _build(self):
        root=QHBoxLayout(self); root.setContentsMargins(10,10,10,10); root.setSpacing(10)
        left=QVBoxLayout(); left.setSpacing(6)
        lg=QGroupBox("  LIVE VIEW"); ll=QVBoxLayout(lg); ll.setContentsMargins(4,8,4,4)
        self.vid=ScaledLabel("No live view — start the app with a camera, screen or demo source")
        self.vid.setMinimumSize(320,190); ll.addWidget(self.vid)
        left.addWidget(lg, stretch=1)
        mg=QGroupBox("  MOSAIC"); ml=QVBoxLayout(mg); ml.setContentsMargins(4,8,4,4)
        self.mos=ScaledLabel("The mosaic builds here during a scan")
        self.mos.setMinimumSize(320,170); ml.addWidget(self.mos)
        left.addWidget(mg, stretch=1)
        root.addLayout(left, stretch=6)

        right=QVBoxLayout(); right.setSpacing(8)
        sg=QGroupBox("  STAGE"); sl=QGridLayout(sg); sl.setContentsMargins(8,12,8,8); sl.setSpacing(5)
        self.cmb_drv=QComboBox()
        self.cmb_drv.addItems(["Simulated (demo)", "GRBL / G-code (USB serial)", "Manual (no motors)"])
        self.cmb_port=QComboBox(); self.cmb_port.setEditable(True)
        self.btn_ports=QPushButton("↻"); self.btn_ports.setFixedWidth(36)
        self.btn_ports.clicked.connect(self._refresh_ports)
        self.cmb_baud=QComboBox(); self.cmb_baud.addItems(["115200","250000","9600"])
        self.btn_conn=QPushButton("Connect"); self.btn_conn.setObjectName("green")
        self.btn_conn.clicked.connect(self._toggle_connect)
        self.lbl_pos=QLabel("X —   Y —"); self.lbl_pos.setStyleSheet("font-size:14px;color:#c0c0ff;")
        sl.addWidget(QLabel("Driver"),0,0); sl.addWidget(self.cmb_drv,0,1,1,2)
        sl.addWidget(QLabel("Port"),1,0); sl.addWidget(self.cmb_port,1,1); sl.addWidget(self.btn_ports,1,2)
        sl.addWidget(QLabel("Baud"),2,0); sl.addWidget(self.cmb_baud,2,1,1,2)
        sl.addWidget(self.btn_conn,3,0,1,3); sl.addWidget(self.lbl_pos,4,0,1,3)
        jog=QGridLayout(); jog.setSpacing(3)
        self.cmb_step=QComboBox(); self.cmb_step.addItems([f"{v:g} mm" for v in self.STEPS_MM])
        self.cmb_step.setCurrentIndex(3)
        for txt,dx,dy,r,c in (("▲",0,1,0,1),("◀",-1,0,1,0),("▶",1,0,1,2),("▼",0,-1,2,1)):
            b=QPushButton(txt); b.setFixedHeight(28)
            b.clicked.connect(lambda _,dx=dx,dy=dy: self.jog(dx,dy)); jog.addWidget(b,r,c)
        jog.addWidget(self.cmb_step,1,1)
        sl.addLayout(jog,5,0,1,3)
        self.btn_continue=QPushButton("✓  I've moved there — Continue")
        self.btn_continue.setObjectName("amber"); self.btn_continue.setVisible(False)
        self.btn_continue.clicked.connect(self._confirm_manual)
        sl.addWidget(self.btn_continue,6,0,1,3)
        right.addWidget(sg)

        cg=QGroupBox("  CAMERA ↔ STAGE CALIBRATION"); cl=QVBoxLayout(cg)
        cl.setContentsMargins(8,12,8,8); cl.setSpacing(5)
        self.btn_cal=QPushButton("⟲  Auto-calibrate (two small test moves)")
        self.btn_cal.clicked.connect(self._start_calibration)
        self.lbl_cal=QLabel("Not calibrated — park over a flake or scratch, then calibrate")
        self.lbl_cal.setWordWrap(True); self.lbl_cal.setObjectName("section")
        cl.addWidget(self.btn_cal); cl.addWidget(self.lbl_cal)
        right.addWidget(cg)

        ag=QGroupBox("  SCAN AREA"); al=QGridLayout(ag); al.setContentsMargins(8,12,8,8); al.setSpacing(5)
        self.btn_a=QPushButton("Set corner A (here)"); self.btn_a.clicked.connect(lambda: self._set_corner("a"))
        self.btn_b=QPushButton("Set corner B (here)"); self.btn_b.clicked.connect(lambda: self._set_corner("b"))
        self.lbl_a=QLabel("—"); self.lbl_b=QLabel("—")
        self.sld_ov=QSlider(Qt.Orientation.Horizontal); self.sld_ov.setRange(15,50); self.sld_ov.setValue(30)
        self.lbl_ov=QLabel("30 %"); self.lbl_ov.setFixedWidth(40)
        self.sld_ov.valueChanged.connect(lambda v: (self.lbl_ov.setText(f"{v} %"), self._update_plan()))
        self.spn_settle=QSpinBox(); self.spn_settle.setRange(0,5000); self.spn_settle.setSingleStep(50)
        self.spn_settle.setValue(150 if self.win.sim is not None else 400)
        self.spn_settle.setPrefix("Settle "); self.spn_settle.setSuffix(" ms")
        self.spn_settle.valueChanged.connect(lambda _: self._update_plan())
        self.lbl_plan=QLabel("Calibrate, then set both corners"); self.lbl_plan.setObjectName("section")
        self.lbl_plan.setWordWrap(True)
        al.addWidget(self.btn_a,0,0); al.addWidget(self.lbl_a,0,1)
        al.addWidget(self.btn_b,1,0); al.addWidget(self.lbl_b,1,1)
        ovl=QHBoxLayout(); ovl.addWidget(QLabel("Overlap")); ovl.addWidget(self.sld_ov); ovl.addWidget(self.lbl_ov)
        al.addLayout(ovl,2,0,1,2); al.addWidget(self.spn_settle,3,0,1,2); al.addWidget(self.lbl_plan,4,0,1,2)
        right.addWidget(ag)

        rg=QGroupBox("  RUN"); rl=QVBoxLayout(rg); rl.setContentsMargins(8,12,8,8); rl.setSpacing(5)
        row=QHBoxLayout()
        self.btn_run=QPushButton("▶  Start scan"); self.btn_run.setObjectName("green")
        self.btn_run.setMinimumHeight(36); self.btn_run.clicked.connect(self._start_scan)
        self.btn_stop=QPushButton("■  Stop"); self.btn_stop.setObjectName("red")
        self.btn_stop.setMinimumHeight(36); self.btn_stop.clicked.connect(self._stop)
        row.addWidget(self.btn_run,2); row.addWidget(self.btn_stop,1)
        self.pbar=QProgressBar(); self.pbar.setRange(0,1); self.pbar.setValue(0)
        self.pbar.setMaximumHeight(14)
        self.lbl_run=QLabel("Idle"); self.lbl_run.setObjectName("section"); self.lbl_run.setWordWrap(True)
        rl.addLayout(row); rl.addWidget(self.pbar); rl.addWidget(self.lbl_run)
        right.addWidget(rg); right.addStretch()

        rw=QWidget(); rw.setLayout(right)
        sc=QScrollArea(); sc.setWidget(rw); sc.setWidgetResizable(True); sc.setMaximumWidth(380)
        sc.setMinimumWidth(330); sc.setFrameShape(QFrame.Shape.NoFrame)
        root.addWidget(sc, stretch=3)
        self.cmb_drv.currentIndexChanged.connect(self._drv_changed)
        self.cmb_drv.setCurrentIndex(0 if self.win.sim is not None else 1)
        self._drv_changed(); self.sync_ui()

    def sync_ui(self):
        self.btn_conn.setText("Disconnect" if self.stage is not None else "Connect")
        self.btn_conn.setObjectName("red" if self.stage is not None else "green")
        self.btn_conn.style().unpolish(self.btn_conn); self.btn_conn.style().polish(self.btn_conn)
        self.cmb_drv.setEnabled(self.stage is None)

    def activate(self):
        self.sync_ui(); self._update_plan()

    @property
    def stage(self): return self.win.stage

    def _drv_changed(self, *_):
        grbl=self.cmb_drv.currentIndex()==1
        for w in (self.cmb_port, self.btn_ports, self.cmb_baud): w.setEnabled(grbl)
        if grbl and self.cmb_port.count()==0: self._refresh_ports()

    def _refresh_ports(self):
        cur=self.cmb_port.currentText(); self.cmb_port.clear()
        ports=stg.list_serial_ports() if _STAGE_OK else []
        self.cmb_port.addItems(ports or ["COM3"])
        if cur: self.cmb_port.setEditText(cur)

    # ── stage connection / jog ─────────────────────────────────────────────────

    def _toggle_connect(self):
        if not _STAGE_OK:
            QMessageBox.warning(self,"Stage","stage_control.py is missing next to mosaic_builder.py"); return
        if self.stage is not None:
            self._stop()
            if self.win.sim is None or self.stage is not self.win.sim.stage:
                try: self.stage.close()
                except Exception: pass
            self.win.stage=None; self.sync_ui(); self.win.status("Stage disconnected"); return
        i=self.cmb_drv.currentIndex()
        try:
            if i==0:
                if self.win.sim is None:
                    raise RuntimeError("The simulated stage only works in Demo mode (choose it at startup).")
                st=self.win.sim.stage
            elif i==1:
                st=stg.GrblStage(self.cmb_port.currentText().strip(), int(self.cmb_baud.currentText()))
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try: st.connect()
                finally: QApplication.restoreOverrideCursor()
            else:
                st=stg.ManualStage()
            self.win.stage=st; self.sync_ui()
            msg=f"Stage connected: {st.name}"
            if st.needs_confirm:
                msg+=" — the app will tell you where to move; press Continue after each move"
            self.win.status(msg)
        except Exception as e:
            QMessageBox.warning(self,"Stage", f"Could not connect:\n{e}")

    def jog(self, dx, dy):
        st=self.stage
        if st is None or self._state!="idle": return
        step=self.STEPS_MM[self.cmb_step.currentIndex()]
        x,y=st.position()
        if st.needs_confirm: st.set_position(x+dx*step, y+dy*step)    # "I moved it by this much"
        else:
            try: st.jog(dx*step, dy*step)
            except Exception as e: self.win.status(f"Stage error: {e}")

    def _update_pos(self):
        st=self.stage
        if st is None: self.lbl_pos.setText("X —   Y —"); return
        if self._state=="idle" and isinstance(st, getattr(stg,"GrblStage",())):
            try: st.is_idle()                                 # refreshes the reported position
            except Exception: pass
        x,y=st.position(); self.lbl_pos.setText(f"X {x:8.3f} mm   Y {y:8.3f} mm")

    def _confirm_manual(self):
        if self.stage is not None and self.stage.needs_confirm: self.stage.confirm()
        self.btn_continue.setVisible(False)

    # ── live view ──────────────────────────────────────────────────────────────

    def on_frame(self, frame):
        d=frame.copy(); fh,fw=d.shape[:2]; k=max(1.0, max(fh,fw)/1000.0); t=max(1,int(round(k)))
        cx,cy=fw//2,fh//2; L=int(18*k)
        cv2.line(d,(cx-L,cy),(cx+L,cy),(0,255,255),t); cv2.line(d,(cx,cy-L),(cx,cy+L),(0,255,255),t)
        cv2.rectangle(d,(0,0),(fw,int(30*k)),(15,15,20),-1)
        st=self.stage
        txt="stage: not connected" if st is None else "X {:.3f}  Y {:.3f} mm".format(*st.position())
        if self._job=="scan": txt+=f"   tile {min(self._done+1,len(self._plan))}/{len(self._plan)}"
        elif self._job=="cal": txt+="   calibrating…"
        cv2.putText(d,txt,(int(8*k),int(21*k)),cv2.FONT_HERSHEY_SIMPLEX,0.5*k,(255,255,120),t,cv2.LINE_AA)
        self.vid.set_image(d)

    def _show_mosaic(self):
        m=self.canvas.get_mosaic()
        if m.any(): self.mos.set_image(self.canvas.draw_overlay(m, show_grid=True))

    # ── calibration ────────────────────────────────────────────────────────────

    def _ready(self, need_cal):
        if self.stage is None:
            self.win.status("Connect a stage first"); return False
        if self.win.last_frame is None:
            self.win.status("No live view — the scan needs a camera, screen or demo source"); return False
        if self._state!="idle":
            self.win.status("Busy — press Stop first"); return False
        if need_cal and self.A is None:
            self.win.status("Calibrate camera ↔ stage first"); return False
        return True

    def _start_calibration(self):
        if not self._ready(need_cal=False): return
        self._cal={"origin":self.stage.position(), "tries":[0.05,0.15,0.5], "frames":{}}
        self._cal_round()

    def _cal_round(self):
        c=self._cal; d=c["tries"].pop(0); c["d"]=d; c["frames"]={}
        x,y=c["origin"]
        self._job="cal"; self._queue=[("ref",(x,y)),("x",(x+d,y)),("ref",(x,y)),("y",(x,y+d)),("end",(x,y))]
        self._state="move"; self._timer.start(30)
        self.lbl_cal.setText(f"Calibrating — test moves of {d*1000:.0f} µm…")

    def _cal_capture(self, tag, frame):
        c=self._cal; g=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if tag=="ref": c["frames"]["ref"]=g
        elif tag in ("x","y"): c["frames"][tag]=self.canvas._reg.phase(c["frames"]["ref"], g)
        if tag!="end": return
        tx, ty, d = c["frames"].get("x"), c["frames"].get("y"), c["d"]
        ok = (tx is not None and ty is not None and np.hypot(*tx) >= 25 and np.hypot(*ty) >= 25)
        if ok:
            self.A=stg.calib_matrix(tx, ty, d, d); self._finish()
            self.lbl_cal.setText("✓ " + stg.describe_calib(self.A))
            self.win.status("Calibrated: " + stg.describe_calib(self.A)); self._update_plan()
        elif c["tries"]:
            self._cal_round()
        else:
            self._finish()
            self.lbl_cal.setText("✗ Could not measure the image shift — park over a flake, scratch "
                                 "or chip edge (bare substrate has nothing to track) and retry")

    # ── scan area + plan ───────────────────────────────────────────────────────

    def _set_corner(self, which):
        if self.stage is None: self.win.status("Connect a stage first"); return
        p=self.stage.position()
        if which=="a": self.corner_a=p; self.lbl_a.setText(f"{p[0]:.3f}, {p[1]:.3f}")
        else:          self.corner_b=p; self.lbl_b.setText(f"{p[0]:.3f}, {p[1]:.3f}")
        self._update_plan()

    def _plan_now(self):
        if self.A is None or self.corner_a is None or self.corner_b is None or self.win.last_frame is None:
            return None
        fh,fw=self.win.last_frame.shape[:2]
        return stg.plan_grid(self.corner_a, self.corner_b, self.A, (fw,fh), self.sld_ov.value()/100.0)

    def _update_plan(self):
        p=self._plan_now()
        if p is None:
            self.lbl_plan.setText("Calibrate, then set both corners" if self.A is None
                                  else "Set both corners: put each chip corner in the centre of the view"); return
        pts,(nx,ny),(sx,sy)=p
        eta=len(pts)*(self.spn_settle.value()/1000.0+0.9)
        self.lbl_plan.setText(f"{nx} × {ny} = {len(pts)} tiles  ·  step {sx:.3f} × {sy:.3f} mm"
                              f"  ·  ≈ {eta/60:.1f} min")

    # ── scan ───────────────────────────────────────────────────────────────────

    def _start_scan(self):
        if not self._ready(need_cal=True): return
        p=self._plan_now()
        if p is None: self.win.status("Set both corners first"); return
        if self.canvas.frame_count>0:
            r=QMessageBox.question(self,"New mosaic?","Start a new mosaic? The current one will be cleared.",
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No)
            if r!=QMessageBox.StandardButton.Yes: return
            self.win.reset_mosaic(ask=False)
        if self.win.map_tab._auto: self.win.map_tab._toggle_auto()      # one capture path at a time
        self._plan=p[0]; self._queue=[("tile",xy) for xy in self._plan]
        self._done=0; self._last_xy=None; self._counts={}
        self.pbar.setRange(0,len(self._plan)); self.pbar.setValue(0)
        self._job="scan"; self._state="move"; self._timer.start(30)
        self.win.status(f"Scanning {len(self._plan)} tiles…")

    def _scan_capture(self, xy, frame):
        hint=None
        if self._last_xy is not None:
            hint=self.A @ (np.asarray(xy) - np.asarray(self._last_xy))
        ok,m=self.canvas.add_frame(frame, hint=hint, stage_xy=xy)
        self._counts[m]=self._counts.get(m,0)+1
        if ok: self._last_xy=xy
        if m=="canvas_full":
            self._finish(); self.lbl_run.setText("Stopped: the mosaic reached its size limit"); return
        self._done+=1; self.pbar.setValue(self._done)
        self.lbl_run.setText(f"Tile {self._done}/{len(self._plan)}  ·  "
                             + "  ".join(f"{k} {v}" for k,v in sorted(self._counts.items())))
        now=time.time()
        if now-self._last_prev>0.8 or not self._queue:
            self._last_prev=now; self._show_mosaic()
        self.win.map_tab.mark_dirty()
        if not self._queue:
            self._finish(); self._refine_calibration()
            self.win.status(f"Scan complete — {self.canvas.frame_count} tiles. "
                            "Go to Step 2 to detect flakes.")

    def _refine_calibration(self):
        """Every registered tile pairs a stage position with a mosaic position: fit them."""
        if not self.canvas.frame_wh: return
        fw,fh=self.canvas.frame_wh; src=[]; dst=[]
        for H,xy in zip(self.canvas._H_abs, self.canvas._stage_xy):
            if xy is None: continue
            src.append(xy); dst.append(cv2.perspectiveTransform(np.float32([[[fw/2,fh/2]]]),H)[0,0])
        M=stg.fit_affine(src,dst) if len(src)>=3 else None
        if M is not None and np.all(np.isfinite(M)) and abs(np.linalg.det(M[:,:2]))>1e-6:
            self.A=M[:,:2]
            self.lbl_cal.setText("✓ " + stg.describe_calib(self.A) + "  (refined from the scan)")

    # ── shared step machine: move → wait → settle → grab ───────────────────────

    def _tick(self):
        st=self.stage; now=time.time()
        if st is None: self._finish(); self.lbl_run.setText("Stopped: stage disconnected"); return
        if not self._queue: self._finish(); return
        tag,xy=self._queue[0]
        try:
            if self._state=="move":
                st.move_to(*xy); self._state="wait"
                if st.needs_confirm:
                    self.btn_continue.setVisible(True)
                    self.win.status(f"Move the stage to X = {xy[0]:.3f} mm, Y = {xy[1]:.3f} mm, "
                                    "then press Continue")
            elif self._state=="wait":
                if st.is_idle(): self._state="settle"; self._t=now
            elif self._state=="settle":
                if now-self._t>=self.spn_settle.value()/1000.0: self._state="grab"; self._t=now
            elif self._state=="grab":
                if self.win.last_frame is not None and self.win.last_frame_t>self._t:
                    frame=self.win.last_frame.copy(); self._queue.pop(0); self._state="move"
                    if self._job=="cal": self._cal_capture(tag, frame)
                    else:                self._scan_capture(xy, frame)
        except Exception as e:
            self._finish(); self.lbl_run.setText(f"Stopped — stage error: {e}")
            self.win.status(f"Stage error: {e}")

    def _finish(self):
        self._timer.stop(); self._state="idle"; self._job=None; self._queue=[]
        self.btn_continue.setVisible(False)

    def _stop(self):
        was=self._job; self._finish()
        if self.stage is not None:
            try: self.stage.stop()
            except Exception: pass
        if was=="scan": self.lbl_run.setText(f"Stopped after {self._done} tiles")
        if was=="cal": self.lbl_cal.setText("Calibration cancelled")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — HUNT
# ══════════════════════════════════════════════════════════════════════════════

class HuntTab(QWidget):
    """
    Flake detection + interactive bookmarking — all inline, no save required.

    Left panel  — the detected mosaic with all flakes highlighted.
                   Click any flake to bookmark it (red ring + number).
                   Click a bookmarked flake again to remove it.
    Right panel — scrollable list of bookmarked targets + actions.
    """

    def __init__(self, canvas: MosaicCanvas, det_cfg, output_dir: Path, parent_win):
        super().__init__()
        self.canvas    = canvas
        self.det_cfg   = det_cfg
        self.out       = output_dir
        self.win       = parent_win
        self._flakes:  list[Flake]  = []       # all detected flakes
        self._bookmarks: list[Flake] = []       # user-selected targets
        self._ann_base: Optional[np.ndarray] = None   # annotated mosaic (no bookmarks)
        self._det_mosaic: Optional[np.ndarray] = None # mosaic the flake coords refer to
        self._mosaic_shape = (1,1)
        self._build()

    def _build(self):
        root=QHBoxLayout(self); root.setContentsMargins(10,10,10,10); root.setSpacing(10)

        # ── LEFT: annotated mosaic (interactive) ──────────────────────────────
        map_grp=QGroupBox("  FLAKE MAP  — click a flake to bookmark it")
        ml=QVBoxLayout(map_grp); ml.setContentsMargins(4,8,4,4)
        self.map_view=ScaledLabel("Run detection to see flakes here")
        self.map_view.setMinimumSize(400,300)
        self.map_view.mouse_click.connect(self._on_map_click)
        ml.addWidget(self.map_view)

        # Bottom bar under map
        bar=QHBoxLayout(); bar.setSpacing(8)
        self._lbl_found    =QLabel("Flakes: —")
        self._lbl_bookmarked=QLabel("Bookmarked: 0")
        for w in [self._lbl_found,self._lbl_bookmarked]: bar.addWidget(w)
        bar.addStretch()
        ml.addLayout(bar)
        root.addWidget(map_grp,stretch=6)

        # ── RIGHT: controls + bookmark list ───────────────────────────────────
        right=QVBoxLayout(); right.setSpacing(8)

        # Source: the live mosaic, or any image(s) from disk
        srcg=QGroupBox("  SOURCE"); srl=QGridLayout(srcg); srl.setContentsMargins(8,12,8,8); srl.setSpacing(6)
        self.btn_open=QPushButton("📂  Open image…"); self.btn_open.clicked.connect(self._open_image)
        self.btn_tiles=QPushButton("🗂  Open tiles…"); self.btn_tiles.clicked.connect(self._open_tiles)
        srl.addWidget(self.btn_open,0,0); srl.addWidget(self.btn_tiles,0,1)
        sh=QLabel("…or drop photos onto this window"); sh.setObjectName("section"); srl.addWidget(sh,1,0,1,2)
        self.btn_open.setToolTip("Any microscope photo")
        self.btn_tiles.setToolTip("Several overlapping photos: they are stitched together first")
        right.addWidget(srcg)
        self.setAcceptDrops(True)

        # Detect button — big and prominent
        dg=QGroupBox("  STEP 1 — DETECT")
        dl=QVBoxLayout(dg); dl.setContentsMargins(8,12,8,8); dl.setSpacing(6)
        self.btn_detect=QPushButton("🔬  Detect All Flakes"); self.btn_detect.setObjectName("blue")
        self.btn_detect.setMinimumHeight(40)
        self.btn_detect.clicked.connect(self._run_detection)
        self._pbar=QProgressBar(); self._pbar.setVisible(False)
        self._pbar.setMaximumHeight(6); self._pbar.setRange(0,0)
        dl.addWidget(self.btn_detect)
        dl.addWidget(self._pbar)
        self.btn_detect.setToolTip("Finds flakes in the whole photo or mosaic and outlines them by class")
        right.addWidget(dg)

        # Detector engine
        eng_grp=QGroupBox("  DETECTOR"); el=QVBoxLayout(eng_grp); el.setContentsMargins(8,12,8,8); el.setSpacing(4)
        self.cmb_engine=QComboBox()
        self.cmb_engine.addItems(["Colour contrast (ΔE)", "2DMatGMM: graphene", "2DMatGMM: WSe₂",
                                  "My trained model: graphene", "Other model (ONNX)…"])
        self.cmb_engine.activated.connect(self._engine_changed)
        self.lbl_engine=QLabel("Rule-based; no layer numbers."); self.lbl_engine.setObjectName("section")
        self.lbl_engine.setWordWrap(True)
        el.addWidget(self.cmb_engine); el.addWidget(self.lbl_engine)
        right.addWidget(eng_grp)
        self._gmm_repo=None

        # ΔE threshold slider
        thresh_grp=QGroupBox("  SENSITIVITY")
        tl=QGridLayout(thresh_grp); tl.setContentsMargins(8,12,8,8); tl.setSpacing(4)
        tl.addWidget(QLabel("ΔE low"),0,0)
        self.sld_de=QSlider(Qt.Orientation.Horizontal)
        self.sld_de.setRange(1,20); self.sld_de.setValue(4)
        self.lbl_de=QLabel("4.0")
        self.sld_de.valueChanged.connect(lambda v:(self.lbl_de.setText(str(v)),
            setattr(self.det_cfg,'de_thresh_low',float(v)) if self.det_cfg else None))
        tl.addWidget(self.sld_de,0,1); tl.addWidget(self.lbl_de,0,2)
        tl.addWidget(QLabel("Min area (px²)"),1,0)
        self.sld_area=QSlider(Qt.Orientation.Horizontal); self.sld_area.setRange(20,3000)
        self.sld_area.setSingleStep(10)
        self.sld_area.setValue(int(self.det_cfg.min_flake_area) if self.det_cfg else 300)
        self.lbl_area=QLabel(str(self.sld_area.value()))
        self.sld_area.valueChanged.connect(lambda v:(self.lbl_area.setText(str(v)),
            setattr(self.det_cfg,'min_flake_area',int(v)) if self.det_cfg else None))
        tl.addWidget(self.sld_area,1,1); tl.addWidget(self.lbl_area,1,2)
        for w in (self.sld_de, self.sld_area): w.setToolTip("Click Detect All Flakes again after changing this")
        self.chk_bulk=QCheckBox("Outline thick (bulk) flakes"); self.chk_bulk.setChecked(True)
        self.chk_labels=QCheckBox("Text labels on flakes"); self.chk_labels.setChecked(True)
        self.chk_labels.setToolTip("Turned off automatically when more than 60 flakes are found")
        self.chk_pairs=QCheckBox("Lines between matching angles"); self.chk_pairs.setChecked(False)
        self.chk_labels.clicked.connect(self._labels_clicked)
        for c in (self.chk_bulk, self.chk_pairs): c.toggled.connect(self._options_changed)
        tl.addWidget(self.chk_bulk,3,0,1,3); tl.addWidget(self.chk_labels,4,0,1,3); tl.addWidget(self.chk_pairs,5,0,1,3)
        right.addWidget(thresh_grp)

        # Bookmark list
        bk_grp=QGroupBox("  STEP 2 — BOOKMARK TARGETS")
        bl=QVBoxLayout(bk_grp); bl.setContentsMargins(8,12,8,8); bl.setSpacing(4)
        hint=QLabel("Click flakes on the map to add them.")
        hint.setObjectName("section"); hint.setWordWrap(True)
        bl.addWidget(hint)
        self.scroll=QScrollArea(); self.scroll.setWidgetResizable(True)
        self.list_w=QWidget(); self.list_l=QVBoxLayout(self.list_w)
        self.list_l.setAlignment(Qt.AlignmentFlag.AlignTop); self.list_l.setSpacing(2)
        self.scroll.setWidget(self.list_w); self.scroll.setMinimumHeight(64)
        bl.addWidget(self.scroll)
        right.addWidget(bk_grp,stretch=1)

        # Save / clear
        act_grp=QGroupBox("  STEP 3 — EXPORT")
        al=QHBoxLayout(act_grp); al.setContentsMargins(8,12,8,8); al.setSpacing(6)
        self.btn_save_bk=QPushButton("💾  Save targets"); self.btn_save_bk.setObjectName("blue")
        self.btn_save_bk.setToolTip("Writes targets.json, the mosaic and a marked-up picture to the session folder")
        self.btn_save_bk.clicked.connect(self._save_bookmarks)
        self.btn_clear_bk=QPushButton("✕  Clear"); self.btn_clear_bk.setObjectName("red")
        self.btn_clear_bk.clicked.connect(self._clear_bookmarks)
        self.btn_clear_bk.setToolTip("Remove all bookmarks")
        al.addWidget(self.btn_save_bk,3); al.addWidget(self.btn_clear_bk,2)

        # The controls scroll on a small screen; Export stays pinned below them, always visible
        inner=QWidget(); right.setContentsMargins(0,0,4,0); inner.setLayout(right)
        sc=QScrollArea(); sc.setWidget(inner); sc.setWidgetResizable(True); sc.setFrameShape(QFrame.Shape.NoFrame)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff); sc.setMinimumHeight(200)
        col=QVBoxLayout(); col.setContentsMargins(0,0,0,0); col.setSpacing(8)
        col.addWidget(sc,stretch=1); col.addWidget(act_grp)
        right_w=QWidget(); right_w.setLayout(col); right_w.setFixedWidth(330)
        root.addWidget(right_w)

    # ── Detection ──────────────────────────────────────────────────────────────

    def activate(self):
        """Called when the tab is switched to — auto-runs detection if mosaic ready."""
        if self.canvas.frame_count > 0 and self._ann_base is None:
            self._run_detection()
        elif self._ann_base is not None:
            self._redraw()

    def _run_detection(self):
        if not _HUNTER_OK:
            self.win.status("flake_hunter.py not found"); return
        mosaic=self.canvas.get_mosaic()
        if not mosaic.any():
            self.win.status("Mosaic is empty — add frames in the Map tab first"); return
        self._mosaic_shape=(mosaic.shape[0],mosaic.shape[1])
        self.btn_detect.setEnabled(False)
        self._pbar.setVisible(True)
        QApplication.processEvents()

        pl=self.win.detector
        ann=pl.process_frame(mosaic)
        self._flakes=list(pl._last_flakes)
        self.chk_labels.setChecked(pl.labels_shown)         # reflects the automatic choice too
        self._ann_base=ann
        self._det_mosaic=mosaic
        self._mosaic_shape=(mosaic.shape[0],mosaic.shape[1])

        # Push flake pins into canvas (for Map tab overlay)
        ox,oy=self.canvas.get_offset()
        was={p.get("flake_id"):(p["mx"]-ox,p["my"]-oy) for p in self.canvas.flake_pins}
        self.canvas.flake_pins=[
            {"mx":f.centroid[0]+ox,"my":f.centroid[1]+oy,
             "flake_id":f.flake_id,"thickness_class":f.thickness_class,
             "mean_de":f.mean_de,"score":f.score,"angle_deg":f.angle,"area_px2":f.area}
            for f in self._flakes
        ]
        lost=self._carry_bookmarks(was)
        nav=self.win.nav_tab; nav._refresh_types()
        if self.win.tabs.currentWidget() is nav: nav.activate()
        self.win.map_tab.mark_dirty()

        self._pbar.setVisible(False)
        self.btn_detect.setEnabled(True)
        self._lbl_found.setText(f"Flakes: {len(self._flakes)}")
        self.win.status(f"Detection done ({pl.engine_label()}) — {len(self._flakes)} flake(s) found. "
                        +(f"{lost} bookmarked flake(s) no longer detected." if lost
                          else "Click any flake on the map to bookmark it."))
        self._redraw()

    def _carry_bookmarks(self, was: dict) -> int:
        """Re-running detection makes new flake objects: move bookmarks onto the same flakes."""
        kept=[]; lost=0
        for b in self._bookmarks:
            x,y=was.get(b.flake_id, b.centroid); best=None
            for f in self._flakes:
                if cv2.pointPolygonTest(f.contour,(float(x),float(y)),False)>=0: best=f; break
            if best is None:
                near=min(self._flakes, key=lambda f: np.hypot(f.centroid[0]-x,f.centroid[1]-y), default=None)
                if near is not None and np.hypot(near.centroid[0]-x,near.centroid[1]-y)<40: best=near
            if best is None: lost+=1
            elif all(best is not k for k in kept): kept.append(best)
        self._bookmarks=kept; ids={b.flake_id for b in kept}
        for p in self.canvas.flake_pins: p["bookmarked"]=p["flake_id"] in ids
        self._lbl_bookmarked.setText(f"Bookmarked: {len(kept)}"); self._rebuild_list()
        return lost

    # ── Detector engine ────────────────────────────────────────────────────────

    def _labels_clicked(self, on):
        if self.win.detector is None: return
        self.win.detector.show_labels=bool(on)              # the user's choice from now on
        if self.canvas.frame_count>0: self._run_detection()

    def _options_changed(self, *_):
        pl=self.win.detector
        if pl is None: return
        pl.find_bulk=self.chk_bulk.isChecked(); pl.show_pairs=self.chk_pairs.isChecked()
        if self.canvas.frame_count>0: self._run_detection()

    def _engine_changed(self, idx):
        pl=self.win.detector
        if pl is None: return
        try:
            if idx==0:
                pl.engine="contrast"; self.lbl_engine.setText("Rule-based; no layer numbers.")
            elif idx in (1,2):
                if self._gmm_repo is None: self._gmm_repo=find_gmm_repo()
                if self._gmm_repo is None:
                    d=QFileDialog.getExistingDirectory(self,"Folder of your 2DMatGMM clone "
                                                       "(github.com/Jaluus/2DMatGMM)")
                    if not d: raise RuntimeError("cancelled")
                    self._gmm_repo=d
                mat="Graphene" if idx==1 else "WSe2"
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try: pl.gmm=GmmEngine(self._gmm_repo, mat)
                finally: QApplication.restoreOverrideCursor()
                pl.engine="gmm"
                self.lbl_engine.setText(f"2DMatGMM ({mat}): layer numbers from a trained Gaussian mixture "
                                        "(Uslu et al. 2024, MIT). Calibrated for their 20× set-up.")
            else:
                mine=Path(__file__).resolve().parent/"runs"/"Graphene_resnet18.onnx"
                ps=[str(mine)] if idx==3 and mine.exists() else \
                   QFileDialog.getOpenFileNames(self,"Segmentation model(s) from flake_dl.py","","ONNX (*.onnx)")[0]
                if not ps: raise RuntimeError("cancelled")
                pl.dl=OnnxSegmenter(ps); pl.engine="onnx"
                self.lbl_engine.setText(("Your network. Graphene layers 1L-4L; thicker shows as bulk." if ps==[str(mine)]
                                         else f"Deep learning: {len(ps)} model(s)")
                                        + (" — ensemble, probabilities averaged" if len(ps)>1 else ""))
        except Exception as e:
            pl.engine="contrast"; self.cmb_engine.setCurrentIndex(0)
            self.lbl_engine.setText("Rule-based; no layer numbers.")
            if str(e)!="cancelled":
                hint=("\n\nFor 2DMatGMM: clone github.com/Jaluus/2DMatGMM and run  py -m pip install numba"
                      if idx in (1,2) else "\n\nFor deep learning:  py -m pip install onnxruntime")
                QMessageBox.warning(self,"Detector",f"Could not load the detector:\n{e}{hint}")
            return
        self.win.status(f"Detector: {pl.engine_label()}")
        if self.canvas.frame_count>0: self._run_detection()

    # ── Images from disk ───────────────────────────────────────────────────────

    def _confirm_replace(self):
        if self.canvas.frame_count==0: return True
        r=QMessageBox.question(self,"Replace mosaic?",
            "Replace the current mosaic with the image(s) you opened?",
            QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No)
        return r==QMessageBox.StandardButton.Yes

    def _open_image(self):
        p,_=QFileDialog.getOpenFileName(self,"Open a flake image","",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)")
        if p: self.load_image_path(p)

    def _open_tiles(self):
        ps,_=QFileDialog.getOpenFileNames(self,"Open overlapping tiles to stitch","",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)")
        if ps: self.load_tiles(ps)

    def load_image_path(self, path):
        img=imread_any(path)
        if img is None:
            QMessageBox.warning(self,"Open image",f"Could not read:\n{path}"); return
        if not self._confirm_replace(): return
        self.win.reset_mosaic(ask=False)
        self.canvas.load_image(img); self.win.map_tab.mark_dirty()
        self._run_detection()
        self.win.status(f"{Path(path).name} ({img.shape[1]}×{img.shape[0]}) — "
                        f"{len(self._flakes)} flake(s) found. Click one to bookmark it.")

    def load_tiles(self, paths):
        paths=sorted(paths)
        if not self._confirm_replace(): return
        self.win.reset_mosaic(ask=False)
        failed=0
        for i,p in enumerate(paths):
            self.win.status(f"Stitching tile {i+1}/{len(paths)}: {Path(p).name}")
            QApplication.processEvents()
            img=imread_any(p)
            if img is None: failed+=1; continue
            ok,_=self.canvas.add_frame(img)
            failed+= (not ok)
        self.win.map_tab.mark_dirty()
        self._run_detection()
        msg=f"Stitched {self.canvas.frame_count}/{len(paths)} tiles — {len(self._flakes)} flake(s) found."
        if failed: msg+=f"  {failed} tile(s) could not be placed (need ≥30% overlap, in scan order)."
        self.win.status(msg)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls(): e.acceptProposedAction()

    def dropEvent(self, e):
        ps=[u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        ps=[p for p in ps if Path(p).suffix.lower() in IMG_EXT]
        if len(ps)==1: self.load_image_path(ps[0])
        elif ps: self.load_tiles(ps)

    # ── Map interaction ────────────────────────────────────────────────────────

    def _on_map_click(self, nx: float, ny: float):
        """nx,ny are normalised [0-1] coordinates on the displayed mosaic."""
        if not self._flakes: return
        mh,mw = self._mosaic_shape
        px,py  = int(nx*mw), int(ny*mh)

        # Flake under the cursor first; else nearest centroid within a radius that
        # scales with the mosaic (60 px was ~6 screen px on a big mosaic)
        best=None
        for f in self._flakes:
            if cv2.pointPolygonTest(f.contour,(float(px),float(py)),False)>=0:
                best=f; break
        if best is None:
            r=max(60.0, 0.025*max(mw,mh)); best_d=r*r
            for f in self._flakes:
                d=(f.centroid[0]-px)**2+(f.centroid[1]-py)**2
                if d<best_d: best,best_d=f,d

        if best is None:
            self.win.status("No flake nearby — click closer to a highlighted contour")
            return

        self.toggle_bookmark(best)

    def toggle_bookmark(self, best):
        """Bookmark a flake, or remove its bookmark; the map, pins and list follow."""
        ids=[b.flake_id for b in self._bookmarks]
        if best.flake_id in ids:
            self._bookmarks=[b for b in self._bookmarks if b.flake_id!=best.flake_id]
            self.win.status(f"Removed bookmark: {best.flake_id}")
        else:
            self._bookmarks.append(best)
            val=f"p={best.score:.2f}" if best.score is not None else f"ΔE={best.mean_de:.1f}"
            self.win.status(
                f"Bookmarked {best.flake_id}  {best.thickness_class}  {val}  area={best.area:.0f}px²")

        # Update canvas pins bookmark flags
        bk_ids=set(b.flake_id for b in self._bookmarks)
        ox,oy=self.canvas.get_offset()
        for pin in self.canvas.flake_pins:
            pin["bookmarked"]=(pin.get("flake_id","") in bk_ids)
        self.win.map_tab.mark_dirty()

        self._lbl_bookmarked.setText(f"Bookmarked: {len(self._bookmarks)}")
        self._redraw()
        self._rebuild_list()

    def _redraw(self):
        if self._ann_base is None: return
        out=self._ann_base.copy()
        k=max(1.0, max(out.shape[:2])/1500.0); t=max(1,int(round(k)))
        # Draw bookmarks on top
        for i,f in enumerate(self._bookmarks):
            cx,cy=f.centroid
            cv2.circle(out,(cx,cy),int(18*k),(0,0,255),2*t)
            cv2.circle(out,(cx,cy),int(22*k),(255,255,255),t)
            cv2.putText(out,str(i+1),(cx+int(24*k),cy+int(6*k)),
                        cv2.FONT_HERSHEY_DUPLEX,0.7*k,(0,0,255),2*t)
        self.map_view.set_image(out)

    def _rebuild_list(self):
        while self.list_l.count():
            w=self.list_l.takeAt(0).widget()
            if w: w.deleteLater()
        for i,f in enumerate(self._bookmarks):
            row_w=QWidget()
            row_l=QHBoxLayout(row_w); row_l.setContentsMargins(4,2,4,2); row_l.setSpacing(6)
            num=QLabel(f"<b>{i+1}</b>"); num.setFixedWidth(18)
            val=f"p {f.score:.2f}" if f.score is not None else f"ΔE {f.mean_de:.1f}"
            txt=QLabel(
                f"{badge(f.thickness_class)}&nbsp; {val}  ·  {f.area:.0f} px²")
            txt.setToolTip(f.flake_id)
            rm=QPushButton("×"); rm.setFixedSize(24,24); rm.setToolTip("Remove this bookmark")
            rm.setObjectName("red"); rm.setStyleSheet("padding:0; font-size:16px; font-weight:bold;")
            flake_ref=f
            rm.clicked.connect(lambda _,fr=flake_ref: self._remove_bookmark(fr))
            row_l.addWidget(num); row_l.addWidget(txt,stretch=1); row_l.addWidget(rm)
            row_w.setStyleSheet("border-bottom:1px solid #141428;")
            self.list_l.addWidget(row_w)

    def _remove_bookmark(self, f: Flake):
        self._bookmarks=[b for b in self._bookmarks if b.flake_id!=f.flake_id]
        bk_ids=set(b.flake_id for b in self._bookmarks)
        for pin in self.canvas.flake_pins:
            pin["bookmarked"]=(pin.get("flake_id","") in bk_ids)
        self.win.map_tab.mark_dirty()
        self._lbl_bookmarked.setText(f"Bookmarked: {len(self._bookmarks)}")
        self._redraw(); self._rebuild_list()

    def _clear_bookmarks(self):
        self._bookmarks.clear()
        for pin in self.canvas.flake_pins: pin["bookmarked"]=False
        self.win.map_tab.mark_dirty()
        self._lbl_bookmarked.setText("Bookmarked: 0")
        self._redraw(); self._rebuild_list()

    # ── Save ───────────────────────────────────────────────────────────────────

    def _save_bookmarks(self):
        if not self._bookmarks:
            QMessageBox.information(self,"No bookmarks","Bookmark at least one flake first.")
            return
        targets=[{
            "flake_id": f.flake_id,
            "mosaic_x": int(f.centroid[0]),      # pixels in mosaic_latest.tif
            "mosaic_y": int(f.centroid[1]),
            "angle_deg": f.angle,
            "thickness_class": f.thickness_class,
            "mean_de": f.mean_de,
            "score": f.score,
            "area_px2": f.area,
        } for f in self._bookmarks]

        # Also need the mosaic saved to disk for navigate mode
        mosaic_p=self.out/"mosaic_latest.tif"
        cv2.imwrite(str(mosaic_p), self._det_mosaic if self._det_mosaic is not None
                    else self.canvas.get_mosaic())

        tp=self.out/"targets.json"
        with open(tp,"w") as fh:
            json.dump({"mosaic_path":str(mosaic_p.resolve()),
                       "created":datetime.now().strftime("%Y%m%d_%H%M%S"),
                       "targets":targets},fh,indent=2)

        # Annotated preview
        if self._ann_base is not None:
            prev=self._ann_base.copy()
            for i,f in enumerate(self._bookmarks):
                cv2.circle(prev,f.centroid,22,(0,0,255),3)
                cv2.putText(prev,str(i+1),(f.centroid[0]+24,f.centroid[1]+7),
                            cv2.FONT_HERSHEY_DUPLEX,0.8,(0,0,255),2)
            pp=self.out/f"targets_annotated_{datetime.now().strftime('%H%M%S')}.jpg"
            cv2.imwrite(str(pp),prev,[cv2.IMWRITE_JPEG_QUALITY,92])

        self.win.status(f"Saved {len(targets)} target(s) → {tp}")
        QMessageBox.information(self,"Saved",
            f"Targets saved:\n{tp}\n\nMosaic saved:\n{mosaic_p}\n\n"
            f"Use Step 3 — Navigate to return to each flake.")

    # Key shortcuts
    def keypress(self, key):
        if key==Qt.Key.Key_F: self._run_detection()
        elif key==Qt.Key.Key_S: self._save_bookmarks()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — NAVIGATE
# ══════════════════════════════════════════════════════════════════════════════

class NavTab(QWidget):
    """
    Guides the stage back to bookmarked flakes, using the same screen capture as
    the mosaic (so the same pixel scale). The live view is located in the mosaic:
      track  – phase correlation vs. the mosaic at the last known position
      local  – ORB in a 3x3-frame window around it
      global – template match against the whole mosaic at 1/8 scale (when lost)
    """
    ARRIVED_PX = 60

    def __init__(self, canvas: MosaicCanvas, parent_win):
        super().__init__()
        self.canvas = canvas; self.win = parent_win
        self._reg   = FrameRegistrar(MosaicConfig())
        self._pos: Optional[tuple[float, float]] = None   # live-view top-left, canvas coords
        self._state = "—"; self._idx = 0
        self._last_loc = self._last_ok = self._last_global = self._last_ov = 0.0
        self._seen = None
        self._glob_key = None; self._glob_small = None
        self._ov_key = None; self._ov_base = None; self._ov_k = 1.0; self._ov_off = (0, 0)
        self._build()

    def _build(self):
        root=QHBoxLayout(self); root.setContentsMargins(10,10,10,10); root.setSpacing(10)
        lg=self._lg=QGroupBox("  LIVE VIEW — move the stage so the arrow shrinks")
        ll=QVBoxLayout(lg); ll.setContentsMargins(4,8,4,4)
        self.vid=ScaledLabel("Bookmark flakes in Step 2, then come back here")
        self.vid.setMinimumSize(380,280); ll.addWidget(self.vid)
        root.addWidget(lg, stretch=6)

        right=QVBoxLayout(); right.setSpacing(8)
        fg=QGroupBox("  GO THROUGH"); fl=QVBoxLayout(fg); fl.setContentsMargins(8,12,8,8); fl.setSpacing(4)
        self.cmb_type=QComboBox(); self.cmb_type.setToolTip("Which flakes Next and Prev step through")
        self.cmb_type.activated.connect(self._type_chosen); fl.addWidget(self.cmb_type)
        self._mode="bookmarked"; self._mode_by_user=False; self._route_key=None; self._route=[]
        right.addWidget(fg)
        tg=QGroupBox("  TARGET"); tl=QVBoxLayout(tg); tl.setContentsMargins(8,12,8,8); tl.setSpacing(6)
        self._lbl_target=QLabel("—"); self._lbl_target.setWordWrap(True)
        self._lbl_dist=QLabel("—")
        nav_row=QHBoxLayout()
        self.btn_prev=QPushButton("◀  Prev [B]"); self.btn_next=QPushButton("Next [N]  ▶")
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next.clicked.connect(lambda: self._step(+1))
        nav_row.addWidget(self.btn_prev); nav_row.addWidget(self.btn_next)
        st_row=QHBoxLayout(); self._led=LED(); self._lbl_state=QLabel("—")
        st_row.addWidget(self._led); st_row.addWidget(self._lbl_state); st_row.addStretch()
        self.btn_keep=QPushButton("☆  Bookmark this flake  [K]"); self.btn_keep.clicked.connect(self._keep)
        self.btn_reloc=QPushButton("⌖  Re-locate  [L]"); self.btn_reloc.clicked.connect(self._relocate)
        self.btn_drive=QPushButton("🚗  Drive stage to target  [G]"); self.btn_drive.setObjectName("blue")
        self.btn_drive.clicked.connect(self._drive)
        tl.addWidget(self._lbl_target); tl.addWidget(self._lbl_dist)
        tl.addLayout(nav_row); tl.addWidget(self.btn_keep); tl.addLayout(st_row)
        tl.addWidget(self.btn_reloc); tl.addWidget(self.btn_drive)
        right.addWidget(tg)
        og=QGroupBox("  WHERE YOU ARE"); ol=QVBoxLayout(og); ol.setContentsMargins(4,8,4,4)
        self.overview=ScaledLabel(""); self.overview.setMinimumSize(240,150); ol.addWidget(self.overview)
        right.addWidget(og, stretch=1)
        hint=self._hint=QLabel("Arrow = direction of the target in the live image.\n"
                    "Green ring = target in view.\n"
                    "Only areas in the mosaic can be located.")
        hint.setObjectName("section"); hint.setWordWrap(True); right.addWidget(hint)
        rw=QWidget(); rw.setLayout(right); rw.setMaximumWidth(340)
        root.addWidget(rw, stretch=3)

    # ── targets ────────────────────────────────────────────────────────────────

    def _targets(self):
        """The flakes Next / Prev go through: your bookmarks, every flake, or one thickness."""
        pins={p.get("flake_id"): p for p in self.canvas.flake_pins}
        if self._mode=="bookmarked":
            return [pins[f.flake_id] for f in self.win.hunt_tab._bookmarks if f.flake_id in pins]
        ids=tuple(i for i,p in pins.items() if self._mode=="all" or p.get("thickness_class")==self._mode)
        if self._route_key!=(self._mode,ids):
            self._route_key=(self._mode,ids); self._route=self._short_route([pins[i] for i in ids])
        return [pins[i] for i in self._route]

    def _short_route(self, pins):
        """Nearest flake first, then the nearest to that one, and so on: little stage travel."""
        if not pins: return []
        xy=np.array([[p["mx"],p["my"]] for p in pins],float); left=np.ones(len(pins),bool); out=[]
        fr=self.win.last_frame
        at=(np.array(self._pos,float)+[fr.shape[1]/2,fr.shape[0]/2]) if self._pos is not None and fr is not None else xy.min(0)
        for _ in pins:
            d=np.hypot(*(xy-at).T); d[~left]=np.inf; i=int(d.argmin()); left[i]=False; at=xy[i]; out.append(pins[i]["flake_id"])
        return out

    def _refresh_types(self):
        """Fill the list with what the last detection found, with counts."""
        n={}
        for p in self.canvas.flake_pins: n[p.get("thickness_class","")]=n.get(p.get("thickness_class",""),0)+1
        bk=len(self.win.hunt_tab._bookmarks)
        items=[("bookmarked",f"My bookmarks ({bk})"),("all",f"All flakes ({sum(n.values())})")]
        items+=[(k,f"{k} ({n[k]})") for k in CLASS_ORDER+sorted(set(n)-set(CLASS_ORDER)) if k in n]
        if not self._mode_by_user: self._mode="bookmarked" if bk else "all"
        if self._mode not in dict(items): self._mode="all"; self._mode_by_user=False
        if [self.cmb_type.itemText(i) for i in range(self.cmb_type.count())]!=[t for _,t in items]:
            self.cmb_type.clear()
            for k,t in items:
                self.cmb_type.addItem(t,k)
                if k in CLASS_ORDER and _HUNTER_OK:
                    pm=QPixmap(14,14); b,g,r=THICKNESS_COLORS[k]; pm.fill(QColor(r,g,b)); self.cmb_type.setItemIcon(self.cmb_type.count()-1,QIcon(pm))
        self.cmb_type.setCurrentIndex([k for k,_ in items].index(self._mode))

    def _type_chosen(self, i):
        self._mode=self.cmb_type.itemData(i); self._mode_by_user=True; self._route_key=None; self._idx=0
        t=self._targets(); self._show(t)
        self.win.status(f"{len(t)} flake(s) to go through: Next [N], Prev [B], bookmark [K]" if t else
                        "No bookmarks yet: pick a thickness here, or click flakes in Step 2")

    def _step(self, d):
        t=self._targets()
        if not t: return
        self._idx=(self._idx+d) % len(t); self._show(t)

    def _keep(self):
        t=self._targets()
        if not t: return
        fid=t[min(self._idx,len(t)-1)].get("flake_id"); ht=self.win.hunt_tab
        f=next((f for f in ht._flakes if f.flake_id==fid),None)
        if f is None: return
        ht.toggle_bookmark(f); self._refresh_types(); t=self._targets(); self._idx=min(self._idx,max(0,len(t)-1)); self._show(t)

    def _show(self, t):
        self._update_labels(t); self._last_ov=0.0
        live=self.win.last_frame is not None
        self._lg.setTitle("  LIVE VIEW — move the stage so the arrow shrinks" if live else "  ZOOMED IN ON THE CHOSEN FLAKE")
        for w in (self._hint,self.btn_reloc,self.btn_drive): w.setVisible(live)       # these need a microscope
        if self.win.last_frame is None: self._still(t)          # photos only: no live view to draw on

    def _still(self, t):
        """Without a live view, zoom in on the target in the photo or mosaic."""
        if not t or self.canvas._mosaic is None:
            self.vid.clear(); self.vid.setText("Pick what to go through on the right"); self._overview(t); return
        p=t[self._idx]; m=self.canvas.get_mosaic(); H,W=m.shape[:2]; ox,oy=self.canvas.get_offset()
        fl=self.win.hunt_tab._flakes; f=next((f for f in fl if f.flake_id==p.get("flake_id")),None)
        size=max(f.bbox[2:]) if f is not None else 60
        h=int(min(H,max(260,4*size))); w=int(min(W,h*1.35)); cx,cy=p["mx"]-ox,p["my"]-oy
        x0=int(min(max(0,cx-w/2),W-w)); y0=int(min(max(0,cy-h/2),H-h)); k=max(1.0,900.0/w)
        d=cv2.resize(m[y0:y0+h,x0:x0+w],None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)
        for g in ([] if not _HUNTER_OK else fl):
            c=((g.contour-[x0,y0])*k).astype(np.int32); me=g is f; col=THICKNESS_COLORS.get(g.thickness_class,(200,200,200))
            if me or g.thickness_class=="bulk": cv2.drawContours(d,[c],-1,(255,255,255) if me else (190,190,190),7 if me else 2,cv2.LINE_AA)
            cv2.drawContours(d,[c],-1,col,4 if me else 1,cv2.LINE_AA)
        self.vid.set_image(d); self._pos=None; self._view=(x0+ox,y0+oy,w,h)
        self._lbl_dist.setText(f"x {cx:.0f}, y {cy:.0f} px in the photo"); self._lbl_state.setText("photo (no live view)"); self._led.set("#3a4a7a")
        self._overview(t)

    def _relocate(self):
        self._pos=None; self._last_global=0.0
        self.win.status("Re-locating — searching the whole mosaic…")

    def activate(self):
        if self.win.map_tab._auto:
            self.win.map_tab._toggle_auto()            # don't add frames while navigating
        seen=(self.canvas.frame_count, None if self.canvas._mosaic is None else self.canvas._mosaic.shape)
        if seen!=self._seen or self._pos is None:      # mosaic changed: restart from last frame
            self._seen=seen; self._pos=None
            if self.canvas._H_abs:
                H=self.canvas._H_abs[-1]; self._pos=(float(H[0,2]), float(H[1,2]))
        self._refresh_types(); t=self._targets()
        if not t:
            self._show(t); self.win.status("Nothing to go through yet: run Detect in Step 2 first"); return
        self._idx=min(self._idx, len(t)-1); self._show(t)
        self.win.status(f"Navigate: {len(t)} flake(s). Next [N], Prev [B], bookmark [K]"
                        + ("" if self.win.last_frame is None else ". Move the stage toward the arrow."))

    def _update_labels(self, targets):
        if not targets:
            self._lbl_target.setText("—"); self.btn_keep.setText("☆  Bookmark this flake  [K]"); return
        t=targets[self._idx]
        self.btn_keep.setText("★  Bookmarked: remove  [K]" if t.get("bookmarked") else "☆  Bookmark this flake  [K]")
        self._lbl_target.setText(
            f"<b>{self._idx+1}/{len(targets)}</b>  {t.get('flake_id','')}<br>"
            f"{badge(t.get('thickness_class',''))}&nbsp; "
            + (f"p={t['score']:.2f}" if t.get('score') is not None else f"ΔE={t.get('mean_de',0):.1f}")
            + f"  {t.get('area_px2',0):.0f}px²")

    # ── localisation ───────────────────────────────────────────────────────────

    @staticmethod
    def _bp(x):
        x=x.astype(np.float32)
        return robust_clip(cv2.GaussianBlur(x,(0,0),0.7) - cv2.GaussianBlur(x,(0,0),6.0))

    def _patch(self, x, y, w, h):
        m=self.canvas._mosaic; H,W=m.shape[:2]
        out=np.zeros((h,w),np.uint8)
        x0,y0=max(0,x),max(0,y); x1,y1=min(W,x+w),min(H,y+h)
        if x1>x0 and y1>y0:
            out[y0-y:y1-y, x0-x:x1-x]=cv2.cvtColor(m[y0:y1,x0:x1], cv2.COLOR_BGR2GRAY)
        return out

    def _track(self, g, pos, robust=False):
        fh,fw=g.shape; x,y=int(round(pos[0])),int(round(pos[1]))
        ref=self._patch(x,y,fw,fh)
        if cv2.countNonZero(ref) < 0.3*ref.size: return None
        k=2; sz=(max(8,fw//k), max(8,fh//k))
        t=self._reg.phase(cv2.resize(ref,sz,interpolation=cv2.INTER_AREA),
                          cv2.resize(g,sz,interpolation=cv2.INTER_AREA), robust=robust)
        if t is None: return None
        return (x+k*t[0], y+k*t[1])

    def _local(self, g, pos):
        fh,fw=g.shape; x,y=int(round(pos[0])),int(round(pos[1]))
        m=self.canvas._mosaic; H,W=m.shape[:2]
        cx,cy=max(0,x-fw),max(0,y-fh); cx2,cy2=min(W,x+2*fw),min(H,y+2*fh)
        if cx2<=cx or cy2<=cy: return None
        crop=cv2.cvtColor(m[cy:cy2,cx:cx2], cv2.COLOR_BGR2GRAY)
        if cv2.countNonZero(crop)<1000: return None
        Hr=self._reg.orb(crop, g)
        if Hr is None: return None
        return (cx+float(Hr[0,2]), cy+float(Hr[1,2]))

    def _global(self, g):
        m=self.canvas._mosaic; k=8
        key=(self.canvas.frame_count, m.shape)
        if self._glob_key!=key:
            gm=cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
            small=cv2.resize(gm,(max(1,gm.shape[1]//k),max(1,gm.shape[0]//k)),
                             interpolation=cv2.INTER_AREA)
            self._glob_small=self._bp(small); self._glob_key=key
        fh,fw=g.shape
        T=self._bp(cv2.resize(g,(max(1,fw//k),max(1,fh//k)),interpolation=cv2.INTER_AREA))
        T=T*FrameRegistrar._taper(*T.shape, m=max(2, min(T.shape)//8))   # see _bandpass
        M=self._glob_small
        if T.shape[0]>M.shape[0] or T.shape[1]>M.shape[1]: return None
        r=cv2.matchTemplate(M, T, cv2.TM_CCOEFF_NORMED)
        r[~np.isfinite(r)]=-1.0
        # Coarse candidates are only hints: each is verified at full detail by the
        # tracker (correlation on the real overlap) and the first that passes wins.
        for _ in range(6):
            _,v,_,(px,py)=cv2.minMaxLoc(r)
            if v<0.05: break
            pos=self._track(g, (float(px*k), float(py*k)), robust=True)
            if pos is not None: return pos
            cv2.circle(r,(px,py),max(3,T.shape[1]//4),-1.0,-1)
        return None

    # ── motorised stage: mosaic pixels <-> stage millimetres ───────────────────

    def _stage_pairs(self):
        c=self.canvas
        if not c.frame_wh: return [], []
        fw,fh=c.frame_wh; src=[]; dst=[]
        for H,xy in zip(c._H_abs, c._stage_xy):
            if xy is None: continue
            src.append(cv2.perspectiveTransform(np.float32([[[fw/2,fh/2]]]),H)[0,0]); dst.append(xy)
        return src, dst

    def _map_fn(self, to_stage=True):
        """Mosaic px (view centre) -> stage mm, or the inverse. None if unknown."""
        src,dst=self._stage_pairs()
        if not _STAGE_OK or not src: return None
        a,b=(src,dst) if to_stage else (dst,src)
        M=stg.fit_affine(a,b)
        if M is not None: return lambda x,y: tuple(M @ [x,y,1.0])
        A=self.win.scan_tab.A
        if A is None: return None
        A=A if not to_stage else np.linalg.inv(A)
        p0,q0=np.asarray(a[0],float),np.asarray(b[0],float)
        return lambda x,y: tuple(q0 + A @ (np.array([x,y])-p0))

    def _drive(self):
        st=self.win.stage; t=self._targets()
        if not t: return
        if st is None:
            self.win.status("Connect a stage in Auto Scan to drive to targets"); return
        f=self._map_fn(to_stage=True)
        if f is None:
            self.win.status("This mosaic has no stage positions — build it with Auto Scan to drive"); return
        tg=t[self._idx]; x,y=f(tg["mx"], tg["my"])
        try: st.move_to(x,y)
        except Exception as e: self.win.status(f"Stage error: {e}"); return
        if st.needs_confirm:
            self.win.status(f"Move the stage to X = {x:.3f} mm, Y = {y:.3f} mm"); st.confirm()
        else:
            self.win.status(f"Driving to target {self._idx+1}: X = {x:.3f} mm, Y = {y:.3f} mm")

    def _localise(self, frame, now):
        g=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY); pos=None
        prior=self._pos
        st=self.win.stage
        if st is not None and not st.needs_confirm:          # the stage knows where it is
            f=self._map_fn(to_stage=False)
            if f is not None:
                cx,cy=f(*st.position()); fh,fw=g.shape
                prior=(cx-fw/2.0, cy-fh/2.0)
        if prior is not None:
            pos=self._track(g, prior) or self._local(g, prior)
        if pos is None and now-self._last_global>=1.0:
            self._last_global=now; pos=self._global(g)
        if pos is not None:
            self._pos=pos; self._last_ok=now; self._state="LOCKED"
        elif now-self._last_ok>1.0:
            self._state="LOST"

    # ── per-frame ──────────────────────────────────────────────────────────────

    def on_frame(self, frame: np.ndarray):
        if self.canvas._mosaic is None: return
        now=time.time()
        if now-self._last_loc>=0.12:
            self._last_loc=now; self._localise(frame, now)
        targets=self._targets()
        if targets: self._idx=min(self._idx, len(targets)-1)
        self._draw(frame, targets)
        if now-self._last_ov>=0.5:
            self._last_ov=now; self._overview(targets)

    def _draw(self, frame, targets):
        now_on=(self._idx, len(targets), targets[self._idx].get("flake_id") if targets else None)
        if getattr(self, "_shown_idx", None) != now_on:
            self._shown_idx=now_on; self._update_labels(targets)
        d=frame.copy(); fh,fw=d.shape[:2]; k=max(1.0, max(fh,fw)/1000.0); t1=max(1,int(round(k)))
        locked=self._state=="LOCKED" and self._pos is not None
        self._led.set("#22c044" if locked else "#c03020")
        self._lbl_state.setText("LOCKED" if locked else (self._state if self._state!="—" else "searching…"))
        cv2.rectangle(d,(0,0),(fw,int(34*k)),(15,15,20),-1)
        if not targets:
            head="Nothing chosen: pick a thickness on the right"; self._lbl_dist.setText("—")
        else:
            t=targets[self._idx]
            head=f"Target {self._idx+1}/{len(targets)}: {t.get('flake_id','')}  {t.get('thickness_class','')}"
            if not locked:
                cv2.putText(d,"LOST - move to an area in the mosaic",(int(fw*0.12),fh//2),
                            cv2.FONT_HERSHEY_DUPLEX,0.9*k,(0,80,255),2*t1,lineType=cv2.LINE_AA)
                self._lbl_dist.setText("Distance: —")
            else:
                tx=t["mx"]-self._pos[0]; ty=t["my"]-self._pos[1]       # target in live px
                cx,cy=fw/2.0,fh/2.0; dx,dy=tx-cx,ty-cy; dist=float(np.hypot(dx,dy))
                A=self.win.scan_tab.A
                mm=("" if A is None else
                    f"  ≈ {dist/max(1e-9, 0.5*(np.hypot(*A[:,0])+np.hypot(*A[:,1]))):.2f} mm")
                self._lbl_dist.setText(f"Distance: {dist:.0f} px{mm}")
                if dist<self.ARRIVED_PX*k:
                    cv2.circle(d,(int(tx),int(ty)),int(self.ARRIVED_PX*k),(50,255,80),3*t1)
                    cv2.putText(d,"TARGET HERE",(int(cx-90*k),int(cy+(self.ARRIVED_PX+35)*k)),
                                cv2.FONT_HERSHEY_DUPLEX,0.9*k,(50,255,80),2*t1,lineType=cv2.LINE_AA)
                else:
                    if 0<=tx<fw and 0<=ty<fh:
                        cv2.circle(d,(int(tx),int(ty)),int(30*k),(0,165,255),2*t1)
                    ux,uy=dx/dist,dy/dist; r=min(fw,fh)/4.0
                    cv2.arrowedLine(d,(int(cx-ux*r*0.4),int(cy-uy*r*0.4)),(int(cx+ux*r),int(cy+uy*r)),
                                    (0,80,255),5*t1,tipLength=0.28,line_type=cv2.LINE_AA)
                    cv2.putText(d,f"{dist:.0f}px",(int(cx-30*k),int(cy+r+30*k)),
                                cv2.FONT_HERSHEY_SIMPLEX,0.7*k,(0,80,255),2*t1,lineType=cv2.LINE_AA)
        cv2.putText(d,head,(int(8*k),int(23*k)),cv2.FONT_HERSHEY_SIMPLEX,0.5*k,
                    (255,255,100),t1,lineType=cv2.LINE_AA)
        self.vid.set_image(d)

    def _overview(self, targets):
        m=self.canvas._mosaic
        if m is None: return
        key=(self.canvas.frame_count, m.shape, self._mode,
             tuple((p.get("flake_id"), p.get("bookmarked")) for p in self.canvas.flake_pins))
        if self._ov_key!=key:
            mos=self.canvas.get_mosaic()
            ann=self.canvas.draw_overlay(mos, show_grid=False, pins=targets)      # only what you go through
            kk=min(1.0, 900.0/max(ann.shape[:2]))
            self._ov_base=cv2.resize(ann,(max(1,int(ann.shape[1]*kk)),max(1,int(ann.shape[0]*kk))),
                                     interpolation=cv2.INTER_AREA)
            self._ov_k=kk; self._ov_off=self.canvas.get_offset(); self._ov_key=key
        out=self._ov_base.copy(); kk=self._ov_k; ox,oy=self._ov_off
        if targets:
            t=targets[self._idx]
            cv2.circle(out,(int((t["mx"]-ox)*kk),int((t["my"]-oy)*kk)),9,(0,0,255),2)
        v=getattr(self,"_view",None)
        if self.win.last_frame is None and v is not None and targets:
            cv2.rectangle(out,(int((v[0]-ox)*kk),int((v[1]-oy)*kk)),(int((v[0]+v[2]-ox)*kk),int((v[1]+v[3]-oy)*kk)),(255,200,80),2)
        if self._pos is not None and self.win.last_frame is not None:
            fh,fw=self.win.last_frame.shape[:2]
            x0=int((self._pos[0]-ox)*kk); y0=int((self._pos[1]-oy)*kk)
            col=(0,255,120) if self._state=="LOCKED" else (0,140,255)
            cv2.rectangle(out,(x0,y0),(x0+int(fw*kk),y0+int(fh*kk)),col,2)
        self.overview.set_image(out)

    def keypress(self, key):
        if key==Qt.Key.Key_N: self._step(+1)
        elif key==Qt.Key.Key_B: self._step(-1)
        elif key==Qt.Key.Key_L: self._relocate()
        elif key==Qt.Key.Key_G: self._drive()
        elif key==Qt.Key.Key_K: self._keep()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN WINDOW
# ══════════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self, output_dir="./session", source: Optional[dict]=None):
        """
        source: {"kind": "screen", "region": {...}}  – a region of the desktop
                {"kind": "camera", "index": 0}       – any camera OpenCV can open
                {"kind": "sim", "world": img|None}   – demo microscope + motorised stage
                {"kind": "none"}                     – images from disk only
        """
        super().__init__()
        self.source = source or {"kind": "none"}
        self.stage = None; self.sim = None
        if self.source["kind"] == "sim" and _STAGE_OK:
            world = self.source.get("world")
            self.sim = stg.MicroscopeSimulator(world if world is not None else stg.make_demo_chip())
            self.stage = self.sim.stage
        self.out=Path(output_dir); self.out.mkdir(parents=True,exist_ok=True)
        self.cfg     = MosaicConfig()
        self.canvas  = MosaicCanvas(self.cfg)
        self.motion  = MotionGuard(self.cfg.motion_threshold, self.cfg.still_frames_needed,
                                    self.cfg.motion_border_frac)
        self.det_cfg = DetectionConfig() if _HUNTER_OK else None
        self.detector= (FlakeHunterPipeline(self.det_cfg,str(self.out/"flakes"))
                        if _HUNTER_OK else None)
        self.last_frame: Optional[np.ndarray] = None
        self.last_frame_t = 0.0
        self._frame_new = False
        self._saved_path: Optional[Path] = None
        self._cam: Optional[CameraThread] = None

        self._build_ui()
        # Process only the newest frame, ~20x/s: frames that arrive while the GUI
        # is busy are dropped instead of queueing up (no growing lag).
        self._ftimer = QTimer(self); self._ftimer.timeout.connect(self._process_frame)
        self._ftimer.start(50)
        self.setWindowTitle(f"Flake Hunter {VERSION}")
        self.resize(1380,840)
        k = self.source["kind"]
        if k == "screen" and self.source.get("region"):
            self.start_screen_capture(self.source["region"])
        elif k == "camera":
            self._start_thread(CameraThread("camera", index=int(self.source.get("index", 0))),
                               f"Camera {self.source.get('index',0)}")
        elif k == "sim" and self.sim is not None:
            self._start_thread(CameraThread("sim", sim=self.sim), "Demo")
            self.tabs.setCurrentWidget(self.scan_tab); self.scan_tab.sync_ui()
            self.status(f"Demo: simulated {self.sim.w_mm:.1f} × {self.sim.h_mm:.1f} mm chip, "
                        f"{self.sim.um_per_px:.2f} µm/px. Auto-calibrate, set two corners, Start scan.")
        else:
            self.tabs.setCurrentWidget(self.hunt_tab)
            self.status("Images only — open a flake image or a set of tiles (or drop files here)")

    def _start_thread(self, th: "CameraThread", label: str):
        self._cam = th
        th.frame_ready.connect(self._on_frame)
        th.error.connect(lambda e: self.status(f"{label}: {e}"))
        th.start()

    def start_screen_capture(self, region: dict):
        """Called after region picker completes."""
        self._cam = CameraThread("screen", region=region)
        self._cam.frame_ready.connect(self._on_frame)
        self._cam.error.connect(lambda e: self.status(f"Screen capture error: {e}"))
        self._cam.start()

    def _build_ui(self):
        self.setStyleSheet(STYLE)
        central=QWidget(); self.setCentralWidget(central)
        vl=QVBoxLayout(central); vl.setContentsMargins(0,0,0,0); vl.setSpacing(0)

        # Tabs
        self.tabs=QTabWidget()
        self.tabs.setTabPosition(QTabWidget.TabPosition.North)
        self.tabs.currentChanged.connect(self._on_tab_change)
        vl.addWidget(self.tabs)

        self.map_tab  = MapTab(self.canvas, self.cfg, self.motion, self)
        self.scan_tab = ScanTab(self.canvas, self)
        self.hunt_tab = HuntTab(self.canvas, self.det_cfg, self.out, self)
        self.nav_tab  = NavTab(self.canvas, self)

        self.map_tab.switch_to_hunt.connect(lambda: self.tabs.setCurrentWidget(self.hunt_tab))

        self.tabs.addTab(self.map_tab,  "  📡  STEP 1 — MAP (MANUAL)  ")
        self.tabs.addTab(self.scan_tab, "  🤖  STEP 1 — AUTO SCAN  ")
        self.tabs.addTab(self.hunt_tab, "  🔬  STEP 2 — HUNT FLAKES  ")
        self.tabs.addTab(self.nav_tab,  "  🧭  STEP 3 — NAVIGATE  ")

        # Status bar
        self._sb=QStatusBar(); self.setStatusBar(self._sb)
        self._sb.showMessage("Ready")

    def status(self, msg): self._sb.showMessage(msg)

    def _on_tab_change(self, idx):
        w=self.tabs.widget(idx)
        if w is self.hunt_tab: self.hunt_tab.activate()
        elif w is self.nav_tab: self.nav_tab.activate()
        elif w is self.scan_tab: self.scan_tab.activate()

    def _on_frame(self, frame):
        self.last_frame=frame; self.last_frame_t=time.time(); self._frame_new=True

    def _process_frame(self):
        if not self._frame_new or self.last_frame is None: return
        self._frame_new=False; frame=self.last_frame
        # Always feed Map tab (motion guard, auto-add) regardless of the active tab
        self.map_tab.on_frame(frame)
        w=self.tabs.currentWidget()
        if w is self.scan_tab: self.scan_tab.on_frame(frame)
        elif w is self.nav_tab: self.nav_tab.on_frame(frame)

    def save_session(self):
        mosaic=self.canvas.get_mosaic()
        if not mosaic.any(): self.status("Nothing to save yet"); return
        ts=datetime.now().strftime("%Y%m%d_%H%M%S")
        mp=self.out/f"mosaic_{ts}.tif"; cv2.imwrite(str(mp),mosaic)
        ap=self.out/f"mosaic_{ts}_annotated.jpg"
        cv2.imwrite(str(ap),self.canvas.draw_overlay(mosaic),[cv2.IMWRITE_JPEG_QUALITY,92])
        if self.canvas.flake_pins:
            fields=list(self.canvas.flake_pins[0].keys())
            cp=self.out/f"pins_{ts}.csv"
            with open(cp,"w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(self.canvas.flake_pins)
        with open(self.out/"mosaic_meta.json","w") as f:
            json.dump({"mosaic_path":str(mp.resolve()),"created":ts,
                       "frames":self.canvas.frame_count,"pins":len(self.canvas.flake_pins)},f,indent=2)
        self._saved_path=mp
        self.status(f"Saved → {mp.name}")
        QMessageBox.information(self,"Saved",f"Mosaic TIFF:\n{mp}\n\nAnnotated preview:\n{ap}")

    def reset_mosaic(self, ask=True):
        if ask:
            r=QMessageBox.question(self,"Reset?","Reset the mosaic? All frames and pins will be lost.",
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No)
        if not ask or r==QMessageBox.StandardButton.Yes:
            self.canvas.reset()
            self.hunt_tab._flakes=[]; self.hunt_tab._bookmarks=[]
            self.hunt_tab._ann_base=None; self.hunt_tab._det_mosaic=None
            self.hunt_tab.map_view._pm=None; self.hunt_tab.map_view.clear()
            self.hunt_tab._redraw()
            self.hunt_tab._rebuild_list(); self.hunt_tab._lbl_found.setText("Flakes: —")
            self.hunt_tab._lbl_bookmarked.setText("Bookmarked: 0")
            nv=self.nav_tab; nv._pos=None; nv._seen=None; nv._idx=0; nv._mode_by_user=False; nv._route_key=None; nv._view=None
            self.map_tab.mark_dirty()
            self.status("Mosaic reset — ready for a new session")

    def keyPressEvent(self, e):
        k=e.key(); w=self.tabs.currentWidget()
        if k==Qt.Key.Key_F11 or (k==Qt.Key.Key_Escape and self.isFullScreen()):
            self.showMaximized() if self.isFullScreen() else self.showFullScreen(); return
        arrows={Qt.Key.Key_Left:(-1,0),Qt.Key.Key_Right:(1,0),Qt.Key.Key_Up:(0,1),Qt.Key.Key_Down:(0,-1)}
        if k in arrows and self.stage is not None and w in (self.scan_tab, self.nav_tab):
            self.scan_tab.jog(*arrows[k]); return
        if w is self.map_tab: self.map_tab.keypress(k)
        elif w is self.hunt_tab: self.hunt_tab.keypress(k)
        elif w is self.nav_tab: self.nav_tab.keypress(k)

    def closeEvent(self, e):
        self.scan_tab._stop()
        if self._cam: self._cam.stop()
        if self.stage is not None and (self.sim is None or self.stage is not self.sim.stage):
            try: self.stage.close()
            except Exception: pass
        super().closeEvent(e)


# ══════════════════════════════════════════════════════════════════════════════
# OFFLINE FOLDER STITCH
# ══════════════════════════════════════════════════════════════════════════════

def stitch_folder(image_dir, output_dir, cfg=None):
    cfg=cfg or MosaicConfig(); canvas=MosaicCanvas(cfg)
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in Path(image_dir).iterdir()
                 if p.suffix.lower() in {".png",".jpg",".jpeg",".tif",".tiff",".bmp"})
    if not files: raise FileNotFoundError(f"No images in {image_dir}")
    print(f"[Stitch] {len(files)} files …")
    for i,fp in enumerate(files):
        f=cv2.imread(str(fp))
        if f is None: continue
        ok,m=canvas.add_frame(f)
        print(f"  [{i:03d}] {fp.name:40s} {'✓' if ok else '✗'} ({m})")
    mosaic=canvas.get_mosaic()
    mp=out/f"stitched_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tif"
    cv2.imwrite(str(mp),mosaic); print(f"[Stitch] → {mp}"); return mosaic


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# PYQT6 SCREEN REGION PICKER
# Fully self-contained — no tkinter, no extra dependencies beyond PyQt6 + dxcam/mss.
# The picker window is frameless, full-screen, semi-transparent.
# User drags a rectangle over the LCmicroscope live view and releases.
# ══════════════════════════════════════════════════════════════════════════════

class RegionPicker(QWidget):
    """
    Full-screen semi-transparent overlay for selecting a screen region.
    Emits `region_selected` with a region dict when the user
    finishes dragging, or `cancelled` if they press Escape.
    """
    region_selected = pyqtSignal(dict)
    cancelled       = pyqtSignal()

    def __init__(self):
        super().__init__()
        # Frameless, always-on-top, translucent
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setCursor(Qt.CursorShape.CrossCursor)

        # Cover the full virtual desktop (all monitors)
        total = QGuiApplication.primaryScreen().virtualGeometry()
        self.setGeometry(total)

        self._start = None
        self._end   = None
        self._dragging = False

        # Show and force to front — use a short timer so the
        # event loop is running before we grab focus (fixes Windows)
        self.show()
        QTimer.singleShot(100, self._force_front)

    def _force_front(self):
        self.showFullScreen()
        self.raise_()
        self.activateWindow()
        self.setFocus()

    # ── painting ───────────────────────────────────────────────────────────────

    def paintEvent(self, e):
        from PyQt6.QtGui import QPainter, QColor, QPen, QFont
        p = QPainter(self)

        # Dark semi-transparent overlay
        p.fillRect(self.rect(), QColor(0, 0, 0, 120))

        if self._dragging and self._start and self._end:
            rx = min(self._start.x(), self._end.x())
            ry = min(self._start.y(), self._end.y())
            rw = abs(self._end.x() - self._start.x())
            rh = abs(self._end.y() - self._start.y())

            # Cut-out: clear the selected region so you see through to LCmicroscope
            p.setCompositionMode(
                QPainter.CompositionMode.CompositionMode_Clear)
            p.fillRect(rx, ry, rw, rh, QColor(0, 0, 0, 0))
            p.setCompositionMode(
                QPainter.CompositionMode.CompositionMode_SourceOver)

            # Green border
            pen = QPen(QColor(0, 255, 136), 3)
            pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawRect(rx, ry, rw, rh)

            # Size label
            p.setPen(QColor(0, 255, 136))
            p.setFont(QFont("Arial", 12, QFont.Weight.Bold))
            lx = rx + 6
            ly = ry - 10 if ry > 30 else ry + rh + 22
            p.drawText(lx, ly, f"{rw} × {rh} px")

        # Instruction banner at top
        p.fillRect(0, 0, self.width(), 52, QColor(10, 10, 30, 210))
        p.setPen(QColor(220, 220, 255))
        p.setFont(QFont("Arial", 13, QFont.Weight.Bold))
        p.drawText(0, 0, self.width(), 52,
                   Qt.AlignmentFlag.AlignCenter,
                   "Drag a rectangle around the LCmicroscope live-view area  "
                   "—  release mouse to confirm  |  Esc to cancel")

    # ── mouse events ───────────────────────────────────────────────────────────

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._start    = e.position().toPoint()
            self._end      = self._start
            self._dragging = True
            self.update()

    def mouseMoveEvent(self, e):
        if self._dragging:
            self._end = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self._end = e.position().toPoint()
            self.update()

            x0 = min(self._start.x(), self._end.x())
            y0 = min(self._start.y(), self._end.y())
            x1 = max(self._start.x(), self._end.x())
            y1 = max(self._start.y(), self._end.y())

            if x1 - x0 < 30 or y1 - y0 < 30:
                # Too small — reset and let user try again
                self._start = None; self._end = None
                self.update()
                return

            # Convert widget coords → screen coords
            # (handles HiDPI and multi-monitor offsets)
            geo    = self.geometry()
            region = {
                "top":    y0 + geo.top(),
                "left":   x0 + geo.left(),
                "width":  x1 - x0,
                "height": y1 - y0,
            }
            self.hide()
            self.region_selected.emit(region)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self.hide()
            self.cancelled.emit()


# ══════════════════════════════════════════════════════════════════════════════
# STARTUP DIALOG  — shown before the main window
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
# STARTUP DIALOG
# ══════════════════════════════════════════════════════════════════════════════

class StartupDialog(QWidget):
    """
    Shown once at launch: pick where images come from. Nothing here is tied to one
    microscope — any viewer on screen, any camera, a simulated set-up, or files.
    """
    launch = pyqtSignal(dict)

    def __init__(self, default_output="./session"):
        super().__init__()
        self._out = default_output
        self.setWindowTitle("Flake Hunter")
        self.setFixedSize(500, 540)
        self.setStyleSheet(STYLE)
        self._build()
        sg = QGuiApplication.primaryScreen().availableGeometry()
        self.move(sg.center() - self.rect().center())

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(34, 26, 34, 22)
        root.setSpacing(10)

        title = QLabel("FLAKE HUNTER")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size:24px; font-weight:bold; color:#8080ff; letter-spacing:5px;")
        root.addWidget(title)
        sub = QLabel("2D Material Mapping, Detection & Navigation")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet("color:#505088; font-size:11px;")
        root.addWidget(sub)
        line = QFrame(); line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("background:#1a1a2e; max-height:1px;")
        root.addWidget(line)

        lab = QLabel("CHOOSE AN IMAGE SOURCE"); lab.setObjectName("section")
        root.addWidget(lab)
        left = "text-align:left; padding-left:14px;"

        self._btn = QPushButton("🖥   Screen region — LCmicroscope or any camera viewer")
        self._btn.setObjectName("blue"); self._btn.setMinimumHeight(46); self._btn.setStyleSheet(left)
        self._btn.clicked.connect(self._start)
        root.addWidget(self._btn)

        row = QHBoxLayout()
        self.b_cam = QPushButton("📷   USB / built-in camera")
        self.b_cam.setMinimumHeight(46); self.b_cam.setStyleSheet(left)
        self.b_cam.clicked.connect(lambda: self._emit({"kind": "camera", "index": self.spn_cam.value()}))
        self.spn_cam = QSpinBox(); self.spn_cam.setRange(0, 9); self.spn_cam.setPrefix("index ")
        self.spn_cam.setMinimumHeight(46)
        row.addWidget(self.b_cam, 3); row.addWidget(self.spn_cam, 1)
        root.addLayout(row)

        self.b_demo = QPushButton("🧪   Demo — simulated microscope + motorised stage")
        self.b_demo.setObjectName("amber"); self.b_demo.setMinimumHeight(46); self.b_demo.setStyleSheet(left)
        self.b_demo.clicked.connect(lambda: self._emit({"kind": "sim"}))
        self.b_demo_img = QPushButton("…or use my own chip image in the demo")
        self.b_demo_img.setStyleSheet("border:none; background:transparent; color:#8080c0; "
                                      "text-align:right; padding:0 4px;")
        self.b_demo_img.clicked.connect(self._demo_own)
        root.addWidget(self.b_demo); root.addWidget(self.b_demo_img)

        self.b_imgs = QPushButton("🖼   Images only — open photos or tiles, no live view")
        self.b_imgs.setMinimumHeight(46); self.b_imgs.setStyleSheet(left)
        self.b_imgs.clicked.connect(lambda: self._emit({"kind": "none"}))
        root.addWidget(self.b_imgs)

        if not _STAGE_OK:
            for b in (self.b_demo, self.b_demo_img): b.setEnabled(False)

        root.addStretch()
        hint = QLabel("Screen region works with any viewer window, including the\n"
                      "LC35 / LCmicroscope, which blocks direct camera access.")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("color:#404068; font-size:10px;")
        root.addWidget(hint)
        note = QLabel("Output: " + self._out)
        note.setStyleSheet("color:#303058; font-size:10px;")
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(note)

    def _emit(self, src: dict):
        self.hide()
        self.launch.emit(src)

    def _demo_own(self):
        p, _ = QFileDialog.getOpenFileName(self, "Chip image for the demo", "",
                                           "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)")
        if not p: return
        img = imread_any(p)
        if img is None:
            QMessageBox.warning(self, "Demo", f"Could not read:\n{p}"); return
        self._emit({"kind": "sim", "world": img})

    def _start(self):
        if not _CAPTURE_OK:
            QMessageBox.critical(self, "Missing capture backend",
                "No screen capture backend found.\n\n"
                "Open PowerShell and run:\n"
                "    py -m pip install dxcam\n\n"
                "Then restart the app.")
            return
        # Countdown so the user can switch to the viewer window first
        self._countdown = 3
        self._btn.setEnabled(False)
        self._btn.setText(f"Switch to your microscope viewer now…  {self._countdown}")
        self._timer = QTimer()
        self._timer.timeout.connect(self._tick)
        self._timer.start(1000)

    def _tick(self):
        self._countdown -= 1
        if self._countdown > 0:
            self._btn.setText(f"Switch to your microscope viewer now…  {self._countdown}")
        else:
            self._timer.stop()
            self._btn.setText("Drag a box over the live view…")
            self.hide()
            QTimer.singleShot(200, lambda: self.launch.emit({"kind": "screen"}))


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Flake Hunter — Mosaic Builder")
    p.add_argument("--output_dir", type=str, default="./session")
    p.add_argument("--stitch",     type=str, default=None,
                   help="Offline folder stitch: path to a folder of images")
    args = p.parse_args()

    if args.stitch:
        stitch_folder(args.stitch, args.output_dir)
        return

    app = QApplication(sys.argv)
    app.setApplicationName("Flake Hunter")

    def _open(src):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            win = MainWindow(args.output_dir, src)
        finally:
            QApplication.restoreOverrideCursor()
        if src["kind"] == "screen":
            r = src["region"]
            win.status(f"Capturing screen region — {r['width']}×{r['height']} px  |  "
                       "Pan the stage, press Space or enable Auto-add to build the mosaic.")
        win.showMaximized()
        app._win = win

    def _launch(src):
        if src["kind"] != "screen":
            _open(src); return
        picker = RegionPicker()
        picker.region_selected.connect(lambda region: _open({"kind": "screen", "region": region}))
        picker.cancelled.connect(_show_dialog)
        app._picker = picker

    def _show_dialog():
        dlg = StartupDialog(args.output_dir)
        dlg.launch.connect(_launch)
        dlg.show()
        app._dlg = dlg

    _show_dialog()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

