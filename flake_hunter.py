"""
flake_hunter.py  v3 — Lab ΔE detection · analyze · navigate
=============================================================
Companion to mosaic_builder.py.  Can be run stand-alone (CLI) or
imported by the GUI (FlakeHunterApp in mosaic_builder.py).

Three operational modes
-----------------------
  analyze   – loads a saved mosaic TIFF, detects flakes, user bookmarks targets
  navigate  – ORB-matches live camera to mosaic, draws orientation-agnostic
               direction arrow to each bookmarked target. Opens the camera with
               OpenCV, which the LC35 blocks — with the LC35 use
               "Step 3 — Navigate" in mosaic_builder.py instead.
  live      – classic frame-by-frame flake detection on live camera
  folder    – folder-watch for microscope auto-save
  image     – single image (batch / test)

Key algorithmic change vs v1/v2
---------------------------------
Detection is now based on CIE L*a*b* ΔE from a **measured SiO₂ reference
colour** rather than raw green-channel intensity.  This makes the threshold
independent of lamp power, camera AGC, and substrate batch.

Dependencies
------------
  pip install opencv-python numpy PyQt6
"""

from __future__ import annotations
import cv2
import numpy as np
import csv
import json
import time
import argparse
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# Colour helpers
# ──────────────────────────────────────────────────────────────────────────────

_DEFAULT_SIO2_BGR = np.array([175, 143, 195], dtype=np.float32)


def bgr_to_lab(bgr_u8: np.ndarray) -> np.ndarray:
    # float32 input gives true CIELAB (L 0-100, a/b ±127) — matches skimage.rgb2lab
    # to <0.5 ΔE. The old uint8 fallback (used when skimage was missing) scaled L
    # by 2.55, which silently changed every ΔE threshold.
    return cv2.cvtColor(bgr_u8.astype(np.float32) * (1.0/255.0), cv2.COLOR_BGR2Lab)


def bgr_pixel_to_lab(bgr: np.ndarray) -> np.ndarray:
    return bgr_to_lab(np.clip(bgr, 0, 255).astype(np.uint8).reshape(1, 1, 3))[0, 0]


def delta_e_map(lab_img: np.ndarray, lab_ref: np.ndarray) -> np.ndarray:
    diff = lab_img - lab_ref[np.newaxis, np.newaxis, :]
    return np.sqrt((diff ** 2).sum(axis=2))


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Flake:
    flake_id:        str
    centroid:        tuple
    angle:           float
    area:            float
    mean_de:         float
    thickness_class: str
    contour:         np.ndarray
    bbox:            tuple
    min_rect:        tuple
    paired_with:     Optional[str]   = None
    pair_angle_diff: Optional[float] = None
    score:           Optional[float] = None    # confidence, from the trained engines


@dataclass
class DetectionConfig:
    sio2_bgr: np.ndarray = field(
        default_factory=lambda: _DEFAULT_SIO2_BGR.copy()
    )
    de_thresh_low:  float = 4.0
    de_thresh_high: float = 28.0    # above this = bulk (thick crystals, HOPG), found separately
    green_channel_blur: int = 5
    min_flake_area: int = 300
    max_flake_area: int = 100_000_000   # no practical limit; see max_flake_frac
    max_flake_frac: float = 0.6         # skip a region covering more than this share of the image
    mono_de_max:  float = 8.0
    thin_de_max:  float = 15.0
    thick_de_max: float = 28.0
    pair_angle_tolerance_deg: float = 3.0
    pair_max_distance_px:     int   = 600
    morph_kernel_size: int = 3
    morph_iterations:  int = 2
    # ΔE is measured against a smooth *local* substrate colour, so vignetting,
    # seams between tiles and SiO2 thickness drift across the chip don't read as
    # flakes. Flakes of any size are left out of it (substrate-like pixels only).
    local_background: bool = True
    bg_window_px:     int  = 400
    edge_margin_px:   int  = 32     # ignore this band along mosaic edges / stitching gaps
    halo_px:          int  = 10     # blurred rim around bulk crystals that isn't a thin flake


# ──────────────────────────────────────────────────────────────────────────────
# Segmenter
# ──────────────────────────────────────────────────────────────────────────────

class FlakeSegmenter:
    def __init__(self, cfg: DetectionConfig):
        self.cfg = cfg
        self._sio2_lab = bgr_pixel_to_lab(cfg.sio2_bgr)
        self.calibrated = False
        self.last_auto_ref: Optional[np.ndarray] = None
        self.last_bulk: Optional[np.ndarray] = None      # mask of thick crystals from segment()
        self.last_offchip: Optional[np.ndarray] = None   # True where the view is past the chip's edge

    def calibrate_substrate(self, frame: np.ndarray, roi=None):
        if roi is not None:
            x, y, w, h = roi
            patch = frame[y:y+h, x:x+w]
        else:
            fh, fw = frame.shape[:2]
            cy, cx = fh // 2, fw // 2
            dy, dx = fh // 10, fw // 10
            patch = frame[cy-dy:cy+dy, cx-dx:cx+dx]
        ref_bgr = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
        self.cfg.sio2_bgr = ref_bgr
        self._sio2_lab    = bgr_pixel_to_lab(ref_bgr)
        self.calibrated   = True
        # Noise floor: ΔE spread inside the patch after the detection blur.
        k  = self.cfg.green_channel_blur
        de = delta_e_map(bgr_to_lab(cv2.GaussianBlur(patch, (k, k), 0)), self._sio2_lab)
        self.last_noise_de = float(np.percentile(de, 95))
        # Uneven illumination: ΔE of the frame corners vs. the centre reference.
        fh, fw = frame.shape[:2]; ch, cw = max(4, fh // 10), max(4, fw // 10)
        corners = [frame[:ch, :cw], frame[:ch, -cw:], frame[-ch:, :cw], frame[-ch:, -cw:]]
        self.last_corner_de = float(max(
            np.linalg.norm(bgr_pixel_to_lab(np.median(c.reshape(-1, 3), axis=0)) - self._sio2_lab)
            for c in corners))
        b, g, r = ref_bgr
        print(f"[Cal] SiO2 BGR=({b:.0f},{g:.0f},{r:.0f})  noise dE95={self.last_noise_de:.1f}"
              f"  corner dE={self.last_corner_de:.1f}")
        return ref_bgr

    @staticmethod
    def _thick_regions(d, high, ell, min_area, rim, gap=10.0):
        """
        Mask of regions thicker than `high` (in ΔE). Each connected region is judged as one.
        It is split only when it holds both a thick part and a separate thinner area that is
        big enough to be a flake itself (beyond the blurred rim, and lower by `gap`);
        otherwise it goes wholly to the side its average falls on.
        """
        strong = cv2.morphologyEx((d > high).astype(np.uint8), cv2.MORPH_OPEN, ell(2))
        weak   = ((d > high - 4.0) | (strong > 0)).astype(np.uint8)
        far    = cv2.distanceTransform(1 - strong, cv2.DIST_L2, 3) > rim if strong.any() \
                 else np.ones(d.shape, bool)
        rest   = ((weak > 0) & (strong == 0) & far).astype(np.uint8)
        n, lb  = cv2.connectedComponents(weak, connectivity=8)
        at = np.flatnonzero(weak); f, s_, r_, d_ = (q.ravel()[at] for q in (lb, strong, rest, d))     # flake pixels only: a
        count  = lambda m: np.bincount(f, weights=m, minlength=n)                                     # big map is mostly bare
        na, ns, nr = np.bincount(f, minlength=n), count(s_), count(r_)
        mean_s = count(s_ * d_) / np.maximum(ns, 1); mean_r = count(r_ * d_) / np.maximum(nr, 1)
        distinct = (ns >= min_area) & (nr >= min_area) & (mean_s - mean_r >= gap)
        whole    = (ns > 0) & ~distinct & (count(d_) / np.maximum(na, 1) > high)
        distinct[0] = whole[0] = False
        out = ((whole[lb] & (weak > 0)) | (distinct[lb] & (strong > 0))).astype(np.uint8)
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, ell(3))
        m, lo, st, _ = cv2.connectedComponentsWithStats(out, connectivity=8)     # too small to list on
        keep = st[:, cv2.CC_STAT_AREA] >= min_area; keep[0] = False              # its own: leave it to
        return keep[lo].astype(np.uint8)                                         # the thinner classes

    @staticmethod
    def _off_chip(small, vsmall):
        """
        Dark, colourless area beside the chip (sample holder), when a scan runs past its edges:
        it touches the border and spans a whole side. Returns a mask at the scale of `small`.
        """
        lab  = bgr_to_lab(small)
        dark = (vsmall & (lab[..., 0] < 45) & (np.hypot(lab[..., 1], lab[..., 2]) < 12)).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        out  = np.zeros(small.shape[:2], bool)
        if not dark.any(): return out
        ys, xs = np.where(vsmall); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        n, lb, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            edge  = x <= x0 + 3 or y <= y0 + 3 or x + w >= x1 - 3 or y + h >= y1 - 3
            spans = w >= 0.85 * (x1 - x0) or h >= 0.85 * (y1 - y0)
            if edge and spans and a > 0.01 * vsmall.sum(): out |= lb == i
        return out

    def segment(self, frame: np.ndarray, valid_mask: Optional[np.ndarray] = None):
        """
        valid_mask: nonzero where the image has data. Default: every pixel that
        isn't pure black, so empty mosaic canvas and stitching gaps are ignored
        (their blurred edges otherwise fall inside the ΔE band).
        """
        cfg = self.cfg
        H, W = frame.shape[:2]
        blurred = cv2.GaussianBlur(
            frame, (cfg.green_channel_blur, cfg.green_channel_blur), 0
        )
        if valid_mask is None:
            valid_mask = frame.max(axis=2) > 0
        valid = (valid_mask > 0).astype(np.uint8)

        # 1/8-scale working copy for the reference and background estimates
        f = 8
        Hp, Wp = -(-H // f) * f, -(-W // f) * f
        small  = cv2.resize(cv2.copyMakeBorder(blurred, 0, Hp-H, 0, Wp-W, cv2.BORDER_REPLICATE),
                            (Wp//f, Hp//f), interpolation=cv2.INTER_AREA)
        vsmall = cv2.resize(cv2.copyMakeBorder(valid, 0, Hp-H, 0, Wp-W, cv2.BORDER_REPLICATE)
                            .astype(np.float32), (Wp//f, Hp//f), interpolation=cv2.INTER_AREA) > 0.99

        # Past the chip's edge there is nothing to find, and it mustn't sway the substrate colour
        off = self._off_chip(small, vsmall)
        if off.any() and (vsmall & ~off).sum() > 0.02 * vsmall.sum():
            vsmall = vsmall & ~cv2.dilate(off.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            self.last_offchip = cv2.resize(off.astype(np.uint8), (Wp, Hp),
                                           interpolation=cv2.INTER_NEAREST)[:H, :W] > 0
        else:
            self.last_offchip = None

        # Reference colour: calibrated, else the median colour (substrate dominates)
        ref_bgr = np.asarray(cfg.sio2_bgr, np.float32)
        if not self.calibrated and vsmall.any():
            ref_bgr = np.median(small[vsmall], axis=0).astype(np.float32)
            self._sio2_lab = bgr_pixel_to_lab(ref_bgr)
            self.last_auto_ref = ref_bgr

        bg_small = None
        if cfg.local_background and vsmall.any():
            ks = max(3, int(cfg.bg_window_px / f) | 1)            # odd kernel, small px
            fill = small.astype(np.float32)
            # Only substrate-like pixels define the background. Flakes and empty canvas are
            # replaced by the substrate around them, so a crystal bigger than the window
            # can't become its own background and vanish.
            subs = vsmall & (delta_e_map(bgr_to_lab(small), bgr_pixel_to_lab(ref_bgr)) < 12.0)
            if not subs.any(): subs = vsmall
            if not subs.all():
                vf  = subs.astype(np.float32)
                num = cv2.GaussianBlur(fill * vf[..., None], (0, 0), ks / 2.0)
                den = cv2.GaussianBlur(vf, (0, 0), ks / 2.0)[..., None]
                ext = np.where(den > 1e-3, num / np.maximum(den, 1e-6), ref_bgr)
                fill = np.where(subs[..., None], fill, ext)
            med = cv2.medianBlur(np.clip(fill, 0, 255).astype(np.uint8), ks)
            bg_small = bgr_to_lab(cv2.GaussianBlur(med.astype(np.float32), (0, 0), ks / 6.0))

        de = np.empty((H, W), np.float32); dl = np.empty((H, W), np.float32)      # dl: lightness difference
        for y0 in range(0, H, 1024):                               # strips: bounded memory
            y1  = min(H, y0 + 1024)
            lab = bgr_to_lab(blurred[y0:y1])
            if bg_small is None:
                de[y0:y1] = delta_e_map(lab, self._sio2_lab); dl[y0:y1] = lab[..., 0] - self._sio2_lab[0]
            else:
                s0 = max(0, y0 // f - 1); s1 = min(bg_small.shape[0], -(-y1 // f) + 1)
                slab = cv2.resize(bg_small[s0:s1], (Wp, (s1 - s0) * f),
                                  interpolation=cv2.INTER_LINEAR)
                bg = slab[y0 - s0*f : y1 - s0*f, :W]
                de[y0:y1] = np.sqrt(((lab - bg) ** 2).sum(axis=2)); dl[y0:y1] = lab[..., 0] - bg[..., 0]
        # Thick crystals first, then everything else that differs from the substrate. Which side
        # a region falls on is decided for the region as a whole: a flake whose contrast sits
        # right at the limit must stay in one piece, not be split pixel by pixel.
        ell  = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
        dsm  = cv2.medianBlur(np.clip(de * 3.0, 0, 255).astype(np.uint8), 5).astype(np.float32) / 3.0
        bulk = self._thick_regions(dsm, cfg.de_thresh_high, ell, cfg.min_flake_area, cfg.halo_px)
        mask = (dsm >= cfg.de_thresh_low).astype(np.uint8) * 255
        # A thick crystal's blurred rim fades through every lower contrast and would be outlined
        # as a "thin flake": next to one, keep only areas wide enough to be a real terrace.
        if bulk.any():
            mask[cv2.dilate(bulk, ell(cfg.green_channel_blur // 2 + 2)) > 0] = 0
            near = cv2.dilate(bulk, ell(2 * cfg.halo_px)) > 0
            wide = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ell(cfg.halo_px))
            mask[near & (wide == 0)] = 0
        vmin = valid.min()
        if vmin == 0:
            edge = cv2.erode(valid, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13)))
            bulk[edge == 0] = 0                                    # strong contrast: a thin margin is enough
            r = max(cfg.edge_margin_px, cfg.green_channel_blur + 2 * cfg.morph_iterations + 2)
            valid = cv2.erode(valid, cv2.getStructuringElement(cv2.MORPH_RECT, (2*r+1, 2*r+1)))
            mask[valid == 0] = 0
        if self.last_offchip is not None:
            near_edge = cv2.dilate(self.last_offchip.astype(np.uint8), ell(16)) > 0
            mask[near_edge] = 0; bulk[near_edge] = 0
        self.last_bulk = bulk * 255
        # Thin graphene is darker than the oxide. An area that differs in colour without being darker
        # is a thick crystal, even below the bulk limit. Only used beside the graphene detectors,
        # which can't name it.
        bright = cv2.morphologyEx(((dl > -2.0) & (dsm > 12.0)).astype(np.uint8), cv2.MORPH_OPEN, ell(3))
        bright = cv2.morphologyEx(bright | bulk, cv2.MORPH_CLOSE, ell(4))
        if self.last_offchip is not None: bright[near_edge] = 0
        if vmin == 0: bright[edge == 0] = 0
        n_, l_, s_, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
        ok_ = s_[:, cv2.CC_STAT_AREA] >= max(800, cfg.min_flake_area); ok_[0] = False
        self.last_bulk_graphene = ((ok_[l_] | (bulk > 0)) * 255).astype(np.uint8)
        k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
               (cfg.morph_kernel_size, cfg.morph_kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=cfg.morph_iterations)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=cfg.morph_iterations)
        return mask, de


# ──────────────────────────────────────────────────────────────────────────────
# Analyzer
# ──────────────────────────────────────────────────────────────────────────────

class FlakeAnalyzer:
    def __init__(self, cfg: DetectionConfig):
        self.cfg = cfg
        self._counter = 0

    def reset_counter(self): self._counter = 0

    def _next_id(self):
        self._counter += 1
        return f"FLK-{datetime.now().strftime('%H%M%S')}-{self._counter:03d}"

    def _classify(self, de):
        c = self.cfg
        if de <= c.mono_de_max:  return "monolayer"
        if de <= c.thin_de_max:  return "thin"
        if de <= c.thick_de_max: return "thick"
        return "bulk"

    def _pca_angle(self, cnt):
        pts = cnt.reshape(-1, 2).astype(np.float32)
        _, ev, _ = cv2.PCACompute2(pts, mean=np.array([]))
        return float(np.degrees(np.arctan2(ev[0, 1], ev[0, 0])) % 180)

    def _min_rect_info(self, cnt):
        rect  = cv2.minAreaRect(cnt)
        w, h  = rect[1]
        angle = rect[2] + (90 if w < h else 0)
        return rect, float(angle % 180)

    def analyse(self, frame, mask, de_map):
        cfg = self.cfg
        # RETR_CCOMP lists every region, including those lying inside another region's hole
        contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = {}
        for i, c in enumerate(contours):
            if hier[0][i][3] != -1: holes[hier[0][i][3]] = holes.get(hier[0][i][3], 0.0) + cv2.contourArea(c)
        flakes = []
        biggest = min(cfg.max_flake_area, cfg.max_flake_frac * mask.size)
        for i, cnt in enumerate(contours):
            if hier[0][i][3] != -1: continue                       # a hole, not a region
            area = cv2.contourArea(cnt)
            if not (cfg.min_flake_area <= area <= biggest): continue
            solid = area - holes.get(i, 0.0)
            if solid < 0.4 * area and solid < 1.5 * cfg.halo_px * cv2.arcLength(cnt, True): continue
            if len(cnt) < 5: continue
            M = cv2.moments(cnt)
            if M["m00"] == 0: continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            x, y, w, h = cv2.boundingRect(cnt)
            fm = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(fm, [cnt], -1, 255, -1, offset=(-x, -y))
            own = cv2.bitwise_and(fm, (mask[y:y+h, x:x+w] > 0).astype(np.uint8) * 255)
            mean_de = float(cv2.mean(de_map[y:y+h, x:x+w], mask=own)[0])
            try:    angle = self._pca_angle(cnt)
            except: _, angle = self._min_rect_info(cnt)
            min_rect, _ = self._min_rect_info(cnt)
            flakes.append(Flake(
                flake_id=self._next_id(), centroid=(cx, cy), angle=angle,
                area=area, mean_de=mean_de, thickness_class=self._classify(mean_de),
                contour=cnt, bbox=(x, y, w, h), min_rect=min_rect,
            ))
        return flakes


# ──────────────────────────────────────────────────────────────────────────────
# Pairer
# ──────────────────────────────────────────────────────────────────────────────

class FlakePairer:
    def __init__(self, cfg: DetectionConfig): self.cfg = cfg

    @staticmethod
    def _adiff(a1, a2):
        d = abs(a1 - a2) % 180
        return min(d, 180 - d)

    def find_pairs(self, flakes):
        cfg, pairs, n = self.cfg, [], len(flakes)
        for i in range(n):
            for j in range(i + 1, n):
                fa, fb = flakes[i], flakes[j]
                ad = self._adiff(fa.angle, fb.angle)
                if ad > cfg.pair_angle_tolerance_deg: continue
                if np.hypot(fa.centroid[0]-fb.centroid[0],
                            fa.centroid[1]-fb.centroid[1]) > cfg.pair_max_distance_px: continue
                pairs.append((fa, fb, ad))
                fa.paired_with = fb.flake_id; fa.pair_angle_diff = ad
                fb.paired_with = fa.flake_id; fb.pair_angle_diff = ad
        return pairs


# ──────────────────────────────────────────────────────────────────────────────
# Logger
# ──────────────────────────────────────────────────────────────────────────────

THICKNESS_COLORS = {
    "monolayer": (255, 220,  50),
    "thin":      (100, 220, 100),
    "thick":     ( 80, 150, 255),
    "bulk":      ( 22,  18,  18),       # black: the least interesting, so it stays in the background
    # layer numbers from the trained engines (2DMatGMM, deep learning)
    "1L": (255, 220,  50), "2L": (100, 220, 100), "3L": ( 80, 150, 255),
    "4L": (220,  90, 230), "5L": ( 60,  60, 200),
}


class FlakeLogger:
    CSV_FIELDS = [
        "flake_id", "timestamp", "centroid_x", "centroid_y", "angle_deg",
        "area_px2", "mean_de", "thickness_class", "paired_with",
        "pair_angle_diff_deg", "crop_path", "context_path",
    ]

    def __init__(self, output_dir: str):
        self.out   = Path(output_dir)
        self.crops = self.out / "crops"
        self.ctx   = self.out / "context_maps"
        self.csv_p = self.out / "flake_log.csv"
        for d in [self.crops, self.ctx]: d.mkdir(parents=True, exist_ok=True)
        if not self.csv_p.exists():
            with open(self.csv_p, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.CSV_FIELDS).writeheader()

    def save_flake(self, flake: Flake, frame, annotated):
        ts  = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        fid = flake.flake_id.replace(":", "-")
        pad = 30
        x, y, w, h = flake.bbox
        x1, y1 = max(0, x-pad), max(0, y-pad)
        x2, y2 = min(frame.shape[1], x+w+pad), min(frame.shape[0], y+h+pad)
        crop = frame[y1:y2, x1:x2].copy()
        rcx, rcy = flake.centroid[0]-x1, flake.centroid[1]-y1
        ln  = max(w, h)//2 + 10
        ar  = np.radians(flake.angle)
        dx, dy = int(ln*np.cos(ar)), int(ln*np.sin(ar))
        cv2.line(crop, (rcx-dx, rcy-dy), (rcx+dx, rcy+dy), (0, 255, 255), 2)
        cv2.putText(crop, f"{flake.angle:.1f}deg {flake.thickness_class}",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cp = self.crops / f"{fid}_{ts}_crop.png"
        cv2.imwrite(str(cp), crop)
        ctx = annotated.copy()
        cv2.circle(ctx, flake.centroid, 18, (0, 0, 255), 3)
        s = 0.35
        ctp = self.ctx / f"{fid}_{ts}_context.jpg"
        cv2.imwrite(str(ctp),
                    cv2.resize(ctx, (int(ctx.shape[1]*s), int(ctx.shape[0]*s))),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        row = {
            "flake_id": flake.flake_id, "timestamp": ts,
            "centroid_x": flake.centroid[0], "centroid_y": flake.centroid[1],
            "angle_deg": f"{flake.angle:.2f}", "area_px2": f"{flake.area:.0f}",
            "mean_de": f"{flake.mean_de:.2f}", "thickness_class": flake.thickness_class,
            "paired_with": flake.paired_with or "",
            "pair_angle_diff_deg": (f"{flake.pair_angle_diff:.2f}"
                                    if flake.pair_angle_diff is not None else ""),
            "crop_path": str(cp), "context_path": str(ctp),
        }
        with open(self.csv_p, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.CSV_FIELDS).writerow(row)
        return row


# ──────────────────────────────────────────────────────────────────────────────
# Overlay drawing
# ──────────────────────────────────────────────────────────────────────────────

def overlay_scale(img) -> float:
    """>1 for big mosaics, so marks stay visible when the GUI shrinks the image."""
    return max(1.0, max(img.shape[:2]) / 1500.0)


def _draw_labels(out, flakes, s, angles=False):
    """One box per flake in the colour of its class, moved until it covers no other label or small flake."""
    H, W = out.shape[:2]; fs, th = 0.5*s, max(1, int(round(1.2*s))); pad = int(round(4*s)); placed = []
    boxes = [f.bbox for f in flakes]
    hit = lambda a, b: a[0] < b[0]+b[2] and b[0] < a[0]+a[2] and a[1] < b[1]+b[3] and b[1] < a[1]+a[3]
    short = len(flakes) > 60                     # crowded: the colour says enough, leave the number out
    placed.append((W-int(175*s)-6, 0, int(175*s)+6, int(26*s)+int(18*s)*len({f.thickness_class for f in flakes})))   # legend
    order = {"bulk": 1}                          # thin flakes choose their spot first, bulk last
    for i in sorted(range(len(flakes)), key=lambda i: (order.get(flakes[i].thickness_class, 0), flakes[i].area)):
        f = flakes[i]; x, y, w, h = f.bbox; col = THICKNESS_COLORS.get(f.thickness_class, (200, 200, 200))
        tag = f"{f.score:.2f}" if f.score is not None else f"dE {f.mean_de:.0f}"
        txt = f.thickness_class + ("" if short else f" {tag}") + (f" {f.angle:.0f}deg" if angles else "")
        if getattr(f, "note", ""): txt += f"  {f.note}"
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th); bw, bh = tw+2*pad, tht+2*pad; g = int(5*s)
        inside = [(f.centroid[0]-bw//2, f.centroid[1]-bh//2)] if w > 1.6*bw and h > 2.5*bh else []
        cand = inside + [(x+w//2-bw//2, y-bh-g), (x+w//2-bw//2, y+h+g), (x+w+g, y+h//2-bh//2), (x-bw-g, y+h//2-bh//2)]
        for r in (1, 2, 3):
            d = r*(bh+g); cand += [(x+w+g, y-d), (x-bw-g, y-d), (x+w+g, y+h+d-bh), (x-bw-g, y+h+d-bh), (x+w//2-bw//2, y-bh-g-d), (x+w//2-bw//2, y+h+g+d)]
        best = None
        for n, (bx, by) in enumerate(cand):
            bx, by = min(max(2, bx), W-bw-2), min(max(2, by), H-bh-2); r = (bx, by, bw, bh)
            cost = 10*sum(hit(r, q) for q in placed) + 3*sum(hit(r, q) for j, q in enumerate(boxes)
                   if j != i and q[2]*q[3] < 40*bw*bh) + 3*(hit(r, f.bbox) and n >= len(inside)) + 0.1*n
            if best is None or cost < best[0]: best = (cost, r)
            if cost < 1: break
        bx, by, _, _ = best[1]; placed.append(best[1])
        cx, cy = min(max(x, bx+bw//2), x+w), min(max(y, by+bh//2), y+h)
        if not (bx <= cx <= bx+bw and by <= cy <= by+bh): cv2.line(out, (bx+bw//2, by+bh//2), (cx, cy), col, max(1, th//2), cv2.LINE_AA)
        dark = sum(col) < 300                                # white text on black, black text on a colour
        cv2.rectangle(out, (bx, by), (bx+bw, by+bh), col, -1)
        cv2.rectangle(out, (bx, by), (bx+bw, by+bh), (150, 150, 150) if dark else (20, 20, 20), max(1, int(s)))
        cv2.putText(out, txt, (bx+pad, by+pad+tht), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255) if dark else (10, 10, 10), th, cv2.LINE_AA)


def draw_outlines(out, flakes, t1):
    """Bulk first with a thin light edge (so black shows on dark crystals), then the thinner classes on top."""
    for f in sorted(flakes, key=lambda f: f.thickness_class != "bulk"):
        if f.thickness_class == "bulk": cv2.drawContours(out, [f.contour], -1, (225, 225, 225), 2*t1 + 2, cv2.LINE_AA)
        cv2.drawContours(out, [f.contour], -1, THICKNESS_COLORS.get(f.thickness_class, (200, 200, 200)), 2*t1, cv2.LINE_AA)


def draw_flake_overlay(frame, flakes, pairs, show_pairs=True, labels=True):
    out = frame.copy()
    s  = overlay_scale(out)
    t1 = max(1, int(round(s)))
    draw_outlines(out, flakes, t1)
    if labels:
        _draw_labels(out, flakes, s, show_pairs)
    if show_pairs:
        for fa, fb, ad in pairs:
            for flk in (fa, fb):
                x, y, w, h = flk.bbox
                cv2.rectangle(out, (x-4, y-4), (x+w+4, y+h+4), (0, 255, 80), 2*t1)
            cv2.line(out, fa.centroid, fb.centroid, (0, 255, 80), t1)
            mx = (fa.centroid[0]+fb.centroid[0])//2
            my = (fa.centroid[1]+fb.centroid[1])//2
            cv2.putText(out, f"d{ad:.1f}deg", (mx+5, my),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45*s, (0, 255, 80), t1)
    lx, ly = out.shape[1]-int(175*s), int(15*s)
    present = {f.thickness_class for f in flakes}
    legend = [k for k in THICKNESS_COLORS if k in present] or ["monolayer", "thin", "thick", "bulk"]
    cv2.rectangle(out, (lx-int(6*s), ly-int(7*s)), (out.shape[1]-int(4*s), ly+int(18*s)*len(legend)), (40, 34, 34), -1)
    for lbl in legend:
        col = THICKNESS_COLORS[lbl]
        cv2.rectangle(out, (lx-1, ly-1), (lx+int(12*s)+1, ly+int(12*s)+1), (200, 200, 200), 1)
        cv2.rectangle(out, (lx, ly), (lx+int(12*s), ly+int(12*s)), col, -1)
        cv2.putText(out, lbl, (lx+int(16*s), ly+int(11*s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38*s, (230, 230, 230), t1)
        ly += int(18*s)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Trained engines: deep-learning segmentation (ONNX) and 2DMatGMM
# ──────────────────────────────────────────────────────────────────────────────

INPUT_SCALE = 5.0      # contrast ±0.2 -> ±1 for the network; flake_dl.py uses the same value


def background_bgr(bgr: np.ndarray, use: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Substrate colour: per-channel mode of the values 20-230 (the substrate dominates).
    use: optional mask of pixels to count, for mosaics that run past the chip's edge.
    """
    bg = np.empty(3, np.float32); px = bgr[::2, ::2]
    px = px.reshape(-1, 3) if use is None else px[use[::2, ::2]]
    for c in range(3):
        h = np.bincount(px[:, c], minlength=256).astype(np.int64)
        h[:20] = 0; h[231:] = 0
        bg[c] = float(np.argmax(h)) if h.any() else max(1.0, float(np.median(bgr[..., c])))
    return bg


def contrast_input(bgr: np.ndarray, bg: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Optical contrast (I - I_bg) / I_bg per channel, the quantity 2DMatGMM is built on.
    Training (flake_dl.py) and inference share this function, so they always agree.
    """
    bg = background_bgr(bgr) if bg is None else np.asarray(bg, np.float32)
    x = (bgr.astype(np.float32) - bg) / np.maximum(bg, 1.0)
    return np.clip(x, -1.0, 1.0)


def instances_from_classmap(cls_map: np.ndarray, prob: np.ndarray, min_area: int):
    """Connected components per class -> list of (class_id, contour, score)."""
    out = []
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for k in [int(v) for v in np.unique(cls_map) if v > 0]:
        m = cv2.morphologyEx((cls_map == k).astype(np.uint8), cv2.MORPH_OPEN, k3)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area: continue
            x, y, w, h = stats[i, :4]
            comp = (lab[y:y+h, x:x+w] == i).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts: continue
            cnt = max(cnts, key=cv2.contourArea) + np.array([[x, y]])
            score = float(prob[y:y+h, x:x+w][comp > 0].mean())
            out.append((k, cnt.astype(np.int32), score))
    return out


class OnnxSegmenter:
    """
    Runs a segmentation network exported by flake_dl.py: input 1x3xHxW contrast image
    (x INPUT_SCALE), output 1xKxHxW logits, class k > 0 = k layers. Large images are
    processed in overlapping tiles so memory stays bounded.
    """
    def __init__(self, paths):
        """paths: one .onnx file, or several (an ensemble: probabilities are averaged)."""
        import onnxruntime as ort
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        avail = ort.get_available_providers()
        prov = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider",
                            "CPUExecutionProvider") if p in avail]
        self.sessions = [ort.InferenceSession(str(p), providers=prov) for p in paths]
        self.inputs = [s.get_inputs()[0].name for s in self.sessions]
        meta = self.sessions[0].get_modelmeta().custom_metadata_map or {}
        try:    self.class_names = json.loads(meta.get("class_names", "null"))
        except ValueError: self.class_names = None
        # models trained with flake_dl.py --median need the same 5x5 median before the contrast
        self.median = [(s.get_modelmeta().custom_metadata_map or {}).get("median", "0") != "0"
                       for s in self.sessions]
        self.paths = [str(p) for p in paths]
        self.path = self.paths[0] if len(paths) == 1 else f"ensemble of {len(paths)}"

    def _run(self, xs):                                   # {median: HxWx3 float32}, H,W % 32 == 0
        acc = None
        for sess, name, md in zip(self.sessions, self.inputs, self.median):
            y = sess.run(None, {name: xs[md].transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
            y = y - y.max(0, keepdims=True); e = np.exp(y); p = e / e.sum(0, keepdims=True)
            acc = p if acc is None else acc + p
        return acc / len(self.sessions)                   # KxHxW probabilities

    def predict(self, bgr: np.ndarray, tile: int = 1024, overlap: int = 64, use=None):
        xs = {}
        for md in set(self.median):
            im = cv2.medianBlur(bgr, 5) if md else bgr
            xs[md] = contrast_input(im, background_bgr(im, use)) * INPUT_SCALE
        H, W = bgr.shape[:2]
        cls = np.zeros((H, W), np.uint8); conf = np.zeros((H, W), np.float32)
        step = tile - 2 * overlap
        for y0 in range(0, H, step):
            for x0 in range(0, W, step):
                ya, xa = max(0, y0 - overlap), max(0, x0 - overlap)
                yb, xb = min(H, y0 + step + overlap), min(W, x0 + step + overlap)
                ph, pw = (ya - yb) % 32, (xa - xb) % 32
                t = {md: np.pad(x[ya:yb, xa:xb], ((0, ph), (0, pw), (0, 0)), mode="reflect")
                     for md, x in xs.items()}
                p = self._run(t)[:, :yb - ya, :xb - xa]
                cy0, cx0 = y0 - ya, x0 - xa                      # keep the tile's core only
                cy1, cx1 = min(cy0 + step, yb - ya), min(cx0 + step, xb - xa)
                core = p[:, cy0:cy1, cx0:cx1]
                cls[y0:y0 + (cy1 - cy0), x0:x0 + (cx1 - cx0)] = core.argmax(0)
                conf[y0:y0 + (cy1 - cy0), x0:x0 + (cx1 - cx0)] = core.max(0)
        return cls, conf

    def name_of(self, k: int) -> str:
        if self.class_names and k < len(self.class_names): return str(self.class_names[k])
        return f"{k}L"


class GmmEngine:
    """
    2DMatGMM (Uslu et al., Mach. Learn.: Sci. Technol. 5, 015027 (2024); MIT licence) as
    a detection engine. Needs a clone of github.com/Jaluus/2DMatGMM and `pip install numba`.
    Big mosaics are split into 1920x1200 tiles (the size it was trained on).
    """
    def __init__(self, repo_dir: str, material: str = "Graphene",
                 std_threshold: float = 5.0, size_threshold: int = 200):
        import sys
        if str(repo_dir) not in sys.path: sys.path.insert(0, str(repo_dir))
        from GMMDetector import MaterialDetector
        with open(Path(repo_dir) / "GMMDetector" / "trained_parameters" / f"{material}_GMM.json") as f:
            params = json.load(f)
        self.det = MaterialDetector(contrast_dict=params, size_threshold=size_threshold,
                                    standard_deviation_threshold=std_threshold, used_channels="BGR")
        self.material = material

    def detect(self, bgr: np.ndarray, valid=None, tile=(1920, 1200), overlap=128):
        """-> list of (layers, contour, confidence = 1 - false-positive probability)."""
        H, W = bgr.shape[:2]; tw, th = tile; out = []
        def starts(size, t):                    # stop at the tile that reaches the edge: another one
            out_, p = [0], 0                    # after it would report the same flakes twice
            while p + t < size: p += t - 2 * overlap; out_.append(p)
            return out_
        xs, ys = starts(W, tw), starts(H, th)
        for y0 in ys:
            for x0 in xs:
                x1, y1 = min(W, x0 + tw), min(H, y0 + th)
                sub = bgr[y0:y1, x0:x1]
                if valid is not None and not valid[y0:y1, x0:x1].any(): continue
                for fl in self.det(sub):
                    cx, cy = fl.center[0] + x0, fl.center[1] + y0
                    if valid is not None and not valid[min(H-1, int(cy)), min(W-1, int(cx))]: continue
                    # keep each flake once: from the tile whose core holds its centre
                    if (len(xs) > 1 and not (x0 + (overlap if x0 else 0) <= cx < x1 - (overlap if x1 < W else 0))) or \
                       (len(ys) > 1 and not (y0 + (overlap if y0 else 0) <= cy < y1 - (overlap if y1 < H else 0))):
                        continue
                    cnts, _ = cv2.findContours((fl.mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                    if not cnts: continue
                    cnt = max(cnts, key=cv2.contourArea) + np.array([[x0, y0]])
                    out.append((int(fl.thickness), cnt.astype(np.int32),
                                float(1.0 - fl.false_positive_probability)))
        return out


# ──────────────────────────────────────────────────────────────────────────────
# Core pipeline
# ──────────────────────────────────────────────────────────────────────────────

class FlakeHunterPipeline:
    def __init__(self, cfg: DetectionConfig, output_dir: str):
        self.cfg       = cfg
        self.segmenter = FlakeSegmenter(cfg)
        self.analyzer  = FlakeAnalyzer(cfg)
        self.pairer    = FlakePairer(cfg)
        self.logger    = FlakeLogger(output_dir)
        self.show_pairs           = False   # lines between flakes with matching edge angles
        self.find_bulk            = True    # also outline thick crystals (HOPG, bulk)
        self.show_labels: Optional[bool] = None   # None: labels unless the image is crowded
        self._last_flakes: list[Flake]          = []
        self._last_pairs:  list                 = []
        self._last_frame:  Optional[np.ndarray] = None
        self._last_ann:    Optional[np.ndarray] = None
        self.engine = "contrast"            # "contrast" | "onnx" | "gmm"
        self.dl: Optional[OnnxSegmenter] = None
        self.gmm: Optional[GmmEngine] = None
        self.min_score = 0.5                # trained engines: drop less confident flakes

    def engine_label(self) -> str:
        if self.engine == "onnx" and self.dl:  return f"deep learning ({Path(self.dl.path).name})"
        if self.engine == "gmm" and self.gmm:  return f"2DMatGMM ({self.gmm.material})"
        return "colour contrast (ΔE)"

    def _flakes_from(self, items, name_of):
        flakes = []
        for k, cnt, score in items:
            if score < self.min_score: continue
            area = float(cv2.contourArea(cnt))
            if not (self.cfg.min_flake_area <= area <= self.cfg.max_flake_area) or len(cnt) < 5:
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0: continue
            try:    angle = self.analyzer._pca_angle(cnt)
            except Exception: _, angle = self.analyzer._min_rect_info(cnt)
            min_rect, _ = self.analyzer._min_rect_info(cnt)
            flakes.append(Flake(
                flake_id=self.analyzer._next_id(),
                centroid=(int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])),
                angle=angle, area=area, mean_de=0.0, thickness_class=name_of(k),
                contour=cnt, bbox=cv2.boundingRect(cnt), min_rect=min_rect, score=score))
        return flakes

    def process_frame(self, frame, valid_mask=None):
        self.analyzer.reset_counter()
        valid = (frame.max(axis=2) > 0) if valid_mask is None else valid_mask
        mask, de = self.segmenter.segment(frame, valid_mask); off = self.segmenter.last_offchip
        if off is not None: valid = (valid > 0) & ~off
        if self.engine == "onnx" and self.dl is not None:
            cls, conf = self.dl.predict(frame, use=None if off is None else valid)
            cls[~valid] = 0
            flakes = self._flakes_from(instances_from_classmap(cls, conf, self.cfg.min_flake_area),
                                       self.dl.name_of)
        elif self.engine == "gmm" and self.gmm is not None:
            flakes = self._flakes_from(self.gmm.detect(frame, valid), lambda k: f"{k}L")
        else:
            flakes   = self.analyzer.analyse(frame, mask, de)
            if self.find_bulk:
                flakes += self.analyzer.analyse(frame, self.segmenter.last_bulk, de)
        if self.engine != "contrast" and self.find_bulk:
            # the trained detectors only know 1-4 layers: add thick crystals from the contrast
            graphene = self.engine == "onnx" or (self.gmm is not None and self.gmm.material == "Graphene")
            bulk = (self.segmenter.last_bulk_graphene if graphene else self.segmenter.last_bulk).copy()
            for f in flakes: cv2.drawContours(bulk, [f.contour], -1, 0, -1)     # already labelled
            extra = self.analyzer.analyse(frame, bulk, de)
            for f in extra: f.thickness_class = "bulk"        # one name beside the layer numbers
            flakes += extra
        pairs    = self.pairer.find_pairs(flakes)
        self.labels_shown = len(flakes) <= 60 if self.show_labels is None else self.show_labels
        ann      = draw_flake_overlay(frame, flakes, pairs, self.show_pairs, self.labels_shown)
        self._last_frame  = frame
        self._last_ann    = ann
        self._last_flakes = flakes
        self._last_pairs  = pairs
        return ann

    def restyle(self, frame, flakes):
        """Draw flakes that are already known, with the current label and line settings."""
        self.labels_shown = len(flakes) <= 60 if self.show_labels is None else self.show_labels
        pairs = self.pairer.find_pairs(flakes) if self.show_pairs else []
        self._last_frame, self._last_flakes, self._last_pairs = frame, list(flakes), pairs
        self._last_ann = draw_flake_overlay(frame, flakes, pairs, self.show_pairs, self.labels_shown)
        return self._last_ann

    def save_flake(self, flake):
        if self._last_frame is not None:
            return self.logger.save_flake(flake, self._last_frame, self._last_ann)

    def save_all(self):
        for f in self._last_flakes: self.save_flake(f)


# ──────────────────────────────────────────────────────────────────────────────
# MosaicAnalyzer  (Phase 2)
# ──────────────────────────────────────────────────────────────────────────────

class MosaicAnalyzer:
    def __init__(self, mosaic_path, cfg, output_dir):
        self.mosaic_path = Path(mosaic_path)
        self.out         = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.pipeline    = FlakeHunterPipeline(cfg, str(output_dir))
        self.mosaic      = cv2.imread(str(mosaic_path))
        if self.mosaic is None:
            raise FileNotFoundError(mosaic_path)
        self.flakes:  list[Flake] = []
        self.targets: list[dict]  = []
        self._scale   = 0.4
        self._win     = "Flake Hunter – Analyze"
        self._ann     = None

    def run(self):
        print(f"[Analyze] Detecting on {self.mosaic_path.name} …")
        self._ann   = self.pipeline.process_frame(self.mosaic)
        self.flakes = list(self.pipeline._last_flakes)
        print(f"[Analyze] {len(self.flakes)} flakes found.")
        cv2.namedWindow(self._win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self._win, self._mouse)
        while True:
            cv2.imshow(self._win, self._render())
            k = cv2.waitKey(50) & 0xFF
            if k in (ord("q"), 27): break
            if k in (ord("s"), ord("S")): self.save()
        cv2.destroyWindow(self._win)
        return self.targets

    def _render(self):
        out = self._ann.copy()
        for i, t in enumerate(self.targets):
            mx, my = t["mosaic_x"], t["mosaic_y"]
            cv2.circle(out, (mx, my), 20, (0, 0, 255), 3)
            cv2.putText(out, str(i+1), (mx+22, my+6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 255), 2)
        for i, l in enumerate([
            f"Flakes:{len(self.flakes)}  Bookmarked:{len(self.targets)}",
            "L-click=bookmark  R-click=remove  S=save  Q=quit"
        ]):
            cv2.putText(out, l, (10, 20+i*20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, lineType=cv2.LINE_AA)
        s = self._scale
        return cv2.resize(out, (max(1, int(out.shape[1]*s)),
                                max(1, int(out.shape[0]*s))))

    def _s2m(self, sx, sy):
        s = self._scale; return int(sx/s), int(sy/s)

    def _nearest(self, mx, my, r=80):
        best, best_d = None, r**2
        for f in self.flakes:
            d = (f.centroid[0]-mx)**2 + (f.centroid[1]-my)**2
            if d < best_d: best, best_d = f, d
        return best

    def _mouse(self, event, sx, sy, flags, param):
        mx, my = self._s2m(sx, sy)
        if event == cv2.EVENT_LBUTTONDOWN:
            f = self._nearest(mx, my)
            if f is None or any(t["flake_id"] == f.flake_id for t in self.targets): return
            self.targets.append({
                "flake_id": f.flake_id, "mosaic_x": f.centroid[0],
                "mosaic_y": f.centroid[1], "angle_deg": f.angle,
                "thickness_class": f.thickness_class, "mean_de": f.mean_de,
                "area_px2": f.area,
            })
        elif event == cv2.EVENT_RBUTTONDOWN:
            best_i, best_d = None, 80**2
            for i, t in enumerate(self.targets):
                d = (t["mosaic_x"]-mx)**2 + (t["mosaic_y"]-my)**2
                if d < best_d: best_i, best_d = i, d
            if best_i is not None: self.targets.pop(best_i)

    def save(self):
        if not self.targets: return None
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tp = self.out / "targets.json"
        with open(tp, "w") as f:
            json.dump({"mosaic_path": str(self.mosaic_path.resolve()),
                       "created": ts, "targets": self.targets}, f, indent=2)
        prev = self._ann.copy()
        for i, t in enumerate(self.targets):
            cv2.circle(prev, (t["mosaic_x"], t["mosaic_y"]), 22, (0, 0, 255), 3)
            cv2.putText(prev, str(i+1), (t["mosaic_x"]+24, t["mosaic_y"]+7),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 255), 2)
        pp = self.out / f"targets_annotated_{ts}.jpg"
        cv2.imwrite(str(pp), prev, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return str(tp)


# ──────────────────────────────────────────────────────────────────────────────
# FlakeNavigator  (Phase 3)
# ──────────────────────────────────────────────────────────────────────────────

class FlakeNavigator:
    ORB_N = 5000; MIN_M = 15; ARRIVED = 60

    def __init__(self, mosaic_path, targets_path, camera_index, cfg, output_dir):
        self.out = Path(output_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.mosaic      = cv2.imread(str(mosaic_path))
        if self.mosaic is None: raise FileNotFoundError(mosaic_path)
        self.mosaic_gray = cv2.cvtColor(self.mosaic, cv2.COLOR_BGR2GRAY)
        with open(targets_path) as f: data = json.load(f)
        self.targets = data["targets"]
        self.target_idx = 0; self.cam_idx = camera_index
        self._orb     = cv2.ORB_create(nfeatures=self.ORB_N)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._kp_m, self._des_m = self._orb.detectAndCompute(self.mosaic_gray, None)

    @property
    def current_target(self): return self.targets[self.target_idx]

    def _H(self, gray):
        kp, des = self._orb.detectAndCompute(gray, None)
        if des is None or len(kp) < self.MIN_M: return None
        raw = self._matcher.knnMatch(self._des_m, des, k=2)
        good = [p[0] for p in raw if len(p) == 2 and p[0].distance < 0.75*p[1].distance]
        if len(good) < self.MIN_M: return None
        src = np.float32([self._kp_m[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if H is None or int(mask.sum()) < self.MIN_M: return None
        return H

    def _project(self, H, t):
        pt = np.float32([[[t["mosaic_x"], t["mosaic_y"]]]])
        c  = cv2.perspectiveTransform(pt, H)[0][0]
        return int(c[0]), int(c[1])

    def run(self):
        cap = cv2.VideoCapture(self.cam_idx)
        if not cap.isOpened(): raise RuntimeError(f"Cannot open camera {self.cam_idx}")
        win = "Flake Hunter – Navigate"; cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        while True:
            ret, frame = cap.read()
            if not ret: time.sleep(0.03); continue
            fh, fw = frame.shape[:2]
            out = frame.copy()
            H = self._H(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            t = self.current_target
            cv2.rectangle(out, (0, 0), (fw, 62), (20, 20, 20), -1)
            cv2.putText(out,
                f"Target {self.target_idx+1}/{len(self.targets)}: "
                f"{t['flake_id']}  {t['thickness_class']}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 100), 1,
                lineType=cv2.LINE_AA)
            cv2.putText(out, "[N]=next [B]=back [S]=save [Q]=quit",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1,
                lineType=cv2.LINE_AA)
            if H is None:
                cv2.putText(out, "LOST — pan to mapped area",
                    (fw//2-180, fh//2), cv2.FONT_HERSHEY_DUPLEX, 0.9,
                    (0, 80, 255), 2, lineType=cv2.LINE_AA)
            else:
                tc = self._project(H, t)
                cx, cy = fw//2, fh//2
                if abs(tc[0]-cx) < self.ARRIVED and abs(tc[1]-cy) < self.ARRIVED:
                    r = self.ARRIVED; col = (50, 255, 80)
                    cv2.circle(out, tc, r, col, 3)
                    cv2.putText(out, "TARGET HERE", (cx-70, cy+r+30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, col, 2, lineType=cv2.LINE_AA)
                else:
                    dx = tc[0]-cx; dy = tc[1]-cy; dist = np.hypot(dx, dy)
                    ux, uy = dx/dist, dy/dist; r = min(fw, fh)//4
                    cv2.arrowedLine(out,
                        (int(cx-ux*r*0.4), int(cy-uy*r*0.4)),
                        (int(cx+ux*r), int(cy+uy*r)),
                        (0, 80, 255), 5, tipLength=0.28, line_type=cv2.LINE_AA)
                    cv2.putText(out, f"{dist:.0f}px",
                        (cx-25, cy+r+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 80, 255), 2, lineType=cv2.LINE_AA)
            cv2.imshow(win, out)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), 27): break
            elif k in (ord("n"), ord("N")):
                self.target_idx = (self.target_idx+1) % len(self.targets)
            elif k in (ord("b"), ord("B")):
                self.target_idx = (self.target_idx-1) % len(self.targets)
            elif k in (ord("s"), ord("S")):
                p = self.out / f"nav_{t['flake_id']}_{datetime.now().strftime('%H%M%S')}.png"
                cv2.imwrite(str(p), frame)
        cap.release(); cv2.destroyWindow(win)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["live","folder","image","analyze","navigate"], default="live")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--mosaic", type=str, default=None)
    p.add_argument("--targets", type=str, default=None)
    p.add_argument("--image", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="./found_flakes")
    p.add_argument("--de_low", type=float, default=4.0)
    p.add_argument("--de_high", type=float, default=45.0)
    args = p.parse_args()
    cfg  = DetectionConfig(de_thresh_low=args.de_low, de_thresh_high=args.de_high)

    if args.mode == "analyze" and args.mosaic:
        MosaicAnalyzer(args.mosaic, cfg, args.output_dir).run()
    elif args.mode == "navigate" and args.mosaic and args.targets:
        FlakeNavigator(args.mosaic, args.targets, args.camera, cfg, args.output_dir).run()
    elif args.mode == "image" and args.image:
        pl = FlakeHunterPipeline(cfg, args.output_dir)
        frame = cv2.imread(args.image)
        if frame is not None:
            cv2.imshow("Result", pl.process_frame(frame))
            cv2.waitKey(0); cv2.destroyAllWindows()
