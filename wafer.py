"""
Saved wafers: keep a scanned chip with its flakes and bookmarks in one file, open it again
later, and find it under the microscope whatever way round it was put back.

  save_wafer / open_wafer   one .wafer file (a zip: mosaic.png, wafer.json, preview.jpg)
  WaferFinder               where on the saved map is this live view, at any angle?
  turn_flakes / turn_image  redraw the map the way the wafer lies now
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from flake_hunter import Flake

FORMAT = 1


# ── one file per wafer ────────────────────────────────────────────────────────

def _flake_to_json(f: Flake) -> dict:
    return {"id": f.flake_id, "class": f.thickness_class, "de": round(float(f.mean_de), 2),
            "score": None if f.score is None else round(float(f.score), 4), "area": round(float(f.area), 1),
            "angle": round(float(f.angle), 2), "centroid": [int(v) for v in f.centroid],
            "contour": f.contour.reshape(-1, 2).tolist()}


def _flake_from_json(d: dict) -> Flake:
    c = np.asarray(d["contour"], np.int32).reshape(-1, 1, 2)
    return Flake(flake_id=d["id"], centroid=tuple(d["centroid"]), angle=d["angle"], area=d["area"],
                 mean_de=d["de"], thickness_class=d["class"], contour=c, bbox=cv2.boundingRect(c),
                 min_rect=cv2.minAreaRect(c), score=d.get("score"))


def save_wafer(path, mosaic: np.ndarray, flakes, bookmarks, preview=None, **meta) -> None:
    """Write everything needed to come back to this wafer. The map is stored without loss."""
    ok, png = cv2.imencode(".png", mosaic, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok: raise OSError("could not encode the map")
    info = {"format": FORMAT, "saved": datetime.now().isoformat(timespec="seconds"),
            "size": [int(mosaic.shape[1]), int(mosaic.shape[0])], **meta,
            "flakes": [_flake_to_json(f) for f in flakes], "bookmarks": [b.flake_id for b in bookmarks]}
    tmp = str(path) + ".part"                              # never leave a half-written wafer behind
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        z.writestr("wafer.json", json.dumps(info))
        z.writestr("mosaic.png", png.tobytes())
        if preview is not None:
            z.writestr("preview.jpg", cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
    import os
    os.replace(tmp, str(path))


def open_wafer(path):
    """-> (mosaic BGR, flakes, bookmarked flakes, info). Raises ValueError with a plain reason."""
    try:
        with zipfile.ZipFile(path) as z:
            info = json.loads(z.read("wafer.json")); raw = z.read("mosaic.png")
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as e:
        raise ValueError(f"This isn't a wafer file, or it is damaged ({type(e).__name__}).") from e
    if info.get("format", 0) > FORMAT:
        raise ValueError("This wafer was saved by a newer version of Flake Hunter. Update the app to open it.")
    mosaic = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if mosaic is None: raise ValueError("The map inside this wafer file can't be read.")
    flakes = [_flake_from_json(d) for d in info["flakes"]]; by_id = {f.flake_id: f for f in flakes}
    return mosaic, flakes, [by_id[i] for i in info["bookmarks"] if i in by_id], info


# ── turning the map ───────────────────────────────────────────────────────────

def as3(M) -> np.ndarray: return np.vstack([np.asarray(M, float)[:2], [0, 0, 1]])


def fit_on_canvas(M, w: int, h: int):
    """Shift M so that a w x h image lands at (0, 0). -> (2x3 matrix, new width, new height)"""
    q = (as3(M) @ np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]], float))[:2]
    lo, hi = np.floor(q.min(1)), np.ceil(q.max(1)); M = as3(M)[:2].copy(); M[:, 2] -= lo
    return M, int(hi[0] - lo[0]), int(hi[1] - lo[1])


def turn_image(img, M, w, h):
    s = float(np.hypot(M[0, 0], M[1, 0]))
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_AREA if s < 0.7 else cv2.INTER_LINEAR)


def turn_flakes(flakes, M):
    """The same flakes in a turned (and possibly rescaled) map; IDs stay, so bookmarks do too."""
    M = as3(M)[:2]; s = float(np.hypot(M[0, 0], M[1, 0])); out = []
    for f in flakes:
        c = np.rint(cv2.transform(f.contour.reshape(-1, 1, 2).astype(np.float64), M)).astype(np.int32)
        p = M @ [f.centroid[0], f.centroid[1], 1.0]; a = np.radians(f.angle); v = M[:, :2] @ [np.cos(a), np.sin(a)]
        out.append(replace(f, contour=c, centroid=(int(round(p[0])), int(round(p[1]))), area=float(f.area) * s * s,
                           angle=float(np.degrees(np.arctan2(v[1], v[0])) % 180), bbox=cv2.boundingRect(c),
                           min_rect=cv2.minAreaRect(c)))
    return out


def turn_disc(disc, M):
    """The same for a round wafer's outline: (centre x, centre y, radius px, radius mm)."""
    if disc is None: return None
    M = as3(M); p = M @ [disc[0], disc[1], 1.0]
    return (float(p[0]), float(p[1]), float(disc[2] * np.hypot(M[0, 0], M[1, 0])), float(disc[3]))


# ── is this really the same place? ────────────────────────────────────────────

@dataclass
class Look:
    match: float          # correlation of the two pictures, -1 to 1
    share: float          # of the parts with any detail, how many also match on their own
    busy: int             # how many parts hold detail
SHARE = 0.60


def detail(g, fine=1.0, wide=8.0):
    """Edges and spots only: slow brightness changes out, single strong objects toned down."""
    g = g.astype(np.float32); d = cv2.GaussianBlur(g, (0, 0), fine) - cv2.GaussianBlur(g, (0, 0), wide)
    s = 1.4826 * float(np.median(np.abs(d))) + 1e-6
    return np.clip(d, -5 * s, 5 * s)


def correlation(a, b) -> float:
    a = a - a.mean(); b = b - b.mean(); n = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / n if n > 0 else -1.0


def same_place(on_map, view, nx=6, ny=4, least=0.25) -> Look:
    """
    Compare a view with the piece of map it should show (same size, 0 where there is no map).

    One long edge can match some other edge by luck, but not several separate details at once. So
    the view is also cut into 6 x 4 parts, and every part that holds detail must match by itself.
    least: how much of the view the map must cover for the comparison to count.
    """
    h, w = view.shape; k = max(1, max(h, w) // 480); size = (w // k, h // k)
    m, v = (cv2.resize(q, size, interpolation=cv2.INTER_AREA) for q in (on_map, view))
    ok = cv2.erode((cv2.resize((on_map > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)), np.ones((9, 9), np.uint8)) > 0
    if ok.mean() < least: return Look(-1.0, 0.0, 0)
    def busy(g):
        d = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5) - cv2.GaussianBlur(g.astype(np.float32), (0, 0), 8.0)
        return np.clip(d / (1.4826 * float(np.median(np.abs(d[ok]))) + 1e-6), -12, 12)         # in units of the noise
    a, b = busy(m), busy(v); W, H = size; hits = []
    for j in range(ny):
        for i in range(nx):
            q = np.s_[j * H // ny:(j + 1) * H // ny, i * W // nx:(i + 1) * W // nx]; o = ok[q]
            if o.mean() < 0.6: continue
            x, y = a[q][o], b[q][o]
            if max(x.std(), y.std()) >= 2.0: hits.append(correlation(x, y) > 0.4)
    return Look(correlation(detail(m)[ok], detail(v)[ok]), float(np.mean(hits)) if hits else 0.0, len(hits))


# ── finding the wafer again ───────────────────────────────────────────────────

class WaferFinder:
    """
    Finds a live view on a saved map at any angle.

    Points first. SIFT picks distinctive points on the map once, and on each view. Each point is
    described relative to its own direction, so turning the wafer doesn't change its description.
    Points that look alike are paired, and RANSAC finds the one turn, zoom and shift that most
    pairs agree on. Quick, exact, and it copes with a different zoom.

    Whole pattern second, for views with few sharp details: a small copy of the view is turned in
    steps of 4 degrees and slid over a small copy of the map; the best places are then sharpened.

    Either way the map is finally turned to fit and compared with the view, so that a different
    wafer isn't mistaken for this one. After the pattern search the view is also checked piece by
    piece: one long edge can match some other edge by luck, but not several separate details at once.
    """
    # From tests on real graphene photos and simulated chips (see tests/ and the README):
    #   points:  wrong places never scored above 0.08, right ones never below 0.34
    #   pattern: 0 of 130 wrong places passed both limits, 82 of 85 right ones did
    MIN_PAIRS, ZOOM = 5, (0.4, 2.5)
    MATCH = {"points": 0.20, "pattern": 0.35}; PIECES = SHARE
    COARSE, STEP = 8, 4                                            # pattern search: 1/8 size, every 4 degrees

    def __init__(self, mosaic: np.ndarray, max_points: int = 60000):
        g = cv2.cvtColor(mosaic, cv2.COLOR_BGR2GRAY); self.gray = g
        self.k = 2 if max(g.shape) > 2500 else 1
        s = self._small(g, self.k); ok = cv2.erode((s > 0).astype(np.uint8), np.ones((15, 15), np.uint8))
        self.sift = cv2.SIFT_create(nfeatures=max_points, contrastThreshold=0.004)
        # A second, softer copy of the map, so a view that is a little out of focus still fits
        xy, des = [], []
        for blur in (1.0, 2.0):
            p, d = self.sift.detectAndCompute(cv2.GaussianBlur(s, (0, 0), blur), ok)
            if d is not None: xy.append(np.float32([q.pt for q in p]) * self.k); des.append(d)
        self.xy = np.concatenate(xy) if xy else np.zeros((0, 2), np.float32)
        self.des = np.concatenate(des) if des else None
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.maps = {k: self._detail(self._small(g, k), 0.7, 6.0) for k in (self.COARSE, 4)}

    @staticmethod
    def _small(g, k):
        return g if k == 1 else cv2.resize(g, (max(1, g.shape[1] // k), max(1, g.shape[0] // k)), interpolation=cv2.INTER_AREA)

    _detail = staticmethod(detail)

    def look(self, view, T) -> "Look":
        """Turn the map to fit the view and compare the two."""
        h, w = view.shape
        return same_place(cv2.warpAffine(self.gray, np.asarray(T, float)[:2], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), view)

    def agreement(self, view, T) -> float: return self.look(view, T).match

    def find(self, view_gray: np.ndarray) -> Optional[dict]:
        """-> {T: 2x3 matrix view px -> map px, match, how}, or None if it isn't found."""
        for how, search in (("points", self._by_points), ("pattern", self._by_pattern)):
            T = search(view_gray)
            if T is None: continue
            q = self.look(view_gray, T)
            if q.match >= self.MATCH[how] and (how == "points" or (q.busy >= 2 and q.share >= self.PIECES)):
                return {"T": T, "match": q.match, "how": how}
        return None

    # ── distinctive points ──

    def _by_points(self, view):
        if self.des is None or len(self.xy) < self.MIN_PAIRS: return None
        k = 2 if max(view.shape) > 900 else 1
        kp, des = self.sift.detectAndCompute(cv2.GaussianBlur(self._small(view, k), (0, 0), 1.0), None)
        if des is None or len(kp) < self.MIN_PAIRS: return None
        # The soft copy repeats each point, so "clearly better than the next best" is judged
        # against the nearest point that lies somewhere else on the map.
        src, dst = [], []
        for m in self.bf.knnMatch(des, self.des, k=min(5, len(self.xy))):
            far = next((q for q in m[1:] if np.hypot(*(self.xy[q.trainIdx] - self.xy[m[0].trainIdx])) > 8), None)
            if far is None or m[0].distance < 0.8 * far.distance: src.append(kp[m[0].queryIdx].pt); dst.append(self.xy[m[0].trainIdx])
        if len(src) < self.MIN_PAIRS: return None
        T, inl = cv2.estimateAffinePartial2D(np.float32(src) * k, np.float32(dst), method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0 * self.k, maxIters=5000, confidence=0.999)
        if T is None or int(inl.sum()) < self.MIN_PAIRS: return None
        return T if self.ZOOM[0] < float(np.hypot(T[0, 0], T[1, 0])) < self.ZOOM[1] else None

    # ── the whole pattern, at every angle ──

    def _disc(self, detail, deg):
        """The middle of the view as a soft-edged disc, turned by deg: the same area at any angle."""
        h, w = detail.shape; n = min(h, w); M = cv2.getRotationMatrix2D((w / 2 - 0.5, h / 2 - 0.5), deg, 1.0); M[:, 2] += [(n - w) / 2, (n - h) / 2]
        yy, xx = np.mgrid[0:n, 0:n]; r = np.hypot(xx - n / 2 + 0.5, yy - n / 2 + 0.5) / (n / 2)
        return cv2.warpAffine(detail, M, (n, n), flags=cv2.INTER_LINEAR) * np.clip((1.0 - r) / 0.12, 0, 1).astype(np.float32)

    def _by_pattern(self, view):
        k = self.COARSE if min(view.shape) >= 360 else 4          # a small view keeps more of its detail
        m, v = self.maps[k], self._detail(self._small(view, k), 0.7, 6.0); n = min(v.shape)
        if min(m.shape) <= n or n < 24: return None
        best = []
        for deg in range(0, 360, self.STEP):
            r = cv2.matchTemplate(m, self._disc(v, deg), cv2.TM_CCOEFF_NORMED); r[~np.isfinite(r)] = -1
            for _ in range(2):
                _, s, _, (x, y) = cv2.minMaxLoc(r); best.append((s, float(deg), (x + n / 2) * k, (y + n / 2) * k))
                cv2.circle(r, (x, y), n // 3, -1.0, -1)
        best.sort(reverse=True); m, v = self.maps[4], self._detail(self._small(view, 4), 0.7, 6.0); n = min(v.shape); top = []
        for _, deg, cx, cy in best[:14]:                           # sharpen: finer angle and place at 1/4 size
            here = (-2.0, deg, cx, cy)
            for span in ((-3, -1.5, 0, 1.5, 3), (-0.75, -0.35, 0.35, 0.75)):
                _, d0, x0, y0 = here
                for dd in span:
                    px, py = int(round(x0 / 4 - n / 2)) - 5, int(round(y0 / 4 - n / 2)) - 5
                    if px < 0 or py < 0 or px + n + 10 > m.shape[1] or py + n + 10 > m.shape[0]: continue
                    r = cv2.matchTemplate(m[py:py + n + 10, px:px + n + 10], self._disc(v, d0 + dd), cv2.TM_CCOEFF_NORMED)
                    _, s, _, (x, y) = cv2.minMaxLoc(r)
                    if np.isfinite(s) and s > here[0]: here = (s, d0 + dd, (px + x + n / 2) * 4, (py + y + n / 2) * 4)
            top.append(here)
        s, deg, cx, cy = max(top)
        if s < 0.15: return None
        c, q = np.cos(np.radians(deg)), np.sin(np.radians(deg)); h, w = view.shape
        T = np.array([[c, q, cx - c * w / 2 - q * h / 2], [-q, c, cy + q * w / 2 - c * h / 2]])
        return self._polish(view, T)

    def _polish(self, view, T):
        """Last fraction of a degree and pixel, by sliding the map until both pictures fit best (ECC)."""
        k = 2; S = np.diag([k, k, 1.0]); size = (view.shape[1] // k, view.shape[0] // k); P = (as3(T) @ S)[:2]
        m = self._detail(cv2.warpAffine(self.gray, P, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), 1.5, 8.0)
        v = self._detail(self._small(view, k)[:size[1], :size[0]], 1.5, 8.0); W = np.eye(2, 3, dtype=np.float32)
        try: _, W = cv2.findTransformECC(v, m, W, cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4), None, 5)
        except cv2.error: return T
        better = (as3(P) @ as3(W) @ np.linalg.inv(S))[:2]          # half-size view px -> map px, back to full size
        return better if self.agreement(view, better) > self.agreement(view, T) else T
