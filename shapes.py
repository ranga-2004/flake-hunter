"""
Size and shape of a flake: area, length and width, straight edges, parallel edges, rectangles.

Made for choosing flakes for devices: where a gate or contact crosses a flake, a straight edge
keeps the channel length the same along the whole width, and two parallel edges keep the width
the same too.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

UP = 4                 # outlines are traced at 1/4 of a pixel
MIN_EDGE_PX = 8.0      # shorter pieces say nothing: any curve looks straight up close


@dataclass
class Edge:
    a: tuple; b: tuple             # its two ends, in map pixels
    length: float                  # px
    off: float                     # furthest it strays from a straight line, px

    @property
    def deg(self) -> float:        # direction, 0 to 180, anticlockwise from horizontal
        return math.degrees(math.atan2(self.a[1] - self.b[1], self.b[0] - self.a[0])) % 180


@dataclass
class Shape:
    """Everything in map pixels; multiply by the scale for µm."""
    outline: np.ndarray            # the traced outline, N x 2
    area: float
    length: float; width: float    # of the tightest rectangle around it
    edges: list                    # straight edges, longest first
    pair: Optional[tuple]          # two parallel edges facing each other: (edge, edge, shared length, distance between)
    kind: str                      # "square", "rectangle" or ""
    cut: bool = False              # runs off the map, so its real size and shape aren't known

    @property
    def straight(self) -> float: return self.edges[0].length if self.edges else 0.0


def trace(img, contour, room: int = 12) -> np.ndarray:
    """
    The flake's outline to a fraction of a pixel, as an N x 2 array.

    A detector draws its outline where a flake first differs from the wafer, which is a little
    outside the real edge. Here the edge is where the colour is halfway between wafer and flake.
    """
    H, W = img.shape[:2]; x, y, w, h = cv2.boundingRect(contour); x0, y0, x1, y1 = max(0, x - room), max(0, y - room), min(W, x + w + room), min(H, y + h + room)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.drawContours(m, [contour - [x0, y0]], -1, 1, -1); rough = contour.reshape(-1, 2).astype(np.float64)
    ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); crop = img[y0:y1, x0:x1].astype(np.float32)
    inner = cv2.erode(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), ell(3))[1:-1, 1:-1]
    if inner.sum() < 12: inner = m
    ring = (cv2.dilate(m, ell(room - 1)) > 0) & (cv2.dilate(m, ell(5)) == 0) & (crop.max(2) > 0)
    if ring.sum() < 20: return rough
    wafer, flake = np.median(crop[ring], 0), np.median(crop[inner > 0], 0); v = flake - wafer; n = float(v @ v)
    if n < 9: return rough                                               # too faint to refine
    s = cv2.GaussianBlur(((crop - wafer) @ v / n).astype(np.float32), (0, 0), 0.8)        # 0 = wafer, 1 = flake
    s[cv2.dilate(m, ell(3)) == 0] = 0; s[(cv2.erode(m, ell(4)) > 0) & (s < 0.6)] = 0.6    # stay on this flake; ignore marks on it
    big = cv2.resize(s, None, fx=UP, fy=UP, interpolation=cv2.INTER_LINEAR); cs, _ = cv2.findContours((big > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs: return rough
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.4 * UP * UP * max(1.0, cv2.contourArea(contour)): return rough
    return (c.reshape(-1, 2) + 0.5) / UP - 0.5 + [x0, y0]


def allowed(length: float, most: float = 1.0) -> float:
    """
    How far a straight edge may stray from a perfect line, in px: never more than `most`, and less
    for short edges, because a short piece of any curve looks nearly straight.
    """
    return min(most, 0.30 + 0.011 * length)


def _even(p, step=0.5):
    """The closed outline as points every half pixel, with the pixel staircase smoothed out."""
    q = np.vstack([p, p[:1]]); d = np.hypot(*np.diff(q, axis=0).T); s = np.r_[0, np.cumsum(d)]; n = max(16, int(s[-1] / step))
    t = np.linspace(0, s[-1], n, endpoint=False); e = np.column_stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])])
    k = np.exp(-0.5 * (np.arange(-4, 5) / 1.6) ** 2); k /= k.sum(); r = np.vstack([e[-4:], e, e[:4]])
    return np.column_stack([np.convolve(r[:, i], k, "valid") for i in (0, 1)]), s[-1] / n


def _line(p):
    """Best straight line through points: (centre, direction, furthest distance from it)."""
    c = p.mean(0); q = p - c; _, v = np.linalg.eigh(q.T @ q); d = v[:, 1]
    return c, d, float(np.abs(q @ [-d[1], d[0]]).max())


def straight_edges(outline, most: float = 1.0) -> list:
    """All straight edges of an outline, longest first. None of them overlap."""
    p, step = _even(outline); n = len(p); pp = np.vstack([p, p]); least = max(4, int(MIN_EDGE_PX / step)); best = []
    good = lambda i, j: _line(pp[i:i + j + 1])[2] <= allowed(j * step, most)      # is the piece of j steps from point i straight?
    starts = sorted({int(np.hypot(*(p - q).T).argmin()) for q in cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), 0.8, True).reshape(-1, 2)} | set(range(0, n, max(1, n // 24))))
    for i in starts:                                                     # grow from each corner for as long as it stays straight
        lo, hi = least, n - 1
        if not good(i, lo): continue
        step2 = lo; j = lo
        while step2 >= 1:                                                # take big steps, then smaller ones
            if j + step2 <= hi and good(i, j + step2): j += step2; step2 *= 2
            else: step2 //= 2
        a = i
        while j < hi and good((a - 1) % n, j + 1): a = (a - 1) % n; j += 1              # and backwards from its start
        best.append((j, a))
    out, used = [], np.zeros(n, bool)
    for j, a in sorted(best, reverse=True):
        idx = np.arange(a, a + j + 1) % n
        if used[idx].mean() > 0.15: continue
        c, d, off = _line(p[idx]); t = (p[idx] - c) @ d; L = float(t.max() - t.min())
        if L < MIN_EDGE_PX: continue
        used[idx] = True; A, B = c + d * t.min(), c + d * t.max(); out.append(Edge(tuple(map(float, A)), tuple(map(float, B)), L, off))
    return sorted(out, key=lambda e: -e.length)


def _parallel(outline, edges, least, within=3.0):
    """The best pair of parallel edges with the flake between them, facing each other for at least `least` px."""
    best = None; poly = outline.astype(np.float32).reshape(-1, 1, 2)
    for i, e in enumerate(edges[:6]):
        a, b = np.array(e.a), np.array(e.b); d = (b - a) / max(e.length, 1e-9); nrm = np.array([-d[1], d[0]])
        for f in edges[i + 1:8]:
            if min(abs(e.deg - f.deg), 180 - abs(e.deg - f.deg)) > within: continue
            t = sorted(((np.array(f.a) - a) @ d, (np.array(f.b) - a) @ d)); lo, hi = max(0.0, t[0]), min(e.length, t[1]); mid = (np.array(f.a) + np.array(f.b)) / 2
            gap = float((mid - a) @ nrm); shared = hi - lo
            if shared < max(MIN_EDGE_PX, least) or abs(gap) < 3: continue
            if any(cv2.pointPolygonTest(poly, tuple(map(float, a + d * (lo + shared * q) + nrm * gap * r)), False) < 0 for q in (.2, .5, .8) for r in (.3, .5, .7)): continue
            if best is None or shared > best[2]: best = (e, f, float(shared), abs(gap))
    return best


def _off_map(img, e: Edge, out: float = 5.0) -> bool:
    """True for an 'edge' that is only where the picture ends."""
    a, b = np.array(e.a), np.array(e.b); d = (b - a) / max(e.length, 1e-9); H, W = img.shape[:2]; bad = 0
    for side in (1, -1):
        q = [a + (b - a) * t + side * out * np.array([-d[1], d[0]]) for t in (.15, .3, .5, .7, .85)]
        bad = max(bad, sum(not (0 <= x < W - 1 and 0 <= y < H - 1) or not img[int(y), int(x)].any() for x, y in q))
    return bad >= 3


def measure(img, contour, most: float = 1.0) -> Shape:
    """Size and shape of one flake on the map. most: how far a straight edge may stray from a line, in px."""
    o = trace(img, contour); p = o.astype(np.float32).reshape(-1, 1, 2); area = float(cv2.contourArea(p)); (_, _), (a, b), ang = cv2.minAreaRect(p); L, W = max(a, b), min(a, b)
    every = straight_edges(o, most); edges = [e for e in every if not _off_map(img, e)]; kind = ""
    if W > 4 and area >= 0.88 * L * W:                                   # fills its tightest rectangle, with straight sides along it
        axis = (-ang) % 90; along = sum(e.length for e in edges if min(abs(e.deg % 90 - axis), 90 - abs(e.deg % 90 - axis)) < 6)
        if along >= 0.6 * 2 * (L + W): kind = "square" if L <= 1.2 * W else "rectangle"
    return Shape(o, area, float(L), float(W), edges, _parallel(o, edges, 0.3 * L), kind, len(edges) < len(every))
