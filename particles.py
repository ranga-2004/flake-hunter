"""
Count particles on a wafer, and compare two wafers, e.g. one from a cleanroom and one from a lab.

  find_particles   every speck that stands out from the wafer around it, with its size
  Sample           one wafer: several photos, or a whole map split into fields
  compare          how many times more particles, with a 95 % range

What it can't do: tell dust from a tiny flake, a pit or a stain, or see anything smaller than the
microscope resolves. Sizes of only 2 or 3 pixels are upper limits, because the lens blurs them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

BINS_UM = (0.0, 1.0, 2.0, 5.0, 10.0, math.inf)
TILE, LAP = 2048, 96


@dataclass
class Particle:
    x: float; y: float                 # centre, px
    d_px: float                        # diameter of a circle with the same area
    dark: bool                         # darker or brighter than the wafer
    strength: float                    # how far it stands out, in units of the noise


# ── finding them ──────────────────────────────────────────────────────────────

def _stand_out(bgr):
    """How far each pixel differs from the wafer around it, in units of the noise; and the brightness change."""
    h, w = bgr.shape[:2]; s = cv2.resize(bgr, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
    k = min(41, (min(s.shape[:2]) - 1) | 1)                         # about 160 px: wider than any particle
    bg = cv2.GaussianBlur(cv2.medianBlur(s, k), (0, 0), 3); bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    d = cv2.GaussianBlur(bgr.astype(np.float32) - bg.astype(np.float32), (0, 0), 1.0)
    noise = [1.4826 * float(np.median(np.abs(d[::3, ::3, c]))) + 0.15 for c in range(3)]
    return np.sqrt(((d / np.float32(noise)) ** 2).mean(2)), d.sum(2)


def find_particles(bgr, skip=None, limit: float = 6.0, min_px: float = 1.5):
    """
    skip: mask of areas to leave out (flakes, off the chip). -> (particles, scratches, area counted in px)

    A speck starts where a pixel stands out by more than `limit` times the noise. Its edge is where
    it falls to half its own peak, so a faint and a strong particle of the same size measure alike.
    """
    H, W = bgr.shape[:2]; ok = (bgr.max(2) > 0).astype(np.uint8)
    if skip is not None: ok[skip > 0] = 0
    ok = cv2.erode(cv2.copyMakeBorder(ok, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), np.ones((13, 13), np.uint8))[1:-1, 1:-1]
    out, scratches = [], []
    for y0 in range(0, H, TILE):
        for x0 in range(0, W, TILE):
            ya, xa, yb, xb = max(0, y0 - LAP), max(0, x0 - LAP), min(H, y0 + TILE + LAP), min(W, x0 + TILE + LAP)
            here = ok[ya:yb, xa:xb]
            if not here.any(): continue
            z, sign = _stand_out(bgr[ya:yb, xa:xb]); z = np.where(here > 0, z, 0)
            n, lab, st, _ = cv2.connectedComponentsWithStats((z > limit).astype(np.uint8), connectivity=8)
            for i in range(1, n):
                bx, by, bw, bh, _ = st[i]; q = np.s_[max(0, by - 4):by + bh + 4, max(0, bx - 4):bx + bw + 4]
                zi = np.where(lab[q] == i, z[q], 0); py, px = np.unravel_index(int(zi.argmax()), zi.shape); peak = float(zi[py, px])
                _, l2 = cv2.connectedComponents((z[q] > 0.5 * peak).astype(np.uint8), connectivity=8); body = l2 == l2[py, px]
                ys, xs = np.nonzero(body); d = 2 * math.sqrt(len(ys) / math.pi)
                if d < min_px: continue
                cx, cy = xs.mean() + q[1].start + xa, ys.mean() + q[0].start + ya
                if not (x0 <= cx < x0 + TILE and y0 <= cy < y0 + TILE): continue            # counted by the next tile
                (_, _), (a, b), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32)); a, b = max(a, b) + 1, min(a, b) + 1
                p = Particle(float(cx), float(cy), d, bool(sign[q][body].mean() < 0), peak)
                (scratches if a > 25 and a > 4 * b else out).append(p)
    return out, scratches, int(ok.sum())


# ── one wafer ─────────────────────────────────────────────────────────────────

@dataclass
class Sample:
    """Particles on one wafer. A field is one photo, or one piece of a map."""
    name: str
    um_per_px: float
    fields: list = field(default_factory=list)                     # [(diameters in µm, area in mm²)]
    scratches: int = 0

    def add(self, particles, area_px, scratches=0):
        self.fields.append(([p.d_px * self.um_per_px for p in particles], area_px * (self.um_per_px / 1000) ** 2)); self.scratches += scratches

    @property
    def area(self) -> float: return sum(a for _, a in self.fields)

    def counts(self, at_least=0.0): return [sum(d >= at_least for d in ds) for ds, _ in self.fields]
    def total(self, at_least=0.0): return sum(self.counts(at_least))
    def by_size(self): return [sum(lo <= d < hi for ds, _ in self.fields for d in ds) for lo, hi in zip(BINS_UM, BINS_UM[1:])]

    def clumping(self, at_least=0.0) -> float:
        """
        1 = specks land at random. More = they come in patches, so fields differ more than luck
        allows, and the ranges below are widened to match (variance over mean, at least 1).
        """
        n, a = np.array(self.counts(at_least), float), np.array([a for _, a in self.fields])
        if len(n) < 3 or n.sum() == 0: return 1.0
        e = n.sum() * a / a.sum(); return max(1.0, float((((n - e) ** 2) / e).sum() / (len(n) - 1)))

    def density(self, at_least=0.0):
        """Particles per cm² with the 95 % range."""
        n, f = self.total(at_least), self.clumping(at_least); lo, hi = poisson_range(n / f); k = 100.0 / self.area
        return n * k, lo * f * k, hi * f * k

    def iso_grade(self, d_um: float = 1.0) -> Optional[int]:
        """
        ISO 14644-9: grade N allows up to 10^N / D particles per m² that are at least D µm wide.
        -> the cleanest grade (1 to 8) this wafer meets, None if it is worse than 8. For orientation only.
        """
        c = max(self.density(d_um)[0], 100.0 / self.area) * 1e4            # per m²; can't claim cleaner than one speck
        n = max(1, math.ceil(math.log10(c * d_um) - 1e-9)); return n if n <= 8 else None


def map_fields(particles, skip_or_valid, um_per_px, name, scratches=0, cell_px=900) -> Sample:
    """Split a map into fields, so that patchiness can be judged. skip_or_valid: 1 where counted."""
    H, W = skip_or_valid.shape; s = Sample(name, um_per_px, scratches=scratches); nx, ny = max(1, round(W / cell_px)), max(1, round(H / cell_px))
    cells = {}
    for p in particles: cells.setdefault((min(nx - 1, int(p.x * nx / W)), min(ny - 1, int(p.y * ny / H))), []).append(p)
    areas = [[int(np.count_nonzero(skip_or_valid[j * H // ny:(j + 1) * H // ny, i * W // nx:(i + 1) * W // nx])) for i in range(nx)] for j in range(ny)]
    full = max(max(r) for r in areas)
    for j in range(ny):
        for i in range(nx):
            if areas[j][i] >= 0.25 * full or (i, j) in cells: s.add(cells.get((i, j), []), max(1, areas[j][i]))
    return s


# ── statistics, without needing SciPy ─────────────────────────────────────────

def _bisect(f, lo, hi):
    for _ in range(200):
        m = (lo + hi) / 2
        if f(m) < 0: lo = m
        else: hi = m
    return (lo + hi) / 2


def _gamma_cdf(a, x):
    """P(a, x), the regularised lower incomplete gamma function."""
    if x <= 0: return 0.0
    if x < a + 1:
        t = s = 1 / a; n = a
        while abs(t) > abs(s) * 1e-13: n += 1; t *= x / n; s += t
        return min(1.0, s * math.exp(-x + a * math.log(x) - math.lgamma(a)))
    b = x + 1 - a; c = 1e300; d = 1 / b; h = d
    for i in range(1, 500):
        an = -i * (i - a); b += 2; d = 1 / (an * d + b); c = b + an / c; h *= d * c
        if abs(d * c - 1) < 1e-13: break
    return 1 - math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def _beta_cdf(a, b, x):
    """I_x(a, b), the regularised incomplete beta function."""
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    if x > (a + 1) / (a + b + 2): return 1 - _beta_cdf(b, a, 1 - x)
    c = 1.0; d = 1 - (a + b) * x / (a + 1); d = 1 / (d if abs(d) > 1e-300 else 1e-300); h = d
    for m in range(1, 500):
        for t in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + t * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300); c = 1 + t / (c if abs(c) > 1e-300 else 1e-300); h *= d * c
        if abs(d * c - 1) < 1e-13: break
    return h * math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)) / a


def poisson_range(n: float, conf=0.95):
    """95 % range for a true count, given n were seen (Garwood)."""
    q = (1 - conf) / 2; hi = _bisect(lambda x: _gamma_cdf(n + 1, x) - (1 - q), 0, 4 * n + 60)
    return (0.0 if n <= 0 else _bisect(lambda x: _gamma_cdf(n, x) - q, 0, n + 1)), hi


def compare(a: Sample, b: Sample, at_least=0.0) -> dict:
    """
    How many times more particles per area b has than a, with a 95 % range (exact conditional
    test, widened for patchiness). clear: the range doesn't include "no difference".
    """
    f = max(a.clumping(at_least), b.clumping(at_least)); na, nb = a.total(at_least) / f, b.total(at_least) / f; n = na + nb
    da, db = a.density(at_least)[0], b.density(at_least)[0]; r = {"ratio": db / da if da > 0 else math.inf, "clumping": f}
    if n <= 0: return {**r, "ratio": float("nan"), "low": 0.0, "high": math.inf, "p": 1.0, "clear": False}
    share = lambda p: math.inf if p >= 1 else p / (1 - p) * a.area / b.area
    lo = 0.0 if nb <= 0 else _bisect(lambda p: _beta_cdf(nb, na + 1, p) - 0.025, 0, 1)
    hi = 1.0 if na <= 0 else _bisect(lambda p: _beta_cdf(nb + 1, na, p) - 0.975, 0, 1)
    p0 = b.area / (a.area + b.area); up = 1.0 if nb <= 0 else _beta_cdf(nb, na + 1, p0); down = 1.0 if na <= 0 else 1 - _beta_cdf(nb + 1, na, p0)
    r.update(low=share(lo), high=share(hi), p=min(1.0, 2 * min(up, down))); r["clear"] = r["low"] > 1 or r["high"] < 1
    return r
