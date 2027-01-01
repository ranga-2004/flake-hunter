"""
stage_control.py — motorised-stage support and the demo simulator for Flake Hunter
===================================================================================

All stage positions are in millimetres.

Drivers
-------
  SimulatedStage  – a virtual stage over a virtual chip (demo mode, no hardware)
  GrblStage       – any GRBL / G-code controller on USB serial (Arduino CNC shields
                    and most DIY motorised stages).  Needs:  py -m pip install pyserial
  ManualStage     – no motors: the app says where to move, you move and press Continue

Helpers
-------
  plan_grid()      serpentine scan between two corners, from the camera calibration
  calib_matrix()   camera <-> stage calibration from two test moves
  fit_affine()     least-squares map from mosaic pixels to stage millimetres
  make_demo_chip() synthetic SiO2/Si chip with exfoliated flakes, for demos
  MicroscopeSimulator  renders the camera view of a chip at the simulated stage position
"""

from __future__ import annotations
import math
import threading
import time
from typing import Optional

import cv2
import numpy as np

try:
    import serial
    import serial.tools.list_ports
    _SERIAL_OK = True
except ImportError:
    _SERIAL_OK = False


# ══════════════════════════════════════════════════════════════════════════════
# DRIVERS
# ══════════════════════════════════════════════════════════════════════════════

class StageDriver:
    name = "stage"
    needs_confirm = False          # True: the GUI must ask the user to confirm each move

    def connect(self): pass
    def close(self): pass
    def move_to(self, x: float, y: float): raise NotImplementedError
    def position(self) -> tuple[float, float]: raise NotImplementedError
    def is_idle(self) -> bool: return True
    def stop(self): pass

    def jog(self, dx: float, dy: float):
        x, y = self.position()
        self.move_to(x + dx, y + dy)


class SimulatedStage(StageDriver):
    """Moves at a finite speed, so 'moving' and 'idle' behave like real hardware."""
    name = "Simulated"

    def __init__(self, width_mm: float, height_mm: float, speed_mm_s: float = 3.0,
                 start: Optional[tuple[float, float]] = None):
        self.w_mm, self.h_mm, self.speed = width_mm, height_mm, speed_mm_s
        self._lock = threading.Lock()
        p = start or (width_mm / 2, height_mm / 2)
        self._from = self._to = p
        self._t0 = time.time(); self._dur = 0.0

    margin = 0.0            # how far past the chip's edges the stage can travel (mm)

    def _clamp(self, x, y):
        m = self.margin
        return (min(max(x, -m), self.w_mm + m), min(max(y, -m), self.h_mm + m))

    def _pos(self):
        if self._dur <= 0: return self._to
        f = min(1.0, (time.time() - self._t0) / self._dur)
        return (self._from[0] + f * (self._to[0] - self._from[0]),
                self._from[1] + f * (self._to[1] - self._from[1]))

    def move_to(self, x, y):
        with self._lock:
            cur = self._pos(); tgt = self._clamp(x, y)
            self._from, self._to = cur, tgt
            self._t0 = time.time()
            self._dur = math.hypot(tgt[0] - cur[0], tgt[1] - cur[1]) / self.speed

    def position(self):
        with self._lock: return self._pos()

    def velocity(self):
        with self._lock:
            if self._dur <= 0 or time.time() - self._t0 >= self._dur: return (0.0, 0.0)
            return ((self._to[0] - self._from[0]) / self._dur,
                    (self._to[1] - self._from[1]) / self._dur)

    def is_idle(self):
        with self._lock: return self._dur <= 0 or time.time() - self._t0 >= self._dur

    def stop(self):
        with self._lock:
            p = self._pos(); self._from = self._to = p; self._dur = 0.0


class ManualStage(StageDriver):
    """No motors. move_to() records a request; confirm() says 'I have moved there'."""
    name = "Manual (no motors)"
    needs_confirm = True

    def __init__(self):
        self._pos = (0.0, 0.0); self.pending: Optional[tuple[float, float]] = None

    def move_to(self, x, y): self.pending = (float(x), float(y))
    def confirm(self):
        if self.pending is not None: self._pos, self.pending = self.pending, None
    def set_position(self, x, y): self._pos = (float(x), float(y)); self.pending = None
    def position(self): return self._pos
    def is_idle(self): return self.pending is None
    def stop(self): self.pending = None


def list_serial_ports() -> list[str]:
    if not _SERIAL_OK: return []
    return [p.device for p in serial.tools.list_ports.comports()]


class GrblStage(StageDriver):
    """
    GRBL 1.1-style controller: absolute mm moves (G90 G21), status by the '?' report.
    Works with Arduino + CNC shield stages and most G-code motion boards.
    """
    name = "GRBL / G-code (USB serial)"

    def __init__(self, port: str, baud: int = 115200, feed_mm_min: float = 600.0):
        self.port, self.baud, self.feed = port, baud, feed_mm_min
        self.ser = None; self._pos = (0.0, 0.0)

    def connect(self):
        if not _SERIAL_OK:
            raise RuntimeError("pyserial is not installed — run:  py -m pip install pyserial")
        self.ser = serial.Serial(self.port, self.baud, timeout=0.2, write_timeout=1)
        self.ser.write(b"\r\n\r\n"); time.sleep(2.0)       # opening the port resets GRBL
        self.ser.reset_input_buffer()
        self._send("$X")                                    # clear an alarm lock if present
        self._send("G21"); self._send("G90")                # millimetres, absolute
        st, pos = self._query()
        if st is None: raise RuntimeError(f"No GRBL status reply on {self.port}")
        if pos: self._pos = pos

    def close(self):
        if self.ser:
            try: self.ser.close()
            finally: self.ser = None

    def _send(self, line: str):
        self.ser.write((line + "\n").encode())
        t = time.time()
        while time.time() - t < 3.0:
            r = self.ser.readline().decode(errors="ignore").strip()
            if r.startswith("ok"): return
            if r.startswith("error") or r.startswith("ALARM"):
                raise RuntimeError(f"GRBL replied '{r}' to '{line}'")
        raise RuntimeError(f"GRBL did not answer '{line}'")

    def _query(self):
        self.ser.write(b"?")
        t = time.time()
        while time.time() - t < 1.0:
            r = self.ser.readline().decode(errors="ignore").strip()
            if r.startswith("<") and r.endswith(">"):
                parts = r[1:-1].split("|"); pos = None
                for p in parts[1:]:
                    if p.startswith(("MPos:", "WPos:")):
                        v = [float(a) for a in p[5:].split(",")]; pos = (v[0], v[1])
                return parts[0], pos
        return None, None

    def move_to(self, x, y):
        self._send(f"G90 G1 X{x:.4f} Y{y:.4f} F{self.feed:.0f}")

    def position(self): return self._pos

    def is_idle(self):
        st, pos = self._query()
        if pos: self._pos = pos
        return st is not None and st.startswith("Idle")

    def stop(self):
        if not self.ser: return
        self.ser.write(b"!"); time.sleep(0.2)               # feed hold
        self.ser.write(b"\x18"); time.sleep(1.0)            # soft reset (flushes the queue)
        self.ser.reset_input_buffer()
        try: self._send("$X")
        except RuntimeError: pass


# ══════════════════════════════════════════════════════════════════════════════
# CALIBRATION + PLANNING
# ══════════════════════════════════════════════════════════════════════════════

def calib_matrix(shift_x_px, shift_y_px, dx_mm: float, dy_mm: float) -> np.ndarray:
    """
    2x2 matrix A: view displacement in image pixels per mm of stage motion.
    Column 0 = stage X, column 1 = stage Y. Captures flips, axis swaps and rotation.
    """
    return np.column_stack([np.asarray(shift_x_px, float) / dx_mm,
                            np.asarray(shift_y_px, float) / dy_mm])


def describe_calib(A: np.ndarray) -> str:
    um_px = 1000.0 / max(1e-9, 0.5 * (np.hypot(*A[:, 0]) + np.hypot(*A[:, 1])))
    rot = math.degrees(math.atan2(A[1, 0], A[0, 0]))
    flips = []
    if np.linalg.det(A) < 0: flips.append("mirrored")
    if abs(A[0, 0]) < abs(A[1, 0]): flips.append("X/Y swapped")
    tail = ("  ·  " + ", ".join(flips)) if flips else ""
    return f"{um_px:.3f} µm/px  ·  rotation {rot:+.1f}°{tail}"


def plan_grid(a, b, A: np.ndarray, frame_wh, overlap: float):
    """
    Serpentine list of stage positions (mm) whose views cover the rectangle between
    corners a and b (positions that put each corner in the centre of the view).
    The step per axis is the largest that keeps the image shift within (1-overlap)
    of the frame along whichever image axis that stage axis moves the picture.
    """
    fw, fh = frame_wh
    sx = (1.0 - overlap) / max(abs(A[0, 0]) / fw, abs(A[1, 0]) / fh, 1e-12)
    sy = (1.0 - overlap) / max(abs(A[0, 1]) / fw, abs(A[1, 1]) / fh, 1e-12)
    x0, x1 = sorted((a[0], b[0])); y0, y1 = sorted((a[1], b[1]))
    nx = max(1, int(math.ceil((x1 - x0) / sx - 1e-9)) + 1)
    ny = max(1, int(math.ceil((y1 - y0) / sy - 1e-9)) + 1)
    xs = np.linspace(x0, x1, nx) if nx > 1 else np.array([(x0 + x1) / 2])
    ys = np.linspace(y0, y1, ny) if ny > 1 else np.array([(y0 + y1) / 2])
    pts = []
    for j, y in enumerate(ys):
        for x in (xs if j % 2 == 0 else xs[::-1]):
            pts.append((float(x), float(y)))
    return pts, (nx, ny), (sx, sy)


def circle_from(points):
    """(centre x, centre y, radius) of the circle through three points, or None if they are (nearly) in line."""
    (x1, y1), (x2, y2), (x3, y3) = points
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)); far = max(math.dist(p, q) for p in points for q in points)
    if far == 0 or abs(d) < 0.05 * far * far: return None
    a, b, c = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    cx = (a * (y2 - y3) + b * (y3 - y1) + c * (y1 - y2)) / d; cy = (a * (x3 - x2) + b * (x1 - x3) + c * (x2 - x1)) / d
    return cx, cy, math.hypot(x1 - cx, y1 - cy)


def wafer_size(diameter_mm: float) -> str:
    """The usual name of a wafer this wide, e.g. 2-inch, or '' if it isn't a standard size."""
    for mm, name in ((25.4, "1-inch"), (50.8, "2-inch"), (76.2, "3-inch"), (100, "4-inch"), (125, "5-inch"), (150, "6-inch"), (200, "8-inch"), (300, "12-inch")):
        if abs(diameter_mm / mm - 1) < 0.03: return name
    return ""


def plan_round(cx, cy, r, A: np.ndarray, frame_wh, overlap: float):
    """Like plan_grid, for a round wafer: only the views that show some of the circle."""
    pts, _, step = plan_grid((cx - r, cy - r), (cx + r, cy + r), A, frame_wh, overlap)
    V = np.linalg.inv(A) @ np.array([[frame_wh[0] / 2, frame_wh[0] / 2], [frame_wh[1] / 2, -frame_wh[1] / 2]])
    hx, hy = np.abs(V).max(1)                                           # half the view, in mm
    keep = [(x, y) for x, y in pts if math.hypot(max(0.0, abs(x - cx) - hx), max(0.0, abs(y - cy) - hy)) < r]
    return keep, (len(keep), 1), step


def fit_affine(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    """Least-squares 2x3 affine dst ≈ M @ [src, 1]; None if the points are degenerate."""
    src = np.asarray(src, float); dst = np.asarray(dst, float)
    if len(src) < 3: return None
    X = np.column_stack([src, np.ones(len(src))])
    if np.linalg.matrix_rank(X) < 3: return None
    M, *_ = np.linalg.lstsq(X, dst, rcond=None)
    return M.T


# ══════════════════════════════════════════════════════════════════════════════
# DEMO: SYNTHETIC CHIP + MICROSCOPE SIMULATOR
# ══════════════════════════════════════════════════════════════════════════════

_SUBSTRATE_BGR = np.array([198, 92, 46], np.float32)       # strong blue SiO2/Si
# colour shift (B, G, R) per thickness class — roughly ΔE 6 / 12 / 22 / >45
_FLAKE_SHIFT = {
    "monolayer": np.array([-18, -13, 5], np.float32),
    "thin":      np.array([-36, -21, 14], np.float32),
    "thick":     np.array([-44, -7, 28], np.float32),
    "bulk":      np.array([-150, 125, 175], np.float32),
}


def make_demo_chip(width_px: int = 6000, height_px: int = 4500, seed: int = 7,
                   n_flakes: int = 70) -> np.ndarray:
    """Synthetic exfoliated chip at ~1 µm/px: substrate gradient, flakes, residue, dust."""
    rng = np.random.default_rng(seed)
    H, W = height_px, width_px
    world = np.empty((H, W, 3), np.float32); world[:] = _SUBSTRATE_BGR
    grad = cv2.resize(rng.normal(0, 1, (6, 8)).astype(np.float32), (W, H),
                      interpolation=cv2.INTER_CUBIC)
    world += (grad * 2.0)[:, :, None]                       # oxide thickness drift
    # tape residue: faint large smudges
    for _ in range(int(W * H / 4e6)):
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        ax = (int(rng.uniform(80, 400)), int(rng.uniform(40, 200)))
        m = np.zeros((H // 8 + 1, W // 8 + 1), np.uint8)
        cv2.ellipse(m, (int(cx / 8), int(cy / 8)), (ax[0] // 8, ax[1] // 8),
                    rng.uniform(0, 180), 0, 360, 255, -1)
        m = cv2.resize(cv2.GaussianBlur(m, (0, 0), 6), (W, H)).astype(np.float32) / 255.0
        world += (m * rng.uniform(-6, 6))[:, :, None]
    classes = (["monolayer"] * 14 + ["thin"] * 20 + ["thick"] * 18 + ["bulk"] * 8)
    placed = []
    for i in range(n_flakes):
        cls = classes[i % len(classes)]
        for _ in range(300):
            cx, cy = rng.uniform(250, W - 250), rng.uniform(250, H - 250)
            if all(math.hypot(cx - px, cy - py) > 260 for px, py in placed): break
        placed.append((cx, cy))
        n = int(rng.integers(4, 8)); r = rng.uniform(30, 110)
        stretch = rng.uniform(1.0, 2.6); rot = rng.uniform(0, math.pi)
        ang = np.sort(rng.uniform(0, 2 * math.pi, n))
        pts = np.stack([r * stretch * rng.uniform(0.6, 1.2, n) * np.cos(ang),
                        r * rng.uniform(0.6, 1.2, n) * np.sin(ang)], 1)
        R = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
        pts = (pts @ R.T + [cx, cy]).astype(np.int32)
        hull = cv2.convexHull(pts)
        x, y, w, h = cv2.boundingRect(hull)
        x0, y0 = max(0, x - 2), max(0, y - 2); x1, y1 = min(W, x + w + 2), min(H, y + h + 2)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [hull - [x0, y0]], 255)
        world[y0:y1, x0:x1][m > 0] += _FLAKE_SHIFT[cls]
        if cls in ("thick", "bulk") and rng.random() < 0.6:     # thinner terrace on one side
            t = hull.reshape(-1, 2).astype(np.float32)
            c = t.mean(0); d = np.array([math.cos(rot), math.sin(rot)]) * r * stretch * 0.9
            terrace = cv2.convexHull(((t - c) * 0.55 + c + d).astype(np.int32))
            x, y, w, h = cv2.boundingRect(terrace)
            x0, y0 = max(0, x - 2), max(0, y - 2); x1, y1 = min(W, x + w + 2), min(H, y + h + 2)
            m2 = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(m2, [terrace - [x0, y0]], 255)
            sub = "thin" if cls == "thick" else "thick"
            world[y0:y1, x0:x1][m2 > 0] = _SUBSTRATE_BGR + _FLAKE_SHIFT[sub]
    for _ in range(int(W * H / 6000)):                       # dust / debris specks
        x, y = int(rng.uniform(0, W)), int(rng.uniform(0, H))
        d = rng.uniform(-70, 60)
        cv2.circle(world, (x, y), int(rng.integers(1, 3)),
                   tuple(float(c + d) for c in _SUBSTRATE_BGR), -1)
    world = cv2.GaussianBlur(world, (0, 0), 0.7)             # optics
    return np.clip(world, 0, 255).astype(np.uint8)


OUTSIDE_BGR = (38, 38, 42)                                                # what the camera sees beside the chip


def make_demo_wafer(diameter_mm: float = 25.4, um: float = 5.0, seed: int = 7, n_flakes: int = 150) -> np.ndarray:
    """A whole round wafer with its flat edge at the bottom, at `um` µm per pixel, for a low-zoom objective."""
    n = int(round((diameter_mm + 1.5) * 1000 / um)); w = make_demo_chip(n, n, seed, n_flakes); r = diameter_mm * 500 / um
    m = np.zeros((n, n), np.uint8); cv2.circle(m, (n // 2, n // 2), int(r), 255, -1, cv2.LINE_AA)
    m[int(n / 2 + 0.95 * r):] = 0; a = cv2.GaussianBlur(m, (0, 0), 1.0).astype(np.float32)[..., None] / 255
    for y in range(0, n, 512): w[y:y + 512] = np.clip(w[y:y + 512] * a[y:y + 512] + np.float32(OUTSIDE_BGR) * (1 - a[y:y + 512]), 0, 255).astype(np.uint8)
    return w


class MicroscopeSimulator:
    """
    Camera view of a chip under a SimulatedStage: the stage position (mm) picks the
    view centre; the camera is slightly rotated and mirrored relative to the stage
    (as real set-ups often are), with vignetting, sensor noise and motion blur.
    """

    def __init__(self, world_bgr: np.ndarray, frame_wh=(960, 720), um_per_world_px: float = 1.0,
                 world_px_per_frame_px: Optional[float] = None, rot_deg: float = 0.7,
                 flip_y: bool = True, vignette: float = 0.10, noise: float = 2.0, seed: int = 0):
        self.world = world_bgr
        self.fw, self.fh = frame_wh
        Hw, Ww = world_bgr.shape[:2]
        if world_px_per_frame_px is None:                    # aim for a field of view ~1/5 of the chip
            world_px_per_frame_px = float(np.clip(Ww / (5.0 * self.fw), 0.25, 4.0))
        self.s = world_px_per_frame_px
        self.um_world = um_per_world_px
        self.rot = math.radians(rot_deg); self.flip_y = flip_y
        self.w_mm = Ww * um_per_world_px / 1000.0
        self.h_mm = Hw * um_per_world_px / 1000.0
        self.stage = SimulatedStage(self.w_mm, self.h_mm)
        yy, xx = np.mgrid[0:self.fh, 0:self.fw].astype(np.float32)
        r2 = ((xx - self.fw / 2) / (self.fw / 2)) ** 2 + ((yy - self.fh / 2) / (self.fh / 2)) ** 2
        self._vig = (1.0 - vignette * r2 / 2.0)[:, :, None].astype(np.float32)
        rng = np.random.default_rng(seed)
        self._noise = [rng.normal(0, noise, (self.fh, self.fw, 3)).astype(np.float32)
                       for _ in range(6)]
        self._k = 0
        self._place = np.eye(3)              # how the wafer lies on the stage (chip px -> holder px)

    def set_lens(self, times: float):
        """Swap the objective: times = 2 shows half as much at twice the size."""
        self._s0 = getattr(self, "_s0", self.s); self.s = self._s0 / times

    def put_back(self, turn_deg: float, dx_mm: float = 0.0, dy_mm: float = 0.0):
        """Take the wafer out and put it back turned and shifted, as happens in a real lab."""
        Hw, Ww = self.world.shape[:2]; c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
        k = 1000.0 / self.um_world; cx, cy = Ww / 2, Hw / 2
        self._place = np.array([[c, -s, cx - c * cx + s * cy + dx_mm * k],
                                [s,  c, cy - s * cx - c * cy + dy_mm * k], [0, 0, 1.0]])
        self.stage.margin = 0.75 * math.hypot(self.w_mm, self.h_mm)

    @property
    def um_per_px(self) -> float:
        return self.s * self.um_world

    def _render_at(self, x_mm, y_mm):
        cx = x_mm * 1000.0 / self.um_world
        cy = (self.h_mm - y_mm if self.flip_y else y_mm) * 1000.0 / self.um_world
        c, s_ = math.cos(self.rot), math.sin(self.rot)
        a, b = self.s * c, -self.s * s_
        d, e = self.s * s_, self.s * c
        M = np.float32([[a, b, cx - a * self.fw / 2 - b * self.fh / 2],
                        [d, e, cy - d * self.fw / 2 - e * self.fh / 2]])
        M = np.float32((np.linalg.inv(self._place) @ np.vstack([M, [0, 0, 1]]))[:2])
        return cv2.warpAffine(self.world, M, (self.fw, self.fh),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=OUTSIDE_BGR)

    def render(self) -> np.ndarray:
        x, y = self.stage.position(); vx, vy = self.stage.velocity()
        if vx or vy:                                         # ~30 ms exposure while moving
            img = np.mean([self._render_at(x + vx * t, y + vy * t).astype(np.float32)
                           for t in np.linspace(-0.015, 0.015, 7)], axis=0)
        else:
            img = self._render_at(x, y).astype(np.float32)
        self._k = (self._k + 1) % len(self._noise)
        out = img * self._vig + self._noise[self._k]
        return np.clip(out, 0, 255).astype(np.uint8)
