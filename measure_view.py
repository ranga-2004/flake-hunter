"""
A map you can zoom into and measure on, and the small window for entering the scale.

Scroll to zoom, drag to move, double-click to see everything. Tools: pick a flake, measure a
length, measure an area by clicking around it.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget


def say_length(px: float, um: Optional[float]) -> str:
    if um is None: return f"{px:.0f} px"
    v = px * um; return f"{v:.2f} µm" if v < 10 else f"{v:.1f} µm" if v < 1000 else f"{v / 1000:.2f} mm"


def say_area(px2: float, um: Optional[float]) -> str:
    if um is None: return f"{px2:,.0f} px²"
    v = px2 * um * um; return f"{v:.2f} µm²" if v < 10 else f"{v:.1f} µm²" if v < 1000 else f"{v:,.0f} µm²" if v < 1e5 else f"{v / 1e6:.3f} mm²"


class ZoomMap(QWidget):
    mouse_click = pyqtSignal(float, float)        # a picked point, 0 to 1 across and down the picture
    line_drawn = pyqtSignal(float)                # a finished length, in picture pixels

    def __init__(self, placeholder=""):
        super().__init__(); self.text = placeholder; self.img = None; self.small = None; self.k = 1.0
        self.z = 0.0; self.c = (0.0, 0.0)         # screen pixels per picture pixel (0 = fit), and the picture point in the middle
        self.tool = "pick"; self.pts = []; self.closed = False; self.um: Optional[float] = None; self._mouse = None; self._press = None; self._moved = False; self._cache = (None, None)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding); self.setMouseTracking(True); self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    # ── picture and view ──
    def set_image(self, img):
        if img is None: return
        if self.img is None or img.shape != self.img.shape: self.z = 0.0; self.clear_measure()
        self.img = img; self.k = max(1.0, max(img.shape[:2]) / 2400); self._cache = (None, None)
        self.small = img if self.k == 1 else cv2.resize(img, None, fx=1 / self.k, fy=1 / self.k, interpolation=cv2.INTER_AREA); self.update()

    def clear(self): self.img = None; self.update()
    def setText(self, t): self.text = t; self.update()
    def fit(self) -> float: h, w = self.img.shape[:2]; return min(self.width() / w, self.height() / h)

    def view(self):
        """(zoom, picture point at the widget's top-left corner)"""
        h, w = self.img.shape[:2]; f = self.fit()
        if self.z <= f: z, cx, cy = f, w / 2, h / 2
        else:
            z = self.z; hw, hh = self.width() / 2 / z, self.height() / 2 / z
            cx = w / 2 if 2 * hw >= w else min(max(self.c[0], hw), w - hw); cy = h / 2 if 2 * hh >= h else min(max(self.c[1], hh), h - hh)
        self.c = (cx, cy); return z, cx - self.width() / 2 / z, cy - self.height() / 2 / z

    def at(self, pos): z, x0, y0 = self.view(); return x0 + pos.x() / z, y0 + pos.y() / z
    def on_screen(self, p): z, x0, y0 = self.view(); return QPointF((p[0] - x0) * z, (p[1] - y0) * z)
    def go_to(self, x, y, size): self.z = max(self.fit(), min(self.width(), self.height()) / max(1.0, 3.0 * size)); self.c = (x, y); self.update()

    def set_tool(self, tool): self.tool = tool; self.clear_measure(); self.setCursor(Qt.CursorShape.ArrowCursor if tool == "pick" else Qt.CursorShape.CrossCursor)
    def clear_measure(self): self.pts = []; self.closed = False; self.update()

    # ── mouse and keys ──
    def wheelEvent(self, e):
        if self.img is None: return
        p = self.at(e.position()); z = min(24.0, max(self.fit(), self.view()[0] * 1.25 ** (e.angleDelta().y() / 120))); self.z = z
        self.c = (p[0] - (e.position().x() - self.width() / 2) / z, p[1] - (e.position().y() - self.height() / 2) / z); self.update(); e.accept()

    def mousePressEvent(self, e): self._press = (e.position(), self.view()[0] if self.img is not None else 1, self.c); self._moved = False

    def mouseMoveEvent(self, e):
        self._mouse = e.position()
        if self._press is not None and self.img is not None:
            d = e.position() - self._press[0]
            if self._moved or abs(d.x()) + abs(d.y()) > 6: self._moved = True; self.c = (self._press[2][0] - d.x() / self._press[1], self._press[2][1] - d.y() / self._press[1]); self.z = max(self.z, self._press[1])
        if self._moved or self.pts: self.update()

    def mouseReleaseEvent(self, e):
        moved, self._press, self._moved = self._moved, None, False
        if moved or self.img is None: return
        x, y = self.at(e.position()); h, w = self.img.shape[:2]
        if not (0 <= x < w and 0 <= y < h): return
        if self.tool == "pick": self.mouse_click.emit(x / w, y / h); return
        if self.closed or (self.tool == "length" and len(self.pts) == 2): self.clear_measure()
        if self.tool == "area" and len(self.pts) >= 3 and (e.button() == Qt.MouseButton.RightButton or (self.on_screen(self.pts[0]) - e.position()).manhattanLength() < 14): self.closed = True
        elif e.button() == Qt.MouseButton.LeftButton: self.pts.append((x, y))
        if self.tool == "length" and len(self.pts) == 2: self.line_drawn.emit(float(np.hypot(self.pts[0][0] - self.pts[1][0], self.pts[0][1] - self.pts[1][1])))
        self.update()

    def mouseDoubleClickEvent(self, e):
        if self.tool == "area" and len(self.pts) >= 3: self.closed = True
        elif self.tool == "pick": self.z = 0.0
        self._press = None; self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape and self.pts: self.clear_measure()
        else: super().keyPressEvent(e)

    # ── what was measured ──
    def area(self) -> float: return float(cv2.contourArea(np.float32(self.pts))) if len(self.pts) >= 3 else 0.0
    def around(self) -> float: q = np.float32(self.pts + self.pts[:1]); return float(np.hypot(*np.diff(q, axis=0).T).sum())

    def result(self) -> str:
        if self.tool == "length" and len(self.pts) == 2:
            a, b = self.pts; deg = float(np.degrees(np.arctan2(a[1] - b[1], b[0] - a[0])) % 180); return f"{say_length(np.hypot(a[0] - b[0], a[1] - b[1]), self.um)}  ·  {deg:.1f}°"
        if self.tool == "area" and len(self.pts) >= 3: return f"{say_area(self.area(), self.um)}  ·  {say_length(self.around(), self.um)} around"
        return ""

    # ── drawing ──
    def paintEvent(self, _):
        q = QPainter(self); q.fillRect(self.rect(), QColor("#04040a")); q.setPen(QColor("#26264a")); q.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if self.img is None: q.setPen(QColor("#505078")); q.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.text); return
        z, x0, y0 = self.view(); r = self.devicePixelRatioF(); key = (z, x0, y0, self.width(), self.height(), r)
        if self._cache[0] != key:                                   # cut out what is visible, at the screen's own resolution
            H, W = self.img.shape[:2]; src, k = (self.small, self.k) if z * r < 1 / self.k * 1.01 else (self.img, 1.0)
            a, b = max(0, int(x0)), max(0, int(y0)); c, d = min(W, int(np.ceil(x0 + self.width() / z)) + 1), min(H, int(np.ceil(y0 + self.height() / z)) + 1)
            s = src[int(b / k):int(np.ceil(d / k)), int(a / k):int(np.ceil(c / k))]; w, h = max(1, int(round((c - a) * z * r))), max(1, int(round((d - b) * z * r)))
            s = cv2.cvtColor(cv2.resize(s, (w, h), interpolation=cv2.INTER_AREA if w < s.shape[1] else cv2.INTER_NEAREST if z * r > 6 else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            self._cache = (key, (QImage(s.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy(), QRectF((a - x0) * z, (b - y0) * z, (c - a) * z, (d - b) * z)))
        im, box = self._cache[1]; q.drawImage(box, im); q.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.pts:
            p = [self.on_screen(t) for t in self.pts]; live = p + ([self._mouse] if self._mouse is not None and not self.closed and not (self.tool == "length" and len(p) == 2) else [])
            for pen in (QPen(QColor(0, 0, 0, 190), 5), QPen(QColor("#ffe24a"), 2)):
                q.setPen(pen); q.setBrush(QColor(255, 226, 74, 45) if self.closed else Qt.BrushStyle.NoBrush)
                q.drawPolygon(QPolygonF(p)) if self.closed else q.drawPolyline(QPolygonF(live))
            q.setBrush(QColor("#ffe24a")); q.setPen(QPen(QColor("#101010"), 1)); [q.drawEllipse(t, 4, 4) for t in p]
            if self.result(): self._tag(q, p[-1] + QPointF(14, -14), self.result())
        if self.um:                                                 # scale bar: a round length about a fifth of the width
            want = self.width() / 5 / z * self.um; e = 10 ** np.floor(np.log10(want)); v = max(m * e for m in (1, 2, 5, 10) if m * e <= want * 1.01); n = v / self.um * z; y = self.height() - 16
            q.fillRect(QRectF(12, y - 20, n + 12, 30), QColor(0, 0, 0, 130)); q.fillRect(QRectF(18, y, n, 4), QColor("white")); q.setPen(QColor("white")); q.drawText(QRectF(18, y - 19, max(n, 70), 18), Qt.AlignmentFlag.AlignLeft, f"{v:g} µm" if v < 1000 else f"{v / 1000:g} mm")

    def _tag(self, q, at, text):
        w = q.fontMetrics().horizontalAdvance(text) + 14; x = min(max(4, at.x()), self.width() - w - 4); y = min(max(26, at.y()), self.height() - 6)
        q.fillRect(QRectF(x, y - 20, w, 25), QColor("#ffe24a")); q.setPen(QColor("#101010")); q.drawText(QRectF(x + 7, y - 20, w, 25), Qt.AlignmentFlag.AlignVCenter, text)


class ScaleDialog(QDialog):
    """How many µm one pixel covers with this lens: typed in, or from something of known length."""

    def __init__(self, parent, lens: str, width_px: int, um: Optional[float], line_px: Optional[float] = None):
        super().__init__(parent); self.setWindowTitle(f"Scale for {lens or 'this lens'}"); self.width_px = width_px; self.line_px = line_px; v = QVBoxLayout(self); f = QFormLayout()
        box = lambda top, dec: (b := QDoubleSpinBox(), b.setDecimals(dec), b.setRange(0, top), b.setMinimumWidth(140))[0]
        self.um, self.field, self.line = box(100, 5), box(200000, 1), box(200000, 2)
        if line_px: f.addRow(f"The line you drew ({line_px:.0f} px) is, in µm:", self.line)
        f.addRow("One pixel is, in µm:", self.um); f.addRow(f"The whole picture ({width_px} px) is wide, in µm:", self.field); v.addLayout(f)
        self.others = QCheckBox("Work out the other lenses from this one, until they are measured"); self.others.setChecked(True); v.addWidget(self.others)
        t = QLabel("Fill in any one of these. The surest way: photograph a ruler slide, or use the scale bar\nyour camera software draws, and measure it with the Length tool."); t.setWordWrap(True); v.addWidget(t)
        b = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel); b.accepted.connect(self.accept); b.rejected.connect(self.reject); v.addWidget(b)
        self._busy = False; self.um.valueChanged.connect(lambda x: self._set(x, self.um)); self.field.valueChanged.connect(lambda x: self._set(x / width_px, self.field)); self.line.valueChanged.connect(lambda x: self._set(x / line_px, self.line) if line_px else None)
        if um: self._set(um, None)

    def _set(self, um, who):
        if self._busy: return
        self._busy = True
        for b, k in ((self.um, 1.0), (self.field, self.width_px), (self.line, self.line_px or 0)):
            if b is not who and k: b.setValue(um * k)
        self._busy = False

    @property
    def value(self) -> float:
        for b, k in ((self.line, self.line_px), (self.field, self.width_px)):      # the longer the length, the less rounding
            if k and b.value() > 0: return b.value() / k
        return self.um.value()
