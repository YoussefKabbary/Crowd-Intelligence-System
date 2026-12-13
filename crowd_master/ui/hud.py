"""The heads-up display: side panel, chips and the dashboard.
"""

import os
import time
from typing import Dict, Tuple, Any

import cv2
import numpy as np

from crowd_master.detection.results import DetectionResult
from crowd_master.gates import GateManager
from crowd_master.runtime import logger
from crowd_master.ui.view import PanZoomView


# ══════════════════════════════════════════════════════════════
#  STATS DASHBOARD
# ══════════════════════════════════════════════════════════════
class HudRenderer:
    """Draws the stats panel with a real TrueType font.

    The panel used to be painted with cv2.putText and OpenCV's Hershey stroke
    fonts, at the *video's* resolution — 240x360 px on a 640x360 clip, a third of
    the frame — and the window then scaled that up to its own size, so every
    glyph was stretched about 3x. Coarse strokes plus a 3x upscale is why the
    readout looked so rough.

    Two changes fix it: text is rendered by PIL with a real font, and the display
    loop upscales small frames before the HUD goes on, so the panel is drawn near
    the resolution it will actually be viewed at.

    Rendering the panel costs ~8.5 ms, so it is cached and re-rendered only when
    the values change (and at most at REFRESH_HZ). Compositing the cached panel
    is ~0.17 ms, which is what runs on most frames.
    """

    REFRESH_HZ = 8.0

    # Restrained palette. The old panel used eight competing hues for what is
    # mostly neutral data; colour now carries meaning — accent for the headline
    # count, amber/red only for conditions that want attention.
    C_BG     = (16, 18, 23)
    C_LABEL  = (150, 158, 170)
    C_VALUE  = (232, 236, 242)
    C_ACCENT = (110, 214, 232)
    C_OK     = (120, 205, 120)
    C_WARN   = (240, 176, 74)
    C_ALERT  = (238, 106, 100)
    C_RULE   = (46, 52, 62)

    _FONT_DIRS = (r"C:\Windows\Fonts",
                  "/usr/share/fonts/truetype/dejavu",
                  "/Library/Fonts")
    _FONT_NAMES = {"r": ("segoeui.ttf", "DejaVuSans.ttf", "arial.ttf", "Arial.ttf"),
                   "b": ("segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf",
                         "Arial Bold.ttf")}

    def __init__(self):
        self._panel = None
        self._key = None
        self._last = 0.0
        self._fonts: Dict[Tuple[str, int], Any] = {}
        self.truetype_ok = True

    def _font(self, weight: str, size: int):
        key = (weight, size)
        if key in self._fonts:
            return self._fonts[key]
        from PIL import ImageFont
        font = None
        for name in self._FONT_NAMES[weight]:
            for base in self._FONT_DIRS:
                try:
                    font = ImageFont.truetype(os.path.join(base, name), size)
                    break
                except Exception:
                    continue
            if font is not None:
                break
        if font is None:                    # no TrueType anywhere — degrade
            font = ImageFont.load_default()
            self.truetype_ok = False
        self._fonts[key] = font
        return font

    def render(self, snap, gate_mgr, retrain_status: str,
               enhance_mode: bool, scale: float):
        """Return the panel as a BGR array, re-rendering only when needed."""
        acc = getattr(snap, "accurate_count", snap.final_count)
        drift = snap.drift_score if snap.drift_score == snap.drift_score else 0.0
        key = (snap.status, snap.body_count, snap.head_count,
               len(snap.orphan_heads or []), snap.density_est, snap.final_count,
               acc, gate_mgr.total_entry, gate_mgr.total_exit, snap.crowd_thr,
               tuple(sorted((snap.forecasts or {}).items())), round(drift, 2),
               round(snap.anomaly_score, 2), int(snap.inference_ms),
               round(snap.adaptive_conf, 2), retrain_status, enhance_mode,
               tuple((snap.anomalies or [])[:2]), round(scale, 2))
        now = time.monotonic()
        if (self._panel is not None and key == self._key
                and now - self._last < 1.0 / self.REFRESH_HZ):
            return self._panel
        self._key = key
        self._last = now
        try:
            self._panel = self._draw(snap, gate_mgr, retrain_status,
                                     enhance_mode, scale, acc, drift)
        except Exception as e:
            logger.warning(f"HUD render failed: {e}")
            self._panel = None
        return self._panel

    def _draw(self, snap, gate_mgr, retrain_status, enhance_mode,
              scale, acc, drift):
        from PIL import Image, ImageDraw
        S = scale
        px = lambda v: max(1, int(round(v * S)))
        W       = px(230)
        pad     = px(14)
        row_h   = px(19)
        f_label = self._font("r", px(13))
        f_value = self._font("b", px(13))
        f_head  = self._font("b", px(17))
        f_big   = self._font("b", px(23))
        f_small = self._font("r", px(11))

        gates = bool(gate_mgr.gates)
        entry = gate_mgr.total_entry if gates else snap.entry_count
        exit_ = gate_mgr.total_exit if gates else snap.exit_count
        fc = snap.forecasts or {}
        sections = [
            ("DETECTED", [
                ("Bodies",  str(snap.body_count),              self.C_VALUE),
                ("Heads",   str(snap.head_count),              self.C_VALUE),
                ("Extra",   str(len(snap.orphan_heads or [])), self.C_LABEL),
                ("Density", str(snap.density_est),             self.C_LABEL),
            ]),
            ("FLOW", [
                ("In",  str(entry),                self.C_OK),
                ("Out", str(exit_),                self.C_WARN),
                ("Net", f"{entry - exit_:+d}",     self.C_VALUE),
            ]),
            ("FORECAST", [
                ("5 sec",  str(fc.get(5, 0)),   self.C_VALUE),
                ("30 sec", str(fc.get(30, 0)),  self.C_VALUE),
                ("1 min",  str(fc.get(60, 0)),  self.C_VALUE),
                ("5 min",  str(fc.get(300, 0)), self.C_VALUE),
            ]),
            ("SYSTEM", [
                ("Threshold",  str(snap.crowd_thr),        self.C_LABEL),
                ("Drift",      f"{drift:.2f}",             self.C_LABEL),
                ("Anomaly",    f"{snap.anomaly_score:.2f}",
                 self.C_ALERT if snap.anomaly_score > 0.5 else self.C_LABEL),
                ("Inference",  f"{snap.inference_ms:.0f} ms", self.C_LABEL),
                ("Confidence", f"{snap.adaptive_conf:.2f}",   self.C_LABEL),
                ("Enhance",    "on" if enhance_mode else "off", self.C_LABEL),
            ]),
        ]
        alerts = (snap.anomalies or [])[:2]

        H = pad + px(26) + px(48)
        for _t, rows in sections:
            H += px(16) + row_h * len(rows) + px(8)
        H += px(10)
        if alerts:
            H += px(6) + px(16) * len(alerts)
        H += pad

        img = Image.new("RGB", (W, H), self.C_BG)
        d = ImageDraw.Draw(img)
        y = pad

        ok = snap.status == "Normal"
        status_col = self.C_OK if ok else self.C_ALERT
        d.rectangle([0, 0, px(3), H], fill=status_col)     # status spine
        d.text((pad, y), "NORMAL" if ok else "CROWDED", font=f_head, fill=status_col)
        y += px(28)

        # The two numbers people actually read, given room to breathe.
        total = str(snap.final_count)
        d.text((pad, y), total, font=f_big, fill=self.C_VALUE)
        tw = d.textlength(total, font=f_big)
        d.text((pad + tw + px(7), y + px(10)), "people", font=f_small, fill=self.C_LABEL)
        d.text((W - pad, y + px(2)), str(acc), font=f_head, fill=self.C_ACCENT, anchor="ra")
        d.text((W - pad, y + px(21)), "accurate", font=f_small, fill=self.C_LABEL, anchor="ra")
        y += px(48)

        for title, rows in sections:
            d.line([pad, y, W - pad, y], fill=self.C_RULE, width=1)
            d.text((pad, y + px(3)), title, font=f_small, fill=self.C_LABEL)
            y += px(16)
            for label, value, col in rows:
                d.text((pad, y), label, font=f_label, fill=self.C_LABEL)
                d.text((W - pad, y), value, font=f_value, fill=col, anchor="ra")
                y += row_h
            y += px(8)

        bw = W - pad * 2
        d.rectangle([pad, y, pad + bw, y + px(3)], fill=self.C_RULE)
        fill = int(min(max(drift, 0.0), 1.0) * bw)
        if fill > 0:
            dc = (self.C_ALERT if drift > 0.4 else
                  self.C_WARN if drift > 0.2 else self.C_OK)
            d.rectangle([pad, y, pad + fill, y + px(3)], fill=dc)
        y += px(10)

        for a in alerts:
            d.text((pad, y), f"! {a}", font=f_label, fill=self.C_ALERT)
            y += px(16)

        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


_HUD = HudRenderer()


def _blend(frame: np.ndarray, patch: np.ndarray, x0: int, y0: int,
           alpha: float = 0.88) -> None:
    """Alpha-blend a BGR patch onto the frame, clipped to its bounds."""
    h, w = frame.shape[:2]
    ph, pw = patch.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x0 + pw), min(h, y0 + ph)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    cv2.addWeighted(patch[:y1 - y0, :x1 - x0], alpha, roi, 1.0 - alpha, 0, dst=roi)


def _chip(frame: np.ndarray, text: str, colour, x_right: int, y_top: int,
          scale: float) -> None:
    """Small pill of text, right-aligned at x_right."""
    from PIL import Image, ImageDraw
    px = lambda v: max(1, int(round(v * scale)))
    f = _HUD._font("b", px(13))
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    cw = int(probe.textlength(text, font=f)) + px(18)
    ch = px(26)
    chip = Image.new("RGB", (cw, ch), HudRenderer.C_BG)
    ImageDraw.Draw(chip).text((cw // 2, ch // 2), text, font=f,
                              fill=colour, anchor="mm")
    _blend(frame, cv2.cvtColor(np.asarray(chip), cv2.COLOR_RGB2BGR),
           x_right - cw, y_top, 0.82)


def draw_dashboard(frame: np.ndarray,
                   snap: DetectionResult,
                   gate_mgr: GateManager,
                   show_stats: bool,
                   retrain_status: str,
                   pz: PanZoomView,
                   speed: float,
                   paused: bool,
                   use_tta: bool,
                   use_sliced: bool,
                   enhance_mode: bool = False):
    h, w = frame.shape[:2]
    S = max(0.75, min(1.6, w / 1280.0))
    px = lambda v: max(1, int(round(v * S)))

    hud = f"{speed:.1f}x    zoom {pz.zoom:.1f}x"
    if use_tta:
        hud += "    TTA"
    if use_sliced:
        hud += "    SLICE"
    if paused:
        hud = "PAUSED    " + hud
    _chip(frame, hud,
          HudRenderer.C_ALERT if paused else HudRenderer.C_LABEL,
          w - px(10), px(10), S)

    if snap.detection_error:
        # A zero count with this on screen means nothing is looking, not that
        # nobody is there.
        _chip(frame, snap.detection_error, HudRenderer.C_ALERT,
              w // 2 + px(200), px(44), S)

    if not show_stats:
        ok = snap.status == "Normal"
        _chip(frame, f"{snap.final_count} people    {snap.status}",
              HudRenderer.C_OK if ok else HudRenderer.C_ALERT,
              px(10) + px(230), px(10), S)
        return frame

    panel = _HUD.render(snap, gate_mgr, retrain_status, enhance_mode, S)
    if panel is not None:
        _blend(frame, panel, px(10), px(10), 0.88)
    return frame
