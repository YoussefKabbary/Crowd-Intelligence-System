"""The on-screen key reference (K).
"""

from typing import Dict

import cv2
import numpy as np

from crowd_master.config import Config
from crowd_master.gates import GateManager
from crowd_master.ui.hud import HudRenderer, _HUD, _blend


_CONTROLS_CACHE: Dict[tuple, np.ndarray] = {}


def draw_controls_overlay(frame: np.ndarray, cfg: Config, player, gate_mgr: GateManager,
                          show_boxes: bool, show_heads: bool, show_zones: bool,
                          show_heatmap: bool, show_stats: bool, enhance_mode: bool,
                          det_worker) -> None:
    """Key reference, bottom-right, in the same typeface as the stats panel.

    Was drawn with cv2.putText in a fixed 520x315 box pinned top-left — on a
    640x360 clip that is 81% of the width, on top of the dashboard, in a stroke
    font the window then stretched. It now shares HudRenderer's TrueType setup so
    both overlays look like one piece of UI.
    """
    from PIL import Image, ImageDraw

    h, w = frame.shape[:2]
    S = max(0.75, min(1.6, w / 1280.0))
    px = lambda v: max(1, int(round(v * S)))

    # Nothing here changes unless a toggle flips or the window is resized, so
    # the rendered panel is cached; redrawing it every frame cost ~3 ms.
    ck = (round(S, 2), show_boxes, show_heads, show_zones, show_heatmap,
          show_stats, enhance_mode)
    cached = _CONTROLS_CACHE.get(ck)
    if cached is not None:
        _blend(frame, cached, w - cached.shape[1] - px(12),
               h - cached.shape[0] - px(12), 0.84)
        return

    f_title = _HUD._font("b", px(12))
    f_key   = _HUD._font("b", px(12))
    f_desc  = _HUD._font("r", px(12))
    f_dot   = _HUD._font("r", px(11))

    left = [("Q", "quit"), ("P", "pause"), ("S", "snapshot"), ("+/-", "speed"),
            ("[ ]", "zoom"), ("WAD", "pan"), ("R", "reset view")]
    right = [("B", "boxes"), ("H", "heads"), ("N", "stats"), ("Z", "zones"),
             ("M", "heatmap"), ("G", "gate draw"), ("O", "detection")]
    flags = [("Box", show_boxes), ("Head", show_heads), ("Stat", show_stats),
             ("Zone", show_zones), ("Heat", show_heatmap), ("Enh", enhance_mode)]

    pad    = px(13)
    row_h  = px(17)
    key_w  = px(34)
    col_w  = px(118)
    PW = pad * 2 + col_w * 2
    PH = pad + px(15) + row_h * len(left) + px(10) + px(14) + pad

    panel = Image.new("RGB", (PW, PH), HudRenderer.C_BG)
    d = ImageDraw.Draw(panel)

    d.text((pad, pad), "CONTROLS", font=f_title, fill=HudRenderer.C_ACCENT)
    d.text((PW - pad, pad), "K to hide", font=f_dot,
           fill=HudRenderer.C_LABEL, anchor="ra")
    y = pad + px(17)

    for i in range(max(len(left), len(right))):
        for col, items in ((0, left), (1, right)):
            if i >= len(items):
                continue
            key, desc = items[i]
            x = pad + col * col_w
            d.text((x, y), key, font=f_key, fill=HudRenderer.C_VALUE)
            d.text((x + key_w, y), desc, font=f_desc, fill=HudRenderer.C_LABEL)
        y += row_h

    y += px(6)
    d.line([pad, y, PW - pad, y], fill=HudRenderer.C_RULE, width=1)
    y += px(6)

    # Which view toggles are currently on.
    step = (PW - pad * 2) // len(flags)
    for i, (name, on) in enumerate(flags):
        x = pad + i * step
        col = HudRenderer.C_OK if on else HudRenderer.C_RULE
        r = max(2, px(3))
        cy = y + px(5)
        d.ellipse([x, cy - r, x + r * 2, cy + r], fill=col)
        d.text((x + r * 2 + px(5), y), name, font=f_dot,
               fill=HudRenderer.C_VALUE if on else HudRenderer.C_LABEL)

    arr = cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)
    _CONTROLS_CACHE.clear()          # only ever holds the current variant
    _CONTROLS_CACHE[ck] = arr
    _blend(frame, arr, w - PW - px(12), h - PH - px(12), 0.84)
