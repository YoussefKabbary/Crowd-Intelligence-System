"""Counting lines (gates): crossing detection per track, and the manager that
draws, saves and totals them.
"""

import json
import math
import os
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np

from crowd_master.config import Config
from crowd_master.runtime import logger


class Gate:
    # ★ FIX: was 1, which meant a single frame of box jitter across the line
    # registered as a crossing. A person genuinely walking through a gate is
    # inside the band for several frames; noise is not.
    MIN_CROSS_FRAMES = 3
    RESET_DIST_MULT  = 1.8   # ★ FIX: was 2.5 → re-trigger sooner
    MAX_TRACKED_IDS  = 4000  # bound on the per-track bookkeeping dicts
    # Largest believable movement of one person between two analysed frames.
    # Anything beyond this is a tracker ID reassignment, not motion.
    MAX_JUMP_PX      = 220

    def __init__(self, gate_id: int, x1: int, y1: int,
                 x2: int, y2: int, color: Tuple,
                 direction_mode: str = "auto",
                 in_side: str = "positive"):
        self.gate_id       = gate_id
        self.x1, self.y1   = x1, y1
        self.x2, self.y2   = x2, y2
        self.color          = color
        self.direction_mode = direction_mode
        self.in_side        = in_side
        self.entry          = 0
        self.exit           = 0

        self._side_mem:   Dict[int, int] = {}
        self._zone_frames: Dict[int, int] = {}
        self._crossed:    set = set()
        self._last_pt:    Dict[int, Tuple[int, int]] = {}

        self._dx  = x2 - x1
        self._dy  = y2 - y1
        self._len = math.hypot(self._dx, self._dy) + 1e-9

    def to_dict(self) -> dict:
        return {
            "id":             self.gate_id,
            "x1": self.x1,   "y1": self.y1,
            "x2": self.x2,   "y2": self.y2,
            "direction_mode": self.direction_mode,
            "in_side":        self.in_side,
        }

    @staticmethod
    def from_dict(d: dict, color: Tuple) -> "Gate":
        g = Gate(d["id"], d["x1"], d["y1"], d["x2"], d["y2"], color,
                 direction_mode=d.get("direction_mode", "auto"),
                 in_side=d.get("in_side", "positive"))
        return g

    def reverse_direction(self):
        self.in_side = "negative" if self.in_side == "positive" else "positive"
        logger.info(f"Gate {self.gate_id}: direction reversed → in_side={self.in_side}")

    def _raw_side(self, px: int, py: int) -> int:
        cross = (px - self.x1) * self._dy - (py - self.y1) * self._dx
        return 1 if cross >= 0 else -1

    def _entry_side(self) -> int:
        if self.in_side == "negative":
            return -1
        return 1

    def _dist(self, px: int, py: int) -> float:
        return abs((px - self.x1) * self._dy -
                   (py - self.y1) * self._dx) / self._len

    def _along(self, px: int, py: int) -> float:
        """Where the point projects onto the gate: 0 at (x1,y1), 1 at (x2,y2)."""
        return ((px - self.x1) * self._dx +
                (py - self.y1) * self._dy) / (self._len * self._len)

    def update_multi(self,
                     tid: int,
                     body_cx: Optional[int], body_cy: Optional[int],
                     head_cx: Optional[int], head_cy: Optional[int],
                     fused_cx: Optional[int], fused_cy: Optional[int],
                     cross_dist: int = 55) -> Optional[str]:
        # First available point, in order of trust: smoothed track centre,
        # raw box centre, nearest head.
        cx, cy = None, None
        for (ax, ay) in ((fused_cx, fused_cy), (body_cx, body_cy), (head_cx, head_cy)):
            if ax is not None and ay is not None:
                cx, cy = ax, ay
                break

        if cx is None:
            return None

        # ── Reject teleporting tracks ─────────────────────────
        # A tracker ID can be reassigned to a different person (one leaves the
        # frame as another enters). The new occupant may be on the opposite side
        # of the line, which the side-change test below reads as a crossing —
        # observed as a phantom "exit" while three people all walked in the same
        # direction. A real person cannot jump this far between frames, so treat
        # a large jump as a new track and re-seed rather than count it.
        prev_pt = self._last_pt.get(tid)
        self._last_pt[tid] = (cx, cy)
        if prev_pt is not None:
            if math.hypot(cx - prev_pt[0], cy - prev_pt[1]) > self.MAX_JUMP_PX:
                self._side_mem[tid]    = self._raw_side(cx, cy)
                self._zone_frames[tid] = 0
                self._crossed.discard(tid)
                return None

        dist    = self._dist(cx, cy)
        reset_d = cross_dist * self.RESET_DIST_MULT
        # ★ FIX: only the drawn segment counts. Distance and side were measured
        # against the infinite line through the two end points, so anyone
        # crossing that line anywhere in the frame was counted, and two gates
        # drawn on the same row (left and right halves) counted the same people.
        t   = self._along(cx, cy)
        tol = cross_dist / self._len
        off_segment = t < -tol or t > 1.0 + tol

        if dist > cross_dist or off_segment:
            self._side_mem[tid]    = self._raw_side(cx, cy)
            self._zone_frames[tid] = 0
            if dist > reset_d or off_segment:
                self._crossed.discard(tid)
            return None

        current = self._raw_side(cx, cy)
        prev    = self._side_mem.get(tid)

        self._zone_frames[tid] = self._zone_frames.get(tid, 0) + 1

        if prev is None:
            self._side_mem[tid] = current
            return None

        if self._zone_frames.get(tid, 0) < self.MIN_CROSS_FRAMES:
            return None

        if current != prev and tid not in self._crossed:
            self._side_mem[tid] = current
            self._crossed.add(tid)
            is_entry = (current == self._entry_side())
            if is_entry:
                self.entry += 1
                return "entry"
            else:
                self.exit += 1
                return "exit"

        self._side_mem[tid] = current
        return None

    def update(self, tid: int, cx: int, cy: int,
               cross_dist: int = 55) -> Optional[str]:
        return self.update_multi(tid, cx, cy, None, None, None, None,
                                 cross_dist)

    def prune(self, live_ids: set):
        """Drop bookkeeping for track IDs that no longer exist.

        ★ FIX: _side_mem / _zone_frames / _crossed were keyed by tracker ID and
        never cleaned. Tracker IDs increase forever, so a camera left running
        leaked memory for the life of the process.
        """
        if len(self._side_mem) <= self.MAX_TRACKED_IDS:
            return
        for d in (self._side_mem, self._zone_frames, self._last_pt):
            for k in [k for k in d if k not in live_ids]:
                d.pop(k, None)
        self._crossed &= live_ids

    @property
    def total(self) -> int:
        return self.entry + self.exit

    def draw(self, frame: np.ndarray, scale: float = 1.0,
             selected: bool = False):
        x1 = int(self.x1 * scale); y1 = int(self.y1 * scale)
        x2 = int(self.x2 * scale); y2 = int(self.y2 * scale)

        thickness = 5 if selected else 3
        cv2.line(frame, (x1,y1), (x2,y2), self.color, thickness, cv2.LINE_AA)
        if selected:
            cv2.line(frame, (x1,y1), (x2,y2), (255,255,255), 1, cv2.LINE_AA)

        mx = (x1+x2)//2; my = (y1+y2)//2
        nx = -self._dy / self._len
        ny =  self._dx / self._len
        sign = 1 if self._entry_side() == 1 else -1
        ax = int(mx + sign*nx*32*scale)
        ay = int(my + sign*ny*32*scale)
        cv2.arrowedLine(frame, (mx,my), (ax,ay), (0,255,0), 2, tipLength=0.35)

        mode_tag = " [REV]" if self.in_side == "negative" else ""
        label = f"G{self.gate_id} In:{self.entry} Out:{self.exit}{mode_tag}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        lx = mx - tw//2; ly = my - 14
        cv2.rectangle(frame, (lx-3, ly-th-3), (lx+tw+3, ly+3), (0,0,0), -1)
        cv2.putText(frame, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, self.color, 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════
#  GATE MANAGER
# ══════════════════════════════════════════════════════════════
class GateManager:
    def __init__(self, cfg: Config):
        self.cfg          = cfg
        self.gates: List[Gate] = []
        self._draw_mode   = False
        self._drawing     = False
        self._start_pt    = None
        self._preview     = None
        self._win_name    = ""
        self._scale       = 1.0
        self.selected_idx = -1
        self._load()

    def _color(self, idx: int) -> Tuple:
        return self.cfg.GATE_COLORS[idx % len(self.cfg.GATE_COLORS)]

    def _load(self):
        p = self.cfg.GATES_FILE
        if not os.path.exists(p):
            return
        try:
            with open(p) as f:
                data = json.load(f)
            self.gates = [Gate.from_dict(d, self._color(i))
                          for i, d in enumerate(data)]
            logger.info(f"Loaded {len(self.gates)} gate(s) from {p}")
        except Exception as e:
            logger.warning(f"Gate load failed: {e}")

    def save(self):
        p = self.cfg.GATES_FILE
        try:
            with open(p, "w") as f:
                json.dump([g.to_dict() for g in self.gates], f, indent=2)
            logger.info(f"Saved {len(self.gates)} gate(s) to {p}")
        except Exception as e:
            logger.warning(f"Gate save failed: {e}")

    def toggle_draw_mode(self, win_name: str, display_scale: float):
        self._draw_mode = not self._draw_mode
        self._win_name  = win_name
        self._scale     = display_scale
        if self._draw_mode:
            logger.info("Gate draw mode ON — click+drag to draw a gate line.")
            cv2.setMouseCallback(win_name, self._mouse_cb)
        else:
            logger.info("Gate draw mode OFF — gates saved.")
            cv2.setMouseCallback(win_name, lambda *a: None)
            self.save()

    def clear_all(self):
        self.gates         = []
        self.selected_idx  = -1
        self.save()
        logger.info("All gates cleared.")

    def select_next(self):
        if not self.gates:
            return
        self.selected_idx = (self.selected_idx + 1) % len(self.gates)
        logger.info(f"Gate selected: G{self.gates[self.selected_idx].gate_id}")

    def reverse_selected(self):
        if 0 <= self.selected_idx < len(self.gates):
            self.gates[self.selected_idx].reverse_direction()
            self.save()

    def delete_selected(self):
        if 0 <= self.selected_idx < len(self.gates):
            gid = self.gates[self.selected_idx].gate_id
            del self.gates[self.selected_idx]
            self.selected_idx = min(self.selected_idx, len(self.gates)-1)
            self.save()
            logger.info(f"Gate G{gid} deleted.")

    def _mouse_cb(self, event, x, y, flags, param):
        ox = int(x / self._scale)
        oy = int(y / self._scale)

        if event == cv2.EVENT_LBUTTONDOWN:
            self._drawing  = True
            self._start_pt = (ox, oy)
            self._preview  = (ox, oy)

        elif event == cv2.EVENT_MOUSEMOVE and self._drawing:
            self._preview = (ox, oy)

        elif event == cv2.EVENT_LBUTTONUP and self._drawing:
            self._drawing = False
            if self._start_pt and self._preview:
                x1, y1 = self._start_pt
                x2, y2 = self._preview
                if math.hypot(x2-x1, y2-y1) > 20:
                    gid = len(self.gates)
                    self.gates.append(
                        Gate(gid, x1, y1, x2, y2, self._color(gid)))
                    self.selected_idx = gid
                    logger.info(f"Gate {gid} created: ({x1},{y1})→({x2},{y2})")
            self._start_pt = self._preview = None

    def draw_preview(self, display_frame: np.ndarray, scale: float = 1.0):
        for i, g in enumerate(self.gates):
            g.draw(display_frame, scale, selected=(i == self.selected_idx))

        if self._draw_mode:
            h, w = display_frame.shape[:2]
            cv2.rectangle(display_frame, (0, 0), (w, 30), (0, 0, 170), -1)
            cv2.putText(display_frame,
                        "GATE DRAW MODE  —  Click+drag to place gate. Press G to finish.",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (255,255,255), 1, cv2.LINE_AA)

            if self._drawing and self._start_pt and self._preview:
                sx = int(self._start_pt[0] * scale)
                sy = int(self._start_pt[1] * scale)
                ex = int(self._preview[0]  * scale)
                ey = int(self._preview[1]  * scale)
                cv2.line(display_frame, (sx,sy), (ex,ey),
                         self._color(len(self.gates)), 2, cv2.LINE_AA)

    def update_tracking(self,
                        body_boxes_orig: np.ndarray,
                        body_ids: Optional[np.ndarray],
                        head_centers: Optional[List[Tuple[int,int]]] = None,
                        fused_centers: Optional[Dict[int, Tuple[int,int]]] = None):
        if body_ids is None or len(body_boxes_orig) == 0:
            return

        cross_d = self.cfg.GATE_CROSS_DIST
        live_ids = {int(t) for t in np.asarray(body_ids).tolist()}
        for gate in self.gates:
            gate.prune(live_ids)

        for box, tid in zip(body_boxes_orig, body_ids):
            bcx = int((box[0]+box[2]) / 2)
            bcy = int((box[1]+box[3]) / 2)

            fc  = fused_centers.get(int(tid)) if fused_centers else None
            fcx = int(fc[0]) if fc else None
            fcy = int(fc[1]) if fc else None

            hcx = hcy = None
            if head_centers:
                best_d = float("inf")
                for (hx, hy) in head_centers:
                    d = math.hypot(hx - bcx, hy - bcy)
                    if d < best_d:
                        best_d = d; hcx = int(hx); hcy = int(hy)

            for gate in self.gates:
                gate.update_multi(
                    int(tid),
                    body_cx=bcx,  body_cy=bcy,
                    head_cx=hcx,  head_cy=hcy,
                    fused_cx=fcx, fused_cy=fcy,
                    cross_dist=cross_d,
                )

    @property
    def total_entry(self) -> int:
        return sum(g.entry for g in self.gates)

    @property
    def total_exit(self) -> int:
        return sum(g.exit for g in self.gates)

    @property
    def draw_mode(self) -> bool:
        return self._draw_mode
