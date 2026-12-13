"""Occupancy of user-drawn zones.
"""

from collections import defaultdict
from typing import Dict, List, Tuple

from crowd_master.runtime import logger


# ══════════════════════════════════════════════════════════════
#  CSV LOGGER
# ══════════════════════════════════════════════════════════════
class ZoneTracker:
    """Per-zone occupancy: current counts, and the history a report needs.

    ★ NEW. Zone counts were computed in the display loop, drawn on screen, and
    then thrown away — nothing reached the CSV, the report or the API. For a
    site with named areas (a door, a hall, a corridor) the interesting question
    is not "how many people are in frame" but "how full was the hall at 18:30",
    and that could not be answered afterwards at all.
    """

    def __init__(self, zones: Dict[str, Tuple[float, float, float, float]]):
        self.zones  = dict(zones)
        self.names  = list(self.zones)
        self.counts = {n: 0 for n in self.names}
        self._by_sec: Dict[str, Dict[int, List[int]]] = {n: defaultdict(list)
                                                         for n in self.names}
        self.peak   = {n: 0 for n in self.names}

        # A case-only difference between two zone names is almost always a typo,
        # and it produces two independently-counted areas that read as one.
        seen: Dict[str, str] = {}
        for n in self.names:
            k = n.strip().lower()
            if k in seen:
                logger.warning(
                    "Zones %r and %r differ only by case — they are counted "
                    "separately and will be hard to tell apart in reports.",
                    seen[k], n)
            seen[k] = n

    def update(self, boxes, frame_w: int, frame_h: int) -> Dict[str, int]:
        counts = {n: 0 for n in self.names}
        if boxes is not None and len(boxes) > 0 and frame_w > 0 and frame_h > 0:
            for box in boxes:
                cx = (box[0] + box[2]) / 2.0 / frame_w
                cy = (box[1] + box[3]) / 2.0 / frame_h
                for name, (x1, y1, x2, y2) in self.zones.items():
                    if x1 <= cx <= x2 and y1 <= cy <= y2:
                        counts[name] += 1
        self.counts = counts
        return counts

    def record(self, sec: int) -> None:
        """Bucket the current counts by session second, for the report."""
        for n, v in self.counts.items():
            self._by_sec[n][sec].append(v)
            if v > self.peak[n]:
                self.peak[n] = v

    def summary(self) -> List[Tuple[str, int, float, int]]:
        """(zone, peak, mean, busiest_second) — mean over seconds, not samples,
        so a second that happened to be sampled more often does not dominate."""
        out = []
        for n in self.names:
            per_sec = {s: (sum(v) / len(v)) for s, v in self._by_sec[n].items() if v}
            if not per_sec:
                out.append((n, 0, 0.0, 0))
                continue
            busiest = max(per_sec, key=lambda s: per_sec[s])
            out.append((n, self.peak[n],
                        sum(per_sec.values()) / len(per_sec), busiest))
        return out
