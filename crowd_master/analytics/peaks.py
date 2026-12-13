"""Peak times and the session text report.
"""

from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from crowd_master.analytics.zones import ZoneTracker
from crowd_master.config import APP_VERSION, Config
from crowd_master.gates import GateManager
from crowd_master.runtime import logger
from crowd_master.util import fmt_metric


# ══════════════════════════════════════════════════════════════
#  PEAK TIME TRACKER
# ══════════════════════════════════════════════════════════════
class PeakTimeTracker:
    def __init__(self):
        self.sc: Dict[int, list] = defaultdict(list)

    def update(self, sec: int, count: int):
        self.sc[sec].append(count)

    def _avg(self, sec: int) -> float:
        v = self.sc.get(sec, [0])
        return sum(v) / len(v)

    def build_report(self, threshold: int, report_path: str,
                     session_stats: dict, cfg: Config,
                     gate_mgr: GateManager,
                     zone_track: Optional["ZoneTracker"] = None):
        if not self.sc:
            return

        max_sec    = max(self.sc.keys())
        all_c      = [v for vals in self.sc.values() for v in vals]
        lines: List[str] = []

        lines.append("=" * 70)
        lines.append(f"   CROWD MASTER  |  ENTERPRISE SESSION REPORT  v{APP_VERSION}")
        lines.append("=" * 70)
        lines.append(f"  Generated   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"  Video       : {Path(cfg.VIDEO_PATH).name}")
        lines.append(f"  Duration    : {str(timedelta(seconds=max_sec))}")
        lines.append(f"  Threshold   : {threshold} people")
        lines.append(f"  Device      : {cfg.DEVICE.upper()}")
        lines.append(f"  Body model  : {cfg.BODY_MODEL}")
        lines.append(f"  Head model  : {cfg.HEAD_MODEL}")
        lines.append(f"  Tracker     : {cfg.TRACKER}")
        lines.append(f"  Sliced inf. : {'YES' if cfg.USE_SLICED else 'NO'}")
        lines.append("")

        if gate_mgr.gates:
            lines.append("── GATE / DOOR STATISTICS ─────────────────────────────────────")
            for g in gate_mgr.gates:
                net = g.entry - g.exit
                lines.append(
                    f"  Gate {g.gate_id:2d}  |  "
                    f"Entry: {g.entry:5d}  "
                    f"Exit: {g.exit:5d}  "
                    f"Net: {net:+d}")
            lines.append(f"  {'─'*50}")
            lines.append(f"  TOTAL Entry : {gate_mgr.total_entry}")
            lines.append(f"  TOTAL Exit  : {gate_mgr.total_exit}")
            lines.append(f"  Net inside  : {gate_mgr.total_entry - gate_mgr.total_exit:+d}")
            lines.append("")

        if zone_track is not None:
            rows = zone_track.summary()
            if any(peak or mean for _n, peak, mean, _b in rows):
                lines.append("── ZONE OCCUPANCY ───────────────────────────────────────────")
                lines.append(f"  {'Zone':<22}{'Peak':>7}{'Average':>10}   Busiest at")
                for name, peak, mean, busiest in rows:
                    lines.append(f"  {name[:22]:<22}{peak:>7}{mean:>10.1f}   "
                                 f"{str(timedelta(seconds=busiest))}")
                lines.append("")

        lines.append("── SESSION PERFORMANCE ────────────────────────────────────────")
        lines.append(f"  Frames processed  : {session_stats.get('frames', 0)}")
        lines.append(f"  Avg infer ms      : {session_stats.get('avg_infer_ms', 0):.1f}")
        lines.append(f"  Display FPS (avg) : {session_stats.get('display_fps', 0):.1f}")
        lines.append(f"  Online updates    : {session_stats.get('updates', 0)}")
        lines.append(f"  Drift events      : {session_stats.get('drifts', 0)}")
        lines.append(f"  CNN MAE vs YOLO   : {fmt_metric(session_stats.get('mae_cnn'))}")
        lines.append(f"  Forecaster MAE 5s : {fmt_metric(session_stats.get('mae_lstm'))}")
        lines.append("")

        lines.append("── CROWD STATISTICS ───────────────────────────────────────────")
        lines.append(f"  Peak count  : {int(max(all_c))} people")
        lines.append(f"  Average     : {np.mean(all_c):.1f} people")
        lines.append(f"  Median      : {np.median(all_c):.1f} people")
        lines.append(f"  Std dev     : {np.std(all_c):.1f}")
        lines.append(f"  95th pct    : {np.percentile(all_c, 95):.1f}")
        lines.append("")

        lines.append("── CROWDED PERIODS ────────────────────────────────────────────")
        in_c = False; ps = 0; pb: list = []; periods: list = []
        for sec in range(max_sec + 1):
            avg = self._avg(sec)
            if avg >= threshold:
                if not in_c:
                    in_c = True; ps = sec; pb = []
                pb.append(avg)
            else:
                if in_c:
                    periods.append((ps, sec-1, float(np.mean(pb))))
                    in_c = False
        if in_c:
            periods.append((ps, max_sec, float(np.mean(pb))))

        if not periods:
            lines.append("  No crowded periods detected.")
        else:
            for i, (s, e, avg) in enumerate(periods, 1):
                dur = e - s + 1
                lines.append(
                    f"  Period {i:02d} | "
                    f"{str(timedelta(seconds=s))} -> "
                    f"{str(timedelta(seconds=e))} | "
                    f"Avg:{avg:.1f} | Duration:{dur}s")

        lines.append("")
        lines.append("── TOP 5 BUSIEST MOMENTS ──────────────────────────────────────")
        top5 = sorted(self.sc.keys(),
                      key=lambda s: self._avg(s), reverse=True)[:5]
        for rank, sec in enumerate(top5, 1):
            lines.append(
                f"  #{rank}  {str(timedelta(seconds=sec))}  |  "
                f"{self._avg(sec):.0f} people avg")

        lines.append("")
        lines.append("── BUSIEST MINUTE ─────────────────────────────────────────────")
        minute_avgs: Dict[int, list] = defaultdict(list)
        for sec, vals in self.sc.items():
            minute_avgs[sec // 60].extend(vals)
        if minute_avgs:
            bm  = max(minute_avgs, key=lambda m: np.mean(minute_avgs[m]))
            avg = float(np.mean(minute_avgs[bm]))
            lines.append(f"  Minute {bm+1}  ->  avg {avg:.1f} people")

        lines.append("")
        lines.append(f"  Total crowded periods : {len(periods)}")
        lines.append("")

        lines.append("── HOURLY CROWD BREAKDOWN ─────────────────────────────────────")
        hourly: Dict[int,list] = defaultdict(list)
        for sec,vals in self.sc.items():
            hourly[sec//3600].extend(vals)
        for hr in sorted(hourly.keys()):
            avg_h = np.mean(hourly[hr])
            bar_len = int(avg_h / max(int(max(all_c)), 1) * 30)
            bar = "#" * bar_len
            lines.append(f"  Hour {hr:02d}  | {bar:<30} | avg {avg_h:.0f}")

        lines.append("")
        lines.append("── DETECTION QUALITY SUMMARY ──────────────────────────────────")
        lines.append(f"  Avg CNN MAE vs YOLO : {fmt_metric(session_stats.get('mae_cnn'))}")
        lines.append(f"  Forecast MAE (5s)   : {fmt_metric(session_stats.get('mae_lstm'))}")
        avg_ms = session_stats.get('avg_infer_ms', 0)
        fps_est = 1000.0/max(avg_ms,1)
        lines.append(f"  Avg inference ms    : {avg_ms:.1f}  (~{fps_est:.1f} det/s)")
        lines.append("")
        lines.append("=" * 70)

        for line in lines:
            print(line)

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        logger.info(f"Report -> {report_path}")
