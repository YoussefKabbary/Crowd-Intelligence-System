"""PDF session report.
"""

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from crowd_master.analytics.peaks import PeakTimeTracker
from crowd_master.config import APP_VERSION, Config
from crowd_master.gates import GateManager
from crowd_master.runtime import logger
from crowd_master.util import fmt_metric


# ══════════════════════════════════════════════════════════════
#  PDF REPORT
# ══════════════════════════════════════════════════════════════
def generate_pdf_report(peak_track: PeakTimeTracker,
                        cfg: Config,
                        session_stats: dict,
                        gate_mgr: GateManager):
    W, H = 794, 1123
    img  = np.ones((H,W,3), dtype=np.uint8) * 255

    def txt(im, t, x, y, sc=0.5, col=(30,30,30), th=1):
        cv2.putText(im, t, (x,y), cv2.FONT_HERSHEY_SIMPLEX,
                    sc, col, th, cv2.LINE_AA)

    def hrule(im, y, col=(180,180,180)):
        cv2.line(im, (40,y), (W-40,y), col, 1)

    cv2.rectangle(img, (0,0), (W,80), (20,20,20), -1)
    txt(img, f"CROWD MASTER v{APP_VERSION}  |  Session report",
        30, 50, 0.80, (255,255,255), 2)
    txt(img, f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        40, 108, 0.48)
    txt(img, f"Video     : {Path(cfg.VIDEO_PATH).name}", 40, 132, 0.44)
    hrule(img, 148)

    cv2.rectangle(img, (40,162), (W-40,350), (240,240,250), -1)
    cv2.rectangle(img, (40,162), (W-40,350), (180,180,200), 1)
    txt(img, "SESSION DIAGNOSTICS", 55, 190, 0.55, (50,50,150), 2)
    diag = [
        ("Frames",         str(session_stats.get("frames",0))),
        ("Avg infer ms",   f"{session_stats.get('avg_infer_ms',0):.1f}"),
        ("Online updates", str(session_stats.get("updates",0))),
        ("Drift events",   str(session_stats.get("drifts",0))),
        ("CNN MAE",        fmt_metric(session_stats.get("mae_cnn"))),
        ("Forecast MAE 5s", fmt_metric(session_stats.get("mae_lstm"))),
        ("Body model",     f"{cfg.BODY_MODEL} ({getattr(cfg, 'BODY_BACKEND', '') or 'PyTorch'})"),
        ("Head model",     f"{cfg.HEAD_MODEL} ({getattr(cfg, 'HEAD_BACKEND', '') or 'PyTorch'})"),
        ("Tracker",        cfg.TRACKER),
        ("Sliced inf.",    "YES" if cfg.USE_SLICED else "NO"),
    ]
    for i, (label, value) in enumerate(diag):
        col = 0 if i < 5 else 1
        row = i if i < 5 else i - 5
        xb = 55 + col*380
        yp = 218 + row*26
        txt(img, f"{label}:", xb, yp, 0.43, (80,80,80))
        txt(img, value, xb+195, yp, 0.45, (20,20,120), 1)
    hrule(img, 358)

    cy_off = 370
    if gate_mgr.gates:
        txt(img, "GATE STATISTICS", 40, cy_off, 0.55, (50,50,150), 2)
        cy_off += 28
        for g in gate_mgr.gates:
            txt(img,
                f"Gate {g.gate_id}  Entry:{g.entry}  Exit:{g.exit}  "
                f"Net:{g.entry-g.exit:+d}",
                55, cy_off, 0.45)
            cy_off += 22
        txt(img,
            f"TOTAL  Entry:{gate_mgr.total_entry}  "
            f"Exit:{gate_mgr.total_exit}  "
            f"Net:{gate_mgr.total_entry-gate_mgr.total_exit:+d}",
            55, cy_off, 0.48, (20,20,120), 1)
        cy_off += 30
        hrule(img, cy_off)
        cy_off += 14

    if peak_track.sc:
        txt(img, "PEAK CROWD ANALYSIS", 40, cy_off+8, 0.55, (50,50,150), 2)
        cy_off += 36
        all_c      = [v for vals in peak_track.sc.values() for v in vals]
        peak_val   = int(max(all_c))
        txt(img, f"Peak: {peak_val} people", 55, cy_off, 0.50, (200,0,0))
        cy_off += 24
        txt(img, f"Avg:  {np.mean(all_c):.1f}  Median:{np.median(all_c):.1f}  "
            f"Std:{np.std(all_c):.1f}", 55, cy_off, 0.45)
        cy_off += 28

        cx, cw, ch = 40, W-80, 130
        cv2.rectangle(img, (cx,cy_off), (cx+cw,cy_off+ch), (245,245,245), -1)
        cv2.rectangle(img, (cx,cy_off), (cx+cw,cy_off+ch), (180,180,180), 1)
        secs = sorted(peak_track.sc.keys())
        if len(secs) > 120:
            step = len(secs)//120
            secs = secs[::step][:120]
        if secs and peak_val > 0:
            bw = max(1, (cw-10)//len(secs))
            for bi, sec in enumerate(secs):
                avg = peak_track._avg(sec)
                bh  = int(avg/max(peak_val,1)*(ch-20))
                bx  = cx + 5 + bi*bw
                by2 = cy_off + ch - bh - 5
                rat = avg/max(peak_val,1)
                color = (int(50+200*rat), int(200-200*rat), 50)
                if bh > 0:
                    cv2.rectangle(img, (bx,by2),
                                  (bx+bw-1, cy_off+ch-5), color, -1)
        cy_off += ch + 10

    hrule(img, H-80)
    cv2.rectangle(img, (0,H-60), (W,H), (20,20,20), -1)
    txt(img, f"Crowd Master v{APP_VERSION}",
        40, H-25, 0.42, (200,200,200))

    png_path = cfg.PDF_REPORT.replace(".pdf", "_report.png")
    cv2.imwrite(png_path, img)
    logger.info(f"Report PNG: {png_path}")
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import SimpleDocTemplate, Image as RLI
        # حساب الأبعاد بحيث تتناسب مع الصفحة بدون overflow
        page_w, page_h = A4
        margin = 40
        max_w = page_w - margin * 2
        max_h = page_h - margin * 2
        # حافظ على نسبة الأبعاد
        import PIL.Image as PILImg
        with PILImg.open(png_path) as pil_img:
            iw, ih = pil_img.size
        ratio = min(max_w / iw, max_h / ih)
        draw_w, draw_h = iw * ratio, ih * ratio
        doc = SimpleDocTemplate(cfg.PDF_REPORT, pagesize=A4,
                                leftMargin=margin, rightMargin=margin,
                                topMargin=margin, bottomMargin=margin)
        doc.build([RLI(png_path, width=draw_w, height=draw_h)])
        logger.info(f"PDF: {cfg.PDF_REPORT}")
    except ImportError:
        logger.info("reportlab not installed — PNG saved.")
    except Exception as e:
        logger.warning(f"PDF error: {e}")
