"""Local HTTP API with the live numbers (/api/status).
"""

import threading
from typing import Optional

from crowd_master.config import APP_VERSION, Config
from crowd_master.detection.results import DetectionResult
from crowd_master.gates import GateManager
from crowd_master.runtime import logger


# ══════════════════════════════════════════════════════════════
#  REST API
# ══════════════════════════════════════════════════════════════
def start_api(result: DetectionResult, gate_mgr: GateManager, cfg: Config):
    if not cfg.API_ENABLED:
        return
    host = str(getattr(cfg, "API_HOST", "127.0.0.1"))
    key  = str(getattr(cfg, "API_KEY", ""))
    if host not in ("127.0.0.1", "localhost", "::1") and not key:
        logger.error(
            "API refused to start: API_HOST=%s exposes live occupancy data to the "
            "network but no CROWD_MASTER_API_KEY is set. Set a key, or leave "
            "API_HOST at 127.0.0.1.", host)
        return

    try:
        from fastapi import FastAPI, Header, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        import uvicorn
        app = FastAPI(title=f"Crowd Master API v{APP_VERSION}")
        origins = list(getattr(cfg, "API_ORIGINS", []) or [])
        if origins:
            app.add_middleware(CORSMiddleware, allow_origins=origins)

        def _auth(x_api_key: Optional[str]):
            if key and x_api_key != key:
                raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")

        @app.get("/api/status")
        def status(x_api_key: Optional[str] = Header(default=None)):
            _auth(x_api_key)
            s = result.snapshot()
            return {
                "final_count":   s.final_count,
                "body_count":    s.body_count,
                "head_count":    s.head_count,
                "density_est":   s.density_est,
                "gate_entry":    gate_mgr.total_entry,
                "gate_exit":     gate_mgr.total_exit,
                "gates":         [{"id":g.gate_id,"entry":g.entry,"exit":g.exit}
                                   for g in gate_mgr.gates],
                "zones":         s.zone_counts,
                "status":        s.status,
                "crowd_thr":     s.crowd_thr,
                "forecasts":     s.forecasts,
                "anomalies":     s.anomalies,
                "anomaly_score": s.anomaly_score,
                "drift_score":   s.drift_score,
                "inference_ms":  s.inference_ms,
                "adaptive_conf": s.adaptive_conf,
                # Empty while detection is healthy. When set, the counts in this
                # response are the absence of detection, not an empty scene.
                "detection_error": s.detection_error,
            }

        @app.get("/api/health")
        def health():
            return {"status": "ok", "device": cfg.DEVICE}

        def _run():
            uvicorn.run(app, host=host, port=cfg.API_PORT, log_level="error")
        threading.Thread(target=_run, daemon=True, name="FastAPI").start()
        logger.info(f"API: http://{host}:{cfg.API_PORT}/api/status"
                    f"{'  (X-API-Key required)' if key else ''}")
    except ImportError:
        logger.info("FastAPI not installed — API disabled.")
