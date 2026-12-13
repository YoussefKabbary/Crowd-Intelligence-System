"""Per-second CSV log of the session.
"""

import csv
import os
import re
from typing import List, Optional


class CSVLogger:
    def __init__(self, path: str, zone_names: Optional[List[str]] = None):
        self.zone_names = list(zone_names or [])
        exists = os.path.exists(path)
        self._file   = open(path, "a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        if not exists:
            self._writer.writerow([
                "ts", "body", "head", "fused", "smooth", "cnn", "dens",
                "orphans", "gate_entry", "gate_exit", "status",
                "p5", "p30", "p60", "p300",
                "drift", "anomaly", "anom_score",
                "thr", "conf", "loss", "ms",
            ] + [f"zone_{self._slug(n)}" for n in self.zone_names])

    @staticmethod
    def _slug(name: str) -> str:
        return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower() or "zone"

    def write(self, row):
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        self._file.close()
