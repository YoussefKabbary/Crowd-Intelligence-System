"""Load Crowd Master once for the unit tests, without models or a window.

The crowd_master package is tested by default; CROWD_MASTER_IMPL=single tests
the single-file copy (crowd_master_v2.py) instead. CI runs both.

The program writes its log under CROWD_MASTER_DATA_DIR at import time, so that
is pointed at a temporary folder first. Nothing here loads YOLO weights: these
tests cover the logic between the networks and the numbers on screen, and run
on a machine with no GPU in a few seconds.
"""
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("CROWD_MASTER_DATA_DIR", tempfile.mkdtemp(prefix="cm_unit_"))
os.environ.setdefault("CROWD_MASTER_DEVICE", "cpu")
os.environ.setdefault("CROWD_MASTER_HEADLESS", "1")


sys.path.insert(0, str(ROOT / "tools"))
from cm_loader import load  # noqa: E402

_CM = load(ROOT)


@pytest.fixture(scope="session")
def cm():
    return _CM
