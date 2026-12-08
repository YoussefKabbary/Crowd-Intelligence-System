"""Load crowd_master_v2 once for the unit tests, without models or a window.

The module writes its log under CROWD_MASTER_DATA_DIR at import time, so that
is pointed at a temporary folder first. Nothing here loads YOLO weights: these
tests cover the logic between the networks and the numbers on screen, and run
on a machine with no GPU in a few seconds.
"""
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("CROWD_MASTER_DATA_DIR", tempfile.mkdtemp(prefix="cm_unit_"))
os.environ.setdefault("CROWD_MASTER_DEVICE", "cpu")
os.environ.setdefault("CROWD_MASTER_HEADLESS", "1")


def _load():
    spec = importlib.util.spec_from_file_location("crowd_master_v2", ROOT / "crowd_master_v2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["crowd_master_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


_CM = _load()


@pytest.fixture(scope="session")
def cm():
    return _CM
