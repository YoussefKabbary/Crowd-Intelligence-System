"""Process set-up shared by every module: dependency check, torch and OpenCV
settings, the log file and the shared logger.

Imported first by the package, so it runs before anything else.
"""

import logging
import os
import sys
import warnings
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent


try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torchvision
    import torchvision.transforms as T
    import torchvision.models as models
    from torch.utils.data import DataLoader, TensorDataset
    from ultralytics import YOLO
    from PIL import Image
except ImportError as _exc:
    # Almost always this means the script was launched with the wrong Python —
    # the system interpreter instead of the project's venv (VS Code's Run button
    # uses whichever interpreter is selected, which is not necessarily this one).
    _venv_py = PROJECT_DIR / "venv" / "Scripts" / "python.exe"
    _msg = [
        "",
        "=" * 68,
        f"  Crowd Master cannot start: {_exc.name!r} is not installed",
        "  in the Python that launched it.",
        "=" * 68,
        f"  Running under : {sys.executable}",
    ]
    if _venv_py.exists():
        _msg += [
            f"  Should be     : {_venv_py}",
            "",
            "  Run it with the project's environment instead:",
            "",
            f'      cd "{PROJECT_DIR}"',
            "      venv\\Scripts\\python.exe -m crowd_master",
            "",
            "  Or just double-click run_crowd_master.cmd.",
            "",
            "  In VS Code: Ctrl+Shift+P -> 'Python: Select Interpreter'",
            "              -> .\\venv\\Scripts\\python.exe",
        ]
    else:
        _msg += [
            "",
            "  No venv found in the project folder. Create one:",
            "",
            "      python -m venv venv",
            "      venv\\Scripts\\python.exe -m pip install torch==2.11.0 "
            "torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130",
            "      venv\\Scripts\\python.exe -m pip install -r requirements.txt",
        ]
    _msg += ["=" * 68, ""]
    print("\n".join(_msg), file=sys.stderr)
    sys.exit(1)

# ── GPU performance tuning ───────────────────────────────────
# ★ OFF by default. cuDNN autotuning only pays off when the input shape never
# changes, but ultralytics letterboxes frames to varying sizes, so the search is
# re-run instead of amortised. Measured back-to-back on this machine:
#
#                     benchmark=False   benchmark=True
#   first inference        8.6 s           22.5 s
#   model.fuse()           3.6 s            6.4 s
#   startup total         29.1 s           43.3 s
#   steady state          73 ms/frame      98 ms/frame
#
# It cost ~14 s of startup and made steady state no faster.
# Set CROWD_MASTER_CUDNN_BENCHMARK=1 to re-enable.
torch.backends.cudnn.benchmark = os.getenv("CROWD_MASTER_CUDNN_BENCHMARK", "0") == "1"

warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"]         = "TRUE"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ★ FIX: this was hardcoded to <script dir>/DATA and ignored CROWD_MASTER_DATA_DIR,
# so the log landed somewhere other than every other output of the same run.
_LOG_DIR  = Path(os.getenv("CROWD_MASTER_DATA_DIR", PROJECT_DIR / "DATA"))
_LOG_FILE = str(_LOG_DIR / "crowd_master.log")
Path(_LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.FileHandler(_LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("CrowdMaster")
