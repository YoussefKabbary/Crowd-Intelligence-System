"""OpenCV window helpers: whether a window can be shown, a key poll that is
safe without one, and the window title.
"""

import time

import cv2

from crowd_master.config import APP_VERSION
from crowd_master.runtime import logger


_HIGHGUI_AVAILABLE = None
_HIGHGUI_WARNING_LOGGED = False
_HIGHGUI_LAST_CHECK = 0.0
_HIGHGUI_RECHECK_SEC = 5.0


def highgui_available() -> bool:
    """Return True when this OpenCV build can create desktop windows.

    ★ FIX: this used to create and destroy a probe window on *every* call, and
    safe_wait_key() calls it once per frame. A positive result is now cached for
    good; a negative one is re-checked at most every _HIGHGUI_RECHECK_SEC.
    """
    global _HIGHGUI_AVAILABLE, _HIGHGUI_WARNING_LOGGED, _HIGHGUI_LAST_CHECK
    if _HIGHGUI_AVAILABLE is True:
        return True
    now = time.monotonic()
    if (_HIGHGUI_AVAILABLE is False
            and now - _HIGHGUI_LAST_CHECK < _HIGHGUI_RECHECK_SEC):
        return False
    _HIGHGUI_LAST_CHECK = now

    test_win = "__crowd_master_highgui_test__"
    try:
        cv2.namedWindow(test_win, cv2.WINDOW_NORMAL)
        cv2.waitKey(1)          # pump the event queue so the window actually paints
        cv2.destroyWindow(test_win)
        cv2.waitKey(1)          # ...and again so the destroy actually takes
        _HIGHGUI_AVAILABLE = True
    except cv2.error as exc:
        _HIGHGUI_AVAILABLE = False
        if not _HIGHGUI_WARNING_LOGGED:
            logger.warning(
                "OpenCV HighGUI is unavailable (%s). Install a GUI-enabled OpenCV wheel "
                "with: pip uninstall -y opencv-python-headless opencv-python; "
                "pip install opencv-python",
                str(exc).splitlines()[0],
            )
            _HIGHGUI_WARNING_LOGGED = True
    return _HIGHGUI_AVAILABLE


def safe_wait_key(delay: int = 1) -> int:
    if not highgui_available():
        time.sleep(max(delay, 1) / 1000.0)
        return -1
    try:
        return cv2.waitKey(delay)
    except cv2.error:
        return -1


# ══════════════════════════════════════════════════════════════
#  MAIN RUN
# ══════════════════════════════════════════════════════════════
WIN_NAME = f"Crowd Master v{APP_VERSION}"
