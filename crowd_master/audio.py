"""Audio playback of the source video through ffplay, kept in step with the
video position.
"""

import os
import shutil
import subprocess
import threading
import time
from typing import Optional

from crowd_master.runtime import PROJECT_DIR, logger


# ══════════════════════════════════════════════════════════════
#  AUDIO PLAYER
# ══════════════════════════════════════════════════════════════
class NullAudioPlayer:
    _vol: float = 1.0
    def pause(self):               pass
    def resume(self):              pass
    def seek(self, sec: float, resume: bool = False): pass
    def set_volume(self, v):       self._vol = max(0.0, min(1.0, float(v)))
    def start(self):               pass
    def stop(self):                pass


class AudioPlayerThread(threading.Thread):
    """
    ★ FIX v2: 
      - _find_ffplay() searches PATH + common Windows install paths
      - -volume flag added so V/C keys actually change volume
      - set_volume() restarts ffplay immediately at new volume
    """
    def __init__(self, video_path: str, fps: float = 30.0):
        super().__init__(name="AudioPlayer", daemon=True)
        self._path      = video_path
        self._fps       = fps
        self._lock      = threading.Lock()
        self._stop_ev   = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._paused    = False
        self._start_sec = 0.0
        self._play_t    = 0.0
        self._vol       = 1.0
        self._ffplay    = self._find_ffplay()          # ★ FIX
        self._available = self._ffplay is not None
        if not self._available:
            logger.warning("Audio: ffplay not found. Install ffmpeg to enable audio. Download: https://ffmpeg.org or run: winget install ffmpeg")

    @staticmethod
    def _find_ffplay() -> Optional[str]:
        """Search PATH then common Windows install locations."""
        found = shutil.which("ffplay")
        if found:
            return found
        # Common Windows locations
        for p in [
            r"C:\ffmpeg\bin\ffplay.exe",
            r"C:\Program Files\ffmpeg\bin\ffplay.exe",
            r"C:\Program Files (x86)\ffmpeg\bin\ffplay.exe",
            os.path.join(str(PROJECT_DIR), "ffplay.exe"),
        ]:
            if os.path.isfile(p):
                return p
        return None

    def set_volume(self, v: float):
        new_vol = max(0.0, min(1.0, float(v)))
        self._vol = new_vol
        # ★ FIX: restart with new volume so change takes effect immediately
        with self._lock:
            if not self._paused and self._proc is not None:
                pos = self._current_sec()
                self._kill_proc()
                self._launch(pos)

    def pause(self):
        with self._lock:
            if self._paused:
                return
            self._start_sec = self._current_sec()
            self._paused    = True
            self._kill_proc()

    def resume(self):
        with self._lock:
            if not self._paused:
                return
            self._paused = False
            self._launch(self._start_sec)

    def seek(self, sec: float, resume: bool = False):
        """Jump to `sec`. With resume=True this also lifts a pause.

        ★ FIX: the P key called seek() to restart audio after a pause, but seek()
        bailed out while _paused was True and resume() was never called from
        anywhere — so audio died permanently at the first pause.
        """
        with self._lock:
            self._start_sec = max(0.0, sec)
            if resume:
                self._paused = False
            if not self._paused:
                self._kill_proc()
                self._launch(self._start_sec)

    def stop(self):
        self._stop_ev.set()
        with self._lock:
            self._kill_proc()

    def _current_sec(self) -> float:
        if self._play_t <= 0:
            return self._start_sec
        elapsed = time.perf_counter() - self._play_t
        return self._start_sec + elapsed

    def _kill_proc(self):
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
            self._play_t = 0.0

    def _launch(self, start_sec: float):
        if not self._available:
            return
        vol_int = max(0, min(100, int(self._vol * 100)))
        try:
            cmd = [
                self._ffplay,          # ★ FIX: use found path, not bare "ffplay"
                "-nodisp", "-autoexit",
                "-loglevel", "quiet",
                "-ss", f"{start_sec:.2f}",
                "-volume", str(vol_int),  # ★ FIX: actual volume control
                self._path,
            ]
            # No console window for the audio player when the app itself has
            # none (the double-click Windows build would otherwise flash one).
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._play_t = time.perf_counter()
            logger.info(f"Audio: playing {start_sec:.1f}s vol={vol_int}% PID={self._proc.pid}")
        except Exception as e:
            logger.warning(f"Audio: ffplay launch failed — {e}")
            self._proc = None

    def run(self):
        if not self._available:
            return  # warning already logged in __init__
        with self._lock:
            self._launch(0.0)

        while not self._stop_ev.is_set():
            time.sleep(0.5)
            with self._lock:
                if self._paused or self._proc is None:
                    continue
                ret = self._proc.poll()
                if ret is not None:
                    self._start_sec = 0.0
                    self._launch(0.0)

        with self._lock:
            self._kill_proc()
