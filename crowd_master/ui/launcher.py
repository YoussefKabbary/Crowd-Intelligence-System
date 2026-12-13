"""Source picker shown at start: video file, webcam or IP / RTSP camera.
"""

import os
from pathlib import Path
from typing import Optional

from crowd_master.config import APP_VERSION, Config, source_label
from crowd_master.runtime import logger

# ── Tkinter GUI launcher ─────────────────────────────────────
try:
    import tkinter as tk
    from tkinter import filedialog, ttk, messagebox
    _TK_AVAILABLE = True
except ImportError:
    _TK_AVAILABLE = False


class VideoLauncher:
    """
    Shows a clean Tkinter window with:
      - Video path entry + Browse button
      - Device indicator (GPU/CPU)
      - FP16 toggle
      - Start button

    Returns the selected video path via self.result after closing.
    Call VideoLauncher.run() — blocks until user clicks Start or closes.
    """

    def __init__(self, cfg: Config):
        self.cfg    = cfg
        self.result = None   # video path chosen by user

    def run(self) -> Optional[str]:
        """Show GUI, return chosen video path or None if cancelled."""
        if not _TK_AVAILABLE:
            logger.warning("tkinter not available — skipping GUI launcher.")
            return self.cfg.VIDEO_PATH if os.path.exists(self.cfg.VIDEO_PATH) else None

        root = tk.Tk()
        root.title(f"Crowd Master v{APP_VERSION}  —  Select Source")
        root.resizable(False, False)
        root.configure(bg="#1a1a2e")

        # ── Styles ──────────────────────────────────────────
        BG     = "#1a1a2e"
        ACCENT = "#4ecca3"
        WHITE  = "#e0e0e0"
        DARK2  = "#16213e"
        BTN_BG = "#0f3460"
        FONT   = ("Segoe UI", 10)

        style = ttk.Style()
        style.theme_use("clam")

        # ── Header ──────────────────────────────────────────
        hdr = tk.Frame(root, bg=ACCENT, height=4)
        hdr.pack(fill="x")

        tk.Label(root, text=f"🎥  CROWD MASTER v{APP_VERSION}",
                 font=("Segoe UI", 16, "bold"),
                 bg=BG, fg=ACCENT).pack(pady=(16, 2))
        tk.Label(root, text="Enterprise AI Surveillance Platform",
                 font=("Segoe UI", 9), bg=BG, fg="#888").pack(pady=(0, 14))

        # ── Input source ─────────────────────────────────────
        mode_var = tk.StringVar(value=getattr(self.cfg, "INPUT_MODE", "file"))
        mode_frm = tk.Frame(root, bg=BG)
        mode_frm.pack(fill="x", padx=24, pady=4)
        tk.Label(mode_frm, text="Source:", font=FONT,
                 bg=BG, fg=WHITE, width=12, anchor="w").pack(side="left")
        for value, label in (("file", "Video File"), ("webcam", "Webcam"), ("rtsp", "IP / RTSP")):
            tk.Radiobutton(mode_frm, text=label, value=value, variable=mode_var,
                           font=FONT, bg=BG, fg=WHITE, selectcolor=DARK2,
                           activebackground=BG, activeforeground=ACCENT).pack(side="left", padx=(4, 12))

        # ── Video path ──────────────────────────────────────
        frm = tk.Frame(root, bg=BG)
        frm.pack(fill="x", padx=24, pady=4)
        source_label_var = tk.StringVar(value="Video File:")
        tk.Label(frm, textvariable=source_label_var, font=FONT,
                 bg=BG, fg=WHITE, width=12, anchor="w").pack(side="left")

        path_var = tk.StringVar(value=self.cfg.VIDEO_PATH)
        path_entry = tk.Entry(frm, textvariable=path_var,
                              font=FONT, bg=DARK2, fg=WHITE,
                              insertbackground=WHITE, relief="flat",
                              width=46)
        path_entry.pack(side="left", padx=(4, 6))
        cam_var = tk.StringVar(value=str(getattr(self.cfg, "CAMERA_INDEX", 0)))
        rtsp_var = tk.StringVar(value=str(getattr(self.cfg, "CAMERA_URL", "")))

        def browse():
            f = filedialog.askopenfilename(
                title="Select Video File",
                filetypes=[
                    ("Video files",
                     "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.m4v"),
                    ("All files", "*.*"),
                ])
            if f:
                path_var.set(f)

        browse_btn = tk.Button(frm, text="Browse...", command=browse,
                               font=FONT, bg=BTN_BG, fg=ACCENT,
                               relief="flat", padx=10, cursor="hand2")
        browse_btn.pack(side="left")

        def refresh_source_fields(*_):
            mode = mode_var.get()
            if mode == "file":
                source_label_var.set("Video File:")
                path_var.set(self.cfg.VIDEO_PATH)
                path_entry.configure(textvariable=path_var, state="normal")
                browse_btn.configure(state="normal")
            elif mode == "webcam":
                source_label_var.set("Camera ID:")
                path_entry.configure(textvariable=cam_var, state="normal")
                browse_btn.configure(state="disabled")
            else:
                source_label_var.set("RTSP URL:")
                path_entry.configure(textvariable=rtsp_var, state="normal")
                browse_btn.configure(state="disabled")

        mode_var.trace_add("write", refresh_source_fields)
        refresh_source_fields()

        # ── Data dir ────────────────────────────────────────
        frm2 = tk.Frame(root, bg=BG)
        frm2.pack(fill="x", padx=24, pady=4)
        tk.Label(frm2, text="Output Dir:", font=FONT,
                 bg=BG, fg=WHITE, width=12, anchor="w").pack(side="left")
        dir_var = tk.StringVar(value=str(self.cfg._data_dir))
        tk.Entry(frm2, textvariable=dir_var,
                 font=FONT, bg=DARK2, fg="#aaa",
                 relief="flat", width=46,
                 state="readonly").pack(side="left", padx=(4, 6))
        def browse_dir():
            d = filedialog.askdirectory(title="Select Output Directory")
            if d: dir_var.set(d)
        tk.Button(frm2, text="Change…", command=browse_dir,
                  font=FONT, bg=BTN_BG, fg=ACCENT,
                  relief="flat", padx=10, cursor="hand2").pack(side="left")

        # ── Device info ─────────────────────────────────────
        sep = tk.Frame(root, bg="#333", height=1)
        sep.pack(fill="x", padx=24, pady=10)

        dev_frm = tk.Frame(root, bg=BG)
        dev_frm.pack(fill="x", padx=24, pady=4)
        dev_lbl = ("🟢 GPU (CUDA)" if self.cfg.DEVICE == "cuda"
                   else "🟡 CPU (no GPU)")
        dev_col = (ACCENT if self.cfg.DEVICE == "cuda" else "#f0c040")
        tk.Label(dev_frm, text=f"Device:  {dev_lbl}",
                 font=FONT, bg=BG, fg=dev_col).pack(side="left")

        # FP16 toggle (only shown for GPU)
        fp16_var = tk.BooleanVar(value=self.cfg.USE_FP16)
        if self.cfg.DEVICE == "cuda":
            tk.Checkbutton(dev_frm, text="FP16 (measure first)",
                           variable=fp16_var, font=FONT,
                           bg=BG, fg=WHITE,
                           selectcolor=DARK2,
                           activebackground=BG,
                           activeforeground=ACCENT).pack(side="left", padx=20)

        # ── Key hint ────────────────────────────────────────
        sep2 = tk.Frame(root, bg="#333", height=1)
        sep2.pack(fill="x", padx=24, pady=10)
        hints = ("Q quit  P pause  G gate-draw  TAB select  "
                 "]/[ zoom  WASD pan  I enhance  O detect  +/- speed")
        tk.Label(root, text=hints, font=("Segoe UI", 8),
                 bg=BG, fg="#666", wraplength=520).pack(pady=(0, 6))

        # ── Start / Cancel buttons ───────────────────────────
        btn_frm = tk.Frame(root, bg=BG)
        btn_frm.pack(pady=(4, 18))

        started = {"v": False}

        def on_start():
            mode = mode_var.get()
            p = path_var.get().strip() if mode == "file" else ""
            if mode == "file":
                if not p:
                    messagebox.showerror("Error", "Please select a video file.")
                    return
                if not os.path.exists(p):
                    messagebox.showerror(
                        "File Not Found",
                        f"Video not found:\n{p}\n\nPlease choose a valid file.")
                    return
                self.cfg.VIDEO_PATH = p
            elif mode == "webcam":
                try:
                    self.cfg.CAMERA_INDEX = int(cam_var.get().strip() or "0")
                except ValueError:
                    messagebox.showerror("Error", "Camera ID must be a number, usually 0 or 1.")
                    return
            else:
                self.cfg.CAMERA_URL = rtsp_var.get().strip()
                if not self.cfg.CAMERA_URL:
                    messagebox.showerror("Error", "Please enter the IP camera / RTSP URL.")
                    return
            self.cfg.INPUT_MODE = mode
            self.cfg._data_dir  = Path(dir_var.get())
            self.cfg._data_dir.mkdir(parents=True, exist_ok=True)
            # Update all paths
            self.cfg.LOG_FILE    = str(self.cfg._data_dir / "crowd_log.csv")
            self.cfg.REPORT_FILE = str(self.cfg._data_dir / "crowd_report.txt")
            self.cfg.PDF_REPORT  = str(self.cfg._data_dir / "crowd_report.pdf")
            self.cfg.MODEL_SAVE  = str(self.cfg._data_dir / "best_crowd_model.pth")
            self.cfg.BUFFER_SAVE = str(self.cfg._data_dir / "replay_buffer.pkl")
            self.cfg.DRIFT_LOG   = str(self.cfg._data_dir / "drift_events.csv")
            self.cfg.ONNX_PATH   = str(self.cfg._data_dir / "crowd_model.onnx")
            self.cfg.GATES_FILE  = str(self.cfg._data_dir / "gates.json")
            self.cfg.USE_FP16    = fp16_var.get()
            self.result = source_label(self.cfg)
            started["v"] = True
            root.destroy()

        def on_cancel():
            root.destroy()

        tk.Button(btn_frm, text="  ▶  Start Analysis  ",
                  command=on_start,
                  font=("Segoe UI", 11, "bold"),
                  bg=ACCENT, fg="#000",
                  relief="flat", padx=18, pady=8,
                  cursor="hand2").pack(side="left", padx=8)

        tk.Button(btn_frm, text="  Cancel  ",
                  command=on_cancel,
                  font=FONT,
                  bg="#444", fg=WHITE,
                  relief="flat", padx=12, pady=8,
                  cursor="hand2").pack(side="left", padx=8)

        # Center window on screen
        root.update_idletasks()
        w = root.winfo_width(); h = root.winfo_height()
        sw= root.winfo_screenwidth(); sh = root.winfo_screenheight()
        root.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

        root.mainloop()
        return self.result
