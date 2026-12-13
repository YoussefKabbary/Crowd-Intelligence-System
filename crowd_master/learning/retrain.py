"""Scheduled deep retraining of the crowd CNN from the replay buffer.
"""

import threading
import time
from datetime import datetime
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from crowd_master.config import Config
from crowd_master.learning.networks import CrowdCNN
from crowd_master.learning.online import ReplayBuffer


# ══════════════════════════════════════════════════════════════
#  AUTO RETRAINER
# ══════════════════════════════════════════════════════════════
class AutoRetrainer(threading.Thread):
    def __init__(self, model: CrowdCNN, buffer: ReplayBuffer, cfg: Config,
                 model_lock: Optional[threading.Lock] = None):
        super().__init__(name="AutoRetrainer", daemon=True)
        self.model  = model
        self.buffer = buffer
        self.cfg    = cfg
        self._stop  = threading.Event()
        self._trigger = threading.Event()
        # ★ FIX: shared with OnlineLearner — see the note there.
        self._lock  = model_lock if model_lock is not None else threading.Lock()
        self.last_retrain  = None
        self.retrain_count = 0
        self.status        = "idle"

    def trigger(self):
        self._trigger.set()

    def run(self):
        while not self._stop.is_set():
            time.sleep(30)
            now  = datetime.now()
            auto = (now.hour == self.cfg.RETRAIN_HOUR and
                    (self.last_retrain is None or
                     self.last_retrain.date() < now.date()))
            if auto or self._trigger.is_set():
                self._trigger.clear()
                self._retrain()

    def _retrain(self):
        if len(self.buffer) < self.cfg.MIN_BUFFER_TO_TRAIN * 4:
            return
        self.status = "retraining"
        batch = self.buffer.sample(min(len(self.buffer), 512))
        if batch is None:
            self.status = "idle"; return
        imgs, counts = batch
        device = self.cfg.DEVICE
        crit   = nn.HuberLoss()
        opt    = optim.AdamW(self.model.parameters(),
                             lr=self.cfg.ONLINE_LR * 5, weight_decay=1e-4)
        sch    = optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.cfg.RETRAIN_EPOCHS)
        loader = DataLoader(TensorDataset(imgs, counts),
                            batch_size=16, shuffle=True)
        with self._lock:
            for ep in range(1, self.cfg.RETRAIN_EPOCHS + 1):
                self.model.train(); ep_loss = 0.0
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad()
                    loss = crit(self.model(xb), yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    opt.step()
                    ep_loss += loss.item()
                sch.step()
            self.model.eval()
        save_path = self.cfg.model_save_path()
        torch.save(self.model.state_dict(), save_path)
        self.last_retrain  = datetime.now()
        self.retrain_count += 1
        self.status        = "idle"

    def stop(self):
        self._stop.set()
