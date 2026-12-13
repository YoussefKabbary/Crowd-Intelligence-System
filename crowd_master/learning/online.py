"""Online fine-tuning of the crowd CNN from confident detections (off by
default), with its replay buffer and image transforms.
"""

import os
import pickle
import random
import threading
import time
from collections import deque
from typing import Tuple, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from PIL import Image

from crowd_master.config import Config
from crowd_master.learning.networks import CrowdCNN
from crowd_master.runtime import logger


# ══════════════════════════════════════════════════════════════
#  REPLAY BUFFER
# ══════════════════════════════════════════════════════════════
class ReplayBuffer:
    def __init__(self, capacity: int, save_path: str = ""):
        self.capacity  = capacity
        self.save_path = save_path
        self.buffer    = deque(maxlen=capacity)
        self._lock     = threading.Lock()
        if save_path and os.path.exists(save_path):
            try:
                with open(save_path, "rb") as f:
                    self.buffer = deque(pickle.load(f), maxlen=capacity)
                logger.info(f"Buffer loaded: {len(self.buffer)} samples")
            except Exception as e:
                logger.warning(f"Buffer load failed: {e}")

    def add(self, img_tensor: torch.Tensor, count: float):
        with self._lock:
            self.buffer.append((img_tensor.cpu(), count))

    def sample(self, n: int) -> Optional[Tuple]:
        with self._lock:
            if len(self.buffer) < n:
                return None
            batch = random.sample(list(self.buffer), n)
        imgs   = torch.stack([b[0] for b in batch])
        counts = torch.tensor([[b[1]] for b in batch], dtype=torch.float32)
        return imgs, counts

    def save(self):
        if not self.save_path:
            return
        try:
            with self._lock:
                data = list(self.buffer)
            with open(self.save_path, "wb") as f:
                pickle.dump(data, f)
        except Exception as e:
            logger.warning(f"Buffer save failed: {e}")

    def __len__(self) -> int:
        return len(self.buffer)


CNN_TF = T.Compose([
    T.Resize((224, 224)), T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
CNN_TF_AUG = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.25, 0.25, 0.1),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])


# ══════════════════════════════════════════════════════════════
#  ONLINE LEARNER
# ══════════════════════════════════════════════════════════════
class NullOnlineLearner:
    """Stand-in used when ENABLE_ONLINE_LEARNING is off (the default).

    The real learner cost 20.0 -> 7.7-12.8 FPS on the RTX 3050 while its CNN
    column read 0 in every row of every session log, so it is disabled unless
    explicitly switched on. Same interface, no threads, no GPU work.
    """
    def __init__(self, *_args, **_kwargs):
        self.updates   = 0
        self.last_loss = 0.0

    def push_frame(self, *_a, **_kw):  return None
    def inference(self, *_a, **_kw):   return 0
    def stop(self):                    return None


class OnlineLearner:
    def __init__(self, model: CrowdCNN, buffer: ReplayBuffer, cfg: Config,
                 model_lock: Optional[threading.Lock] = None):
        self.model_ref = model
        self.buffer    = buffer
        self.cfg       = cfg
        self.device    = cfg.DEVICE
        # ★ FIX: this lock must be SHARED with AutoRetrainer. They previously
        # held two independent locks over the same weights, so a nightly retrain
        # could mutate the model while inference was reading it.
        self._lock     = model_lock if model_lock is not None else threading.Lock()
        self._stop     = threading.Event()
        self._queue    = deque(maxlen=80)
        self.optimizer = optim.AdamW(model.parameters(),
                                     lr=cfg.ONLINE_LR, weight_decay=1e-5)
        self.criterion = nn.HuberLoss()
        self.updates   = 0
        self.last_loss = 0.0
        self._thread   = threading.Thread(target=self._loop,
                                          name="OnlineLearner", daemon=True)
        self._thread.start()

    def push_frame(self, bgr: np.ndarray, count: int, conf: float):
        if conf < self.cfg.BODY_CONF_BASE:
            return
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self._queue.append((img, float(count)))

    def _loop(self):
        while not self._stop.is_set():
            time.sleep(0.5)
            if not self._queue:
                continue
            while self._queue:
                img, count = self._queue.popleft()
                self.buffer.add(CNN_TF_AUG(img), count)
            if len(self.buffer) < self.cfg.MIN_BUFFER_TO_TRAIN:
                continue
            batch = self.buffer.sample(self.cfg.ONLINE_BATCH)
            if batch is None:
                continue
            imgs, counts = batch
            imgs = imgs.to(self.device)
            counts = counts.to(self.device)
            with self._lock:
                self.model_ref.train()
                self.optimizer.zero_grad()
                preds = self.model_ref(imgs)
                loss  = self.criterion(preds, counts)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model_ref.parameters(), 1.0)
                self.optimizer.step()
                self.model_ref.eval()
            self.updates   += 1
            self.last_loss  = loss.item()
            if self.updates % 200 == 0:
                save_path = self.cfg.model_save_path()
                torch.save(self.model_ref.state_dict(), save_path)
                self.buffer.save()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3)

    def inference(self, bgr: np.ndarray) -> int:
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        x   = CNN_TF(img).unsqueeze(0).to(self.device)
        with self._lock:
            self.model_ref.eval()
            with torch.no_grad():
                c = self.model_ref(x).item()
        return max(0, int(round(c)))
