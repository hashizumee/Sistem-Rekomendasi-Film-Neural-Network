"""Utilitas umum: path proyek, seed, dan penyimpanan JSON."""
import json
import os
import random

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "ml-100k")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUT_DIR, "logs")

for _d in (PROCESSED_DIR, OUT_DIR, FIG_DIR, CKPT_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Membuat eksperimen dapat direproduksi (deterministik di CPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
