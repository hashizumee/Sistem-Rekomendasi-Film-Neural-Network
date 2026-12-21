"""Metrik evaluasi rekomendasi (ranking) dan metrik klasifikasi pelengkap.

Protokol utama (He dkk., 2017): setiap user punya 100 kandidat
(1 item positif yang benar-benar ditonton + 99 negatif). Model menghasilkan
skor; posisi (rank) item positif dihitung.
- HR@K   : 1 jika item positif masuk Top-K, lalu dirata-rata.
- NDCG@K : 1/log2(rank+2) jika masuk Top-K (memberi bobot posisi).
- MRR    : rata-rata 1/(rank+1).
"""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from common import SEED

KS = (5, 10, 20)


def ranks_from_scores(scores: np.ndarray, rng=None) -> np.ndarray:
    """scores [n_users, n_cand] dengan kolom 0 = positif -> rank 0-based.

    Skor yang seri dipecah secara acak (agar baseline seperti popularitas tidak
    diuntungkan oleh urutan kolom).
    """
    rng = rng or np.random.default_rng(SEED)
    pos = scores[:, :1]
    higher = (scores[:, 1:] > pos).sum(1)
    ties = (scores[:, 1:] == pos).sum(1)
    return higher + np.floor(rng.random(len(ties)) * (ties + 1)).astype(int)


def ranking_metrics(ranks: np.ndarray, ks=KS) -> dict:
    out = {}
    for k in ks:
        hit = ranks < k
        out[f"HR@{k}"] = float(hit.mean())
        out[f"NDCG@{k}"] = float(np.where(hit, 1.0 / np.log2(ranks + 2), 0.0).mean())
    out["MRR"] = float((1.0 / (ranks + 1)).mean())
    return out


def classification_metrics(scores_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Melihat masalah sebagai klasifikasi biner (positif vs negatif) pada kandidat test.

    Catatan: rasio kelas 1:99 sehingga accuracy kurang informatif.
    """
    y_true = np.zeros_like(scores_prob, dtype=int)
    y_true[:, 0] = 1
    y_true, y_prob = y_true.ravel(), scores_prob.ravel()
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
    }
