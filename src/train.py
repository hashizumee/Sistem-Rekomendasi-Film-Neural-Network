"""Training model NCF dengan early stopping berdasarkan NDCG@10 validation.

Contoh:
    python src/train.py --model neumf --factors 32 --num_neg 4 --epochs 30
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

from common import CKPT_DIR, LOG_DIR, SEED, save_json, set_seed
from data import build_splits, sample_training_epoch
from metrics import ranking_metrics, ranks_from_scores
from models import GMF, MLP, build_model, count_params

DEFAULT_CFG = {
    "model": "neumf",
    "factors": 32,
    "num_neg": 4,
    "lr": 1e-3,
    "batch_size": 256,
    "epochs": 30,
    "patience": 5,
    "weight_decay": 0.0,
    "dropout": 0.0,
    "pretrain": False,
    "pretrain_gmf": "final_gmf.pt",  # checkpoint dipakai bila --pretrain
    "pretrain_mlp": "final_mlp.pt",
    "seed": SEED,
}


@torch.no_grad()
def score_pairs(model, users, items, batch=65536):
    """Skor probabilitas untuk pasangan (user, item) sembarang bentuk."""
    model.eval()
    shape = items.shape
    u = torch.as_tensor(np.broadcast_to(users.reshape(-1, *([1] * (items.ndim - 1))), shape).ravel())
    i = torch.as_tensor(items.ravel())
    out = [torch.sigmoid(model(u[s:s + batch], i[s:s + batch])) for s in range(0, len(u), batch)]
    return torch.cat(out).numpy().reshape(shape)


def evaluate_sampled(model, splits, split="val"):
    users, cand = splits.candidates(split)
    scores = score_pairs(model, users, cand)
    return scores, ranking_metrics(ranks_from_scores(scores))


def val_loss(model, splits, n_neg=4):
    """BCE pada item positif validation + n_neg negatif tetap (rasio sama dengan training)."""
    users, cand = splits.candidates("val")
    probs = np.clip(score_pairs(model, users, cand[:, : 1 + n_neg]), 1e-7, 1 - 1e-7)
    y = np.zeros_like(probs)
    y[:, 0] = 1
    return float(-(y * np.log(probs) + (1 - y) * np.log(1 - probs)).mean())


def train_model(cfg, splits=None, tag=None, verbose=True):
    cfg = {**DEFAULT_CFG, **cfg}
    splits = splits or build_splits()
    tag = tag or f"{cfg['model']}_f{cfg['factors']}_neg{cfg['num_neg']}"
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    model = build_model(cfg["model"], splits.n_users, splits.n_items,
                        factors=cfg["factors"], dropout=cfg["dropout"])
    if cfg["pretrain"]:
        assert cfg["model"] == "neumf"
        gmf = GMF(splits.n_users, splits.n_items, cfg["factors"])
        mlp = MLP(splits.n_users, splits.n_items, cfg["factors"])
        gmf.load_state_dict(torch.load(os.path.join(CKPT_DIR, cfg["pretrain_gmf"]))["state_dict"])
        mlp.load_state_dict(torch.load(os.path.join(CKPT_DIR, cfg["pretrain_mlp"]))["state_dict"])
        model.load_pretrained(gmf, mlp)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    history, best, best_state, wait = [], -1.0, None, 0

    # Kondisi sebelum training (epoch 0) sebagai acuan
    _, m0 = evaluate_sampled(model, splits, "val")
    history.append({"epoch": 0, "train_loss": None, "val_loss": val_loss(model, splits),
                    **{f"val_{k}": v for k, v in m0.items()}, "time_s": 0.0})

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        u, i, y = (torch.as_tensor(a) for a in sample_training_epoch(splits, cfg["num_neg"], rng))
        total = 0.0
        for s in range(0, len(u), cfg["batch_size"]):
            sl = slice(s, s + cfg["batch_size"])
            opt.zero_grad()
            loss = loss_fn(model(u[sl], i[sl]), y[sl])
            loss.backward()
            opt.step()
            total += loss.item() * len(y[sl])
        _, m = evaluate_sampled(model, splits, "val")
        rec = {"epoch": epoch, "train_loss": total / len(u), "val_loss": val_loss(model, splits),
               **{f"val_{k}": v for k, v in m.items()}, "time_s": time.time() - t0}
        history.append(rec)
        if verbose:
            print(f"[{tag}] ep{epoch:02d} loss={rec['train_loss']:.4f} val_loss={rec['val_loss']:.4f} "
                  f"HR@10={m['HR@10']:.4f} NDCG@10={m['NDCG@10']:.4f} ({rec['time_s']:.1f}s)")
        if m["NDCG@10"] > best:
            best, wait, best_epoch = m["NDCG@10"], 0, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                if verbose:
                    print(f"[{tag}] early stopping (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    info = {"tag": tag, "config": cfg, "best_epoch": best_epoch, "best_val_NDCG@10": best,
            "n_params": count_params(model), "history": history}
    torch.save({"state_dict": model.state_dict(), "config": cfg,
                "n_users": splits.n_users, "n_items": splits.n_items},
               os.path.join(CKPT_DIR, f"{tag}.pt"))
    save_json(info, os.path.join(LOG_DIR, f"{tag}.json"))
    return model, info


def main():
    p = argparse.ArgumentParser()
    for k, v in DEFAULT_CFG.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k}", action="store_true")
        else:
            p.add_argument(f"--{k}", type=type(v), default=v)
    p.add_argument("--tag", default=None)
    args = vars(p.parse_args())
    tag = args.pop("tag")
    train_model(args, tag=tag)


if __name__ == "__main__":
    main()
