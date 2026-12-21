"""Evaluasi akhir pada data TEST (dijalankan sekali setelah semua training selesai).

Menghasilkan:
- outputs/results.json            : seluruh metrik (sampled, full-ranking, klasifikasi, analisis)
- outputs/test_metrics_table.csv  : tabel ringkas perbandingan model
- outputs/per_user_ranks.csv      : rank item test per user (untuk analisis kesalahan)
"""
import glob
import os

import numpy as np
import pandas as pd
import torch

from common import CKPT_DIR, LOG_DIR, OUT_DIR, SEED, load_json, save_json
from data import build_splits, load_raw
from metrics import classification_metrics, ranking_metrics, ranks_from_scores
from models import build_model
from train import score_pairs

MODEL_NAMES = {"final_gmf": "GMF", "final_mlp": "MLP", "final_neumf": "NeuMF",
               "final_neumf_pre": "NeuMF (pre-trained)"}


def load_model(tag):
    ck = torch.load(os.path.join(CKPT_DIR, f"{tag}.pt"))
    cfg = ck["config"]
    m = build_model(cfg["model"], ck["n_users"], ck["n_items"], factors=cfg["factors"],
                    dropout=cfg["dropout"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, cfg


def full_scores(splits, scorer):
    """Skor seluruh film untuk setiap user [n_users, n_items]."""
    users = np.arange(splits.n_users)
    items = np.tile(np.arange(splits.n_items), (splits.n_users, 1))
    return scorer(users, items)


def full_ranking(splits, S, rng):
    """Rank item test di antara SEMUA film yang belum pernah dilihat di train/val."""
    mask = splits.train_mat.copy()
    mask[splits.val[:, 0], splits.val[:, 1]] = True
    S = np.where(mask, -np.inf, S)
    u, t = splits.test[:, 0], splits.test[:, 1]
    pos = S[u, t][:, None]
    higher = (S[u] > pos).sum(1)
    ties = (S[u] == pos).sum(1) - 1
    ranks = higher + np.floor(rng.random(len(u)) * (ties + 1)).astype(int)
    top10 = np.argsort(-S, axis=1, kind="stable")[:, :10]
    return ranks, top10


def main():
    splits = build_splits()
    _, items = load_raw()
    titles = items.set_index("item").loc[splits.item_ids]
    users, cand = splits.candidates("test")
    pop = splits.train_mat.sum(0).astype(float)  # popularitas film di data training
    rng = np.random.default_rng(SEED)

    scorers = {
        "Random": lambda u, it: np.random.default_rng(SEED).random(it.shape),
        "Most Popular": lambda u, it: pop[it],
    }
    for tag in MODEL_NAMES:
        if os.path.exists(os.path.join(CKPT_DIR, f"{tag}.pt")):
            model, _ = load_model(tag)
            scorers[MODEL_NAMES[tag]] = (lambda mm: lambda u, it: score_pairs(mm, u, it))(model)

    results, per_user, top10s = {}, {"user_id": splits.user_ids[users]}, {}
    for name, scorer in scorers.items():
        S_cand = scorer(users, cand)
        r_s = ranks_from_scores(S_cand, rng)
        r_f, top10 = full_ranking(splits, full_scores(splits, scorer), rng)
        res = {"sampled": ranking_metrics(r_s), "full": ranking_metrics(r_f)}
        if name not in ("Random", "Most Popular"):
            res["classification"] = classification_metrics(S_cand)
        rec_items = np.unique(top10)
        res["coverage@10"] = float(len(rec_items) / splits.n_items)
        res["avg_pop_top10"] = float(pop[top10].mean())
        results[name] = res
        per_user[f"rank_{name}"] = r_s
        per_user[f"fullrank_{name}"] = r_f
        top10s[name] = top10
        print(f"{name:22s} HR@10={res['sampled']['HR@10']:.4f} NDCG@10={res['sampled']['NDCG@10']:.4f} "
              f"| full HR@10={res['full']['HR@10']:.4f}")

    # Variasi antar-seed (mean ± std) untuk model neural
    seeds = {}
    for base, name in [("final_gmf", "GMF"), ("final_mlp", "MLP"), ("final_neumf", "NeuMF")]:
        vals = []
        for p in sorted(glob.glob(os.path.join(CKPT_DIR, f"{base}.pt")) +
                        glob.glob(os.path.join(CKPT_DIR, f"{base}_s*.pt"))):
            m, _ = load_model(os.path.basename(p)[:-3])
            vals.append(ranking_metrics(ranks_from_scores(score_pairs(m, users, cand),
                                                          np.random.default_rng(SEED))))
        if vals:
            seeds[name] = {k: {"mean": float(np.mean([v[k] for v in vals])),
                               "std": float(np.std([v[k] for v in vals], ddof=0)),
                               "n": len(vals)} for k in vals[0]}

    # Model utama dipilih berdasarkan NDCG@10 VALIDATION (bukan test)
    val_scores = {MODEL_NAMES[t]: load_json(os.path.join(LOG_DIR, f"{t}.json"))["best_val_NDCG@10"]
                  for t in MODEL_NAMES if os.path.exists(os.path.join(LOG_DIR, f"{t}.json"))}
    main_model = max(val_scores, key=val_scores.get)

    # Analisis kesalahan: performa per kelompok aktivitas user & popularitas film test
    df = pd.DataFrame(per_user)
    df["n_train"] = splits.train_mat.sum(1)[users]
    df["test_item_pop"] = pop[splits.test[:, 1]]
    df["test_title"] = titles.title.values[splits.test[:, 1]]
    df["user_group"] = pd.qcut(df.n_train, 4, labels=["Q1 (paling sedikit)", "Q2", "Q3", "Q4 (paling aktif)"])
    df["item_group"] = pd.cut(df.test_item_pop, [-1, 10, 50, 150, 1000],
                              labels=["<=10", "11-50", "51-150", ">150"])
    df.to_csv(os.path.join(OUT_DIR, "per_user_ranks.csv"), index=False)
    groups = {}
    for col in ("user_group", "item_group"):
        g = df.groupby(col, observed=True)
        groups[col] = {
            "count": g.size().to_dict(),
            **{name: g[f"rank_{name}"].apply(lambda r: float((r < 10).mean())).to_dict()
               for name in ("Most Popular", main_model)},
        }

    # Contoh rekomendasi (Top-10 dari model utama, film yang belum ditonton)
    examples = []
    for uid in (1, 100, 500):
        u = int(np.where(splits.user_ids == uid)[0][0])
        examples.append({
            "user_id": uid,
            "n_train": int(splits.train_mat[u].sum()),
            "test_item": titles.title.values[splits.test[u, 1]],
            "test_rank_sampled": int(per_user[f"rank_{main_model}"][u]) + 1,
            "test_rank_full": int(per_user[f"fullrank_{main_model}"][u]) + 1,
            "top10": [titles.title.values[i] for i in top10s[main_model][u]],
        })

    out = {"main_model": main_model, "val_NDCG@10": val_scores, "test": results,
           "seed_variation": seeds, "groups": groups, "examples": examples,
           "n_test_users": int(len(users))}
    save_json(out, os.path.join(OUT_DIR, "results.json"))

    rows = []
    for name, r in results.items():
        rows.append({"Model": name, **{f"{k}": round(v, 4) for k, v in r["sampled"].items()},
                     "Full HR@10": round(r["full"]["HR@10"], 4),
                     "Full NDCG@10": round(r["full"]["NDCG@10"], 4),
                     "Coverage@10": round(r["coverage@10"], 4)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "test_metrics_table.csv"), index=False)
    print(f"Model utama (dipilih via validation): {main_model}")


if __name__ == "__main__":
    main()
