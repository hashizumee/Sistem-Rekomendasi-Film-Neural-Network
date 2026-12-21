"""Demonstrasi inferensi: rekomendasi Top-N film untuk seorang pengguna.

    python src/recommend.py --user 1 --k 10
    python src/recommend.py --user 1 --k 10 --model final_gmf
"""
import argparse

import numpy as np

from data import build_splits, load_raw
from evaluate import load_model
from train import score_pairs


def recommend(user_id, k=10, tag="final_neumf", include_holdout=False, splits=None, items=None, model=None):
    splits = splits or build_splits()
    if items is None:
        _, items = load_raw()
    if model is None:
        model, _ = load_model(tag)
    items = items.set_index("item").loc[splits.item_ids].reset_index()
    u = int(np.where(splits.user_ids == user_id)[0][0])
    probs = score_pairs(model, np.array([u]), np.arange(splits.n_items)[None, :])[0]
    seen = splits.train_mat[u].copy()
    if not include_holdout:  # film validation juga dianggap sudah ditonton
        seen[splits.val[u, 1]] = True
    probs[seen] = -1
    top = np.argsort(-probs, kind="stable")[:k]
    recs = items.iloc[top][["item", "title", "genres"]].copy()
    recs.insert(0, "rank", np.arange(1, k + 1))
    recs["score"] = probs[top].round(4)
    test_item = splits.test[u, 1]
    hist = splits.train[splits.train[:, 0] == u]
    hist = hist[np.argsort(-hist[:, 2], kind="stable")][:10]  # rating tertinggi
    history = items.iloc[hist[:, 1]][["title", "genres"]].assign(rating=hist[:, 2])
    return recs, history, items.title.iloc[test_item], int(test_item in top)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--user", type=int, default=1)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--model", default="final_neumf")
    a = p.parse_args()
    recs, history, test_title, hit = recommend(a.user, a.k, a.model)
    print(f"\n=== Riwayat user {a.user} (rating tertinggi di data training) ===")
    print(history.to_string(index=False))
    print(f"\n=== Top-{a.k} rekomendasi ({a.model}) ===")
    print(recs.to_string(index=False))
    print(f"\nFilm yang sebenarnya ditonton berikutnya (data test): {test_title}"
          f" -> {'MASUK' if hit else 'tidak masuk'} Top-{a.k}")


if __name__ == "__main__":
    main()
