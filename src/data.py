"""Pemuatan data MovieLens 100K, pembagian leave-one-out, dan negative sampling.

Alur:
1. Rating eksplisit (1-5) diubah menjadi umpan balik implisit:
   setiap pasangan (user, film) yang pernah dirating = interaksi positif (1).
2. Pembagian leave-one-out berbasis waktu per pengguna:
   - interaksi TERAKHIR  -> test
   - interaksi KEDUA TERAKHIR -> validation
   - sisanya -> training
   Pembagian berdasarkan waktu mencegah model "melihat masa depan".
3. Untuk validation/test, setiap item positif dipasangkan dengan 99 film yang
   TIDAK pernah ditonton user (seed tetap) -> 100 kandidat yang diranking.
4. Untuk training, negatif diambil ulang setiap epoch HANYA dari film yang tidak
   ada di data training user (tidak memakai informasi validation/test).
"""
import os

import numpy as np
import pandas as pd

from common import DATA_DIR, PROCESSED_DIR, SEED, load_json, save_json

N_EVAL_NEG = 99


def load_raw():
    ratings = pd.read_csv(os.path.join(DATA_DIR, "u.data"), sep="\t",
                          names=["user", "item", "rating", "ts"])
    genres = pd.read_csv(os.path.join(DATA_DIR, "u.genre"), sep="|",
                         names=["genre", "gid"]).dropna()["genre"].tolist()
    cols = ["item", "title", "release", "video_release", "url"] + genres
    items = pd.read_csv(os.path.join(DATA_DIR, "u.item"), sep="|", names=cols,
                        encoding="latin-1")
    items["genres"] = items[genres].apply(
        lambda r: ", ".join(g for g in genres if r[g] == 1), axis=1)
    items = items[["item", "title", "release", "genres"]]
    return ratings, items


def build_splits(force: bool = False):
    """Membangun dan menyimpan split ke data/processed (sekali, deterministik)."""
    path = os.path.join(PROCESSED_DIR, "splits.npz")
    meta_path = os.path.join(PROCESSED_DIR, "meta.json")
    if os.path.exists(path) and not force:
        return load_splits()

    ratings, items = load_raw()
    # Reindeks ID ke 0..n-1 untuk lapisan embedding
    user_ids = np.sort(ratings.user.unique())
    item_ids = np.sort(items.item.unique())
    u2idx = {u: i for i, u in enumerate(user_ids)}
    i2idx = {it: i for i, it in enumerate(item_ids)}
    ratings["u"] = ratings.user.map(u2idx)
    ratings["i"] = ratings.item.map(i2idx)

    # Urut waktu; jika timestamp sama, urut berdasarkan ID film (deterministik)
    ratings = ratings.sort_values(["u", "ts", "i"], kind="mergesort")
    ratings["rank_from_last"] = ratings.groupby("u").cumcount(ascending=False)
    test = ratings[ratings.rank_from_last == 0]
    val = ratings[ratings.rank_from_last == 1]
    train = ratings[ratings.rank_from_last >= 2]

    n_users, n_items = len(user_ids), len(item_ids)
    rng = np.random.default_rng(SEED)
    seen = np.zeros((n_users, n_items), dtype=bool)
    seen[ratings.u.values, ratings.i.values] = True  # seluruh riwayat user

    def sample_eval_negs(df):
        negs = np.zeros((len(df), N_EVAL_NEG), dtype=np.int64)
        for row, u in enumerate(df.u.values):
            pool = np.flatnonzero(~seen[u])
            negs[row] = rng.choice(pool, N_EVAL_NEG, replace=False)
        return negs

    val = val.sort_values("u")
    test = test.sort_values("u")
    np.savez_compressed(
        path,
        train=train[["u", "i", "rating", "ts"]].values.astype(np.int64),
        val=val[["u", "i", "rating", "ts"]].values.astype(np.int64),
        test=test[["u", "i", "rating", "ts"]].values.astype(np.int64),
        val_negs=sample_eval_negs(val),
        test_negs=sample_eval_negs(test),
    )
    save_json({"n_users": int(n_users), "n_items": int(n_items),
               "user_ids": user_ids.tolist(), "item_ids": item_ids.tolist()},
              meta_path)
    return load_splits()


class Splits:
    def __init__(self, z, meta):
        self.train = z["train"]
        self.val = z["val"]
        self.test = z["test"]
        self.val_negs = z["val_negs"]
        self.test_negs = z["test_negs"]
        self.n_users = meta["n_users"]
        self.n_items = meta["n_items"]
        self.user_ids = np.array(meta["user_ids"])
        self.item_ids = np.array(meta["item_ids"])
        # Matriks interaksi training (dipakai untuk negative sampling & masking)
        self.train_mat = np.zeros((self.n_users, self.n_items), dtype=bool)
        self.train_mat[self.train[:, 0], self.train[:, 1]] = True

    def candidates(self, split: str):
        """Kandidat evaluasi [n_users, 100]; kolom 0 = item positif."""
        pos = (self.val if split == "val" else self.test)
        negs = self.val_negs if split == "val" else self.test_negs
        users = pos[:, 0]
        cand = np.concatenate([pos[:, 1:2], negs], axis=1)
        return users, cand


def load_splits():
    z = np.load(os.path.join(PROCESSED_DIR, "splits.npz"))
    meta = load_json(os.path.join(PROCESSED_DIR, "meta.json"))
    return Splits(z, meta)


def sample_training_epoch(splits: Splits, num_neg: int, rng: np.random.Generator):
    """Membuat data satu epoch: setiap positif training + num_neg negatif acak."""
    users = splits.train[:, 0]
    items = splits.train[:, 1]
    n = len(users)
    neg_u = np.repeat(users, num_neg)
    neg_i = rng.integers(0, splits.n_items, size=n * num_neg)
    # Tolak (resample) negatif yang ternyata ada di data training user
    bad = splits.train_mat[neg_u, neg_i]
    while bad.any():
        neg_i[bad] = rng.integers(0, splits.n_items, size=bad.sum())
        bad = splits.train_mat[neg_u, neg_i]
    u = np.concatenate([users, neg_u])
    i = np.concatenate([items, neg_i])
    y = np.concatenate([np.ones(n, dtype=np.float32), np.zeros(n * num_neg, dtype=np.float32)])
    perm = rng.permutation(len(u))
    return u[perm], i[perm], y[perm]


if __name__ == "__main__":
    s = build_splits(force=True)
    print(f"users={s.n_users} items={s.n_items} train={len(s.train)} "
          f"val={len(s.val)} test={len(s.test)}")
