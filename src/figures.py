"""Membuat seluruh gambar untuk laporan di outputs/figures/.

    python src/figures.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from common import FIG_DIR, LOG_DIR, OUT_DIR, load_json  # noqa: E402
from data import build_splits, load_raw  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C = {"GMF": "#2a78b5", "MLP": "#e08a1e", "NeuMF": "#2e9e55", "NeuMF (pre-trained)": "#7b52ab",
     "Most Popular": "#8c8c8c", "Random": "#c9c9c9"}


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name))
    plt.close(fig)


def eda():
    ratings, items = load_raw()
    s = build_splits()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ratings.rating.value_counts().sort_index().plot.bar(ax=ax[0], color="#2a78b5")
    ax[0].set(title="Distribusi nilai rating", xlabel="Rating", ylabel="Jumlah")
    ax[0].tick_params(axis="x", rotation=0)
    per_user = ratings.groupby("user").size()
    ax[1].hist(per_user, bins=40, color="#2e9e55")
    ax[1].set(title="Jumlah rating per pengguna", xlabel="Rating per user", ylabel="Jumlah user")
    per_item = ratings.groupby("item").size().sort_values(ascending=False).values
    ax[2].plot(np.arange(1, len(per_item) + 1), per_item, color="#e08a1e")
    ax[2].set(yscale="log", title="Long-tail popularitas film", xlabel="Peringkat film", ylabel="Jumlah rating (log)")
    save(fig, "eda_distribusi.png")

    genres = items.genres.str.split(", ").explode()
    g = ratings.merge(items, on="item").genres.str.split(", ").explode().value_counts()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    g.drop("unknown", errors="ignore").plot.bar(ax=ax, color="#7b52ab")
    ax.set(title="Jumlah interaksi per genre (satu film bisa >1 genre)", ylabel="Interaksi")
    save(fig, "eda_genre.png")

    split = pd.DataFrame({"Bagian": ["Training", "Validation", "Testing"],
                          "Jumlah": [len(s.train), len(s.val), len(s.test)]})
    split.to_csv(os.path.join(OUT_DIR, "split_summary.csv"), index=False)
    stats = {"n_ratings": len(ratings), "n_users": s.n_users, "n_items": s.n_items,
             "sparsity": 1 - len(ratings) / (s.n_users * s.n_items),
             "min_per_user": int(per_user.min()), "max_per_user": int(per_user.max()),
             "median_per_user": float(per_user.median()),
             "items_le5": int((per_item <= 5).sum()), "top10pct_share":
                 float(per_item[: len(per_item) // 10].sum() / per_item.sum()),
             "rating_counts": ratings.rating.value_counts().sort_index().to_dict(),
             "ts_min": str(pd.to_datetime(ratings.ts.min(), unit="s").date()),
             "ts_max": str(pd.to_datetime(ratings.ts.max(), unit="s").date()),
             "n_genres": int(genres.nunique())}
    pd.Series(stats).to_json(os.path.join(OUT_DIR, "dataset_stats.json"), indent=2)


def curves():
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for tag, name in [("final_gmf", "GMF"), ("final_mlp", "MLP"), ("final_neumf", "NeuMF"),
                      ("final_neumf_pre", "NeuMF (pre-trained)")]:
        h = pd.DataFrame(load_json(os.path.join(LOG_DIR, f"{tag}.json"))["history"])
        ht = h[h.epoch > 0]
        ax[0].plot(ht.epoch, ht.train_loss, "-", color=C[name], label=f"{name} train")
        ax[0].plot(h.epoch, h.val_loss, "--", color=C[name], label=f"{name} val")
        ax[1].plot(h.epoch, h["val_HR@10"], color=C[name], label=name)
        ax[2].plot(h.epoch, h["val_NDCG@10"], color=C[name], label=name)
    ax[0].set(title="Loss BCE (garis putus = validation)", xlabel="Epoch", ylabel="Loss")
    ax[1].set(title="HR@10 validation", xlabel="Epoch")
    ax[2].set(title="NDCG@10 validation", xlabel="Epoch")
    ax[0].legend(fontsize=7, ncol=2)
    ax[2].legend(fontsize=8)
    save(fig, "kurva_training.png")


def tuning():
    sel = load_json(os.path.join(OUT_DIR, "selected_config.json"))
    bf = sel["best_factors"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for a, xs, fmt, xl in [(ax[0], [8, 16, 32, 64], "tune_neumf_f{}_neg4", "Jumlah faktor laten (neg=4)"),
                           (ax[1], [1, 4, 8], "tune_neumf_f%d_neg{}" % bf, f"Rasio negatif (faktor={bf})")]:
        hr = [load_json(os.path.join(LOG_DIR, fmt.format(x) + ".json")) for x in xs]
        best = [max(r["history"], key=lambda e: e["val_NDCG@10"]) for r in hr]
        idx = np.arange(len(xs))
        a.bar(idx - 0.2, [b["val_HR@10"] for b in best], 0.4, label="HR@10", color="#2a78b5")
        a.bar(idx + 0.2, [b["val_NDCG@10"] for b in best], 0.4, label="NDCG@10", color="#2e9e55")
        for j, b in enumerate(best):
            a.text(j - 0.2, b["val_HR@10"] + 0.01, f"{b['val_HR@10']:.3f}", ha="center", fontsize=7)
            a.text(j + 0.2, b["val_NDCG@10"] + 0.01, f"{b['val_NDCG@10']:.3f}", ha="center", fontsize=7)
        a.set(xticks=idx, xticklabels=xs, xlabel=xl, ylim=(0, 0.85), title="Tuning NeuMF (data validation)")
        a.legend(fontsize=8)
    save(fig, "tuning.png")


def results():
    r = load_json(os.path.join(OUT_DIR, "results.json"))
    names = list(r["test"].keys())
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    for a, key in [(ax[0], "HR@10"), (ax[1], "NDCG@10")]:
        vals = [r["test"][n]["sampled"][key] for n in names]
        err = [r["seed_variation"].get(n, {}).get(key, {}).get("std", 0) for n in names]
        a.bar(names, vals, yerr=err, capsize=3, color=[C[n] for n in names])
        for j, v in enumerate(vals):
            a.text(j, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
        a.set(title=f"{key} pada data TEST (1 positif + 99 negatif)", ylim=(0, 0.85))
        a.tick_params(axis="x", rotation=20)
    save(fig, "perbandingan_test.png")

    df = pd.read_csv(os.path.join(OUT_DIR, "per_user_ranks.csv"))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ks = np.arange(1, 21)
    for n in names:
        ax.plot(ks, [(df[f"rank_{n}"] < k).mean() for k in ks], marker=".", color=C[n], label=n)
    ax.set(title="HR@K pada data test untuk berbagai K", xlabel="K", ylabel="HR@K", xticks=[1, 5, 10, 15, 20])
    ax.legend(fontsize=8)
    save(fig, "hr_at_k.png")

    main = r["main_model"]
    cm = np.array(r["test"][main]["classification"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Pred. tidak", "Pred. ditonton"],
           yticklabels=["Aktual tidak", "Aktual ditonton"], title=f"Confusion matrix {main} (thr 0,5)")
    save(fig, "confusion_matrix.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for a, col, title in [(ax[0], "user_group", "HR@10 per kelompok aktivitas user"),
                          (ax[1], "item_group", "HR@10 per popularitas film test (jml interaksi)")]:
        g = r["groups"][col]
        labels = list(g["count"].keys())
        idx = np.arange(len(labels))
        a.bar(idx - 0.2, [g["Most Popular"][lb] for lb in labels], 0.4, color=C["Most Popular"], label="Most Popular")
        a.bar(idx + 0.2, [g[main][lb] for lb in labels], 0.4, color=C[main], label=main)
        a.set(xticks=idx, xticklabels=[f"{lb}\n(n={g['count'][lb]})" for lb in labels], title=title, ylim=(0, 1))
        a.legend(fontsize=8)
    save(fig, "analisis_kelompok.png")


def box(ax, x, y, w, h, text, color, fs=8.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
                                fc=color, ec="#333333", lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color="#333333"))


def diagrams():
    neg = load_json(os.path.join(OUT_DIR, "selected_config.json"))["best_num_neg"]
    # Diagram alur sistem
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set(xlim=(0, 12), ylim=(0, 3.2))
    ax.axis("off")
    steps = [("MovieLens 100K\n(u.data, u.item)", "#dbe9f6"),
             ("Pra-pemrosesan\nrating → implisit\nreindeks ID", "#dbe9f6"),
             ("Split leave-one-out\n(waktu): train /\nval / test", "#fde9d0"),
             (f"Negative sampling\ntrain: {neg} neg/positif\nval/test: 99 neg", "#fde9d0"),
             ("Training NeuMF\n(BCE + Adam)\nearly stop val", "#d6f0de"),
             ("Evaluasi TEST\nHR@K, NDCG@K,\nMRR, full-ranking", "#e8def5"),
             ("Rekomendasi\nTop-N film\n(CLI / Streamlit)", "#e8def5")]
    xs = np.linspace(0.85, 11.15, len(steps))
    for k, ((t, c), x) in enumerate(zip(steps, xs)):
        box(ax, x, 1.6, 1.5, 1.35, t, c)
        if k:
            arrow(ax, xs[k - 1] + 0.76, 1.6, x - 0.76, 1.6)
    ax.text(xs[4], 0.45, "Tuning hyperparameter hanya memakai data validation", ha="center", fontsize=8, style="italic")
    save(fig, "diagram_alur_sistem.png")

    # Diagram arsitektur NeuMF
    sel = load_json(os.path.join(OUT_DIR, "selected_config.json"))
    f = sel["best_factors"]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set(xlim=(0, 10), ylim=(0, 10.4))
    ax.axis("off")
    box(ax, 2.5, 0.6, 2.6, 0.7, f"User ID (one-hot, 943)", "#eeeeee")
    box(ax, 7.5, 0.6, 2.6, 0.7, f"Movie ID (one-hot, 1682)", "#eeeeee")
    box(ax, 1.4, 2.0, 2.2, 0.7, f"GMF user emb. ({f})", "#dbe9f6")
    box(ax, 3.7, 2.0, 2.2, 0.7, f"MLP user emb. ({f})", "#fde9d0")
    box(ax, 6.3, 2.0, 2.2, 0.7, f"GMF movie emb. ({f})", "#dbe9f6")
    box(ax, 8.6, 2.0, 2.2, 0.7, f"MLP movie emb. ({f})", "#fde9d0")
    for x in (1.4, 3.7):
        arrow(ax, 2.5, 0.95, x, 1.65)
    for x in (6.3, 8.6):
        arrow(ax, 7.5, 0.95, x, 1.65)
    box(ax, 2.2, 4.2, 2.8, 0.8, f"GMF layer\nperkalian elemen  p ⊙ q ({f})", "#dbe9f6")
    arrow(ax, 1.4, 2.35, 2.0, 3.8)
    arrow(ax, 6.3, 2.35, 2.6, 3.8)
    mlp = [f"Concatenation ({2 * f})", f"Dense {2 * f} + ReLU", f"Dense {f} + ReLU", f"Dense {f // 2} + ReLU"]
    for k, t in enumerate(mlp):
        box(ax, 7.0, 3.3 + 1.0 * k, 3.0, 0.65, t, "#fde9d0")
        if k:
            arrow(ax, 7.0, 3.3 + 1.0 * (k - 1) + 0.33, 7.0, 3.3 + 1.0 * k - 0.33)
    arrow(ax, 3.7, 2.35, 6.2, 2.97)
    arrow(ax, 8.6, 2.35, 7.6, 2.97)
    box(ax, 4.6, 7.6, 3.6, 0.7, f"NeuMF layer: concat ({f} + {f // 2})", "#d6f0de")
    arrow(ax, 2.2, 4.6, 4.0, 7.25)
    arrow(ax, 7.0, 6.63, 5.2, 7.25)
    box(ax, 4.6, 8.8, 3.6, 0.7, "Dense 1 + Sigmoid  →  ŷ_ui", "#d6f0de")
    arrow(ax, 4.6, 7.95, 4.6, 8.45)
    box(ax, 4.6, 9.9, 4.8, 0.6, "Loss: Binary Cross-Entropy terhadap y_ui ∈ {0,1}", "#ffffff")
    arrow(ax, 4.6, 9.15, 4.6, 9.6)
    ax.text(0.2, 6.2, "Jalur GMF\n(interaksi linear)", color="#2a78b5", fontsize=9)
    ax.text(8.6, 6.9, "Jalur MLP\n(interaksi non-linear)", color="#b5651d", fontsize=9)
    save(fig, "arsitektur_neumf.png")


if __name__ == "__main__":
    eda()
    diagrams()
    curves()
    tuning()
    results()
    print(f"Gambar disimpan di {FIG_DIR}")
