"""Menjalankan seluruh skenario eksperimen secara berurutan (dapat dilanjutkan/resume).

Tahap 1 : Tuning jumlah faktor laten NeuMF (8, 16, 32, 64) -> dipilih via NDCG@10 VALIDATION.
Tahap 2 : Tuning rasio negative sampling (1, 4, 8) pada faktor terbaik.
Tahap 3 : Model final GMF, MLP, NeuMF dengan konfigurasi terbaik, masing-masing 3 seed.
Tahap 4 : NeuMF dengan pre-training (inisialisasi dari GMF & MLP seed 42).
Data TEST sama sekali tidak dipakai di skrip ini (hanya di evaluate.py).

    python src/run_experiments.py --workers 4
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import torch

from common import LOG_DIR, load_json, save_json, OUT_DIR

SEEDS = [42, 43, 44]


def _run(job):
    torch.set_num_threads(job.pop("_threads"))
    tag = job.pop("_tag")
    log = os.path.join(LOG_DIR, f"{tag}.json")
    if os.path.exists(log):
        print(f"[skip] {tag} sudah ada")
        return load_json(log)
    from train import train_model
    _, info = train_model(job, tag=tag)
    return info


def run_wave(jobs, workers, threads):
    for tag, cfg in jobs:
        cfg.update(_tag=tag, _threads=threads)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_run, [c for _, c in jobs]))
    return {tag: r for (tag, _), r in zip(jobs, results)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    base = {"epochs": a.epochs, "patience": 5, "lr": 1e-3, "batch_size": 256}

    # Tahap 1: jumlah faktor
    jobs = [(f"tune_neumf_f{f}_neg4", {**base, "model": "neumf", "factors": f, "num_neg": 4})
            for f in (8, 16, 32, 64)]
    r1 = run_wave(jobs, a.workers, a.threads)
    best_f = max([8, 16, 32, 64], key=lambda f: r1[f"tune_neumf_f{f}_neg4"]["best_val_NDCG@10"])
    print(f">> faktor terbaik (validation): {best_f}")

    # Tahap 2: rasio negatif
    jobs = [(f"tune_neumf_f{best_f}_neg{n}", {**base, "model": "neumf", "factors": best_f, "num_neg": n})
            for n in (1, 8)]
    r2 = run_wave(jobs, a.workers, a.threads)
    r2[f"tune_neumf_f{best_f}_neg4"] = r1[f"tune_neumf_f{best_f}_neg4"]
    best_n = max([1, 4, 8], key=lambda n: r2[f"tune_neumf_f{best_f}_neg{n}"]["best_val_NDCG@10"])
    print(f">> rasio negatif terbaik (validation): {best_n}")

    # Tahap 3: model final x 3 seed
    final = {**base, "factors": best_f, "num_neg": best_n}
    jobs = []
    for m in ("gmf", "mlp", "neumf"):
        for s in SEEDS:
            tag = f"final_{m}" if s == 42 else f"final_{m}_s{s}"
            jobs.append((tag, {**final, "model": m, "seed": s}))
    run_wave(jobs, a.workers, a.threads)

    # Tahap 4: NeuMF dengan pre-training (He dkk. 2017), learning rate lebih kecil
    run_wave([("final_neumf_pre", {**final, "model": "neumf", "pretrain": True, "lr": 1e-4,
                                   "pretrain_gmf": "final_gmf.pt", "pretrain_mlp": "final_mlp.pt"})],
             1, a.workers * a.threads)

    save_json({"best_factors": best_f, "best_num_neg": best_n, "final_config": final,
               "seeds": SEEDS}, os.path.join(OUT_DIR, "selected_config.json"))
    print("Selesai. Jalankan: python src/evaluate.py")


if __name__ == "__main__":
    main()
