# Sistem Rekomendasi Film Menggunakan Neural Network

Project Kelompok 11, Kecerdasan Buatan (TIF701).
Metode: **Neural Collaborative Filtering** (GMF, MLP, NeuMF; He dkk., 2017) dengan PyTorch, dataset **MovieLens 100K**.

## Ringkasan
- **Masalah**: merekomendasikan film yang kemungkinan ditonton seorang pengguna berdasarkan riwayat rating.
- **Data**: MovieLens 100K (943 user, 1.682 film, 100.000 rating). Rating diubah menjadi interaksi implisit (1 = pernah dirating).
- **Split**: leave-one-out berbasis waktu. Interaksi terakhir tiap user = test, kedua terakhir = validation, sisanya = training.
- **Evaluasi**: setiap item test diranking bersama 99 film yang belum ditonton. Metriknya HR@K, NDCG@K, dan MRR, ditambah full-ranking, coverage, metrik klasifikasi, dan confusion matrix.
- **Pembanding**: Random, Most Popular, GMF, MLP, NeuMF, dan NeuMF pre-trained.

## Hasil (data test, 943 user)
Konfigurasi yang dipilih dari data validation: 16 faktor laten dan 8 negatif per positif. Adam lr 0.001, batch 256, early stopping (patience 5).
Model utama yang dipilih berdasarkan validation: **NeuMF**.

| Model | HR@10 | NDCG@10 | MRR | HR@10 full-ranking | Coverage@10 |
|---|---|---|---|---|---|
| Random | 0.0870 | 0.0435 | 0.0540 | 0.0053 | 99.6% |
| Most Popular | 0.3150 | 0.1615 | 0.1416 | 0.0498 | 5.4% |
| GMF | 0.6002 | 0.3226 | 0.2567 | 0.0838 | 41.8% |
| MLP | 0.5387 | 0.2899 | 0.2360 | 0.0668 | 41.4% |
| NeuMF | 0.5832 | 0.3214 | 0.2614 | 0.0891 | 42.3% |
| NeuMF (pre-trained) | 0.5864 | 0.3208 | 0.2592 | 0.0838 | 47.3% |

Di data test, GMF sedikit lebih tinggi daripada NeuMF, tetapi selisihnya masih di dalam variasi antar-seed. Penjelasan lengkap ada di laporan Bab 6.


## Cara menjalankan
```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # bila belum ada PyTorch

python src/download_data.py          # 1. unduh dataset dari GroupLens
python src/data.py                   # 2. pra-pemrosesan + split (data/processed/)
python src/run_experiments.py        # 3. tuning (validation) + training model final (~1-2 jam di CPU)
python src/evaluate.py               # 4. evaluasi sekali pada data TEST
python src/figures.py                # 5. grafik -> outputs/figures/
python src/build_report.py           # 6. (opsional) laporan DOCX/PDF -> laporan/ (butuh Template-Laporan-Makalah.docx di root)

python src/recommend.py --user 1 --k 10   # demo rekomendasi di terminal
streamlit run app.py                      # demo antarmuka web
```
Training satu model saja: `python src/train.py --model neumf --factors 32 --num_neg 4 --tag coba`

## Struktur
```
src/download_data.py   unduh MovieLens 100K
src/data.py            pra-pemrosesan, split leave-one-out, negative sampling
src/models.py          GMF, MLP, NeuMF (PyTorch)
src/train.py           training + early stopping (NDCG@10 validation)
src/run_experiments.py semua skenario eksperimen (resume otomatis)
src/metrics.py         HR@K, NDCG@K, MRR, metrik klasifikasi
src/evaluate.py        evaluasi test, baseline, analisis kesalahan
src/figures.py         grafik EDA, kurva training, hasil, diagram
src/recommend.py       inferensi Top-N
src/build_report.py    penyusun laporan DOCX -> PDF
app.py                 demo Streamlit
outputs/               log, checkpoint, hasil (results.json), grafik
laporan/               laporan akhir
```

## Reproducibility
- Seed 42 untuk semua split dan sampling. Model final juga dilatih dengan seed 43 dan 44.
- Kandidat negatif untuk evaluasi disimpan di `data/processed/splits.npz`.
- Konfigurasi terpilih ada di `outputs/selected_config.json`, dan konfigurasi tiap run ada di `outputs/logs/*.json`.
- Data test hanya dipakai di `src/evaluate.py`.

## Dataset & lisensi
F. M. Harper & J. A. Konstan (2015). *The MovieLens Datasets: History and Context*. ACM TiiS 5(4). doi:10.1145/2827872.
Dataset hanya boleh dipakai untuk penelitian non-komersial dan **tidak boleh diredistribusi**, jadi dataset tidak disertakan di repositori. Gunakan `src/download_data.py` untuk mengunduhnya.
