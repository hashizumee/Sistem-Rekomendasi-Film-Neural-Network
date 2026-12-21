"""Mengunduh dataset MovieLens 100K dari situs resmi GroupLens.

Dataset TIDAK disertakan di repositori karena lisensinya melarang
redistribusi. Jalankan:  python src/download_data.py
"""
import io
import os
import zipfile

import requests  # memakai bundle sertifikat certifi

from common import DATA_DIR

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def main():
    if os.path.exists(os.path.join(DATA_DIR, "u.data")):
        print(f"Dataset sudah ada di {DATA_DIR}")
        return
    print(f"Mengunduh {URL} ...")
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(os.path.dirname(DATA_DIR))
    print(f"Selesai. File diekstrak ke {DATA_DIR}")


if __name__ == "__main__":
    main()
