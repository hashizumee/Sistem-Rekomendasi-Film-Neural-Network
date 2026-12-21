"""Demo antarmuka web sistem rekomendasi film.

    streamlit run app.py
"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from data import build_splits, load_raw  # noqa: E402
from evaluate import load_model  # noqa: E402
from recommend import recommend  # noqa: E402

MODELS = {"NeuMF": "final_neumf", "NeuMF (pre-trained)": "final_neumf_pre",
          "GMF": "final_gmf", "MLP": "final_mlp"}


@st.cache_resource
def resources():
    splits = build_splits()
    _, items = load_raw()
    return splits, items


@st.cache_resource
def get_model(tag):
    return load_model(tag)[0]


st.set_page_config(page_title="Rekomendasi Film NCF", layout="wide")
st.title("Sistem Rekomendasi Film — Neural Collaborative Filtering")
st.caption("Dataset: MovieLens 100K (GroupLens Research). Model dilatih dengan PyTorch.")

splits, items = resources()
c1, c2, c3 = st.columns(3)
user = c1.selectbox("ID pengguna", splits.user_ids.tolist())
k = c2.slider("Jumlah rekomendasi (Top-N)", 5, 20, 10)
name = c3.selectbox("Model", list(MODELS))

recs, history, test_title, hit = recommend(int(user), k, splits=splits, items=items,
                                           model=get_model(MODELS[name]))
left, right = st.columns(2)
left.subheader("Riwayat (rating tertinggi)")
left.dataframe(history, hide_index=True, width="stretch")
right.subheader(f"Top-{k} rekomendasi")
right.dataframe(recs.drop(columns="item"), hide_index=True, width="stretch")
st.info(f"Film yang benar-benar ditonton user berikutnya (data test): **{test_title}** — "
        f"{'masuk' if hit else 'tidak masuk'} Top-{k}.")
