from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.sparse import load_npz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_API_URL = "http://localhost:7071/api/recommend"
API_URL = os.environ.get("RECSYS_API_URL", DEFAULT_API_URL)
ARTICLES_METADATA_PATH = PROJECT_ROOT / "data" / "articles_metadata.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "azure_function" / "artifacts"
USER_ID_MAP_PATH = ARTIFACTS_DIR / "user_id_map.json"
USER_SEEN_PATH = ARTIFACTS_DIR / "user_seen.npz"
USER_FACTORS_PATH = ARTIFACTS_DIR / "als_user_factors.npy"
ITEM_FACTORS_PATH = ARTIFACTS_DIR / "als_item_factors.npy"
ARTICLES_EMBEDDINGS_PICKLE = PROJECT_ROOT / "data" / "articles_embeddings.pickle"

@st.cache_data
def load_articles_metadata() -> pd.DataFrame | None:
    if not ARTICLES_METADATA_PATH.exists():
        return None
    df = pd.read_csv(ARTICLES_METADATA_PATH)
    df["created_at"] = pd.to_datetime(df["created_at_ts"], unit="ms", errors="coerce")
    return df

@st.cache_data
def load_known_users() -> list[int]:
    if not USER_ID_MAP_PATH.exists():
        return []
    with open(USER_ID_MAP_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    return sorted(int(k) for k in mapping.keys())

@st.cache_data
def load_user_id_map() -> dict[int, int]:
    if not USER_ID_MAP_PATH.exists():
        return {}
    with open(USER_ID_MAP_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    return {int(k): int(v) for k, v in mapping.items()}

@st.cache_resource
def load_user_seen():
    if not USER_SEEN_PATH.exists():
        return None
    return load_npz(USER_SEEN_PATH)

@st.cache_resource
def load_embeddings() -> np.ndarray | None:
    """
    Charge les embeddings d'articles
    """
    if ARTICLES_EMBEDDINGS_PICKLE.exists():
        import pickle
        with open(ARTICLES_EMBEDDINGS_PICKLE, "rb") as f:
            return np.asarray(pickle.load(f), dtype=np.float32)

    if ITEM_FACTORS_PATH.exists():
        return np.load(ITEM_FACTORS_PATH)
    return None

def call_api(user_id: int, top_k: int = 5) -> dict:
    response = requests.get(
        API_URL, params={"user_id": user_id, "top_k": top_k}, timeout=30,
    )
    response.raise_for_status()
    return response.json()

def get_user_history(user_id: int, user_id_map: dict, user_seen, n_last: int = 10):
    """
    Retourne les article_ids vus par l'user (les n_last derniers).
    """
    if user_seen is None or user_id_map is None:
        return np.array([], dtype=np.int64)
    row_idx = user_id_map.get(user_id)
    if row_idx is None:
        return np.array([], dtype=np.int64)
    return user_seen[row_idx].indices.astype(np.int64)[-n_last:]

def cosine_sim_matrix(vec_a: np.ndarray, vec_b: np.ndarray) -> np.ndarray:
    """
    Matrice de similarité cosinus entre 2 ensembles de vecteurs.
    """
    a_norm = vec_a / np.linalg.norm(vec_a, axis=1, keepdims=True).clip(min=1e-12)
    b_norm = vec_b / np.linalg.norm(vec_b, axis=1, keepdims=True).clip(min=1e-12)
    return a_norm @ b_norm.T


def analyze_recos(
    recos: list[int],
    user_history: np.ndarray,
    metadata: pd.DataFrame,
    embeddings: np.ndarray,
) -> dict:
    """
    Calcule des indicateurs de qualité pour les recommandations.
    """
    if metadata is None or len(user_history) == 0:
        return {"per_reco": [], "avg_similarity": None, "shared_categories": None}

    history_meta = metadata[metadata["article_id"].isin(user_history)]
    history_cats = set(history_meta["category_id"].astype(int).tolist())

    per_reco = []
    sims_list = []
    n_known_cat = 0

    if embeddings is not None and len(user_history) > 0:
        hist_emb = embeddings[user_history]
        reco_emb = embeddings[recos]
        sim_matrix = cosine_sim_matrix(reco_emb, hist_emb)
        max_sims = sim_matrix.max(axis=1)
        closest_idx = sim_matrix.argmax(axis=1)
    else:
        max_sims = np.zeros(len(recos))
        closest_idx = np.zeros(len(recos), dtype=int)

    for i, art_id in enumerate(recos):
        meta_row = metadata[metadata["article_id"] == art_id]

        if meta_row.empty:
            per_reco.append({
                "article_id": int(art_id),
                "category_id": None,
                "is_known_cat": False,
                "similarity": float(max_sims[i]),
                "closest_article": int(user_history[closest_idx[i]]) if len(user_history) else None,
            })
            continue

        cat = int(meta_row["category_id"].iloc[0])
        is_known = cat in history_cats

        if is_known:
            n_known_cat += 1

        per_reco.append({
            "article_id": int(art_id),
            "category_id": cat,
            "is_known_cat": is_known,
            "words_count": int(meta_row["words_count"].iloc[0]),
            "similarity": float(max_sims[i]),
            "closest_article": int(user_history[closest_idx[i]]) if len(user_history) else None,
        })

        sims_list.append(float(max_sims[i]))

    return {
        "per_reco": per_reco,
        "avg_similarity": float(np.mean(sims_list)) if sims_list else None,
        "shared_categories_pct": n_known_cat / len(recos) if recos else 0.0,
        "history_categories": history_cats,
    }

st.set_page_config(
    page_title="Reco d'articles — MVP", page_icon="📰", layout="wide",
)

st.title("Système de recommandation d'articles")
st.caption("MVP — Implicit ALS + fallback Popularity, déployé sur Azure Functions.")

articles_df = load_articles_metadata()
known_users = load_known_users()
user_id_map = load_user_id_map()
user_seen = load_user_seen()
embeddings = load_embeddings()

missing_local = []
if articles_df is None:
    missing_local.append("`data/articles_metadata.csv`")
if user_seen is None:
    missing_local.append("`azure_function/artifacts/user_seen.npz`")
if embeddings is None:
    missing_local.append("embeddings (`data/articles_embeddings.pickle` ou `als_item_factors.npy`)")
if missing_local:
    st.warning(
        "Fichiers locaux manquants pour l'analyse qualitative : "
        + ", ".join(missing_local)
        + ". Les recommandations s'afficheront sans indicateurs de qualité."
    )

col1, col2 = st.columns([2, 1])
with col1:
    mode = st.radio(
        "Mode de sélection",
        ["Choisir parmi les users connus", "Saisir un user_id (cold-start)"],
        horizontal=True,
    )
with col2:
    top_k = st.number_input("Nombre de recos", min_value=1, max_value=20, value=5)

if mode == "Choisir parmi les users connus":
    if not known_users:
        st.warning("Aucun user connu. Lance `scripts/export_artifacts.py`.")
        st.stop()
    user_id = st.selectbox(
        f"User ID (parmi {len(known_users):,} users)",
        options=known_users[:5000],
        index=0,
    )
else:
    user_id = st.number_input("User ID", min_value=0, value=999_999, step=1)

if user_id_map.get(int(user_id)) is not None and articles_df is not None:
    history = get_user_history(int(user_id), user_id_map, user_seen, n_last=10)

    if len(history) > 0:
        with st.expander(f"👤 Historique de l'user {user_id} ({len(history)} derniers articles vus)"):
            hist_meta = articles_df[articles_df["article_id"].isin(history)][
                ["article_id", "category_id", "words_count", "created_at"]
            ].copy()
            hist_meta = hist_meta.set_index("article_id").loc[
                [a for a in history if a in hist_meta.index]
            ].reset_index()
            st.dataframe(hist_meta, hide_index=True, use_container_width=True)
            cats = sorted(set(hist_meta["category_id"].astype(int)))
            st.markdown(f"**Catégories vues** : {', '.join(map(str, cats))}")


if st.button("Recommander les articles", type="primary", use_container_width=True):
    with st.spinner("Appel de l'Azure Function..."):
        try:
            result = call_api(int(user_id), top_k=int(top_k))
        except requests.exceptions.ConnectionError:
            st.error(f"Impossible de joindre l'API à `{API_URL}`.")
            st.stop()
        except requests.exceptions.HTTPError as e:
            st.error(f"Erreur HTTP {e.response.status_code} — {e.response.text}")
            st.stop()
        except Exception as e:
            st.error(f"Erreur : {e}")
            st.stop()

    strategy = result.get("strategy", "?")
    recs = result.get("recommendations", [])

    if strategy == "popularity":
        st.info("User sans historique connu : fallback **Popularity** (cold-start).")
    else:
        st.success(f"Stratégie : **{strategy.upper()}** — top {len(recs)} articles")

    history = get_user_history(int(user_id), user_id_map, user_seen, n_last=50)
    analysis = analyze_recos(recs, history, articles_df, embeddings)

    if analysis.get("avg_similarity") is not None:
        st.subheader("📊 Indicateurs de qualité des recommandations")
        c1, c2, c3 = st.columns(3)

        avg_sim = analysis["avg_similarity"]
        c1.metric(
            "Similarité sémantique moyenne",
            f"{avg_sim:.2f}",
            help=(
                "Cosine similarity entre chaque reco et l'article le + proche "
                "de l'historique. 1.0 = identique, 0.0 = différent.\n\n"
                "• > 0.7 : très ciblé (peu de sérendipité)\n"
                "• 0.4-0.7 : équilibré\n"
                "• < 0.4 : forte sérendipité"
            ),
        )
        c2.metric(
            "Catégories familières",
            f"{analysis['shared_categories_pct'] * 100:.0f}%",
            help="% des recos dont la catégorie figure dans l'historique de l'user.",
        )
        c3.metric(
            "Articles dans historique",
            f"{len(history)}",
            help="Nombre d'articles cliqués par l'user dans le train set.",
        )

        if avg_sim > 0.7:
            st.success("Recommandations très ciblées — proches des intérêts connus.")
        elif avg_sim > 0.4:
            st.info("⚖Bon équilibre entre pertinence et découverte.")
        else:
            st.warning("Forte sérendipité — beaucoup d'articles hors des thèmes habituels.")

    st.subheader(f"Articles recommandés pour user {user_id}")

    per_reco = analysis.get("per_reco", [])
    if per_reco and articles_df is not None:
        for i, info in enumerate(per_reco, start=1):
            with st.container(border=True):
                cols = st.columns([0.5, 2, 1, 1, 1.5])
                cols[0].markdown(f"**#{i}**")
                cols[1].markdown(f"**Article `{info['article_id']}`**")

                cat = info.get("category_id")
                if cat is None:
                    cols[2].markdown("Catégorie : `?`")
                elif info.get("is_known_cat"):
                    cols[2].markdown(f"Cat **{cat}**")
                else:
                    cols[2].markdown(f"Cat **{cat}** (nouvelle)")

                wc = info.get("words_count")
                if wc:
                    cols[3].markdown(f"📝 {wc} mots")

                sim = info.get("similarity", 0.0)
                color = "🟢" if sim > 0.6 else ("🟡" if sim > 0.3 else "🔴")
                cols[4].markdown(f"{color} Sim : **{sim:.2f}**")
                if info.get("closest_article") is not None:
                    cols[4].caption(f"≈ article {info['closest_article']}")
    else:
        for i, art_id in enumerate(recs, start=1):
            st.markdown(f"**#{i}** — Article `{art_id}`")

    if per_reco and articles_df is not None:
        with st.expander("Distribution des catégories"):
            cats_reco = [r["category_id"] for r in per_reco if r["category_id"] is not None]
            cats_hist = list(analysis.get("history_categories", set()))
            df_chart = pd.DataFrame({
                "category_id": cats_reco + cats_hist,
                "source": ["Reco"] * len(cats_reco) + ["Historique"] * len(cats_hist),
            })
            if not df_chart.empty:
                chart = df_chart.groupby(["category_id", "source"]).size().reset_index(name="count")
                st.bar_chart(
                    chart.pivot(index="category_id", columns="source", values="count").fillna(0)
                )

    with st.expander("Réponse JSON brute de l'API"):
        st.json(result)
