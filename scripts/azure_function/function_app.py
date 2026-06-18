from __future__ import annotations
import json
import logging
import os
from io import BytesIO
from typing import Any
import azure.functions as func
import numpy as np
from scipy.sparse import csr_matrix, load_npz

ARTIFACTS_CONTAINER = os.environ.get("ARTIFACTS_CONTAINER", "artifacts")
DEFAULT_TOP_K = 5

_state: dict[str, Any] = {
    "loaded": False,
    "user_factors": None,
    "item_factors": None,
    "user_id_map": None,
    "popular_articles": None,
    "user_seen": None,
    "metadata": None,
}

logger = logging.getLogger("recsys-azfn")
logger.setLevel(logging.INFO)

def load_artifacts(
    user_factors_blob: bytes,
    item_factors_blob: bytes,
    user_id_map_blob: bytes,
    popular_articles_blob: bytes,
    user_seen_blob: bytes,
    metadata_blob: bytes,
) -> None:
    """
    Charge les artefacts en mémoire à partir des bytes reçus via les bindings.
    """
    if _state["loaded"]:
        return

    logger.info("Chargement initial des artefacts depuis Blob Storage...")

    _state["user_factors"] = np.load(BytesIO(user_factors_blob))
    _state["item_factors"] = np.load(BytesIO(item_factors_blob))

    user_id_map_raw = json.loads(user_id_map_blob.decode("utf-8"))
    _state["user_id_map"] = {int(k): int(v) for k, v in user_id_map_raw.items()}

    _state["popular_articles"] = np.load(BytesIO(popular_articles_blob))
    _state["user_seen"] = load_npz(BytesIO(user_seen_blob))
    _state["metadata"] = json.loads(metadata_blob.decode("utf-8"))

    _state["loaded"] = True
    logger.info(
        f"Artefacts chargés : "
        f"user_factors={_state['user_factors'].shape}, "
        f"item_factors={_state['item_factors'].shape}, "
        f"users mapped={len(_state['user_id_map']):,}, "
        f"popular_top={len(_state['popular_articles']):,}"
    )

def recommend_als(user_id: int, top_k: int) -> list[int]:
    """
    Calcule le top-K via le modèle ALS.
    Score(user, item) = user_factors[u] · item_factors[i]
    """
    row_idx = _state["user_id_map"][user_id]
    u_vec = _state["user_factors"][row_idx]
    scores = _state["item_factors"] @ u_vec

    user_seen: csr_matrix = _state["user_seen"]
    seen_ids = user_seen[row_idx].indices

    if seen_ids.size > 0:
        scores[seen_ids] = -np.inf

    top_idx = np.argpartition(-scores, top_k)[:top_k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]

    return top_idx.astype(int).tolist()

def recommend_popularity(user_id: int, top_k: int) -> list[int]:
    """
    Fallback cold-start : top articles populaires non vus par l'user (si on l'a vu).

    Pour un utilisateur totalement inconnu, on retourne juste les top-K populaires.
    """
    popular = _state["popular_articles"]
    row_idx = _state["user_id_map"].get(user_id)

    if row_idx is None:
        return popular[:top_k].astype(int).tolist()

    seen_ids = _state["user_seen"][row_idx].indices

    if seen_ids.size == 0:
        return popular[:top_k].astype(int).tolist()

    mask = ~np.isin(popular, seen_ids, assume_unique=False)
    filtered = popular[mask][:top_k]

    return filtered.astype(int).tolist()


def recommend(user_id: int, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """
    Point d'entrée principal. Choisit ALS si user connu, sinon Popularity.
    """
    if user_id in _state["user_id_map"]:
        strategy = "als"
        recs = recommend_als(user_id, top_k)
    else:
        strategy = "popularity"
        recs = recommend_popularity(user_id, top_k)

    return {
        "user_id": user_id,
        "strategy": strategy,
        "recommendations": recs,
    }

app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)

@app.route(route="recommend", methods=["GET"])
@app.blob_input(
    arg_name="user_factors_blob",
    path=f"{ARTIFACTS_CONTAINER}/als_user_factors.npy",
    connection="AzureWebJobsStorage",
    data_type=func.DataType.BINARY,
)
@app.blob_input(
    arg_name="item_factors_blob",
    path=f"{ARTIFACTS_CONTAINER}/als_item_factors.npy",
    connection="AzureWebJobsStorage",
    data_type=func.DataType.BINARY,
)
@app.blob_input(
    arg_name="user_id_map_blob",
    path=f"{ARTIFACTS_CONTAINER}/user_id_map.json",
    connection="AzureWebJobsStorage",
    data_type=func.DataType.BINARY,
)
@app.blob_input(
    arg_name="popular_articles_blob",
    path=f"{ARTIFACTS_CONTAINER}/popular_articles.npy",
    connection="AzureWebJobsStorage",
    data_type=func.DataType.BINARY,
)
@app.blob_input(
    arg_name="user_seen_blob",
    path=f"{ARTIFACTS_CONTAINER}/user_seen.npz",
    connection="AzureWebJobsStorage",
    data_type=func.DataType.BINARY,
)
@app.blob_input(
    arg_name="metadata_blob",
    path=f"{ARTIFACTS_CONTAINER}/metadata.json",
    connection="AzureWebJobsStorage",
    data_type=func.DataType.BINARY,
)
def recommend_http(
    req: func.HttpRequest,
    user_factors_blob: bytes,
    item_factors_blob: bytes,
    user_id_map_blob: bytes,
    popular_articles_blob: bytes,
    user_seen_blob: bytes,
    metadata_blob: bytes,
) -> func.HttpResponse:
    """
    Endpoint GET /api/recommend?user_id=<int>&top_k=<int> (top_k optionnel).
    """
    try:
        load_artifacts(
            user_factors_blob,
            item_factors_blob,
            user_id_map_blob,
            popular_articles_blob,
            user_seen_blob,
            metadata_blob,
        )
    except Exception as exc:
        logger.exception("Erreur chargement artefacts")
        return func.HttpResponse(
            json.dumps({"error": f"Failed to load artifacts: {exc}"}),
            status_code=500,
            mimetype="application/json",
        )

    user_id_str = req.params.get("user_id")

    if user_id_str is None:
        return func.HttpResponse(
            json.dumps(
                {"error": "Missing query parameter 'user_id' (integer)."}
            ),
            status_code=400,
            mimetype="application/json",
        )
    try:
        user_id = int(user_id_str)
    except ValueError:
        return func.HttpResponse(
            json.dumps({"error": f"Invalid user_id: {user_id_str!r}"}),
            status_code=400,
            mimetype="application/json",
        )

    top_k_str = req.params.get("top_k", str(DEFAULT_TOP_K))

    try:
        top_k = max(1, min(100, int(top_k_str)))
    except ValueError:
        top_k = DEFAULT_TOP_K

    try:
        result = recommend(user_id, top_k=top_k)
    except Exception as exc:
        logger.exception(f"Erreur recommandation pour user_id={user_id}")
        return func.HttpResponse(
            json.dumps({"error": f"Recommendation failed: {exc}"}),
            status_code=500,
            mimetype="application/json",
        )

    return func.HttpResponse(
        json.dumps(result),
        status_code=200,
        mimetype="application/json",
    )

@app.route(route="health", methods=["GET"])
def health(req: func.HttpRequest) -> func.HttpResponse:
    """Endpoint de santé. Ne charge pas les artefacts."""
    body = {
        "status": "ok",
        "artifacts_loaded": _state["loaded"],
        "metadata": _state["metadata"] if _state["loaded"] else None,
    }
    return func.HttpResponse(
        json.dumps(body), status_code=200, mimetype="application/json"
    )
