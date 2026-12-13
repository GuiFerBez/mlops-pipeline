import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def evaluate_model(model: KMeans, features: np.ndarray) -> dict:
    inertia = model.inertia_
    silhouette = silhouette_score(features, model.labels_)
    return {
        "inertia": round(float(inertia), 2),
        "silhouette_score": round(float(silhouette), 2),
        "n_clusters": int(model.n_clusters),
    }