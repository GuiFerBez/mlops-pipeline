import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from geopy.distance import geodesic

def predict(model: KMeans, scaler: StandardScaler, lat: float, lng: float) -> dict:
    point_scaled = scaler.transform([[lat, lng]])
    cluster = int(model.predict(point_scaled)[0])
    centroid_scaled = model.cluster_centers_[cluster]
    centroid_original = scaler.inverse_transform([centroid_scaled])[0]
    distance_km = geodesic((lat, lng), tuple(centroid_original)).km

    return {
        "cluster": cluster,
        "distance_km": round(float(distance_km), 2),
    }