import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score


def tune_k_values(X_scaled, k_range=range(2, 11), random_state=42):
    results = []
    for k in k_range:
        km = KMeans(
            n_clusters=k, init="k-means++", n_init=10, random_state=random_state
        )
        labels = km.fit_predict(X_scaled)
        inertia = km.inertia_
        sil = silhouette_score(X_scaled, labels)
        db = davies_bouldin_score(X_scaled, labels)
        results.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": sil,
            "davies_bouldin_score": db,
        })
    return pd.DataFrame(results)


def tune_init_methods(X_scaled, n_clusters=5, random_state=42):
    init_methods = ["k-means++", "random"]
    results = []
    for method in init_methods:
        km = KMeans(
            n_clusters=n_clusters,
            init=method,
            n_init=10,
            random_state=random_state,
        )
        labels = km.fit_predict(X_scaled)
        results.append({
            "init_method": method,
            "n_clusters": n_clusters,
            "inertia": km.inertia_,
            "silhouette_score": silhouette_score(X_scaled, labels),
            "n_iter": km.n_iter_,
        })
    return pd.DataFrame(results)
