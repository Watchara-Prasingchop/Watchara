import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def evaluate_clustering(X_scaled, labels, inertia):
    sil = silhouette_score(X_scaled, labels)
    db = davies_bouldin_score(X_scaled, labels)
    ch = calinski_harabasz_score(X_scaled, labels)

    metrics_df = pd.DataFrame([
        {"Metric": "Inertia (WCSS)", "Value": round(inertia, 4)},
        {"Metric": "Silhouette Score", "Value": round(sil, 4)},
        {"Metric": "Davies-Bouldin Index", "Value": round(db, 4)},
        {"Metric": "Calinski-Harabasz Index", "Value": round(ch, 4)},
    ])
    return metrics_df
