import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA


def generate_all_plots(
    X_scaled, labels, feature_cols, tuning_k_df, metrics_df, output_dir="images"
):
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. tuning_k_curves.png (Elbow Method & Silhouette Curve)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(
        tuning_k_df["k"],
        tuning_k_df["inertia"],
        marker="o",
        color="#2b5c8f",
        linewidth=2,
    )
    axes[0].set_title("Elbow Method (Inertia vs k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(
        tuning_k_df["k"],
        tuning_k_df["silhouette_score"],
        marker="s",
        color="#d95f02",
        linewidth=2,
    )
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "tuning_k_curves.png"), dpi=300)
    plt.close()

    # 2. pca_clusters.png (2D PCA Visualization)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    pca_df["Cluster"] = labels.astype(str)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="viridis",
        s=80,
        alpha=0.85,
    )
    plt.title("Mall Customer Segments (PCA 2D Projection)")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pca_clusters.png"), dpi=300)
    plt.close()

    # 3. cluster_waveforms.png (Parallel Coordinates / Cluster Profile Waveforms)
    profile_df = pd.DataFrame(X_scaled, columns=feature_cols)
    profile_df["Cluster"] = labels
    cluster_means = profile_df.groupby("Cluster").mean()

    plt.figure(figsize=(10, 6))
    for cluster_id, row in cluster_means.iterrows():
        plt.plot(
            feature_cols,
            row.values,
            marker="o",
            linewidth=2.5,
            label=f"Cluster {cluster_id}",
        )
    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.title("Cluster Feature Profiles (Standardized Waveforms)")
    plt.xlabel("Features")
    plt.ylabel("Standardized Mean Value (Z-score)")
    plt.legend(title="Customer Segment")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cluster_waveforms.png"), dpi=300)
    plt.close()

    # 4. evaluation_metrics.png (Summary Bar Chart of Evaluation Metrics)
    plot_metrics = metrics_df[
        metrics_df["Metric"].isin(
            ["Silhouette Score", "Davies-Bouldin Index"]
        )
    ]
    plt.figure(figsize=(7, 5))
    bars = sns.barplot(
        data=plot_metrics, x="Metric", y="Value", palette="Set2"
    )
    for bar in bars.patches:
        bars.annotate(
            f"{bar.get_height():.4f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    plt.title("Clustering Evaluation Metrics")
    plt.ylim(0, max(plot_metrics["Value"]) * 1.25)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "evaluation_metrics.png"), dpi=300)
    plt.close()
    print(f"All 4 plots saved successfully in '{output_dir}/'")
