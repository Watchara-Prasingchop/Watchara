import os
from evaluation import evaluate_clustering
from k_mean import train_kmeans
from load_data import load_mall_data
from plot_result import generate_all_plots
from preprocess import preprocess_data
from tune_kmean import tune_init_methods, tune_k_values


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("images", exist_ok=True)

    # 1. โหลดและเตรียมข้อมูล
    df = load_mall_data("Mall_Customers.csv")
    X_scaled, X_raw, feature_cols, _ = preprocess_data(df)

    # 2. จูนค่า k และ init method แล้วบันทึกเป็น CSV
    tuning_k_df = tune_k_values(X_scaled, k_range=range(2, 11))
    tuning_k_df.to_csv("results/tuning_k_results.csv", index=False)

    tuning_init_df = tune_init_methods(X_scaled, n_clusters=5)
    tuning_init_df.to_csv("results/tuning_init_results.csv", index=False)

    # 3. เทรนโมเดล K-Means (ใช้ k=5 ซึ่งเป็นค่ามาตรฐานของชุดข้อมูลนี้)
    optimal_k = 5
    model, labels = train_kmeans(
        X_scaled, n_clusters=optimal_k, init="k-means++"
    )

    # บันทึกผลลัพธ์การจัดกลุ่มลูกค้า
    output_df = df.copy()
    output_df["Cluster"] = labels
    output_df.to_csv("results/cluster_predictions.csv", index=False)

    # 4. ประเมินผลโมเดล
    metrics_df = evaluate_clustering(X_scaled, labels, model.inertia_)
    metrics_df.to_csv("results/evaluation_metrics.csv", index=False)

    # 5. สร้างกราฟทั้ง 4 รูป
    generate_all_plots(
        X_scaled,
        labels,
        feature_cols,
        tuning_k_df,
        metrics_df,
        output_dir="images",
    )

    print("\nPipeline completed! All CSVs and PNGs have been generated.")


if __name__ == "__main__":
    main()
