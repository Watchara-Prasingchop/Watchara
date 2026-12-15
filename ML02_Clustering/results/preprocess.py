import pandas as pd
from sklearn.preprocessing import StandardScaler


def preprocess_data(df):
    data = df.copy()
    # แปลง Gender เป็นตัวเลข (Male=0, Female=1)
    if "Gender" in data.columns:
        data["Gender_Encoded"] = data["Gender"].map({"Male": 0, "Female": 1})
    elif "Genre" in data.columns:
        data["Gender_Encoded"] = data["Genre"].map({"Male": 0, "Female": 1})

    # เลือก Feature หลักสำหรับการจัดกลุ่มลูกค้า
    feature_cols = [
        "Gender_Encoded",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
    ]
    X = data[feature_cols]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, X, feature_cols, scaler
