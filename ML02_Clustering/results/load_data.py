import os
import pandas as pd


def load_mall_data(filepath="Mall_Customers.csv"):
    if os.path.exists(filepath):
        print(f"Loading dataset from local file: {filepath}")
        df = pd.read_csv(filepath)
    else:
        print("Local file not found. Downloading Mall Customer dataset...")
        url = "https://raw.githubusercontent.com/kennedykwangari/Mall-Customer-Segmentation-Data/master/Mall_Customers.csv"
        df = pd.read_csv(url)
        df.to_csv(filepath, index=False)
        print(f"Saved dataset to {filepath}")
    return df
