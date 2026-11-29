import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "superkart_project/data/SuperKart.csv"
CURRENT_YEAR = 2026


def prepare_data():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded raw dataset: {df.shape}")

    # 1. Remove duplicate rows if any
    df = df.drop_duplicates().reset_index(drop=True)

    # 2. Standardize inconsistent category labels ('reg' -> 'Regular')
    df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace({"reg": "Regular"})

    # 3. Lightweight domain feature engineering before dropping IDs
    # Extract 2-letter prefix from Product_Id (FD = Food, DR = Drinks, NC = Non-Consumable)
    df["Product_Category_Code"] = df["Product_Id"].astype(str).str[:2]
    df["Store_Age"] = CURRENT_YEAR - df["Store_Establishment_Year"]

    # 4. Drop high-cardinality identifier columns & raw year
    cols_to_drop = ["Product_Id", "Store_Id", "Store_Establishment_Year"]
    df_cleaned = df.drop(columns=cols_to_drop)

    # Handle any potential missing numerical values defensively
    num_cols = df_cleaned.select_dtypes(include=["int64", "float64"]).columns
    for col in num_cols:
        if df_cleaned[col].isnull().sum() > 0:
            df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].median())

    # 5. Split features and target
    target_col = "Product_Store_Sales_Total"
    X = df_cleaned.drop(columns=[target_col])
    y = df_cleaned[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 6. Save splits locally so GitHub Actions can pass them as artifacts
    X_train.to_csv("Xtrain.csv", index=False)
    X_test.to_csv("Xtest.csv", index=False)
    y_train.to_csv("ytrain.csv", index=False)
    y_test.to_csv("ytest.csv", index=False)

    print(f"Saved train/test splits -> Train: {X_train.shape}, Test: {X_test.shape}")


if __name__ == "__main__":
    prepare_data()
