import os
import sys
import pandas as pd

DATA_PATH = "superkart_project/data/SuperKart.csv"

EXPECTED_COLUMNS = [
    "Product_Id",
    "Product_Weight",
    "Product_Sugar_Content",
    "Product_Allocated_Area",
    "Product_Type",
    "Product_MRP",
    "Store_Id",
    "Store_Establishment_Year",
    "Store_Size",
    "Store_Location_City_Type",
    "Store_Type",
    "Product_Store_Sales_Total",
]


def validate_and_register():
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Dataset not found at {DATA_PATH}")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print("=== SuperKart Dataset Validation & Registration ===")
    print(f"File Path : {DATA_PATH}")
    print(f"Shape     : {df.shape[0]} rows x {df.shape[1]} columns")

    # Verify schema
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        print(f"SCHEMA ERROR: Missing expected columns -> {missing_cols}")
        sys.exit(1)

    print("Schema Check: PASSED (All 12 expected columns verified)")
    print("\n--- Missing Values Count ---")
    print(df.isnull().sum()[df.isnull().sum() > 0] if df.isnull().sum().sum() > 0 else "No missing values found.")

    print("\n--- Numerical Summary ---")
    print(df.describe().round(2).to_string())

    print("\n--- Target Variable (Product_Store_Sales_Total) ---")
    print(f"Min Sales  : {df['Product_Store_Sales_Total'].min():.2f}")
    print(f"Mean Sales : {df['Product_Store_Sales_Total'].mean():.2f}")
    print(f"Max Sales  : {df['Product_Store_Sales_Total'].max():.2f}")
    print("\nDataset registration completed successfully.")


if __name__ == "__main__":
    validate_and_register()
