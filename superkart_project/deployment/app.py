import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="SuperKart Sales Forecaster",
    page_icon="🛒",
    layout="centered",
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "superkart_sales_model.joblib")
CURRENT_YEAR = 2026


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("🛒 SuperKart Sales Revenue Forecaster")
st.markdown(
    "Predict product-level store sales revenue and extrapolate weekly, monthly, "
    "quarterly, and annual revenue projections to support inventory and supply chain planning."
)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model file not found. Please run the GitHub Actions MLOps pipeline first.")
    st.stop()

model = load_model()

st.subheader("1. Product Attributes")
col1, col2 = st.columns(2)

with col1:
    product_category_label = st.selectbox(
        "Product Broad Group",
        options=["FD - Food Items", "NC - Non-Consumables", "DR - Drinks & Beverages"],
    )
    product_category_code = product_category_label.split(" - ")[0]

    product_type = st.selectbox(
        "Product Type",
        options=[
            "Fruits and Vegetables",
            "Snack Foods",
            "Frozen Foods",
            "Dairy",
            "Household",
            "Baking Goods",
            "Canned",
            "Health and Hygiene",
            "Meat",
            "Soft Drinks",
            "Breads",
            "Hard Drinks",
            "Others",
            "Starchy Foods",
            "Breakfast",
            "Seafood",
        ],
    )

    product_sugar_content = st.selectbox(
        "Product Sugar Content",
        options=["Low Sugar", "Regular", "No Sugar"],
    )

with col2:
    product_weight = st.number_input(
        "Product Weight (kg)", min_value=1.0, max_value=30.0, value=12.5, step=0.1
    )
    product_mrp = st.number_input(
        "Product MRP ($)", min_value=20.0, max_value=300.0, value=145.0, step=1.0
    )
    product_allocated_area = st.slider(
        "Product Allocated Display Area Ratio",
        min_value=0.004,
        max_value=0.300,
        value=0.065,
        step=0.005,
    )

st.subheader("2. Store Attributes")
col3, col4 = st.columns(2)

with col3:
    store_type = st.selectbox(
        "Store Type",
        options=[
            "Supermarket Type1",
            "Supermarket Type2",
            "Departmental Store",
            "Food Mart",
        ],
    )
    store_size = st.selectbox(
        "Store Size",
        options=["Medium", "High", "Small"],
    )

with col4:
    store_location_city_type = st.selectbox(
        "City Tier",
        options=["Tier 2", "Tier 1", "Tier 3"],
    )
    store_est_year = st.number_input(
        "Store Establishment Year",
        min_value=1980,
        max_value=2026,
        value=1999,
        step=1,
    )

if st.button("Forecast Sales Revenue", type="primary", use_container_width=True):
    store_age = CURRENT_YEAR - int(store_est_year)

    input_df = pd.DataFrame(
        [
            {
                "Product_Weight": float(product_weight),
                "Product_Sugar_Content": product_sugar_content,
                "Product_Allocated_Area": float(product_allocated_area),
                "Product_Type": product_type,
                "Product_MRP": float(product_mrp),
                "Store_Size": store_size,
                "Store_Location_City_Type": store_location_city_type,
                "Store_Type": store_type,
                "Product_Category_Code": product_category_code,
                "Store_Age": int(store_age),
            }
        ]
    )

    predicted_sales = float(model.predict(input_df)[0])

    st.success(f"### Predicted Product-Store Sales Total: **${predicted_sales:,.2f}**")

    # Extrapolated planning benchmarks for business verticals
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Weekly Est.", f"${predicted_sales / 52:,.2f}")
    m2.metric("Monthly Est.", f"${predicted_sales / 12:,.2f}")
    m3.metric("Quarterly Est.", f"${predicted_sales / 4:,.2f}")
    m4.metric("Annual Benchmark", f"${predicted_sales:,.2f}")

    with st.expander("View Input Feature Payload"):
        st.dataframe(input_df, use_container_width=True)
