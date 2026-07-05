import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Shopper Spectrum")
st.write("Customer Segmentation and Product Recommendation System")

# -----------------------------
# Load Models
# -----------------------------
try:
    scaler = joblib.load("scaler.pkl")
    kmeans = joblib.load("kmeans.pkl")
    similarity_df = joblib.load("product_similarity.pkl")
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

# -----------------------------
# Sidebar
# -----------------------------
menu = st.sidebar.selectbox(
    "Select Module",
    ["Home", "Customer Segmentation", "Product Recommendation"]
)

# -----------------------------
# Home Page
# -----------------------------
if menu == "Home":

    st.header("Welcome")

    st.write("""
    This project contains two Machine Learning modules.

    ### Customer Segmentation
    Predicts whether a customer is:
    - High-Value
    - Regular
    - Occasional
    - At-Risk

    ### Product Recommendation
    Recommends five similar products based on collaborative filtering.
    """)

# -----------------------------
# Customer Segmentation
# -----------------------------
elif menu == "Customer Segmentation":

    st.header("Customer Segmentation")

    recency = st.number_input("Recency", min_value=0)
    frequency = st.number_input("Frequency", min_value=1)
    monetary = st.number_input("Monetary", min_value=0.0)

    if st.button("Predict Segment"):

        data = [[recency, frequency, monetary]]

        scaled = scaler.transform(data)

        cluster = kmeans.predict(scaled)[0]

        labels = {
            0: "High-Value",
            1: "Regular",
            2: "Occasional",
            3: "At-Risk"
        }

        st.success("Customer Segment: " + labels.get(cluster, f"Cluster {cluster}"))

# -----------------------------
# Product Recommendation
# -----------------------------
elif menu == "Product Recommendation":

    st.header("Product Recommendation")

    product = st.text_input("Enter Product Name")

    def recommend_products(product_name):

        product_name = product_name.upper()

        products = similarity_df.index.str.upper()

        if product_name not in products:

            return None

        actual_name = similarity_df.index[
            products.tolist().index(product_name)
        ]

        recommendations = (
            similarity_df[actual_name]
            .sort_values(ascending=False)
            .iloc[1:6]
        )

        return recommendations.index.tolist()

    if st.button("Recommend"):

        result = recommend_products(product)

        if result is None:

            st.error("Product not found.")

        else:

            st.success("Recommended Products")

            for item in result:

                st.write("✅", item)