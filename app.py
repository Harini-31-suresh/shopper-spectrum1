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

st.write("Customer Segmentation System")



# -----------------------------

# Load Models

# -----------------------------

try:

    scaler = joblib.load("scaler.pkl")

    kmeans = joblib.load("kmeans.pkl")

except Exception as e:

    st.error(f"Error loading model files: {e}")

    st.stop()



# -----------------------------

# Sidebar

# -----------------------------

menu = st.sidebar.selectbox(

    "Select Module",

    ["Home", "Customer Segmentation"]

)



# -----------------------------

# Home Page

# -----------------------------

if menu == "Home":



    st.header("Welcome")



    st.write("""

### Shopper Spectrum



This project uses Machine Learning to perform Customer Segmentation.



### Features

- Customer Segmentation using K-Means Clustering

- Predict customer category using Recency, Frequency, and Monetary (RFM) values

- Interactive Streamlit interface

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



        input_data = pd.DataFrame({

            "Recency": [recency],

            "Frequency": [frequency],

            "Monetary": [monetary]

        })



        scaled = scaler.transform(input_data)

        cluster = kmeans.predict(scaled)[0]



        labels = {

            0: "High-Value",

            1: "Regular",

            2: "Occasional",

            3: "At-Risk"

        }



        st.success(f"Customer Segment: {labels.get(cluster, 'Unknown')}")
