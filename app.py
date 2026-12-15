"""Streamlit app: predict California median house value with the saved LinearRegression model.

Run locally:   streamlit run app.py
Needs:         model/linear_regression.pkl (created by the notebook)
"""
import pickle

import pandas as pd
import streamlit as st

MODEL_PATH = "model/linear_regression.pkl"

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")
st.title("🏠 California House Price Predictor")
st.caption("Linear Regression trained on the California Housing dataset (scikit-learn).")


@st.cache_resource
def load_bundle():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error(f"`{MODEL_PATH}` not found. Run the notebook first and commit the model file.")
    st.stop()

model, features = bundle["model"], bundle["features"]

# (label, min, max, default, step, help). Ranges approximate the dataset's range.
SPEC = {
    "MedInc": ("Median income (x $10,000)", 0.5, 15.0, 3.5, 0.1, "3.5 means about $35,000"),
    "HouseAge": ("Median house age (years)", 1.0, 52.0, 29.0, 1.0, ""),
    "AveRooms": ("Average rooms per household", 1.0, 20.0, 5.4, 0.1, ""),
    "AveBedrms": ("Average bedrooms per household", 0.5, 5.0, 1.1, 0.05, ""),
    "Population": ("Block group population", 3.0, 35000.0, 1200.0, 50.0, ""),
    "AveOccup": ("Average household members", 0.5, 20.0, 3.0, 0.1, ""),
    "Latitude": ("Latitude", 32.5, 42.0, 34.0, 0.01, "California: about 32.5 to 42"),
    "Longitude": ("Longitude", -124.4, -114.3, -118.2, 0.01, "California: about -124.4 to -114.3"),
}

values = {}
cols = st.columns(2)
for i, name in enumerate(features):
    label, lo, hi, default, step, help_ = SPEC[name]
    with cols[i % 2]:
        values[name] = st.number_input(label, min_value=lo, max_value=hi, value=default,
                                       step=step, help=help_ or None)

if st.button("Predict price", type="primary"):
    pred = float(model.predict(pd.DataFrame([values], columns=features))[0])
    st.metric("Predicted median house value", f"${pred * 100_000:,.0f}")
    if pred < 0:
        st.warning("Linear regression can output negative values for unusual inputs; treat this as unreliable.")
    st.map(pd.DataFrame({"lat": [values["Latitude"]], "lon": [values["Longitude"]]}))

st.divider()
st.caption("Educational model: predictions are for a block group's median value, not an individual house.")
