import streamlit as st
import pandas as pd
from joblib import load
import shap
import matplotlib.pyplot as plt


model = load("finalized_model.joblib")

st.title("NVDA Return Prediction")

momentum_10 = st.number_input("Momentum_10", value=0.0)
volatility_20 = st.number_input("Volatility_20", value=0.0)
ma_spread = st.number_input("MA_Spread", value=0.0)
high_low_range = st.number_input("High_Low_Range", value=0.0)

input_data = pd.DataFrame({
    "Momentum_10": [momentum_10],
    "Volatility_20": [volatility_20],
    "MA_Spread": [ma_spread],
    "High_Low_Range": [high_low_range]
})

if st.button("Predict"):
    prediction = model.predict(input_data)
    st.success(f"Predicted 5-Day Log Return: {prediction[0]:.5f}")

    # --- SHAP Explanation ---
    st.subheader("Feature Importance (SHAP)")

    # If using Pipeline
    with open("./explainer.shap", "rb") as f:
        explainer = shap.Explainer.load(f)
    #explainer = shap.Explainer(model.named_steps["model"])
    shap_values = explainer(input_data)

    shap.summary_plot(shap_values, input_data, plot_type="bar", show=False)
    st.pyplot(plt.gcf())
