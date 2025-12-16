#STEP 7 – Deployment)
import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("mobile_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("📱 Mobile Price Prediction App")

st.write("Enter mobile phone specifications below:")

# User-friendly inputs
battery_power = st.slider(
    "🔋 Battery Power (mAh)",
    min_value=500,
    max_value=2000,
    step=50
)

ram = st.slider(
    "💾 RAM (MB)",
    min_value=256,
    max_value=8192,
    step=256
)

int_memory = st.slider(
    "📦 Internal Memory (GB)",
    min_value=4,
    max_value=256,
    step=4
)

dual_sim = st.radio(
    "📱 Dual SIM Support",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

if st.button("Predict Price Range"):
    input_data = np.array([[battery_power, ram, int_memory, dual_sim]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    price_labels = {
        0: "Low Price 💰",
        1: "Medium-Low Price 💵",
        2: "Medium-High Price 💷",
        3: "High Price 💎"
    }

    st.subheader("📊 Prediction Result")
    st.success(f"Predicted Price Category: **{price_labels[prediction]}**")
