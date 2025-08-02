import streamlit as st
import joblib
import numpy as np

st.title("Homework Helper")

# Input fields
input1 = st.number_input("Enter feature 1 (e.g., hours studied)", min_value=0.0)
input2 = st.number_input("Enter feature 2 (e.g., number of assignments)", min_value=0.0)

features = np.array([[input1, input2]])

# Load models
try:
    xgb_model = joblib.load("xgboost_model.pkl")
    xgb_pred = xgb_model.predict(features)
    st.write("📊 XGBoost Prediction:", xgb_pred[0])
except:
    st.warning("❌ XGBoost model not found.")

try:
    rnn_model = joblib.load("rnn_model.pkl")
    rnn_pred = rnn_model.predict(features)
    st.write("📈 RNN Prediction:", rnn_pred[0])
except:
    st.warning("❌ RNN model not found.")