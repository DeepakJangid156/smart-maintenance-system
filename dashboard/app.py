import streamlit as st
import numpy as np
import pandas as pd
import joblib
import random
import os
import time
import plotly.graph_objects as go

st.set_page_config(page_title="Industrial Machine Health Monitor", layout="wide")

st.title("⚙ Industrial Machine Health Monitor")
st.write("Live machine monitoring system")

# Load trained model
model = joblib.load("models/failure_model.pkl")

log_path = "data/machine_log.csv"

# Generate sensor values
temperature = random.uniform(60, 100)
vibration = random.uniform(0.1, 0.8)
pressure = random.uniform(30, 50)

data = np.array([[temperature, vibration, pressure]])

prediction = model.predict(data)
probability = model.predict_proba(data)

failure_prob = round(probability[0][1], 2)

# ===============================
# SYSTEM OVERVIEW
# ===============================

st.subheader("System Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Temperature", round(temperature, 2))
col2.metric("Vibration", round(vibration, 2))
col3.metric("Pressure", round(pressure, 2))

# ===============================
# INDUSTRIAL GAUGES
# ===============================

st.subheader("Industrial Gauges")

g1, g2, g3 = st.columns(3)

with g1:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=temperature,
        title={'text': "Temperature"},
        gauge={'axis': {'range': [0, 120]}}
    ))
    st.plotly_chart(fig, use_container_width=True)

with g2:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=vibration,
        title={'text': "Vibration"},
        gauge={'axis': {'range': [0, 1]}}
    ))
    st.plotly_chart(fig, use_container_width=True)

with g3:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pressure,
        title={'text': "Pressure"},
        gauge={'axis': {'range': [0, 80]}}
    ))
    st.plotly_chart(fig, use_container_width=True)

# ===============================
# MACHINE STATUS
# ===============================

st.subheader("Machine Status")

if prediction[0] == 1:
    st.error("⚠ High Risk of Machine Failure")
else:
    st.success("✅ Machine Operating Normally")

st.metric("Failure Probability", failure_prob)

# ===============================
# MACHINE HEALTH SCORE
# ===============================

health_score = int((1 - failure_prob) * 100)

st.subheader("Machine Health Score")

st.progress(health_score / 100)

st.write(f"Health Score: {health_score}%")

# ===============================
# FAILURE RISK INDICATOR
# ===============================

risk = failure_prob * 100

st.subheader("Failure Risk Indicator")

st.progress(risk / 100)

st.write(f"Failure Risk Level: {round(risk, 1)}%")

if risk > 70:
    st.error("🚨 Critical Sensor Alert")
elif risk > 40:
    st.warning("⚠ Medium Risk Warning")
else:
    st.success("System Stable")

# ===============================
# SAVE SENSOR DATA
# ===============================

new_row = pd.DataFrame({
    "temperature": [temperature],
    "vibration": [vibration],
    "pressure": [pressure]
})

if not os.path.exists(log_path):
    new_row.to_csv(log_path, index=False)
else:
    new_row.to_csv(log_path, mode="a", header=False, index=False)

# ===============================
# SENSOR TREND GRAPHS
# ===============================

if os.path.exists(log_path):

    history = pd.read_csv(log_path)

    history = history.tail(50)

    st.subheader("Sensor Trends")

    st.line_chart(history["temperature"])
    st.line_chart(history["vibration"])
    st.line_chart(history["pressure"])

# ===============================
# FAILURE PREDICTION GRAPH
# ===============================

if os.path.exists(log_path):

    probs = []

for i in range(len(history)):
    d = np.array([[history.temperature.iloc[i], history.vibration.iloc[i], history.pressure.iloc[i]]])
    p = model.predict_proba(d)[0][1]
    probs.append(p)

    df = pd.DataFrame({"Failure Probability": probs})

    st.subheader("Failure Probability Trend")

    st.line_chart(df)

# ===============================
# AUTO REFRESH
# ===============================

time.sleep(3)
st.rerun()