
import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import timedelta

from main_pipeline import run_pipeline

# PAGE CONFIG
st.set_page_config(
    page_title="CARE-AI Dashboard",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 CARE-AI: Preventive Health Intelligence")
st.caption(
    "Environmental Monitoring + Wearable Health Signals + Predictive Analytics"
)

# CITY CONFIG

CITIES = {
    "Delhi": (28.61, 77.23),
    "Mumbai": (19.07, 72.87),
    "Bengaluru": (12.97, 77.59),
    "Chennai": (13.08, 80.27),
    "Kolkata": (22.57, 88.36),
    "Hyderabad": (17.38, 78.48),
    "Pune": (18.52, 73.85),
    "Ahmedabad": (23.03, 72.58),
    "Jaipur": (26.91, 75.79),
    "Chandigarh": (30.73, 76.77),
    "Lucknow": (26.85, 80.95),
    "Kanpur": (26.45, 80.33),
    "Indore": (22.72, 75.86),
    "Bhopal": (23.26, 77.41),
    "Patna": (25.59, 85.13),
    "Ranchi": (23.34, 85.30),
    "Guwahati": (26.14, 91.73),
    "Bhubaneswar": (20.30, 85.82),
    "Coimbatore": (11.01, 76.96),
    "Trivandrum": (8.52, 76.93)
}

selected_cities = st.sidebar.multiselect(
    "Select Cities",
    list(CITIES.keys()),
    default=["Mumbai"]
)

if not selected_cities:
    st.warning("Please select at least one city.")
    st.stop()


# PIPELINE
frames = []
forecast_map = {}

for city in selected_cities:
    lat, lon = CITIES[city]

    df_city, forecast = run_pipeline(lat, lon)

    if not df_city.empty:
        df_city["city"] = city
        frames.append(df_city)
        forecast_map[city] = forecast

if not frames:
    st.error("No data available.")
    st.stop()

df_all = pd.concat(frames)
latest = df_all.groupby("city").tail(1)

# KPI SNAPSHOT
st.subheader("Current Health & Environment Snapshot")

cols = st.columns(len(selected_cities))

for i, city in enumerate(selected_cities):

    r = latest[latest["city"] == city].iloc[0]

    with cols[i]:

        st.markdown(f"**{city}**")

        st.metric("AQI", int(r.aqi))

        spo2_val = "NA" if pd.isna(r.spo2) else f"{r.spo2:.1f}%"
        st.metric("SpO₂", spo2_val)

        hr_val = "NA" if pd.isna(r.heart_rate) else f"{int(r.heart_rate)} bpm"
        st.metric("Heart Rate", hr_val)

# INFO POPOVERS (LAYMAN FRIENDLY)
c1, c2, c3 = st.columns(3)

with c1:
    with st.popover("ℹ️ What is AQI?"):
        st.write(
            "AQI (Air Quality Index) measures air pollution. "
            "Higher values indicate worse air quality."
        )

with c2:
    with st.popover("ℹ️ What is SpO₂?"):
        st.write(
            "SpO₂ represents the oxygen level in blood. "
            "Normal levels are typically between 95% and 100%."
        )

with c3:
    with st.popover("ℹ️ What is Heart Rate?"):
        st.write(
            "Heart rate measures beats per minute. "
            "Normal resting heart rate ranges between 60-100 bpm."
        )

# SIGNAL CHARTS (COMPACT VIEW)

st.subheader("Environmental & Physiological Signals")

c1, c2, c3 = st.columns(3)

with c1:
    fig = px.line(
        df_all,
        x="timestamp",
        y="aqi",
        color="city",
        title="Air Quality Index",
        height=250
    )
    st.plotly_chart(fig, use_container_width=True)

with c2:
    fig = px.line(
        df_all,
        x="timestamp",
        y="spo2",
        color="city",
        title="SpO₂ Trend",
        height=250
    )
    st.plotly_chart(fig, use_container_width=True)

with c3:
    fig = px.line(
        df_all,
        x="timestamp",
        y="heart_rate",
        color="city",
        title="Heart Rate Trend",
        height=250
    )
    st.plotly_chart(fig, use_container_width=True)

# FORECAST + MODEL PERFORMANCE
st.subheader("Forecast & Model Evaluation")

left, right = st.columns([1, 2])

#MODEL PERFORMANCE
metrics = []

for city in selected_cities:

    hist = df_all[df_all["city"] == city]["aqi"].values
    forecast = forecast_map.get(city)

    if forecast is None or len(hist) < 3:
        continue

    actual = hist[-len(forecast):]
    naive_pred = np.repeat(hist[-1], len(forecast))

    arima_mae = np.mean(np.abs(actual - forecast))
    naive_mae = np.mean(np.abs(actual - naive_pred))

    metrics.append([city, arima_mae, naive_mae])

metrics_df = pd.DataFrame(
    metrics,
    columns=["City", "ARIMA_MAE", "Naive_MAE"]
)

with left:

    st.markdown("**Model Accuracy (Lower MAE = Better)**")

    st.dataframe(
        metrics_df.style.format({
            "ARIMA_MAE": "{:.2f}",
            "Naive_MAE": "{:.2f}"
        }),
        height=240
    )

    st.caption(
        "ARIMA captures temporal patterns in AQI. "
        "Naive model assumes AQI remains unchanged."
    )

#FORECAST CHARTS
with right:

    fig = go.Figure()

    for city in selected_cities:

        hist = df_all[df_all["city"] == city]
        forecast = forecast_map.get(city)

        if forecast is None:
            continue

        future_time = [
            hist["timestamp"].iloc[-1] + timedelta(hours=i)
            for i in range(1, len(forecast)+1)
        ]

        fig.add_trace(go.Scatter(
            x=hist["timestamp"],
            y=hist["aqi"],
            name=f"{city} Actual",
            mode="lines"
        ))

        fig.add_trace(go.Scatter(
            x=future_time,
            y=forecast,
            name=f"{city} Forecast",
            line=dict(dash="dash")
        ))

    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=30, b=10)
    )

    st.plotly_chart(fig, use_container_width=True)

st.subheader("Environmental vs Health Correlation")

corr_df = df_all[
    ["temperature","humidity","pm25","pm10","aqi","spo2","heart_rate"]
]


fig = px.imshow(
    corr_df.corr(),
    text_auto=".3f",  # slightly smaller text for alignment
    color_continuous_scale="RdBu",
    height=420,       # medium height, aligns with 7 factors
    aspect="auto"     # ensures cells are square and labels align
)
corr_df = corr_df.dropna()
corr_matrix = corr_df.corr()

st.info(
"A positive correlation means both variables increase together. "
"A negative correlation means one increases while the other decreases."
)
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "This matrix shows relationships between environmental pollution and physiological signals."
)

# DATA SOURCE TRANSPARENCY
with st.expander("📌 Data Sources"):

    st.markdown("""
**Environmental Data**
- Weather & Air Quality: Open-Meteo API

**AQI Calculation**
- Based on official CPCB AQI formula (India)

**Wearable Signals**
- Simulated wearable data (SpO₂ & heart rate)
- Architecture supports integration with real devices or EHR systems

**Forecast Model**
- ARIMA Time Series Model
""")

# DOWNLOAD REPORT
st.subheader("REPORT")

st.download_button(
    "Download CSV Report",
    df_all.to_csv(index=False),
    "care_ai_dashboard_data.csv",
    "text/csv"
)