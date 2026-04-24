
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import plotly.express as px
from ta import add_all_ta_features
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(layout="wide")
st.title("📊 NIFTY 500 Stock Analysis & Forecasting Dashboard")

# Sample NIFTY 500 ticker list (can be replaced with live list later)
nifty_500 = ['RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'ITC.NS', 'LT.NS', 'SBIN.NS', 'AXISBANK.NS']

# Sidebar Inputs
st.sidebar.header("🔍 Stock Selection")
selected_stocks = st.sidebar.multiselect("Choose stocks to analyze", options=nifty_500, default=["RELIANCE.NS", "TCS.NS"])
start_date = st.sidebar.date_input("Start Date", datetime(2020, 1, 1))
end_date = st.sidebar.date_input("End Date", datetime.today())

# Fetch data
@st.cache_data
def fetch_data(tickers, start, end):
    data = yf.download(tickers, start=start, end=end, group_by='ticker', auto_adjust=True)
    return data

data = fetch_data(selected_stocks, start_date, end_date)

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Overview", "📊 Strategy Signals", "📉 Forecasting", "🔗 Compare", "⬇️ Export"])

# --- Tab 1: Overview ---
with tab1:
    st.subheader("📈 Stock Price Overview")
    for ticker in selected_stocks:
        if ticker in data:
            df = data[ticker].dropna().copy()
            df['GAP'] = df['Open'] - df['Close'].shift(1)
            df['Returns'] = df['Close'].pct_change()
            st.markdown(f"**{ticker}**")
            st.line_chart(df[['Close']])

# --- Tab 2: Strategy Signals ---
with tab2:
    st.subheader("📊 Profit Strategy Signals (RSI, MACD, GAP, etc.)")
    for ticker in selected_stocks:
        if ticker in data:
            df = data[ticker].dropna().copy()
            df['GAP'] = df['Open'] - df['Close'].shift(1)
            try:
                from ta.momentum import RSIIndicator
                df['RSI'] = RSIIndicator(close=df['Close']).rsi()
                df['Buy Signal'] = np.where(df['RSI'] < 30, 1, 0)
                df['Sell Signal'] = np.where(df['RSI'] > 70, -1, 0)
                st.markdown(f"**{ticker} RSI Signals**")
                st.dataframe(df[['Close', 'RSI', 'Buy Signal', 'Sell Signal']].tail(10))
            except:
                st.warning(f"Technical indicators failed for {ticker}")

# --- Tab 3: Forecasting ---
with tab3:
    st.subheader("📉 Time Series Forecasting (ARIMA/SARIMA)")
    forecast_ticker = st.selectbox("Select stock for forecasting", selected_stocks)
    forecast_steps = st.slider("Forecast steps (days)", 10, 60, 30)

    if forecast_ticker in data:
        df = data[forecast_ticker].dropna().copy()
        y = df['Close']
        model = ARIMA(y, order=(2,1,2))
        results = model.fit()
        forecast = results.forecast(steps=forecast_steps)

        st.line_chart(pd.concat([y, forecast.rename("Forecast")]))
        st.write("📌 Forecast Summary:")
        st.write(forecast.describe())

# --- Tab 4: Comparison ---
with tab4:
    st.subheader("🔗 Compare Multiple Stocks")
    close_prices = pd.DataFrame({ticker: data[ticker]['Close'] for ticker in selected_stocks if ticker in data})
    st.line_chart(close_prices)

    if len(selected_stocks) > 1:
        st.subheader("📈 Correlation Matrix")
        st.dataframe(close_prices.pct_change().corr().round(2))

# --- Tab 5: Export ---
with tab5:
    st.subheader("⬇️ Export Forecast or Strategy")
    if 'df' in locals():
        csv = df.to_csv().encode('utf-8')
        st.download_button("Download Data CSV", csv, f"{forecast_ticker}_data.csv", "text/csv")

    if 'forecast' in locals():
        csv_forecast = forecast.to_frame(name='Forecast').to_csv().encode('utf-8')
        st.download_button("Download Forecast CSV", csv_forecast, f"{forecast_ticker}_forecast.csv", "text/csv")
