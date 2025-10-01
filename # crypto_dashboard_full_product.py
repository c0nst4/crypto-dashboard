import os
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import ta
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

st.set_page_config(layout="wide", page_title="Krypto Dashboard")

st.title("📊 Krypto Dashboard: BTC / ETH / SOL")
st.caption("Technische Signale, Charts, Fear & Greed, News, Heatmap, Makro-Daten & Prognose")

# =================== Einstellungen ===================
WATCHLIST = ["BTC-USD", "ETH-USD", "SOL-USD"]
# =====================================================

# ----------------- Technische Signale -----------------
def get_technical_signals(ticker, period_months=6):
    df = yf.download(ticker, period=f"{period_months}mo", interval="1d", progress=False)
    if df.empty:
        return None, None, ["Daten fehlen"]
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()
    df["RSI"] = ta.momentum.RSIIndicator(df["Close"], window=14).rsi()
    alerts = []
    latest = df.iloc[-1]
    if latest["RSI"] > 70:
        alerts.append("RSI überkauft (>70)")
    elif latest["RSI"] < 30:
        alerts.append("RSI überverkauft (<30)")
    if latest["Close"] > latest["SMA50"]:
        alerts.append("Close > SMA50 (bullish)")
    else:
        alerts.append("Close < SMA50 (bearish)")
    return df, latest, alerts

# ----------------- Fear & Greed -----------------
def get_fear_greed():
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=1")
        data = r.json()
        return data["data"][0]["value"], data["data"][0]["value_classification"]
    except:
        return None, None

# ----------------- News -----------------
def get_news():
    try:
        r = requests.get("https://cointelegraph.com/rss")
        soup = BeautifulSoup(r.content, "xml")
        items = soup.find_all("item")[:6]
        return [item.title.text for item in items]
    except:
        return []

# ----------------- Charts -----------------
def plot_chart(df, ticker):
    fig = go.Figure(data=[go.Candlestick(x=df.index,
                                         open=df['Open'],
                                         high=df['High'],
                                         low=df['Low'],
                                         close=df['Close'])])
    fig.add_trace(go.Scatter(x=df.index, y=df['SMA20'], mode='lines', name='SMA20'))
    fig.add_trace(go.Scatter(x=df.index, y=df['SMA50'], mode='lines', name='SMA50'))
    fig.update_layout(height=350, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ----------------- Makro & Prognose -----------------
def get_macro_events():
    try:
        url = "https://api.tradingeconomics.com/calendar?c=guest:guest"
        r = requests.get(url)
        return r.json()
    except:
        return []

def forecast_next_month(symbol):
    df = yf.download(symbol, period="12mo", interval="1d", progress=False)
    if df.empty:
        return None, None
    monthly = df['Close'].resample('M').last()
    monthly_returns = monthly.pct_change().dropna()
    X = np.arange(len(monthly_returns)).reshape(-1,1)
    y = monthly_returns.values
    model = LinearRegression()
    model.fit(X,y)
    pred = model.predict([[len(X)]])[0]
    return pred, model.score(X,y)

# ----------------- Layout -----------------
st.header("📈 Technische Signale & Charts")
for ticker in WATCHLIST:
    df, latest, alerts = get_technical_signals(ticker)
    if df is not None:
        st.subheader(ticker)
        st.write(f"Close: {latest['Close']:.2f}$ | RSI: {latest['RSI']:.1f}")
        st.write("Alerts: " + ", ".join(alerts))
        plot_chart(df, ticker)

st.header("📊 Fear & Greed Index")
fgi, fgi_text = get_fear_greed()
if fgi:
    st.metric("Fear & Greed", fgi, fgi_text)

st.header("📰 Krypto News")
for n in get_news():
    st.write("- " + n)

st.header("📅 Makro & Prognose")
events = get_macro_events()
if events:
    st.write("High-Impact Events:")
    for ev in events[:5]:
        st.write(f"- {ev.get('date')} {ev.get('country')}: {ev.get('event')}")
for ticker in WATCHLIST:
    pred, r2 = forecast_next_month(ticker)
    if pred is not None:
        st.write(f"{ticker}: Prognose nächster Monat = {pred*100:.2f}% (R²={r2:.2f})")
