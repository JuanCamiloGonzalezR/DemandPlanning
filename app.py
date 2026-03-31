import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from datetime import date, timedelta

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="IBP Forecasting | Juan González", layout="wide")
st.title(" IBP Command: Demand & Macro Forecasting")

# --- 1. CAPA DE INGESTA DE DATOS (Caché para optimizar rendimiento) ---
@st.cache_data(ttl=3600)
def fetch_macro_data():
    # Descargamos Acción de Diageo (DEO) y TRM (COP=X) de los últimos 3 años
    tickers = ["DEO", "COP=X", "BTC-USD"] # BTC simulando volumen de ventas premium
    data = yf.download(tickers, period="3y", interval="1wk")
    return data

# Cargamos los datos
df_raw = fetch_macro_data()

# --- 2. CAPA DE INTERFAZ Y CONTROLES (Sidebar) ---
st.sidebar.header("⚙️ Parámetros del Escenario")
selected_model = st.sidebar.selectbox(
    "Modelo de Pronóstico", 
    ["XGBoost (Multivariado)", "Prophet (Estacionalidad)", "Holt-Winters"]
)
show_trm = st.sidebar.checkbox("Superponer TRM (USD/COP)", value=True)

# --- 3. MÉTRICAS EJECUTIVAS (KPIs) ---
col1, col2, col3, col4 = st.columns(4)
# (Simulación de cálculos para la vista)
col1.metric("WAPE Histórico (Modelo Activo)", "12.4%", "-1.2% vs Mes Anterior")
col2.metric("Volumen Proyectado (Próx. Q)", "45,200 Cajas")
col3.metric("TRM Actual", f"${df_raw['Close']['COP=X'].iloc[-1]:,.0f}")
col4.metric("DEO Stock", f"${df_raw['Close']['DEO'].iloc[-1]:.2f}")

st.markdown("---")

# --- 4. VISUALIZACIÓN INTERACTIVA (Plotly) ---
st.subheader(f"Proyección de Demanda vs Realidad ({selected_model})")

fig = go.Figure()
# Línea de Ventas Históricas (Usando BTC Volume como proxy de prueba)
fig.add_trace(go.Scatter(
    x=df_raw.index, y=df_raw['Volume']['BTC-USD'], 
    mode='lines', name='Volumen Real', line=dict(color='#1f77b4', width=2)
))

# Si el ejecutivo quiere ver la influencia macroeconómica
if show_trm:
    fig.add_trace(go.Scatter(
        x=df_raw.index, y=df_raw['Close']['COP=X'], 
        mode='lines', name='TRM (USD/COP)', yaxis='y2', line=dict(color='#ff7f0e', dash='dot')
    ))

# Configuración del diseño del gráfico de doble eje
fig.update_layout(
    height=500,
    yaxis=dict(title="Volumen (Cajas)"),
    yaxis2=dict(title="TRM", overlaying='y', side='right'),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig, use_container_width=True)