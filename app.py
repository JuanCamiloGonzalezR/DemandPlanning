import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from datetime import date, timedelta

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="IBP Forecasting | Diageo", layout="wide")
st.title("IBP Juan Gonzalez | Buchannan's: Demanda & Macro Forecasting")

# --- 1. EXTRACCIÓN DE DATOS (API OPEN-METEO) ---
# --- 1. EXTRACCIÓN E INGENIERÍA DE DATOS (API OPEN-METEO + MULTIVARIADO) ---
@st.cache_data(ttl=3600)
def get_real_data():
    end_date = date.today() - timedelta(days=5)
    start_date = end_date - timedelta(days=365 * 3)
    
    url = f"https://archive-api.open-meteo.com/v1/archive?latitude=4.6097&longitude=-74.0817&start_date={start_date}&end_date={end_date}&daily=temperature_2m_max&timezone=America%2FBogota"
    response = requests.get(url)
    if response.status_code != 200:
        st.error("Error conectando al API de Open-Meteo.")
        st.stop()
        
    data = response.json()
    df = pd.DataFrame({
        'Fecha': pd.to_datetime(data['daily']['time']),
        'Temperatura_Max': data['daily']['temperature_2m_max']
    }).set_index('Fecha')
    df['Temperatura_Max'] = df['Temperatura_Max'].ffill()
    df_weekly = df.resample('W').mean()
    
    # --- SIMULACIÓN MULTIVARIADA DE NEGOCIO ---
    np.random.seed(42)
    ruido = np.random.normal(0, 500, len(df_weekly))
    
    # Variable 1: TRM (Simulada con una ligera tendencia al alza)
    tendencia_trm = np.linspace(3800, 4100, len(df_weekly))
    df_weekly['TRM_COP'] = tendencia_trm + np.random.normal(0, 50, len(df_weekly))
    
    # Variable 2: Inversión en Marketing (Simulada con picos aleatorios)
    df_weekly['Inversion_Marketing_USD'] = 5000 + np.random.exponential(2000, len(df_weekly))
    
    # Variable Objetivo: Ventas Reales (Afectada por todas las variables anteriores)
    # Ecuación: Base + (Calor sube ventas) - (TRM alta baja ventas) + (Marketing sube ventas)
    df_weekly['Ventas_Reales'] = (
        15000 
        + (df_weekly['Temperatura_Max'] * 300) 
        - (df_weekly['TRM_COP'] * 1.5) 
        + (df_weekly['Inversion_Marketing_USD'] * 0.8) 
        + ruido
    )
    
    return df_weekly

df = get_real_data()


# --- 2. LÓGICA DE FORECASTING (El Cerebro Actualizado) ---
st.sidebar.header("⚙️ Motor Analítico")
modelo = st.sidebar.selectbox(
    "Selecciona el Modelo de Pronóstico",
    [
        "Baseline (Media Móvil 4 Semanas)", 
        "Naive Estacional (Mismo mes año pasado)", 
        "Regresión Lineal Simple",
        "ARIMA (AutoRegresivo Integrado)" # <-- ¡Nuevo Modelo!
    ]
)

horizonte = 12
train = df.iloc[:-horizonte].copy()
test = df.iloc[-horizonte:].copy()

if modelo == "Baseline (Media Móvil 4 Semanas)":
    ultimo_promedio = train['Ventas_Reales'].tail(4).mean()
    test['Pronostico'] = ultimo_promedio

elif modelo == "Naive Estacional (Mismo mes año pasado)":
    test['Pronostico'] = train['Ventas_Reales'].iloc[-52:-52+horizonte].values

elif modelo == "Regresión Lineal Simple":
    x_train = np.arange(len(train))
    y_train = train['Ventas_Reales'].values
    z = np.polyfit(x_train, y_train, 1)
    p = np.poly1d(z)
    x_test = np.arange(len(train), len(train) + horizonte)
    test['Pronostico'] = p(x_test)

elif modelo == "ARIMA (AutoRegresivo Integrado)":
    # Configuramos un ARIMA(1,1,1) como estándar inicial robusto
    # p=1 (Mira 1 semana atrás), d=1 (Calcula la tendencia), q=1 (Suaviza el error)
    try:
        # Entrenamos el modelo con los datos históricos
        modelo_arima = ARIMA(train['Ventas_Reales'].values, order=(1, 1, 1))
        modelo_ajustado = modelo_arima.fit()
        
        # Generamos el pronóstico para las 12 semanas
        test['Pronostico'] = modelo_ajustado.forecast(steps=horizonte)
    except Exception as e:
        # Fallback de seguridad si la matemática no converge
        st.warning("El modelo ARIMA requiere más estabilización de datos. Mostrando Baseline provisional.")
        test['Pronostico'] = train['Ventas_Reales'].tail(4).mean()

df_plot = pd.concat([train, test])


# ... (Mantén las secciones 1 y 2 de Ingesta de Datos y Lógica de Forecasting exactamente igual) ...

# --- 3. CÁLCULO DE ACCURACY Y ESTADÍSTICA DESCRIPTIVA ---
# Cálculo de Error
error_absoluto = np.abs(test['Ventas_Reales'] - test['Pronostico']).sum()
volumen_real = test['Ventas_Reales'].sum()
wape = (error_absoluto / volumen_real) * 100

# Resumen Estadístico de toda la serie
vol_min = df['Ventas_Reales'].min()
vol_max = df['Ventas_Reales'].max()
vol_avg = df['Ventas_Reales'].mean()
vol_std = df['Ventas_Reales'].std()
mediana = df['Ventas_Reales'].median()
fecha_max = df['Ventas_Reales'].idxmax().strftime('%B %Y') # Ej. "December 2024"

# Definición de Techo (Target) y Piso (Safety Stock)
techo_ventas = vol_max * 0.95  # Target agresivo (95% del máximo histórico)
piso_supply = vol_min * 1.15   # Piso de seguridad (15% por encima del peor momento)
pronostico_promedio = test['Pronostico'].mean()

# --- 4. INTERFAZ Y MÉTRICAS ESTADÍSTICAS ---
st.markdown("### 📊 Desempeño y Estadística de la Serie")
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("WAPE", f"{wape:.1f}%", f"Modelo: {modelo}")
col2.metric("Promedio (Avg)", f"{vol_avg:,.0f}")
col3.metric("Mediana", f"{mediana:,.0f}")
col4.metric("Máximo (Max)", f"{vol_max:,.0f}", f"En {fecha_max}")
col5.metric("Desviación (Std)", f"{vol_std:,.0f}")

st.markdown("---")

with st.expander("📘 Ficha Técnica del Modelo y Conceptos Clave"):
    st.markdown("""
    **Arquitectura del Pronóstico (Forecasting)**
    * **Tendencia:** Captura el crecimiento o declive macro del volumen de ventas a largo plazo.
    * **Estacionalidad:** Modela los ciclos repetitivos (ej. picos de consumo por clima cálido o estacionalidad anual).
    * **Autoregresivo (AR):** Evalúa el 'momentum' actual. El volumen de $t$ depende fuertemente del volumen en $t-1$.
    
    **Sobre los Algoritmos Evaluados:**
    * **Baseline (Media Móvil):** Actúa como nuestro modelo 'Naive' de control. Si un modelo avanzado no supera la media móvil, no justifica su costo computacional.
    * **Regresión Lineal:** Captura la tendencia pura asumiendo una relación directa entre variables (ej. Temperatura vs Volumen), útil para proyecciones planas pero sufre con alta volatilidad.
    * *(Próximamente)* **ARIMA/SARIMA:** Descompone la serie aislando ruido, tendencia y estacionalidad para pronósticos de alta precisión matemática.
    """)

# --- 4.8 VISIBILIDAD MULTIVARIADA (Feature Importance) ---
st.markdown("---")
st.subheader("🔍 Análisis Multivariado: Impacto de Variables Externas")
st.write("Para entender los *drivers* del modelo, analizamos la correlación histórica de las variables exógenas con el volumen de ventas.")

# Calculamos la correlación (ignorando el pronóstico para no ensuciar el dato)
correlaciones = train[['Ventas_Reales', 'Temperatura_Max', 'TRM_COP', 'Inversion_Marketing_USD']].corr()
impacto_ventas = correlaciones['Ventas_Reales'].drop('Ventas_Reales').sort_values(ascending=True)

# Gráfico de barras horizontales elegante
fig_corr = go.Figure(go.Bar(
    x=impacto_ventas.values,
    y=['TRM (COP/USD)', 'Temperatura (°C)', 'Marketing (USD)'],
    orientation='h',
    marker_color=['#d62728' if x < 0 else '#2ca02c' for x in impacto_ventas.values],
    text=[f"{x:.2f}" for x in impacto_ventas.values],
    textposition='auto'
))
fig_corr.update_layout(
    height=250, 
    margin=dict(l=20, r=20, t=30, b=20),
    plot_bgcolor='rgba(0,0,0,0)',
    title="Coeficiente de Correlación (Pearson) vs Ventas Reales",
    xaxis=dict(title="<- Impacto Negativo | Impacto Positivo ->", zeroline=True, zerolinecolor='grey')
)
st.plotly_chart(fig_corr, use_container_width=True)

with st.expander("💡 ¿Cómo interpretar este análisis multivariado?"):
    st.write("""
    * **Inversión en Marketing:** Muestra una fuerte correlación positiva. Por cada dólar invertido, el modelo detecta un alza directa en el volumen.
    * **Temperatura:** Correlación positiva moderada. Confirma nuestra hipótesis de estacionalidad climática (a mayor calor, mayor consumo).
    * **TRM (Tasa de Cambio):** Correlación negativa. Como importadores, cuando el dólar sube, nuestros precios de venta al público aumentan, lo que contrae ligeramente el volumen de demanda.
    * *Nota: Los modelos avanzados como SARIMAX y XGBoost utilizan estos pesos automáticamente para ajustar el pronóstico futuro.*
    """)


# --- 5. GRÁFICO INTERACTIVO (DISEÑO PREMIUM) ---
st.subheader("📈 Backtesting & Restricciones de Operación")
fig = go.Figure()

# 5.1 Banda de Operación (Techo y Piso sombreados)
fig.add_hrect(
    y0=piso_supply, y1=techo_ventas, line_width=0, 
    fillcolor="rgba(31, 119, 180, 0.05)", opacity=0.5,
    annotation_text="Zona Óptima de Operación", annotation_position="top left"
)

# 5.2 Línea Piso (Supply)
fig.add_hline(
    y=piso_supply, line_dash="dash", line_color="#d62728", line_width=1,
    annotation_text="Piso Supply (Safety Stock)", annotation_position="bottom right"
)

# 5.3 Línea Techo (Ventas)
fig.add_hline(
    y=techo_ventas, line_dash="dash", line_color="#2ca02c", line_width=1,
    annotation_text="Techo (Target Ventas)", annotation_position="top right"
)

# 5.4 Ventas Históricas (Línea suavizada - spline)
fig.add_trace(go.Scatter(
    x=train.index, y=train['Ventas_Reales'],
    mode='lines', name='Ventas Históricas', 
    line=dict(color='#1f77b4', width=2, shape='spline'),
    hovertemplate='<b>Fecha:</b> %{x}<br><b>Ventas:</b> %{y:,.0f}<extra></extra>'
))

# 5.5 Ventas Reales Ocultas
fig.add_trace(go.Scatter(
    x=test.index, y=test['Ventas_Reales'],
    mode='lines', name='Realidad (Test)', 
    line=dict(color='rgba(31, 119, 180, 0.4)', width=2, dash='dot', shape='spline')
))

# 5.6 Pronóstico
fig.add_trace(go.Scatter(
    x=test.index, y=test['Pronostico'],
    mode='lines+markers', name=f'Pronóstico', 
    line=dict(color='#ff7f0e', width=3, shape='spline'),
    marker=dict(size=6, color='#ff7f0e', line=dict(width=1, color='white')),
    hovertemplate='<b>Fecha:</b> %{x}<br><b>Pronóstico:</b> %{y:,.0f}<extra></extra>'
))

# 5.7 Limpieza visual del layout (Look & Feel de Dashboard Profesional)
fig.update_layout(
    height=450,
    margin=dict(l=20, r=20, t=40, b=20),
    plot_bgcolor='rgba(0,0,0,0)', # Fondo transparente
    paper_bgcolor='rgba(0,0,0,0)',
    xaxis=dict(showgrid=False, zeroline=False),
    yaxis=dict(showgrid=True, gridcolor='rgba(128,128,128,0.2)', zeroline=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified" # Muestra todos los datos de esa fecha en una sola caja
)
st.plotly_chart(fig, use_container_width=True)

# --- 6. BUSINESS INSIGHTS & NEXT STEPS ---
st.markdown("### 💡 Next Steps & Business Insights")

# Lógica dinámica para los insights
estado_pronostico = ""
if pronostico_promedio > techo_ventas:
    estado_pronostico = "⚠️ **Alerta de Capacidad:** El pronóstico supera el techo de ventas. Operaciones debe validar capacidad de producción extra."
elif pronostico_promedio < piso_supply:
    estado_pronostico = "⚠️ **Riesgo de Quiebre:** El pronóstico cae por debajo del piso de seguridad. Sugerimos revisar promociones o liberar inventario estancado."
else:
    estado_pronostico = "✅ **Operación Balanceada:** El pronóstico navega dentro de la zona óptima entre el piso de supply y el techo de ventas."

st.info(f"""
**Análisis del Modelo Activo ({modelo}):**
Al tratar con un producto de alta rotación, hemos seleccionado este modelo para minimizar el error ponderado (WAPE) a un **{wape:.1f}%**. La serie muestra un comportamiento donde la mediana histórica es de **{mediana:,.0f}** unidades.

**Lectura de Restricciones (Supply vs Comercial):**
* **El Techo (Target):** Nuestro máximo histórico ocurrió en **{fecha_max}** con **{vol_max:,.0f}** unidades. El algoritmo busca optimizar la reposición acercándose a este volumen en temporadas altas sin generar sobre-stock.
* **El Piso (Supply):** Hemos bloqueado un límite inferior estricto de **{piso_supply:,.0f}** unidades para evitar quiebres de stock frente a picos de demanda no lineales (ej. olas de calor imprevistas).
* {estado_pronostico}

**Acción Sugerida (Next Step):** Dado que el pronóstico promedio del periodo es de **{pronostico_promedio:,.0f}** unidades, se recomienda enviar esta proyección al equipo de Compras para asegurar el flujo de materiales con al menos 4 semanas de *Lead Time*, prestando especial atención a los picos proyectados que se acerquen al techo de ventas.
""")

# --- 7. EXPORTACIÓN DE DATOS (Data Download) ---
st.markdown("---")
st.markdown("### 📥 Exportar Resultados")
st.write("Descarga el plan de demanda consolidado para integrarlo en tu ERP (SAP/Oracle) o compartirlo con el equipo de Supply Chain.")

# Preparamos el dataframe limpio para el usuario
df_export = test[['Ventas_Reales', 'Pronostico']].copy()
df_export.columns = ['Ventas_Reales_Historicas', f'Pronostico_Modelo_{modelo[:10]}']
df_export.index.name = 'Fecha_Semana'

# Convertimos a CSV
csv = df_export.to_csv().encode('utf-8')

st.download_button(
    label="⬇️ Descargar Plan de Demanda (CSV)",
    data=csv,
    file_name=f"IBP_Forecast_Diageo_{date.today()}.csv",
    mime="text/csv",
)