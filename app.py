"""
app.py - Pagina 1: correlaciones macro vs. activos (SPX, NDX, BTC, Oro) y eventos macro (IPC / NFP / FOMC).

Ejecutar:  streamlit run main.py   (main.py arma la navegacion de las 3 paginas)
Dependencias: pip install -r requirements.txt
Opcional:  export FRED_API_KEY=tu_clave   (si no está, usa el CSV público de FRED)
"""
import io
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

st.set_page_config(page_title="Macro vs Activos", layout="wide")

# Tablas centradas (encabezados, índice y celdas)
st.markdown(
    "<style>[data-testid='stTable'] th, [data-testid='stTable'] td "
    "{text-align:center !important;}</style>",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------------
ACTIVOS = {"S&P 500": "^GSPC", "Nasdaq": "^IXIC", "Bitcoin": "BTC-USD", "Oro": "GC=F"}
YF_MACRO = {"DXY": "DX-Y.NYB", "VIX": "^VIX", "US10Y": "^TNX", "US5Y": "^FVX"}
# Series FRED: tasa real 10Y (TIPS), nominal 2Y y 10Y
FRED = {"TIPS10Y": "DFII10", "DGS2": "DGS2", "DGS10": "DGS10"}

# Variables macro que entran a las matrices (todas en cambios, no en niveles)
MACRO = ["DXY", "VIX", "US10Y", "US5Y", "TIPS10Y", "2s10s"]
# Variables que se miden en puntos porcentuales (se usan en diff, no en %)
EN_PP = ["US10Y", "US5Y", "TIPS10Y", "2s10s"]



# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
def _fred_csv(serie: str) -> pd.Series:
    r = requests.get(
        "https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": serie}, timeout=20
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True)
    return pd.to_numeric(df.iloc[:, 0], errors="coerce")


def _fred_api(serie: str, key: str) -> pd.Series:
    r = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={"series_id": serie, "api_key": key, "file_type": "json"},
        timeout=20,
    )
    r.raise_for_status()
    obs = r.json()["observations"]
    return pd.Series(
        {pd.Timestamp(o["date"]): pd.to_numeric(o["value"], errors="coerce") for o in obs}
    )


def _fred_serie(serie: str) -> pd.Series:
    """Serie diaria de FRED: API si hay clave válida; si falla, CSV público."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    s = None
    if key and key != "tu_clave":
        try:
            s = _fred_api(serie, key)
        except Exception:  # noqa: BLE001  (clave inválida / límite): cae al CSV
            s = None
    if s is None:
        s = _fred_csv(serie)
    s.name = serie
    return s


@st.cache_data(ttl=900)
def cargar_precios(dias: int) -> pd.DataFrame:
    tickers = {**ACTIVOS, **YF_MACRO}
    px = yf.download(
        list(tickers.values()), period=f"{dias}d", interval="1d",
        auto_adjust=True, progress=False,
    )["Close"]
    px = px.rename(columns={v: k for k, v in tickers.items()})
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()

    # FRED: publica con 1 día hábil de rezago; se alinea y se rellena hacia adelante
    fred_ok = True
    px_err = ""
    try:
        f = pd.concat({k: _fred_serie(v) for k, v in FRED.items()}, axis=1)
        f.index = pd.to_datetime(f.index).normalize()
        px = px.join(f, how="left")
        px[list(FRED)] = px[list(FRED)].ffill()
        px["2s10s"] = px["DGS10"] - px["DGS2"]
        px["Breakeven10Y"] = px["DGS10"] - px["TIPS10Y"]
    except Exception as e:  # noqa: BLE001
        fred_ok = False
        px_err = f"{type(e).__name__}: {e}"

    px = px.dropna(how="all").ffill().dropna()
    px.attrs["fred_ok"] = fred_ok
    px.attrs["fred_err"] = px_err
    return px


def retornos(px: pd.DataFrame) -> pd.DataFrame:
    r = px.pct_change()
    for c in EN_PP:
        if c in px:
            r[c] = px[c].diff()           # cambio en pp
    r["VIX"] = np.log(px["VIX"]).diff()
    return r.dropna()


# ----------------------------------------------------------------------------
# Barra lateral
# ----------------------------------------------------------------------------
st.sidebar.header("Parámetros")
ventana_corta = st.sidebar.slider("Ventana corta (días)", 15, 60, 30)
ventana_larga = st.sidebar.slider("Ventana larga (días)", 60, 180, 90)
historia = st.sidebar.slider("Historia a descargar (días)", 250, 1500, 730)
activo_sel = st.sidebar.selectbox("Activo para correlación rodante", list(ACTIVOS))

st.title("Macro vs. activos: SPX · NDX · BTC · Oro")

try:
    px = cargar_precios(historia)
except Exception as e:  # noqa: BLE001
    st.error(f"No se pudieron descargar los datos: {e}")
    st.stop()

fred_ok = px.attrs.get("fred_ok", False) and "TIPS10Y" in px
if not fred_ok:
    st.warning(f"No se pudo leer FRED ({px.attrs.get('fred_err', '')}): se omiten tasa real, 2s10s y breakeven.")

macro_vars = [m for m in MACRO if m in px]
ret = retornos(px)
cols_act = list(ACTIVOS)

# ----------------------------------------------------------------------------
# 1) Panel de régimen
# ----------------------------------------------------------------------------
st.subheader("1. Régimen actual")
ult, prev = px.iloc[-1], px.iloc[-2]
cols = st.columns(6 if fred_ok else 4)
cols[0].metric("DXY", f"{ult['DXY']:.2f}", f"{ult['DXY'] / prev['DXY'] - 1:+.2%}")
cols[1].metric("VIX", f"{ult['VIX']:.1f}", f"{ult['VIX'] - prev['VIX']:+.1f}")
cols[2].metric("US10Y", f"{ult['US10Y']:.2f}%", f"{(ult['US10Y'] - prev['US10Y']) * 100:+.0f} pb")
cols[3].metric("Oro", f"{ult['Oro']:.0f}", f"{ult['Oro'] / prev['Oro'] - 1:+.2%}")
if fred_ok:
    cols[4].metric("Tasa real 10Y (TIPS)", f"{ult['TIPS10Y']:.2f}%",
                   f"{(ult['TIPS10Y'] - prev['TIPS10Y']) * 100:+.0f} pb")
    cols[5].metric("Curva 2s10s", f"{ult['2s10s'] * 100:+.0f} pb",
                   f"{(ult['2s10s'] - prev['2s10s']) * 100:+.0f} pb")

vix = ult["VIX"]
if vix >= 30:
    regimen = "ESTRÉS: correlaciones tienden a 1 entre activos de riesgo; reducir tamaño."
elif vix >= 20:
    regimen = "VOLATILIDAD ELEVADA: ampliar stops (ATR), reaccionar a yields/DXY."
else:
    regimen = "CALMA: las correlaciones históricas suelen ser más estables."
st.info(f"VIX {vix:.1f} -> {regimen}")

# ----------------------------------------------------------------------------
# 2) Matrices de correlación (corta vs. larga)
# ----------------------------------------------------------------------------
st.subheader("2. Matriz de correlación de retornos diarios")


def matriz(n: int) -> pd.DataFrame:
    return ret.tail(n).corr().loc[cols_act, macro_vars]


def heatmap(m: pd.DataFrame, titulo: str) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=m.values, x=m.columns, y=m.index, zmin=-1, zmax=1,
        colorscale="RdBu", reversescale=True,
        text=np.round(m.values, 2), texttemplate="%{text}",
    ))
    fig.update_layout(title=titulo, height=320, margin=dict(l=10, r=10, t=40, b=10))
    return fig


m1, m2 = st.columns(2)
m1.plotly_chart(heatmap(matriz(ventana_corta), f"Últimos {ventana_corta} días"), width='stretch')
m2.plotly_chart(heatmap(matriz(ventana_larga), f"Últimos {ventana_larga} días"), width='stretch')

delta = (matriz(ventana_corta) - matriz(ventana_larga)).round(2)
st.caption("Cambio de correlación (corta - larga). Valores grandes = cambio de régimen reciente.")
st.table(delta.style.format("{:+.2f}").background_gradient(cmap="RdBu_r", vmin=-0.6, vmax=0.6))

# ----------------------------------------------------------------------------
# 3) Correlación rodante del activo elegido
# ----------------------------------------------------------------------------
st.subheader(f"3. Correlación rodante de {activo_sel}")
fig = go.Figure()
for var in macro_vars:
    rc = ret[activo_sel].rolling(ventana_larga).corr(ret[var])
    fig.add_trace(go.Scatter(x=rc.index, y=rc, name=f"vs {var}"))
fig.add_hline(y=0, line_dash="dot", line_color="gray")
fig.update_layout(height=420, yaxis_range=[-1, 1], margin=dict(l=10, r=10, t=10, b=10),
                  legend=dict(orientation="h"))
st.plotly_chart(fig, width='stretch')

st.markdown("**Sensibilidad (beta) ventana larga**: retorno del activo ante +1 desvío estándar en cada variable")
r_l = ret.tail(ventana_larga)
betas = {
    a: {v: np.polyfit(r_l[v], r_l[a], 1)[0] * r_l[v].std() for v in macro_vars}
    for a in cols_act
}
st.table(pd.DataFrame(betas).T.style.format("{:+.2%}").background_gradient(cmap="RdBu", axis=None))

# Beta de la ventana corta, en la MISMA unidad que la larga (desvio estandar de la ventana larga):
# la diferencia refleja un cambio de pendiente y no un cambio de volatilidad.
r_c = ret.tail(ventana_corta)
betas_c = {
    a: {v: np.polyfit(r_c[v], r_c[a], 1)[0] * r_l[v].std() for v in macro_vars}
    for a in cols_act
}
st.markdown(
    f"**Sensibilidad (beta) ventana corta ({ventana_corta} d)**: misma unidad que la tabla anterior "
    "(desvío estándar de la ventana larga)"
)
st.table(pd.DataFrame(betas_c).T.style.format("{:+.2%}").background_gradient(cmap="RdBu", axis=None))

d_beta = pd.DataFrame(betas_c).T - pd.DataFrame(betas).T
lim_b = float(np.nanmax(np.abs(d_beta.values))) or 1e-9
st.markdown("**Cambio de beta (corta − larga)**: cuánto cambió la sensibilidad en las últimas semanas")
st.table(d_beta.style.format("{:+.2%}").background_gradient(cmap="RdBu", axis=None, vmin=-lim_b, vmax=lim_b))
st.caption(
    "Positivo = la sensibilidad subió (más positiva o menos negativa); negativo = bajó. Complementa el cambio de "
    "correlación: aquel dice si la relación se movió, este cuánto cambió el efecto sobre el precio. La ventana corta "
    "está contenida en la larga y tiene pocas observaciones: un día extremo (por ejemplo, un salto del VIX) puede "
    "dominar la pendiente. Contrastar con la matriz de correlación."
)

# ----------------------------------------------------------------------------
# 4) Tasas reales y curva (nuevo)
# ----------------------------------------------------------------------------
if fred_ok:
    st.subheader("4. Tasa real 10Y y curva 2s10s")
    cA, cB = st.columns(2)

    # Oro vs tasa real (eje invertido: relación inversa esperada)
    f1 = make_subplots(specs=[[{"secondary_y": True}]])
    f1.add_trace(go.Scatter(x=px.index, y=px["Oro"], name="Oro", line=dict(color="#d4a017")), secondary_y=False)
    f1.add_trace(go.Scatter(x=px.index, y=px["TIPS10Y"], name="TIPS 10Y (eje invertido)",
                            line=dict(color="#1f77b4")), secondary_y=True)
    f1.update_yaxes(autorange="reversed", secondary_y=True)
    f1.update_layout(title="Oro vs tasa real 10Y", height=360, margin=dict(l=10, r=10, t=40, b=10),
                     legend=dict(orientation="h"))
    cA.plotly_chart(f1, width='stretch')

    # Nasdaq vs tasa real
    f2 = make_subplots(specs=[[{"secondary_y": True}]])
    f2.add_trace(go.Scatter(x=px.index, y=px["Nasdaq"], name="Nasdaq", line=dict(color="#2ca02c")), secondary_y=False)
    f2.add_trace(go.Scatter(x=px.index, y=px["TIPS10Y"], name="TIPS 10Y (eje invertido)",
                            line=dict(color="#1f77b4")), secondary_y=True)
    f2.update_yaxes(autorange="reversed", secondary_y=True)
    f2.update_layout(title="Nasdaq vs tasa real 10Y", height=360, margin=dict(l=10, r=10, t=40, b=10),
                     legend=dict(orientation="h"))
    cB.plotly_chart(f2, width='stretch')

    cC, cD = st.columns(2)
    # Curva 2s10s con línea de inversión
    f3 = go.Figure(go.Scatter(x=px.index, y=px["2s10s"] * 100, name="2s10s (pb)", line=dict(color="#9467bd")))
    f3.add_hline(y=0, line_dash="dot", line_color="gray")
    f3.update_layout(title="Curva 2s10s (pb): <0 = invertida", height=320,
                     margin=dict(l=10, r=10, t=40, b=10))
    cC.plotly_chart(f3, width='stretch')

    # Descomposición de la tasa nominal 10Y: real + breakeven
    f4 = go.Figure()
    f4.add_trace(go.Scatter(x=px.index, y=px["TIPS10Y"], name="Tasa real", stackgroup="one"))
    f4.add_trace(go.Scatter(x=px.index, y=px["Breakeven10Y"], name="Breakeven (inflación esperada)", stackgroup="one"))
    f4.update_layout(title="US10Y = tasa real + breakeven", height=320, margin=dict(l=10, r=10, t=40, b=10),
                     legend=dict(orientation="h"))
    cD.plotly_chart(f4, width='stretch')

    # Lectura automática del último mes
    n = 20
    d_real = (px["TIPS10Y"].iloc[-1] - px["TIPS10Y"].iloc[-n]) * 100
    d_be = (px["Breakeven10Y"].iloc[-1] - px["Breakeven10Y"].iloc[-n]) * 100
    d_curva = (px["2s10s"].iloc[-1] - px["2s10s"].iloc[-n]) * 100
    if d_real > 0 and d_be <= 0:
        lectura = "sube la tasa real con breakeven estable/en baja: ajuste monetario 'puro', presión sobre oro y Nasdaq."
    elif d_real > 0 and d_be > 0:
        lectura = "suben real y breakeven: nominal sube por inflación esperada además de política; oro resiste mejor."
    elif d_real <= 0:
        lectura = "cae la tasa real: viento a favor para oro y tecnología."
    st.info(
        f"Últimas {n} ruedas: tasa real {d_real:+.0f} pb · breakeven {d_be:+.0f} pb · 2s10s {d_curva:+.0f} pb. "
        f"Lectura: {lectura}"
    )
    st.caption(
        "Con la Fed subiendo tasas, una curva que se aplana (2s10s baja) por suba del tramo corto es "
        "típica de ajuste hawkish; una curva que se empina por caída del 2Y anticipa recortes/recesión. "
        "FRED publica con 1 día hábil de rezago: el último dato de TIPS/2s10s puede ser el de ayer."
    )

# ----------------------------------------------------------------------------
# 5) Eventos macro: IPC / NFP
# ----------------------------------------------------------------------------
import datetime as dt

ART = "America/Argentina/Buenos_Aires"

# Activos para medir la reaccion desde el dato (futuros donde hay cotizacion pre-apertura)
REACCION = {
    "S&P 500 (ES=F)": ("ES=F", "pct"),
    "Nasdaq (NQ=F)": ("NQ=F", "pct"),
    "Bitcoin": ("BTC-USD", "pct"),
    "Oro": ("GC=F", "pct"),
    "DXY": ("DX-Y.NYB", "pct"),
    "VIX": ("^VIX", "pct"),
    "US10Y": ("^TNX", "pb"),
    "US5Y": ("^FVX", "pb"),
}
EN_GRAFICO = ["S&P 500 (ES=F)", "Nasdaq (NQ=F)", "Bitcoin", "Oro", "DXY"]

SESGOS = {
    "CALIENTE (hawkish)": {
        "Fed": "Revive la suba en octubre", "US2Y / US5Y": "↑↑ (curva se aplana)", "DXY": "↑",
        "S&P 500": "↓", "Nasdaq": "↓↓", "Bitcoin": "↓↓", "Oro": "↓",
    },
    "EN LÍNEA": {
        "Fed": "Sin cambios en la trayectoria", "US2Y / US5Y": "↔", "DXY": "↔",
        "S&P 500": "↔ (foco en supercore)", "Nasdaq": "↔", "Bitcoin": "↔", "Oro": "↔",
    },
    "SUAVE (dovish)": {
        "Fed": "Baja la probabilidad de más alzas", "US2Y / US5Y": "↓↓", "DXY": "↓",
        "S&P 500": "↑", "Nasdaq": "↑↑", "Bitcoin": "↑↑", "Oro": "↑↑",
    },
    "MIXTO (titular alto, núcleo en línea o suave)": {
        "Fed": "Neutro: la energía no cambia la trayectoria", "US2Y / US5Y": "↔", "DXY": "↔",
        "S&P 500": "↔", "Nasdaq": "↔", "Bitcoin": "↔", "Oro": "↑ (breakevens)",
    },
    "FUERTE (hawkish)": {
        "Fed": "Más alzas en juego", "US2Y / US5Y": "↑↑", "DXY": "↑",
        "S&P 500": "↓", "Nasdaq": "↓↓", "Bitcoin": "↓↓", "Oro": "↓",
    },
    "EN LÍNEA / MIXTO": {
        "Fed": "Sin cambios en la trayectoria", "US2Y / US5Y": "↔", "DXY": "↔",
        "S&P 500": "↔", "Nasdaq": "↔", "Bitcoin": "↔", "Oro": "↔",
    },
    "DÉBIL MODERADO (risk-on)": {
        "Fed": "Menor probabilidad de más alzas", "US2Y / US5Y": "↓", "DXY": "↓",
        "S&P 500": "↑", "Nasdaq": "↑↑", "Bitcoin": "↑↑", "Oro": "↑",
    },
    "DÉBIL RECESIVO (risk-off)": {
        "Fed": "Pausa; el mercado empieza a descontar recortes", "US2Y / US5Y": "↓↓ (curva se empina)",
        "DXY": "↔ / ↓", "S&P 500": "↓", "Nasdaq": "↓", "Bitcoin": "↓ / ↔", "Oro": "↑↑",
    },
}


SESGOS.update({
    "FUERTE + SALARIOS CALIENTES (hawkish fuerte)": {
        "Fed": "Suba de diciembre casi segura; se abre la puerta a más", "US2Y / US5Y": "↑↑", "DXY": "↑↑",
        "S&P 500": "↓", "Nasdaq": "↓↓", "Bitcoin": "↓↓", "Oro": "↓↓",
    },
    "FUERTE + SALARIOS BLANDOS (señal ambigua)": {
        "Fed": "Empleo sólido sin presión salarial: la suba no se refuerza", "US2Y / US5Y": "↔ / ↑",
        "DXY": "↔ / ↑", "S&P 500": "↔ / ↑", "Nasdaq": "↔", "Bitcoin": "↔", "Oro": "↔",
    },
    "EN LÍNEA + SALARIOS CALIENTES (sesgo hawkish)": {
        "Fed": "Sube el riesgo de más alzas", "US2Y / US5Y": "↑", "DXY": "↑",
        "S&P 500": "↓", "Nasdaq": "↓", "Bitcoin": "↓", "Oro": "↓",
    },
    "EN LÍNEA + SALARIOS BLANDOS (sesgo dovish)": {
        "Fed": "Baja la presión salarial", "US2Y / US5Y": "↓", "DXY": "↓",
        "S&P 500": "↑", "Nasdaq": "↑", "Bitcoin": "↑", "Oro": "↑",
    },
    "DÉBIL + SALARIOS CALIENTES (estanflación, señal mixta)": {
        "Fed": "Dilema: empleo flojo con salarios altos; la suba sigue viva", "US2Y / US5Y": "↔ / ↑",
        "DXY": "↔ / ↑", "S&P 500": "↓", "Nasdaq": "↓", "Bitcoin": "↓", "Oro": "↔ / ↑",
    },
    "DÉBIL + SALARIOS BLANDOS (risk-on pleno)": {
        "Fed": "Se desactiva la suba", "US2Y / US5Y": "↓↓", "DXY": "↓",
        "S&P 500": "↑", "Nasdaq": "↑↑", "Bitcoin": "↑↑", "Oro": "↑↑",
    },
})


def clasificar_ipc(s_core: float, s_tit: float) -> str:
    """Escenario segun sorpresa (real - consenso, en pp) del subyacente y del titular m/m."""
    if s_core >= 0.1:
        return "CALIENTE (hawkish)"
    if s_tit >= 0.1 and s_core <= 0:
        return "MIXTO (titular alto, núcleo en línea o suave)"
    if s_core <= -0.1:
        return "SUAVE (dovish)"
    return "EN LÍNEA"


def clasificar_nfp(emp: float, emp_c: float, des: float, des_c: float,
                   ahe: float | None = None, ahe_c: float | None = None) -> str:
    """Escenario segun empleos (miles), desempleo (%) y salarios AHE m/m (%) reales vs. consenso.

    Sin AHE (o con sorpresa salarial menor a 0,1 pp) se mantiene la clasificacion de empleo y desempleo.
    Con sorpresa salarial de 0,1 pp o mas el escenario se matiza (salarios calientes / blandos).
    Un escenario recesivo no se modifica.
    """
    s = emp - emp_c
    d = round(des - des_c, 2)
    if emp < 0 or d >= 0.3 or (s <= -100 and d >= 0.2):
        return "DÉBIL RECESIVO (risk-off)"
    if s <= -30:
        base = "DÉBIL MODERADO (risk-on)"
    elif s >= 50 and d <= 0:
        base = "FUERTE (hawkish)"
    else:
        base = "EN LÍNEA / MIXTO"
    if ahe is None or ahe_c is None:
        return base
    sa = round(ahe - ahe_c, 2)
    if sa >= 0.1:
        caliente = True
    elif sa <= -0.1:
        caliente = False
    else:
        return base
    if base.startswith("FUERTE"):
        return ("FUERTE + SALARIOS CALIENTES (hawkish fuerte)" if caliente
                else "FUERTE + SALARIOS BLANDOS (señal ambigua)")
    if base.startswith("DÉBIL"):
        return ("DÉBIL + SALARIOS CALIENTES (estanflación, señal mixta)" if caliente
                else "DÉBIL + SALARIOS BLANDOS (risk-on pleno)")
    return ("EN LÍNEA + SALARIOS CALIENTES (sesgo hawkish)" if caliente
            else "EN LÍNEA + SALARIOS BLANDOS (sesgo dovish)")


# ---- FOMC: calendario, historial, escenarios --------------------------------
FOMC_CALENDARIO = [dt.date(2026, 10, 28), dt.date(2026, 12, 9)]   # dia de la decision (comunicado 15:00 ART)
FOMC_FECHA = next((d for d in FOMC_CALENDARIO if d >= pd.Timestamp.now(tz=ART).date()), FOMC_CALENDARIO[-1])

FOMC_HIST = [
    ("2024-01-31", "Mantiene"), ("2024-03-20", "Mantiene"), ("2024-05-01", "Mantiene"),
    ("2024-06-12", "Mantiene"), ("2024-07-31", "Mantiene"), ("2024-09-18", "Baja"),
    ("2024-11-07", "Baja"), ("2024-12-18", "Baja"),
    ("2025-01-29", "Mantiene"), ("2025-03-19", "Mantiene"), ("2025-05-07", "Mantiene"),
    ("2025-06-18", "Mantiene"), ("2025-07-30", "Mantiene"), ("2025-09-17", "Baja"),
    ("2025-10-29", "Baja"), ("2025-12-10", "Baja"),
    ("2026-01-28", "Mantiene"), ("2026-03-18", "Mantiene"), ("2026-04-29", "Mantiene"),
    ("2026-06-17", "Mantiene"), ("2026-07-29", "Mantiene"), ("2026-09-16", "Sube"),
]

SESGOS.update({
    "SUBA SORPRESIVA (hawkish shock)": {
        "Fed": "El ciclo de alzas se extiende", "US2Y / US5Y": "↑↑", "DXY": "↑↑",
        "S&P 500": "↓↓", "Nasdaq": "↓↓", "Bitcoin": "↓↓", "Oro": "↓↓",
    },
    "SUBA DESCONTADA (el tono decide)": {
        "Fed": "Sin sorpresa en la decisión; manda la conferencia", "US2Y / US5Y": "↔", "DXY": "↔",
        "S&P 500": "↔", "Nasdaq": "↔", "Bitcoin": "↔", "Oro": "↔",
    },
    "SUBA DESCONTADA CON GUÍA DOVISH (cierre del ciclo)": {
        "Fed": "Última suba del ciclo", "US2Y / US5Y": "↓", "DXY": "↓",
        "S&P 500": "↑", "Nasdaq": "↑↑", "Bitcoin": "↑↑", "Oro": "↑",
    },
    "SUBA DESCONTADA CON GUÍA HAWKISH (más alzas)": {
        "Fed": "Se abre la puerta a más alzas", "US2Y / US5Y": "↑", "DXY": "↑",
        "S&P 500": "↓", "Nasdaq": "↓↓", "Bitcoin": "↓↓", "Oro": "↓",
    },
    "MANTIENE CON SESGO HAWKISH (hawkish hold)": {
        "Fed": "Pausa con sesgo de suba (próxima reunión viva)", "US2Y / US5Y": "↑", "DXY": "↑",
        "S&P 500": "↓", "Nasdaq": "↓", "Bitcoin": "↓", "Oro": "↓",
    },
    "MANTIENE NEUTRAL (en línea)": {
        "Fed": "Sin cambios; foco en la conferencia de prensa", "US2Y / US5Y": "↔", "DXY": "↔",
        "S&P 500": "↔", "Nasdaq": "↔", "Bitcoin": "↔", "Oro": "↔",
    },
    "MANTIENE CON SESGO DOVISH (dovish hold)": {
        "Fed": "Pausa y señal de fin del ciclo", "US2Y / US5Y": "↓↓", "DXY": "↓",
        "S&P 500": "↑", "Nasdaq": "↑↑", "Bitcoin": "↑↑", "Oro": "↑↑",
    },
    "MANTIENE CONTRA LO DESCONTADO (dovish shock)": {
        "Fed": "No sube pese a lo descontado: el mercado recorta la senda", "US2Y / US5Y": "↓↓", "DXY": "↓↓",
        "S&P 500": "↑↑", "Nasdaq": "↑↑", "Bitcoin": "↑↑", "Oro": "↑↑",
    },
    "RECORTE (el motivo decide)": {
        "Fed": "Giro dovish; el motivo define la lectura", "US2Y / US5Y": "↓↓", "DXY": "↓",
        "S&P 500": "↑ si es preventivo / ↓ si es recesivo", "Nasdaq": "↑ si es preventivo / ↓ si es recesivo",
        "Bitcoin": "↑ / ↓", "Oro": "↑↑",
    },
})


def clasificar_fomc(decision: str, p_suba: float, tono: str, disid: int) -> str:
    """Escenario segun la decision, lo descontado (prob. de suba, %), el tono y las disidencias a favor de suba."""
    if decision.startswith("Sube"):
        if p_suba < 50:
            return "SUBA SORPRESIVA (hawkish shock)"
        if tono == "Dovish":
            return "SUBA DESCONTADA CON GUÍA DOVISH (cierre del ciclo)"
        if tono == "Hawkish":
            return "SUBA DESCONTADA CON GUÍA HAWKISH (más alzas)"
        return "SUBA DESCONTADA (el tono decide)"
    if decision.startswith("Baja"):
        return "RECORTE (el motivo decide)"
    if p_suba >= 50:
        return "MANTIENE CONTRA LO DESCONTADO (dovish shock)"
    if tono == "Hawkish" or disid >= 2:
        return "MANTIENE CON SESGO HAWKISH (hawkish hold)"
    if tono == "Dovish":
        return "MANTIENE CON SESGO DOVISH (dovish hold)"
    return "MANTIENE NEUTRAL (en línea)"


@st.cache_data(ttl=120)
def reaccion_desde_dato(evento_iso: str):
    """Variacion de cada activo desde la hora del dato (velas de 5 min). Devuelve (tabla, curvas)."""
    ev = pd.Timestamp(evento_iso, tz=ART)
    filas, curvas = [], {}
    for nombre, (tkr, tipo) in REACCION.items():
        try:
            d = yf.download(tkr, period="5d", interval="5m", progress=False, auto_adjust=True)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            s = d["Close"].dropna()
            idx = pd.DatetimeIndex(s.index)
            idx = idx.tz_localize("UTC") if idx.tz is None else idx
            s.index = idx.tz_convert(ART)
        except Exception:  # noqa: BLE001
            continue
        previas = s[s.index <= ev - pd.Timedelta(minutes=5)]   # ultima vela cerrada antes del dato
        post = s[s.index >= ev]
        if previas.empty or post.empty:
            continue
        base, ult = float(previas.iloc[-1]), float(post.iloc[-1])
        if tipo == "pb":
            var = f"{(ult - base) * 100:+.0f} pb"
        else:
            var = f"{(ult / base - 1) * 100:+.2f}%"
            curvas[nombre] = (s[s.index >= ev - pd.Timedelta(minutes=60)] / base - 1) * 100
        filas.append({"Activo": nombre, "Antes del dato": f"{base:,.2f}",
                      "Último": f"{ult:,.2f}", "Variación": var})
    return pd.DataFrame(filas), pd.DataFrame(curvas)


def hora_art(fecha: dt.date, h_et: int, m_et: int = 0) -> dt.time:
    """Hora de Buenos Aires para un horario fijo de Nueva York (cambia con el horario de verano de EE.UU.)."""
    t = pd.Timestamp(f"{fecha.isoformat()} {h_et:02d}:{m_et:02d}", tz="America/New_York")
    return t.tz_convert(ART).time().replace(second=0, microsecond=0)


st.subheader("5. Eventos macro: IPC / NFP")
st.caption(
    "Régimen: la Fed está en ciclo de alzas, así que manda la sorpresa frente al consenso "
    "(el núcleo en el IPC; empleos, desempleo y revisiones en el NFP)."
)
evento = st.radio("Evento", ["IPC (CPI)", "NFP (empleo)", "FOMC (tasas)"], horizontal=True, key="ev_tipo")

if evento.startswith("IPC"):
    st.markdown("**Consenso**")
    cc = st.columns(4)
    c_core_m = cc[0].number_input("Subyacente m/m (%)", value=0.2, step=0.1, format="%.1f", key="cpi_c_core_m")
    c_tit_m = cc[1].number_input("Titular m/m (%)", value=0.6, step=0.1, format="%.1f", key="cpi_c_tit_m")
    c_core_a = cc[2].number_input("Subyacente a/a (%)", value=2.5, step=0.1, format="%.1f", key="cpi_c_core_a")
    c_tit_a = cc[3].number_input("Titular a/a (%)", value=3.6, step=0.1, format="%.1f", key="cpi_c_tit_a")
    st.markdown("**Dato publicado** (cargarlo al salir; con el consenso cargado el escenario es 'en línea')")
    rr = st.columns(4)
    r_core_m = rr[0].number_input("Subyacente m/m (%)", value=0.2, step=0.1, format="%.1f", key="cpi_r_core_m")
    r_tit_m = rr[1].number_input("Titular m/m (%)", value=0.6, step=0.1, format="%.1f", key="cpi_r_tit_m")
    r_core_a = rr[2].number_input("Subyacente a/a (%)", value=2.5, step=0.1, format="%.1f", key="cpi_r_core_a")
    r_tit_a = rr[3].number_input("Titular a/a (%)", value=3.6, step=0.1, format="%.1f", key="cpi_r_tit_a")

    s_core, s_tit = round(r_core_m - c_core_m, 2), round(r_tit_m - c_tit_m, 2)
    mm = st.columns(4)
    mm[0].metric("Sorpresa subyacente m/m", f"{s_core:+.1f} pp", delta_color="off")
    mm[1].metric("Sorpresa titular m/m", f"{s_tit:+.1f} pp", delta_color="off")
    mm[2].metric("Sorpresa subyacente a/a", f"{round(r_core_a - c_core_a, 2):+.1f} pp", delta_color="off")
    mm[3].metric("Sorpresa titular a/a", f"{round(r_tit_a - c_tit_a, 2):+.1f} pp", delta_color="off")

    esc = clasificar_ipc(s_core, s_tit)
    st.caption(
        "Anterior: subyacente 0,3% m/m y 2,4% a/a; titular 0,4% m/m y 3,4% a/a. A un decimal, un 0,3% de "
        "núcleo (con consenso 0,2%) ya es sorpresa al alza. Mirar también supercore, vivienda y breakevens a 5 años."
    )
elif evento.startswith("NFP"):
    st.caption(
        "Valores cargados: NFP de octubre (publicación 6/11): consenso 60k, desempleo 4,2% y salarios +0,3% m/m. "
        "El dato publicado arranca igual al consenso (escenario 'en línea'): cargar el real al salir. "
        "Anterior: empleos +29k, desempleo 4,2%, AHE +0,1% m/m. Editar para el próximo reporte."
    )
    st.markdown("**Consenso**")
    cc = st.columns(3)
    c_emp = cc[0].number_input("Empleos (miles)", value=60, step=5, key="nfp_c_emp")
    c_des = cc[1].number_input("Desempleo (%)", value=4.2, step=0.1, format="%.1f", key="nfp_c_des")
    c_ahe = cc[2].number_input("Salarios AHE m/m (%)", value=0.3, step=0.1, format="%.1f", key="nfp_c_ahe")
    st.markdown("**Dato publicado**")
    rr = st.columns(4)
    r_emp = rr[0].number_input("Empleos (miles)", value=60, step=5, key="nfp_r_emp")
    r_des = rr[1].number_input("Desempleo (%)", value=4.2, step=0.1, format="%.1f", key="nfp_r_des")
    r_ahe = rr[2].number_input("Salarios AHE m/m (%)", value=0.3, step=0.1, format="%.1f", key="nfp_r_ahe")
    r_rev = rr[3].number_input("Revisiones netas meses previos (miles)", value=0, step=5, key="nfp_r_rev")

    mm = st.columns(4)
    mm[0].metric("Sorpresa empleos", f"{r_emp - c_emp:+,.0f}k", delta_color="off")
    mm[1].metric("Sorpresa desempleo", f"{round(r_des - c_des, 2):+.1f} pp", delta_color="off")
    mm[2].metric("Sorpresa salarios (AHE)", f"{round(r_ahe - c_ahe, 2):+.1f} pp", delta_color="off")
    mm[3].metric("Revisiones netas", f"{r_rev:+,.0f}k", delta_color="off")
    if r_rev <= -50:
        st.warning("Revisiones netas negativas: sesgo hacia una lectura más débil que el titular.")
    elif r_rev >= 50:
        st.warning("Revisiones netas positivas: sesgo hacia una lectura más fuerte que el titular.")

    esc = clasificar_nfp(r_emp, c_emp, r_des, c_des, r_ahe, c_ahe)
    st.caption(
        "Reglas: recesivo = empleos negativos, desempleo +0,3 pp o más sobre el consenso, o miss de 100k con "
        "desempleo +0,2 pp; débil moderado = miss de 30k o más sin señales recesivas; fuerte = beat de 50k o "
        "más con desempleo igual o menor. Salarios (AHE m/m): sorpresa de +0,1 pp o más = calientes (sesgo "
        "hawkish); de -0,1 pp o menos = blandos (sesgo dovish). Con empleo fuerte, salarios blandos dejan la "
        "señal ambigua; con empleo débil y salarios calientes la lectura es de estanflación (mixta). "
        "Un escenario recesivo no se modifica."
    )

else:
    st.caption(
        "Comunicado a las 14:00 ET y conferencia a las 14:30 ET (15:00 y 15:30 hora Argentina con horario de "
        "verano de EE.UU.; 16:00 y 16:30 en invierno). El primer movimiento "
        "suele revertirse con la conferencia. Verificar si la reunión incluye proyecciones (SEP: marzo, junio, "
        "septiembre y diciembre)."
    )
    cf = st.columns(4)
    f_dec = cf[0].selectbox("Decisión", ["Mantiene", "Sube 25 pb", "Baja 25 pb"], key="fomc_dec")
    f_p = cf[1].number_input("Prob. de suba descontada (%)", value=15, min_value=0, max_value=100, step=5,
                             key="fomc_p")
    f_tono = cf[2].select_slider("Tono del comunicado y la conferencia", options=["Dovish", "Neutral", "Hawkish"],
                                 value="Neutral", key="fomc_tono")
    f_dis = cf[3].number_input("Disidencias a favor de suba", value=0, min_value=0, max_value=12, step=1,
                               key="fomc_dis")
    esc = clasificar_fomc(f_dec, f_p, f_tono, f_dis)
    st.caption(
        "Prob. descontada por defecto: ~15% (CME FedWatch, 23/10); actualizar con el valor del día. "
        "Con 2 o más disidencias a favor de suba, un 'mantiene' se trata como hawkish hold. "
        "Si la decisión contradice lo descontado (hold con suba muy probable), la reacción es un shock."
    )

    with st.expander("Historial de reacciones en días de FOMC (cierre a cierre)"):
        filas_h = []
        for fecha_h, dec_h in FOMC_HIST:
            ts_h = pd.Timestamp(fecha_h)
            if ts_h in ret.index:
                x_h = ret.loc[ts_h]
                filas_h.append({
                    "Fecha": fecha_h, "Decisión": dec_h,
                    "S&P 500 (%)": x_h["S&P 500"] * 100, "Nasdaq (%)": x_h["Nasdaq"] * 100,
                    "Bitcoin (%)": x_h["Bitcoin"] * 100, "Oro (%)": x_h["Oro"] * 100,
                    "DXY (%)": x_h["DXY"] * 100,
                    "US10Y (pb)": x_h["US10Y"] * 100, "US5Y (pb)": x_h["US5Y"] * 100,
                })
        if filas_h:
            hist = pd.DataFrame(filas_h)
            num_cols = [c for c in hist.columns if c.endswith("(%)") or c.endswith("(pb)")]
            fmt = {c: ("{:+.0f}" if c.endswith("(pb)") else "{:+.2f}") for c in num_cols}
            st.table(hist.set_index("Fecha").style.format(fmt))
            prom = hist.groupby("Decisión")[num_cols].mean()
            prom.insert(0, "n", hist.groupby("Decisión").size())
            st.markdown("**Promedio por tipo de decisión**")
            st.table(prom.style.format({"n": "{:.0f}", **fmt}))
            st.caption(
                "Rendimiento cierre a cierre del día de la decisión (no la reacción intradía; BTC opera 24/7). "
                "Con pocas observaciones por tipo (una sola suba) el promedio es orientativo. "
                "Fechas y decisiones cargadas a mano: verificar contra el calendario oficial de la Fed."
            )
        else:
            st.info("Sin días de FOMC dentro de la historia descargada: ampliar 'Historia a descargar'.")

st.markdown(f"**Escenario: {esc}**")
st.table(pd.DataFrame({"Sesgo inicial probable": SESGOS[esc]}))

# ---- Reaccion desde el dato -------------------------------------------------
st.markdown("#### Reacción desde el dato (hora Argentina)")
ahora = pd.Timestamp.now(tz=ART)
cr = st.columns(2)
ev_clave = "fomc" if evento.startswith("FOMC") else ("ipc" if evento.startswith("IPC") else "nfp")
f_ev = cr[0].date_input("Fecha del dato", value=(FOMC_FECHA if ev_clave == "fomc" else ahora.date()),
                        key=f"ev_fecha_{ev_clave}")
h_ev = cr[1].time_input("Hora de publicación",
                        value=(hora_art(f_ev, 14, 0) if ev_clave == "fomc" else hora_art(f_ev, 8, 30)),
                        key=f"ev_hora_{ev_clave}")
evento_iso = f"{f_ev.isoformat()}T{h_ev.strftime('%H:%M')}:00"

if pd.Timestamp(evento_iso, tz=ART) > ahora:
    st.info("El dato todavía no salió: la reacción se mide cuando haya velas posteriores a la hora indicada.")
else:
    with st.spinner("Descargando velas de 5 minutos..."):
        tabla_rx, curvas_rx = reaccion_desde_dato(evento_iso)
    if tabla_rx.empty:
        st.info("Sin velas de 5 minutos para esa fecha y hora (fin de semana, feriado o fuera de los últimos 5 días).")
    else:
        st.table(tabla_rx.set_index("Activo"))
        cols_g = [c for c in EN_GRAFICO if c in curvas_rx.columns]
        if cols_g:
            fig_rx = go.Figure()
            for c in cols_g:
                serie = curvas_rx[c].dropna()
                fig_rx.add_trace(go.Scatter(x=serie.index.tz_localize(None), y=serie.values, name=c, mode="lines"))
            ev_naive = pd.Timestamp(evento_iso)
            fig_rx.add_shape(type="line", x0=ev_naive, x1=ev_naive, y0=0, y1=1, yref="paper",
                             line=dict(dash="dot", color="gray"))
            if ev_clave == "fomc":
                conf_x = ev_naive + pd.Timedelta(minutes=30)
                fig_rx.add_shape(type="line", x0=conf_x, x1=conf_x, y0=0, y1=1, yref="paper",
                                 line=dict(dash="dot", color="orange"))
                fig_rx.add_annotation(x=conf_x, y=1, yref="paper", text="Conferencia", showarrow=False,
                                      yanchor="bottom")
            fig_rx.update_layout(height=380, yaxis_title="% desde el dato", margin=dict(l=10, r=10, t=10, b=10),
                                 legend=dict(orientation="h"))
            st.plotly_chart(fig_rx, width="stretch")
        st.caption(
            "Variación desde la última vela cerrada antes de la hora del dato. S&P y Nasdaq se miden con futuros "
            "(cotizan antes de la apertura); los índices pueden venir con ~15 min de retraso. "
            "No operar el primer movimiento: esperar el cierre de la vela de 15 min y confirmar con US2Y/DXY."
        )
