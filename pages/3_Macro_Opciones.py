"""
pages/3_Macro_Opciones.py - Cruce de la senal de opciones BTC con el panel macro (US10Y, DXY, VIX).

Lee el historial de collector.py (SQLite) y descarga los precios macro de yfinance.
No depende de app.py: es una pagina independiente.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
import yfinance as yf  # noqa: E402

import opciones_lib as ol  # noqa: E402

st.set_page_config(page_title="Macro x Opciones", layout="wide")

C_A, C_B, C_C, C_GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85"
TICKERS = {"BTC": "BTC-USD", "DXY": "DX-Y.NYB", "US10Y": "^TNX", "VIX": "^VIX"}
MACRO_COLS = ["US10Y", "DXY", "VIX"]


# ----------------------------------------------------------------------------
# Utilidades de UI
# ----------------------------------------------------------------------------
def show(fig: go.Figure) -> None:
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_df(df, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def estilo(fig: go.Figure, h: int = 320, **kw) -> go.Figure:
    opts = dict(height=h, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                legend=dict(orientation="h", y=1.12), bargap=0.25)
    opts.update(kw)
    fig.update_layout(**opts)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,.18)", zeroline=False)
    return fig


avisos: list[str] = []


def seguro(fn, nombre: str):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        avisos.append(f"{nombre}: {e}")
        return None


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def _macro(dias: int) -> pd.DataFrame:
    px = yf.download(list(TICKERS.values()), period=f"{dias}d", interval="1d",
                     auto_adjust=True, progress=False)["Close"]
    px = px.rename(columns={v: k for k, v in TICKERS.items()})
    if getattr(px.index, "tz", None) is not None:
        px.index = px.index.tz_localize(None)
    px.index = pd.DatetimeIndex(px.index).normalize()
    return px


@st.cache_data(ttl=3600, show_spinner=False)
def _dvol():
    return ol.fetch_dvol(1100)


@st.cache_data(ttl=900, show_spinner=False)
def _spot():
    return ol.fetch_spot_daily(ol.SPOT_PAIRS)


@st.cache_data(ttl=3600, show_spinner=False)
def _funding():
    return ol.fetch_funding_daily(1000)


# ----------------------------------------------------------------------------
# Barra lateral
# ----------------------------------------------------------------------------
st.sidebar.header("Macro x Opciones")
db_path = st.sidebar.text_input("Base SQLite", value=ol.DB_PATH)
v_corta = st.sidebar.slider("Ventana corta (dias habiles)", 15, 60, 30)
v_larga = st.sidebar.slider("Ventana larga (dias habiles)", 60, 250, 90)
historia = st.sidebar.slider("Historia macro a descargar (dias)", 300, 1500, 730)
if st.sidebar.button("Actualizar datos"):
    st.cache_data.clear()

st.title("Macro x Opciones BTC")
st.caption("Como se relaciona el posicionamiento en opciones de BTC con US10Y, DXY y VIX")

# ----------------------------------------------------------------------------
# Carga y armado
# ----------------------------------------------------------------------------
px = seguro(lambda: _macro(historia), "yfinance (macro)")
if px is None or px.empty:
    st.error("No se pudieron descargar los precios macro; reintenta en unos minutos.")
    for a in avisos:
        st.warning(a)
    st.stop()

px = px.dropna(subset=[c for c in ("DXY", "US10Y") if c in px.columns], how="any")
if len(px) < 60:
    st.error(f"Datos macro insuficientes ({len(px)} dias habiles); reintenta en unos minutos.")
    st.stop()
ret = ol.retornos_macro(px)

con = ol.db_connect(db_path)
snaps = ol.load_snapshots(con)
diarios = ol.snapshots_diarios(snaps)
flow = ol.load_flow(con)
con.close()
dvol_df = seguro(_dvol, "DVOL (Deribit)")
spot_res = seguro(_spot, "Binance spot")
spot_df = spot_res[0] if spot_res else None
fund = seguro(_funding, "Binance funding")

panel = ol.panel_senales_diario(diarios, dvol_df, spot_df, fund)     # niveles diarios (24/7)
signals = pd.concat([ol.senales_opciones(flow, dvol_df, diarios, ret.index),
                     ol.senales_cripto(panel, ret.index)], axis=1)
filas = pd.concat([ret[["BTC"]].rename(columns={"BTC": "BTC (retorno)"}), signals], axis=1)
macro_ret = ret[MACRO_COLS]

# ----------------------------------------------------------------------------
# 1) Regimen combinado
# ----------------------------------------------------------------------------
st.subheader("1. Viento macro y posicionamiento")
reg = ol.regimen_macro(px)
ctx = ol.ctx_posicionamiento(snaps, diarios, flow)
lect = ol.puntuar_senales(ctx)
pos = lect["pos"]

c1, c2, c3, c4 = st.columns(4)
if reg:
    c1.metric("US10Y", f"{reg['US10Y']['nivel']:.2f}%", f"{reg['US10Y']['cambio'] * 100:+.0f} pb en 5d", delta_color="off")
    c1.caption(f"z = {reg['US10Y']['z']:+.1f}")
    c2.metric("DXY", f"{reg['DXY']['nivel']:.2f}", f"{reg['DXY']['cambio']:+.2%} en 5d", delta_color="off")
    c2.caption(f"z = {reg['DXY']['z']:+.1f}")
    c3.metric("Viento macro para BTC", reg["etiqueta"], f"z promedio {reg['viento']:+.2f}", delta_color="off")
else:
    c1.metric("US10Y", "n/d")
    c3.metric("Viento macro para BTC", "n/d")
c4.metric("Posicionamiento en opciones", "n/d" if np.isnan(pos) else f"{pos:+.2f}",
          help="Promedio de senales de posicionamiento (P/C OI, prima comprada, delta-flujo, skew): -1 defensivo, +1 alcista")

etq = ol.combinar_macro_opciones(pos, reg["viento"] if reg else np.nan)
(st.warning if etq.startswith(("FRAGIL", "SOBRECOBERTURA")) else st.success if etq.startswith("ALINEADO ALCISTA")
 else st.info)(etq)

if len(snaps):
    edad_h = (time.time() - float(snaps["ts"].iloc[-1])) / 3600
    if edad_h > 3:
        st.warning(f"El ultimo snapshot tiene {edad_h:.0f} h: revisar que el collector siga corriendo.")
with st.expander("Detalle del posicionamiento"):
    if len(lect["tabla"]):
        show_df(lect["tabla"][lect["tabla"]["grupo"] == "Posicionamiento"]
                .rename(columns={"grupo": "Grupo", "senal": "Senal", "valor": "Valor", "puntaje": "Puntaje", "regla": "Regla"}),
                hide_index=True)
    else:
        st.info("Todavia no hay datos de posicionamiento en la base (snapshots y flujo del collector).")
st.caption("Viento macro = promedio de los z-scores del cambio a 5 dias de US10Y y DXY contra el ultimo año. "
           "Es un filtro de contexto, no un gatillo.")

# ----------------------------------------------------------------------------
# 2) Cobertura de datos
# ----------------------------------------------------------------------------
st.subheader("2. Cobertura de datos")
cob = pd.DataFrame({
    "Serie": filas.columns,
    "Observaciones": [int(filas[c].notna().sum()) for c in filas.columns],
    "Desde": [filas[c].dropna().index.min().date() if filas[c].notna().any() else None for c in filas.columns],
    "Hasta": [filas[c].dropna().index.max().date() if filas[c].notna().any() else None for c in filas.columns],
})
cob["Estado"] = np.where(cob["Observaciones"] >= v_larga, "completa",
                         np.where(cob["Observaciones"] >= ol.MIN_OBS_CORR, "parcial", "insuficiente"))
show_df(cob, hide_index=True)
if (cob["Estado"] != "completa").any():
    st.info("Las series de flujo se rellenan hacia atras con `collector.py backfill --days 180`; "
            "P/C OI y skew solo se acumulan con el collector (un dia por dia). "
            f"Se necesitan al menos {ol.MIN_OBS_CORR} observaciones para mostrar una correlacion.")

# ----------------------------------------------------------------------------
# 3) Matrices de correlacion
# ----------------------------------------------------------------------------
st.subheader("3. Matriz de correlacion (cambios diarios)")


def heatmap(n: int, titulo: str) -> go.Figure:
    r, nn, sig = ol.matriz_correlacion(filas, macro_ret, n)
    texto = [[("" if np.isnan(r.iloc[i, j]) else f"{r.iloc[i, j]:.2f}{'*' if sig.iloc[i, j] else ''}")
              for j in range(r.shape[1])] for i in range(r.shape[0])]
    fig = go.Figure(go.Heatmap(z=r.values, x=list(r.columns), y=list(r.index), zmin=-1, zmax=1,
                               colorscale="RdBu", reversescale=True, text=texto, texttemplate="%{text}",
                               customdata=nn.values,
                               hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<br>n = %{customdata}<extra></extra>"))
    fig.update_layout(title=titulo, height=60 + 48 * len(r), margin=dict(l=10, r=10, t=40, b=10))
    fig.update_yaxes(autorange="reversed")
    return fig


m1, m2 = st.columns(2)
with m1:
    show(heatmap(v_corta, f"Ultimos {v_corta} dias habiles"))
with m2:
    show(heatmap(v_larga, f"Ultimos {v_larga} dias habiles"))
st.caption("\\* = |r| supera 2/raiz(n) (aprox. 95%, sin ajustar autocorrelacion). Casilla vacia: menos de "
           f"{ol.MIN_OBS_CORR} observaciones. Series de flujo, volumen spot/mediana y taker buy en nivel; "
           "el resto (DVOL, P/C, skew, funding) en cambio diario. "
           "El flujo de fin de semana se suma al lunes para alinearlo al cambio macro.")

# ----------------------------------------------------------------------------
# 4) Correlacion rodante
# ----------------------------------------------------------------------------
disponibles = [c for c in filas.columns if filas[c].notna().sum() >= ol.MIN_OBS_CORR + 5]
st.subheader("4. Correlacion rodante")
if not disponibles:
    st.info("Todavia no hay series con historia suficiente.")
else:
    sel = st.selectbox("Serie", disponibles, index=0, key="sel_rod")
    fig = go.Figure()
    for col, color in (("US10Y", C_A), ("DXY", C_B), ("VIX", C_C)):
        rc = ol.correlacion_rodante(filas[sel], macro_ret[col], v_larga)
        fig.add_scatter(x=rc.index, y=rc, mode="lines", name=f"vs {col}", line=dict(color=color, width=2))
    fig.add_hline(y=0, line_dash="dot", line_color=C_GRIS)
    fig.update_yaxes(range=[-1, 1], title=f"Correlacion {v_larga}d")
    show(estilo(fig, 340))

    # ------------------------------------------------------------------------
    # 5) Adelanto / rezago
    # ------------------------------------------------------------------------
    st.subheader("5. Quien se adelanta: opciones o macro")
    k1, k2 = st.columns(2)
    mac_sel = k1.selectbox("Variable macro", MACRO_COLS, index=0, key="sel_lag_mac")
    lag_max = k2.slider("Rezago maximo (dias habiles)", 2, 10, 5)
    lg = ol.correlacion_rezagos(filas[sel], macro_ret[mac_sel], lag_max)
    fig = go.Figure()
    fig.add_bar(x=lg["rezago"], y=lg["corr"], marker_color=C_A, marker_line_width=0, name="Correlacion",
                customdata=lg["n"], hovertemplate="rezago %{x}<br>r = %{y:.2f}<br>n = %{customdata}<extra></extra>")
    fig.add_hline(y=0, line_color=C_GRIS)
    fig.update_xaxes(title=f"Rezago k: corr({sel}, {mac_sel} k dias despues)", dtick=1)
    fig.update_yaxes(title="r")
    show(estilo(fig, 280, hovermode="closest"))
    st.caption("k > 0: la serie de opciones se adelanta a la variable macro. k < 0: el macro se adelanta. "
               "Si solo k = 0 destaca, la relacion es contemporanea (no hay ventaja operativa).")

# ----------------------------------------------------------------------------
# 6) Anticipa a BTC? nivel de la senal vs retorno futuro
# ----------------------------------------------------------------------------
precio = None
if spot_df is not None and len(spot_df):
    precio = spot_df.loc[~spot_df["parcial"], "precio"].astype(float)

st.subheader("6. Anticipa a BTC? Nivel de la senal vs retorno futuro")
if precio is None or panel.empty:
    st.info("Hace falta el spot de Binance y al menos una senal para este analisis.")
else:
    rho, nobs = {}, {}
    for col in panel.columns:
        t = ol.correlacion_prediccion(panel[col], precio)
        rho[col] = {f"{int(r.h)}d": ("n/d" if np.isnan(r.rho) else f"{r.rho:+.2f}") for r in t.itertuples()}
        nobs[col] = f"{int(t['n'].iloc[0])} dias (~{int(t['n_efectivo'].iloc[-1])} indep. a 7d)"
    tabla6 = pd.DataFrame(rho).T
    tabla6["Observaciones"] = pd.Series(nobs)
    show_df(tabla6.reset_index().rename(columns={"index": "Senal"}), hide_index=True)
    st.caption("Rho de Spearman entre el nivel de la senal en t y el retorno de BTC de t a t+h dias. Los retornos "
               "se solapan, asi que las observaciones independientes son ~n/h: con |rho| < 0,15 no hay evidencia. "
               "'n/d' = menos de 60 observaciones (P/C y skew recien se acumulan con el collector).")

# ----------------------------------------------------------------------------
# 7) Evidencia historica del regimen
# ----------------------------------------------------------------------------
st.subheader("7. Evidencia historica del regimen (viento macro x DVOL, BTC a 7 dias)")
if precio is None or dvol_df is None or not len(dvol_df):
    st.info("Hace falta el DVOL y el spot de Binance para este analisis.")
else:
    est_m_s = ol.clasificar_viento(ol.viento_macro_serie(px))
    est_o_s = ol.clasificar_percentil(ol.percentil_movil(dvol_df["close"], 365, 120))
    tabla7, base = ol.evento_regimen(est_m_s, est_o_s, precio, h=7, min_n=15)
    b1, b2, b3 = st.columns(3)
    b1.metric("Dias analizados", f"{base['n']:,}")
    b2.metric("Mediana BTC 7d (todos)", f"{base['mediana']:+.1%}" if base["n"] else "n/d")
    b3.metric("% de dias con BTC 7d > 0", f"{base['pos']:.0%}" if base["n"] else "n/d")
    if tabla7.empty:
        st.info("Todavia no hay grupos con 15 o mas observaciones.")
    else:
        show_df(pd.DataFrame({
            "Viento macro": tabla7["macro"], "Opciones (DVOL)": tabla7["opc"], "Dias": tabla7["n"],
            "Mediana 7d": tabla7["mediana"].map("{:+.1%}".format), "% > 0": tabla7["pos"].map("{:.0%}".format)}),
            hide_index=True)
    st.caption("Viento macro = mismo criterio de la seccion 1, calculado dia por dia; opciones = percentil movil de "
               "12 meses del DVOL (proxy: no hay historia de P/C ni de flujo). Observaciones solapadas y pocas por "
               "grupo: es orientacion, no validacion. Comparar cada grupo contra la fila de todos los dias.")

# ----------------------------------------------------------------------------
# Notas
# ----------------------------------------------------------------------------
with st.expander("Como leer esta pagina y sus limites"):
    st.markdown("""
- **Dos relojes distintos:** US10Y y DXY cotizan en horario de Nueva York; las opciones de BTC operan 24/7.
  Por eso el flujo se agrupa por dia habil y se mira el rezago, no solo la correlacion del mismo dia.
- **Correlaciones de ventanas cortas son inestables:** una sola jornada de CPI/FOMC puede dominar 30 dias.
  Comparar ventana corta contra larga (cambio de regimen) es mas informativo que el valor puntual.
- **Significancia aproximada:** el asterisco ignora la autocorrelacion; tratarlo como filtro, no como prueba.
- **Cuadro combinado:** opciones alcistas con yields/dolar subiendo es la configuracion mas fragil;
  cobertura masiva con macro favorable puede indicar sobrecobertura (sesgo contrario).
- **No es gatillo:** validar con historial propio (60-90 dias o mas) antes de darle peso operativo.
- **Volumen spot y taker buy** son solo Binance (proxy relativo, no el mercado total). Un avance de BTC con volumen
  bajo para su dia de la semana es un avance sin conviccion; el funding muy positivo con spot debil deja al mercado
  vulnerable a un barrido de largos.
- **Secciones 6 y 7** miran hacia adelante (la matriz mide co-movimiento): son las que dicen si una senal sirvio
  para anticipar a BTC. Con pocos dias de historial de P/C y skew solo hablan las series largas (DVOL, spot, funding).
""")

for a in avisos:
    st.warning(a)
