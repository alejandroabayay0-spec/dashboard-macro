"""
pages/2_Opciones_BTC.py - Posicionamiento en opciones BTC + confirmacion spot/futuros.

Se coloca en la carpeta `pages/` junto a dashboard_macro.py; Streamlit la agrega como segunda pagina.
Lee el historial que escribe collector.py (SQLite) y consulta Deribit/Binance en vivo.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import opciones_lib as ol  # noqa: E402

st.set_page_config(page_title="Opciones BTC", layout="wide")

# Paleta categorica fija (azul / naranja / aqua) y neutro
C_CALL, C_PUT, C_NEUTRO, C_GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a85"


# ----------------------------------------------------------------------------
# Utilidades de UI
# ----------------------------------------------------------------------------
def show(fig: go.Figure) -> None:
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # versiones viejas de Streamlit
        st.plotly_chart(fig, use_container_width=True)


def show_df(df, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def estilo(fig: go.Figure, h: int = 340, **kw) -> go.Figure:
    opts = dict(height=h, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                legend=dict(orientation="h", y=1.12), bargap=0.25)
    opts.update(kw)
    fig.update_layout(**opts)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,.18)", zeroline=False)
    return fig


def fmt_pct(p, n=None) -> str:
    if p is None:
        return f"percentil: acumulando historial ({n or 0}/{ol.MIN_HIST_DIAS} dias)"
    return f"percentil {p:.0f} (n={n} dias)"


def usd(x, dec=1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/d"
    a = abs(x)
    s = f"{a / 1e9:.{dec}f} B" if a >= 1e9 else f"{a / 1e6:.{dec}f} M" if a >= 1e6 else f"{a / 1e3:.0f} k"
    return ("-" if x < 0 else "") + "US$ " + s


avisos: list[str] = []


def seguro(fn, nombre: str):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        avisos.append(f"{nombre}: {e}")
        return None


# ----------------------------------------------------------------------------
# Datos en vivo (con cache corta)
# ----------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def _cadena():
    spot = ol.fetch_index()
    return ol.fetch_chain(spot), spot


@st.cache_data(ttl=3600, show_spinner=False)
def _dvol():
    return ol.fetch_dvol(1100)


@st.cache_data(ttl=900, show_spinner=False)
def _spot(pares: tuple):
    return ol.fetch_spot_daily(pares)


@st.cache_data(ttl=300, show_spinner=False)
def _futuros():
    return {"now": ol.fetch_futures_now(), "oi": ol.fetch_futures_oi_hist(30),
            "funding": ol.fetch_funding_daily(200)}


# ----------------------------------------------------------------------------
# Barra lateral
# ----------------------------------------------------------------------------
st.sidebar.header("Opciones BTC")
db_path = st.sidebar.text_input("Base SQLite", value=ol.DB_PATH)
pares = tuple(st.sidebar.multiselect("Pares spot (Binance)", list(ol.SPOT_PAIRS), default=list(ol.SPOT_PAIRS)))
semanas = st.sidebar.slider("Semanas para la mediana del mismo dia", 4, 26, 12)
dias_graf = st.sidebar.slider("Dias a graficar", 30, 180, 90)
if st.sidebar.button("Actualizar datos"):
    st.cache_data.clear()

st.title("Opciones BTC: posicionamiento vs. confirmacion")
st.caption("Deribit (opciones, DVOL, trades) · Binance (spot, futuros) · historial propio en SQLite")

# ----------------------------------------------------------------------------
# Carga
# ----------------------------------------------------------------------------
res = seguro(_cadena, "Deribit cadena")
if res is None:
    st.error("No se pudo descargar la cadena de opciones de Deribit; no hay modulo sin ella.")
    for a in avisos:
        st.warning(a)
    st.stop()
chain, spot_px = res
met = ol.chain_metrics(chain)
term = ol.term_structure(chain)
sk7, sk30 = ol.const_maturity(term, 7, "skew25"), ol.const_maturity(term, 30, "skew25")
atm30 = ol.const_maturity(term, 30, "atm_iv")

con = ol.db_connect(db_path)
snaps = ol.load_snapshots(con)
diarios = ol.snapshots_diarios(snaps)
n_hist = len(diarios)
flow = ol.load_flow(con)
con.close()

dvol_df = seguro(_dvol, "DVOL")
spot_res = seguro(lambda: _spot(pares or ol.SPOT_PAIRS), "Binance spot")
spot_df, pares_usados = spot_res if spot_res else (None, [])
fut = seguro(_futuros, "Binance futuros")

pct_pcoi = ol.percentil(diarios["pc_oi"], met["pc_oi"]) if n_hist else None
pct_pcvol = ol.percentil(diarios["pc_vol"], met["pc_vol"]) if n_hist else None
pct_skew = ol.percentil(diarios["skew25_30d"], sk30) if n_hist else None
dvol_now = float(dvol_df["close"].iloc[-1]) if dvol_df is not None and len(dvol_df) else None
pct_dvol = ol.percentil(dvol_df["close"], dvol_now, minimo=60) if dvol_now is not None else None
prima_neta_aprox = met["call_prem_usd"] - met["put_prem_usd"]

# ----------------------------------------------------------------------------
# Insumos de spot / futuros / flujo
# ----------------------------------------------------------------------------
ratio_7d = taker_7d = pct_ratio = rv30 = None
vol_cerrado = ratio_serie = None
if spot_df is not None:
    cerr = spot_df[~spot_df["parcial"]]
    vol_cerrado = cerr["quote_vol"]
    ratio_serie = ol.ratio_mismo_dia(vol_cerrado, semanas)
    if ratio_serie.dropna().size >= 7:
        ratio_7d = float(ratio_serie.tail(7).mean())
        pct_ratio = ol.percentil(ratio_serie.rolling(7).mean(), ratio_7d, minimo=60)
    ult7 = cerr.tail(7)
    taker_7d = float(ult7["taker_quote"].sum() / ult7["quote_vol"].sum())
    rets = np.log(cerr["precio"]).diff().tail(30)
    rv30 = float(rets.std() * np.sqrt(365)) if rets.notna().sum() >= 20 else None

funding_anual = oi_chg = px_chg = None
if fut is not None:
    funding_anual = fut["now"]["funding"] * 3 * 365
    if len(fut["oi"]) >= 8:
        oi_chg = float(fut["oi"]["oi_btc"].iloc[-1] / fut["oi"]["oi_btc"].iloc[-8] - 1)
if spot_df is not None and len(spot_df) >= 8:
    p = spot_df["precio"]
    px_chg = float(p.iloc[-1] / p.iloc[-8] - 1)

prima_c24 = prima_p24 = delta7 = gross7 = None
if len(flow):
    t0 = time.time()
    f24 = flow[flow["hour_ts"] >= t0 - 24 * 3600]
    f7 = flow[flow["hour_ts"] >= t0 - 7 * 86400]
    if len(f24) >= 12:
        prima_c24, prima_p24 = float(f24["call_buy_usd"].sum()), float(f24["put_buy_usd"].sum())
    if len(f7) >= 72:
        delta7, gross7 = float(f7["delta_notional_usd"].sum()), float(f7["delta_gross_usd"].sum())

lectura = ol.puntuar_senales(dict(
    pc_oi=met["pc_oi"], pc_oi_pct=pct_pcoi,
    prima_comprada_call=prima_c24, prima_comprada_put=prima_p24,
    delta_7d=delta7, delta_gross_7d=gross7,
    skew30=sk30, skew30_pct=pct_skew,
    spot_ratio_7d=ratio_7d, taker_share_7d=taker_7d,
    funding_anual=funding_anual, oi_chg_7d=oi_chg, px_chg_7d=px_chg,
))

# ----------------------------------------------------------------------------
# A) Cabecera
# ----------------------------------------------------------------------------
st.subheader("A. Opciones: lectura rapida")
c1, c2, c3, c4, c5 = st.columns(5)
prev_pc = float(diarios["pc_oi"].iloc[-2]) if n_hist >= 2 and pd.notna(diarios["pc_oi"].iloc[-2]) else None
c1.metric("P/C Open Interest", f"{met['pc_oi']:.2f}",
          f"{met['pc_oi'] - prev_pc:+.3f} vs dia previo" if prev_pc else None, delta_color="off")
c1.caption(fmt_pct(pct_pcoi, n_hist))
c2.metric("P/C Volumen 24h", f"{met['pc_vol']:.2f}")
c2.caption(fmt_pct(pct_pcvol, n_hist))
c3.metric("Prima neta calls-puts 24h (~)", usd(prima_neta_aprox))
c3.caption("Aprox: volumen x mark; el detalle exacto esta en 'Flujo'")
c4.metric("DVOL", f"{dvol_now:.1f}" if dvol_now else "n/d")
c4.caption(fmt_pct(pct_dvol, len(dvol_df)) if dvol_now else "")
c5.metric("Skew 25d (30d) puts - calls", f"{sk30 * 100:+.1f} pts" if not np.isnan(sk30) else "n/d",
          f"7d: {sk7 * 100:+.1f}" if not np.isnan(sk7) else None, delta_color="off")
c5.caption(fmt_pct(pct_skew, n_hist))

# ----------------------------------------------------------------------------
# Lectura combinada
# ----------------------------------------------------------------------------
st.subheader("Lectura combinada")
etq = lectura["etiqueta"]
(st.warning if etq.startswith(("FRAGIL", "DEFENSIVO")) else st.success if etq.startswith(("CONFIRMACION", "RALLY"))
 else st.info)(etq)
k1, k2 = st.columns(2)
k1.metric("Posicionamiento (opciones)", "n/d" if np.isnan(lectura["pos"]) else f"{lectura['pos']:+.2f}",
          help="Promedio de senales de -1 (defensivo) a +1 (alcista)")
k2.metric("Confirmacion (spot)", "n/d" if np.isnan(lectura["conf"]) else f"{lectura['conf']:+.2f}",
          help="Promedio de senales de -1 (demanda debil) a +1 (demanda fuerte)")
for fl in lectura["flags"]:
    st.markdown(f"- {fl}")
with st.expander("Detalle de senales y reglas"):
    show_df(lectura["tabla"].rename(columns={"grupo": "Grupo", "senal": "Senal", "valor": "Valor",
                                              "puntaje": "Puntaje", "regla": "Regla"}), hide_index=True)
st.caption("Filtro de contexto, no gatillo: la señal de opciones por si sola tiene poco poder predictivo; "
           "sirve para dimensionar y para exigir confirmacion de volumen.")

# ----------------------------------------------------------------------------
# Pestañas B-E
# ----------------------------------------------------------------------------
t_spot, t_fut, t_flow, t_skew, t_guia = st.tabs(
    ["B. Spot", "C. Apalancamiento", "D. Flujo por direccion", "E. Skew y estructura", "Guia de lectura"])

# ---- B) Spot ---------------------------------------------------------------
with t_spot:
    if spot_df is None:
        st.warning("Sin datos spot de Binance.")
    else:
        st.caption(f"Pares sumados: {', '.join(pares_usados)} (volumen en USD aprox.). "
                   "Binance es una parte del spot total: usar como proxy relativo, no como cifra comparable.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Volumen 7d vs mediana del mismo dia", f"{ratio_7d:.2f}x" if ratio_7d else "n/d")
        m1.caption(fmt_pct(pct_ratio, ratio_serie.dropna().size) if ratio_7d else "")
        m2.metric("Taker buy share 7d", f"{taker_7d:.1%}" if taker_7d else "n/d")
        m3.metric("Ultimo dia cerrado", usd(float(vol_cerrado.iloc[-1])))
        v = vol_cerrado.tail(dias_graf)
        med = (vol_cerrado / ratio_serie).tail(dias_graf)
        fig = go.Figure()
        fig.add_bar(x=v.index, y=v / 1e9, name="Volumen diario", marker_color=C_CALL, marker_line_width=0)
        fig.add_scatter(x=med.index, y=med / 1e9, name="Mediana del mismo dia", mode="lines",
                        line=dict(color=C_GRIS, width=2, dash="dot"))
        fig.update_yaxes(title="US$ miles de millones")
        show(estilo(fig, 320))
        r = ratio_serie.tail(dias_graf)
        fig2 = go.Figure()
        fig2.add_scatter(x=r.index, y=r, mode="lines", name="Volumen / mediana", line=dict(color=C_NEUTRO, width=2))
        fig2.add_hline(y=1.0, line_dash="dot", line_color=C_GRIS)
        fig2.add_hline(y=0.85, line_dash="dash", line_color=C_PUT, annotation_text="debil")
        fig2.add_hline(y=1.10, line_dash="dash", line_color=C_CALL, annotation_text="fuerte")
        fig2.update_yaxes(title="Ratio")
        show(estilo(fig2, 260))

# ---- C) Apalancamiento ------------------------------------------------------
with t_fut:
    if fut is None:
        st.warning("Sin datos de futuros de Binance.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("OI futuros (BTC)", f"{fut['now']['oi_btc']:,.0f}")
        m2.metric("OI 7d", f"{oi_chg:+.1%}" if oi_chg is not None else "n/d")
        m3.metric("Precio 7d", f"{px_chg:+.1%}" if px_chg is not None else "n/d")
        m4.metric("Funding anualizado", f"{funding_anual:+.1%}")
        oi = fut["oi"]["oi_btc"]
        fig = go.Figure()
        fig.add_scatter(x=oi.index, y=oi / oi.iloc[0] * 100, name="OI futuros (BTC)", mode="lines",
                        line=dict(color=C_CALL, width=2))
        if spot_df is not None:
            px = spot_df["precio"].reindex(oi.index).ffill()
            fig.add_scatter(x=px.index, y=px / px.dropna().iloc[0] * 100, name="Precio", mode="lines",
                            line=dict(color=C_PUT, width=2))
        fig.update_yaxes(title="Base 100 = hace 30 dias")
        show(estilo(fig, 300))
        fd = fut["funding"].tail(dias_graf) * 3 * 365
        fig2 = go.Figure()
        fig2.add_bar(x=fd.index, y=fd, name="Funding anualizado", marker_color=C_NEUTRO, marker_line_width=0)
        fig2.update_yaxes(title="Anualizado", tickformat=".0%")
        show(estilo(fig2, 240))
        st.caption("Binance entrega ~30 dias de OI historico; el collector guarda el resto a medida que corre.")

# ---- D) Flujo ---------------------------------------------------------------
with t_flow:
    if flow.empty:
        st.info("Todavia no hay flujo guardado. En el servidor: `python collector.py backfill --days 30` "
                "y luego el cron horario (`collector.py run`).")
    else:
        fd = ol.flujo_diario(flow).tail(dias_graf)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Calls comprados 24h", usd(prima_c24) if prima_c24 is not None else "n/d")
        m2.metric("Puts comprados 24h", usd(prima_p24) if prima_p24 is not None else "n/d")
        m3.metric("Delta-flujo neto 7d", usd(delta7) if delta7 is not None else "n/d")
        m4.metric("Horas almacenadas", f"{len(flow):,}")
        fig = go.Figure()
        fig.add_bar(x=fd.index, y=fd["call_buy_usd"] / 1e6, name="Call comprado", marker_color=C_CALL, marker_line_width=0)
        fig.add_bar(x=fd.index, y=fd["put_buy_usd"] / 1e6, name="Put comprado", marker_color=C_PUT, marker_line_width=0)
        fig.add_bar(x=fd.index, y=-fd["call_sell_usd"] / 1e6, name="Call vendido", marker_color=C_CALL, opacity=0.45, marker_line_width=0)
        fig.add_bar(x=fd.index, y=-fd["put_sell_usd"] / 1e6, name="Put vendido", marker_color=C_PUT, opacity=0.45, marker_line_width=0)
        fig.update_layout(barmode="relative")
        fig.update_yaxes(title="Prima, US$ millones (arriba = compras del taker, abajo = ventas)")
        show(estilo(fig, 340))
        fig2 = go.Figure()
        fig2.add_bar(x=fd.index, y=fd["delta_notional_usd"] / 1e6, name="Delta-notional neto",
                     marker_color=C_NEUTRO, marker_line_width=0)
        fig2.add_hline(y=0, line_color=C_GRIS)
        fig2.update_yaxes(title="US$ millones (>0 alcista)")
        show(estilo(fig2, 260))
        st.caption("Direccion = agresor (taker). Delta-notional = signo x delta x monto x indice: comprar calls y "
                   "vender puts suman; comprar puts y vender calls restan.")

# ---- E) Skew y estructura -----------------------------------------------------
with t_skew:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("IV ATM 30d", f"{atm30 * 100:.1f}%" if not np.isnan(atm30) else "n/d")
    m2.metric("Volatilidad realizada 30d", f"{rv30 * 100:.1f}%" if rv30 else "n/d")
    if rv30 and not np.isnan(atm30):
        m3.metric("Prima de vol (IV - RV)", f"{(atm30 - rv30) * 100:+.1f} pts")
    m4.metric("DVOL", f"{dvol_now:.1f}" if dvol_now else "n/d")

    if dvol_df is not None and len(dvol_df):
        d = dvol_df["close"].tail(dias_graf * 2)
        fig = go.Figure()
        fig.add_scatter(x=d.index, y=d, mode="lines", name="DVOL", line=dict(color=C_CALL, width=2))
        fig.update_yaxes(title="DVOL")
        show(estilo(fig, 260))

    if n_hist >= 2:
        fig = go.Figure()
        fig.add_scatter(x=diarios.index, y=diarios["skew25_30d"] * 100, mode="lines", name="Skew 25d (30d)",
                        line=dict(color=C_PUT, width=2))
        fig.add_scatter(x=diarios.index, y=diarios["skew25_7d"] * 100, mode="lines", name="Skew 25d (7d)",
                        line=dict(color=C_CALL, width=2))
        fig.add_hline(y=0, line_dash="dot", line_color=C_GRIS)
        fig.update_yaxes(title="IV put25 - IV call25 (pts)")
        show(estilo(fig, 280))
    else:
        st.info("El historial de skew se arma con el collector (un snapshot por hora).")

    st.markdown("**Estructura por vencimiento**")
    tt = term.copy()
    tt["Vencimiento"] = tt["expiry"].dt.strftime("%d-%b-%y")
    tt["Dias"] = tt["dias"].round(1)
    tt["IV ATM %"] = (tt["atm_iv"] * 100).round(1)
    tt["Skew 25d pts"] = (tt["skew25"] * 100).round(1)
    tt["OI calls"] = tt["oi_calls"].round(0)
    tt["OI puts"] = tt["oi_puts"].round(0)
    tt["P/C OI"] = (tt["oi_puts"] / tt["oi_calls"].replace(0, np.nan)).round(2)
    tt["Max pain"] = tt["max_pain"]
    tt["Dist. al spot %"] = ((tt["max_pain"] / spot_px - 1) * 100).round(1)
    show_df(tt[["Vencimiento", "Dias", "IV ATM %", "Skew 25d pts", "OI calls", "OI puts", "P/C OI",
                "Max pain", "Dist. al spot %"]], hide_index=True)

    opciones_exp = {f"{r.expiry:%d-%b-%y} ({r.dias:.0f}d)": r.expiry for r in term.itertuples()}
    elegido = st.selectbox("Vencimiento para el mapa de strikes", ["Todos"] + list(opciones_exp))
    g = chain if elegido == "Todos" else chain[chain["expiry"] == opciones_exp[elegido]]
    g = g[(g["strike"] > spot_px * 0.7) & (g["strike"] < spot_px * 1.3)]
    oi_k = g.pivot_table(index="strike", columns="tipo", values="open_interest", aggfunc="sum").fillna(0)
    fig = go.Figure()
    fig.add_bar(x=oi_k.index, y=oi_k.get("call", 0), name="Calls", marker_color=C_CALL, marker_line_width=0)
    fig.add_bar(x=oi_k.index, y=oi_k.get("put", 0), name="Puts", marker_color=C_PUT, marker_line_width=0)
    fig.add_vline(x=spot_px, line_dash="dash", line_color=C_GRIS, annotation_text="spot")
    if elegido != "Todos" and g["open_interest"].sum() > 0:
        mp = ol.max_pain(chain[chain["expiry"] == opciones_exp[elegido]])
        fig.add_vline(x=mp, line_dash="dot", line_color=C_NEUTRO, annotation_text="max pain")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Open interest (BTC)")
    fig.update_xaxes(title="Strike")
    show(estilo(fig, 320, hovermode="closest"))

# ---- Guia ---------------------------------------------------------------------
with t_guia:
    st.markdown("""
**Posicionamiento (opciones)**
- **P/C OI** es posicionamiento acumulado; **P/C volumen** es flujo reciente. En cripto el P/C es estructuralmente < 1
  (covered calls, productos estructurados): importa el *percentil propio*, no el nivel.
- **Prima comprada** calls vs puts mide convicción en dólares; la direccion del agresor distingue compra de venta.
- **Skew 25d** = IV put25 - IV call25: alto = proteccion cara (defensivo); bajo/negativo = demanda de calls.

**Confirmacion (spot)**
- Una suba con volumen bajo para su dia de la semana carece de conviccion (Dow/Wyckoff).
- Taker buy share > 52% indica agresion compradora; < 48%, vendedora.

**Apalancamiento**
- OI sube + precio sube: nuevos largos. OI sube + precio baja: nuevos cortos.
- OI baja + precio baja: liquidacion de largos. Funding muy positivo + spot debil = vulnerabilidad a barrido.

| Opciones | Spot | Lectura |
|---|---|---|
| Alcistas | Volumen fuerte | Confirmacion |
| Alcistas | Volumen debil | Fragil / posicionamiento saturado |
| Defensivas | Volumen fuerte | Rally cubierto |
| Defensivas | Volumen debil | Defensivo; capitulacion si funding < 0 |

**Limites:** el P/C de Deribit no replica al agregado de Glassnode ni incluye opciones de ETF; los percentiles
requieren >= 20 dias de historial propio; el volumen de Binance es un proxy. No usar como gatillo sin backtest.
""")

for a in avisos:
    st.warning(a)
st.caption(f"Cadena Deribit: {len(chain):,} instrumentos · spot indice US$ {spot_px:,.0f} · "
           f"snapshots guardados: {len(snaps):,} ({n_hist} dias)")
