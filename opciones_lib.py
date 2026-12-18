"""
opciones_lib.py - Indicadores de opciones BTC (Deribit) + spot/futuros (Binance)

Usado por:
  * collector.py            -> guarda snapshots y flujo por hora en SQLite (cron en el servidor)
  * pages/2_Opciones_BTC.py -> dashboard Streamlit (lee la DB y consulta APIs en vivo)

Fuentes (todas APIs publicas, sin key):
  Deribit : cadena de opciones, trades con direccion del agresor, DVOL
  Binance : klines spot (volumen + taker buy), futuros perpetuos (OI, funding)

Dependencias: pandas, numpy, requests
"""
from __future__ import annotations

import math
import os
import re
import sqlite3
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

# ----------------------------------------------------------------------------
# Configuracion
# ----------------------------------------------------------------------------
DERIBIT = "https://www.deribit.com/api/v2/public"
BINANCE_SPOT_HOSTS = ["https://api.binance.com", "https://data-api.binance.vision"]
BINANCE_FAPI = "https://fapi.binance.com"
SPOT_PAIRS = ("BTCUSDT", "BTCUSDC", "BTCFDUSD")  # se suman; los que fallen se omiten
FUT_SYMBOL = "BTCUSDT"

DB_PATH = os.environ.get(
    "OPCIONES_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "opciones.db")
)
MIN_HIST_DIAS = 20  # dias de historial minimos para mostrar percentiles

SEG_ANIO = 365.0 * 24 * 3600

_session = requests.Session()
_session.headers["User-Agent"] = "opciones-btc-dashboard/1.0"


# ----------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------
def _get(url: str, params: dict | None = None, retries: int = 4, timeout: int = 15):
    """GET con reintentos (429/5xx y errores de red). Devuelve JSON."""
    last: Exception | None = None
    for i in range(retries):
        try:
            r = _session.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = RuntimeError(f"HTTP {r.status_code}")
                time.sleep(1.5 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            last = e
            time.sleep(1.0 * (i + 1))
    raise RuntimeError(f"GET {url} fallo: {last}")


def _deribit(method: str, **params):
    """Llama a un metodo publico de Deribit y devuelve `result`."""
    for i in range(5):
        d = _get(f"{DERIBIT}/{method}", params)
        if isinstance(d, dict) and "error" in d:
            if d["error"].get("code") == 10028:  # too_many_requests
                time.sleep(1.0 * (i + 1))
                continue
            raise RuntimeError(f"Deribit {method}: {d['error']}")
        return d["result"]
    raise RuntimeError(f"Deribit {method}: rate limit persistente")


# ----------------------------------------------------------------------------
# Instrumentos y griegas
# ----------------------------------------------------------------------------
_MESES = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
_RX = re.compile(r"^BTC-(\d{1,2})([A-Z]{3})(\d{2})-(\d+)-([CP])$")


def parse_instrument(name: str):
    """'BTC-27MAR26-80000-C' -> (expiry_utc_08h, strike, 'C'|'P') o None."""
    m = _RX.match(name)
    if not m:
        return None
    d, mes, a, k, cp = m.groups()
    exp = datetime(2000 + int(a), _MESES[mes], int(d), 8, tzinfo=timezone.utc)
    return exp, float(k), cp


_ncdf = np.vectorize(lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))))


def bs_delta(F, K, T, iv, is_call):
    """Delta Black-76 (r=0 sobre el forward). Arrays o escalares."""
    F, K, T, iv = (np.asarray(x, dtype=float) for x in (F, K, T, iv))
    is_call = np.asarray(is_call, dtype=bool)
    sig = iv * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sig ** 2) / sig
    nd1 = _ncdf(d1)
    delta = np.where(is_call, nd1, nd1 - 1.0)
    return np.where(sig > 0, delta, np.where(is_call, 0.5, -0.5))


# ----------------------------------------------------------------------------
# Deribit: cadena, DVOL, trades
# ----------------------------------------------------------------------------
def fetch_index() -> float:
    return float(_deribit("get_index_price", index_name="btc_usd")["index_price"])


def fetch_chain(spot: float | None = None) -> pd.DataFrame:
    """Cadena completa de opciones BTC con IV, delta y prima estimada (USD)."""
    spot = spot or fetch_index()
    res = _deribit("get_book_summary_by_currency", currency="BTC", kind="option")
    df = pd.DataFrame(res)
    if df.empty:
        raise RuntimeError("Deribit devolvio una cadena vacia")
    parsed = df["instrument_name"].map(parse_instrument)
    ok = parsed.notna()
    df, parsed = df[ok].copy(), parsed[ok]
    df["expiry"] = [p[0] for p in parsed]
    df["strike"] = [p[1] for p in parsed]
    df["tipo"] = ["call" if p[2] == "C" else "put" for p in parsed]
    now = datetime.now(timezone.utc)
    df["T"] = (df["expiry"] - now).dt.total_seconds() / SEG_ANIO
    df = df[df["T"] > 1e-4].copy()  # fuera los que vencen en < ~1 hora
    df["iv"] = pd.to_numeric(df["mark_iv"], errors="coerce") / 100.0
    df["F"] = pd.to_numeric(df["underlying_price"], errors="coerce")
    for c in ("open_interest", "volume", "mark_price"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    df["delta"] = bs_delta(df["F"], df["strike"], df["T"], df["iv"].fillna(0.0), df["tipo"] == "call")
    df["prima_usd"] = df["volume"] * df["mark_price"] * spot  # aproximada (mark, no ejecucion)
    df["spot"] = spot
    return df.reset_index(drop=True)


def chain_metrics(df: pd.DataFrame) -> dict:
    """P/C de OI y volumen, y gasto estimado en primas (24h)."""
    g = df.groupby("tipo")[["open_interest", "volume", "prima_usd"]].sum()
    for t in ("call", "put"):
        if t not in g.index:
            g.loc[t] = 0.0
    c, p = g.loc["call"], g.loc["put"]
    safe = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    return {
        "call_oi": float(c.open_interest), "put_oi": float(p.open_interest),
        "call_vol": float(c.volume), "put_vol": float(p.volume),
        "pc_oi": safe(p.open_interest, c.open_interest),
        "pc_vol": safe(p.volume, c.volume),
        "call_prem_usd": float(c.prima_usd), "put_prem_usd": float(p.prima_usd),
    }


def max_pain(df_exp: pd.DataFrame) -> float:
    """Strike que minimiza el pago total a tenedores (por vencimiento)."""
    strikes = np.sort(df_exp["strike"].unique())
    c = df_exp[df_exp["tipo"] == "call"]
    p = df_exp[df_exp["tipo"] == "put"]
    pago = [
        float((c["open_interest"] * np.clip(s - c["strike"], 0, None)).sum()
              + (p["open_interest"] * np.clip(p["strike"] - s, 0, None)).sum())
        for s in strikes
    ]
    return float(strikes[int(np.argmin(pago))])


def term_structure(df: pd.DataFrame) -> pd.DataFrame:
    """Por vencimiento: IV ATM, IV put/call 25-delta, skew, OI y max pain."""
    now = datetime.now(timezone.utc)
    filas = []
    for exp, g in df.groupby("expiry"):
        g = g[g["iv"] > 0]
        F = float(g["F"].median()) if len(g) else np.nan
        puts = g[(g["tipo"] == "put") & (g["delta"] < 0) & (g["delta"] > -0.5)].sort_values("delta")
        calls = g[(g["tipo"] == "call") & (g["delta"] > 0) & (g["delta"] < 0.5)].sort_values("delta")
        iv_p = iv_c = np.nan
        # Solo se interpola si 25-delta queda dentro del rango observado (sin extrapolar)
        if len(puts) >= 2 and puts["delta"].min() <= -0.25 <= puts["delta"].max():
            iv_p = float(np.interp(-0.25, puts["delta"], puts["iv"]))
        if len(calls) >= 2 and calls["delta"].min() <= 0.25 <= calls["delta"].max():
            iv_c = float(np.interp(0.25, calls["delta"], calls["iv"]))
        # ATM: sonrisa OTM (puts bajo el forward, calls sobre el forward) interpolada en F
        otm = pd.concat([g[(g["tipo"] == "put") & (g["strike"] < F)],
                         g[(g["tipo"] == "call") & (g["strike"] >= F)]]).sort_values("strike")
        atm = float(np.interp(F, otm["strike"], otm["iv"])) if len(otm) >= 2 else np.nan
        full = df[df["expiry"] == exp]
        filas.append({
            "expiry": exp,
            "dias": (exp - now).total_seconds() / 86400.0,
            "T": float(g["T"].iloc[0]) if len(g) else np.nan,
            "atm_iv": atm, "iv_put25": iv_p, "iv_call25": iv_c,
            "skew25": (iv_p - iv_c) if not (np.isnan(iv_p) or np.isnan(iv_c)) else np.nan,
            "oi_calls": float(full.loc[full["tipo"] == "call", "open_interest"].sum()),
            "oi_puts": float(full.loc[full["tipo"] == "put", "open_interest"].sum()),
            "max_pain": max_pain(full) if full["open_interest"].sum() > 0 else np.nan,
        })
    return pd.DataFrame(filas).sort_values("expiry").reset_index(drop=True)


def const_maturity(ts: pd.DataFrame, dias: float, col: str) -> float:
    """Interpola `col` a madurez constante (dias). ATM se interpola en varianza total."""
    d = ts.dropna(subset=[col, "T"]).sort_values("T")
    if d.empty:
        return float("nan")
    T_obj = dias / 365.0
    if col == "atm_iv":
        w = np.interp(T_obj, d["T"], d["atm_iv"] ** 2 * d["T"])
        return float(math.sqrt(w / T_obj))
    return float(np.interp(T_obj, d["T"], d[col]))


def fetch_dvol(dias: int = 365) -> pd.DataFrame:
    """Historia diaria del DVOL (indice de volatilidad implicita de Deribit)."""
    end = int(time.time() * 1000)
    start = end - dias * 86_400_000
    filas, cur_end = [], end
    for _ in range(20):
        res = _deribit("get_volatility_index_data", currency="BTC",
                       start_timestamp=start, end_timestamp=cur_end, resolution="1D")
        data = res.get("data", [])
        filas += data
        cont = res.get("continuation")
        if not data or not cont or cont >= cur_end:
            break
        cur_end = cont
    if not filas:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    df = pd.DataFrame(filas, columns=["ts", "open", "high", "low", "close"]).drop_duplicates("ts")
    df["fecha"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    return df.sort_values("fecha").set_index("fecha")[["open", "high", "low", "close"]]


def _delta_escalar(F, K, T, iv, es_call):
    if iv <= 0 or T <= 0:
        return 0.5 if es_call else -0.5
    d1 = (math.log(F / K) + 0.5 * iv * iv * T) / (iv * math.sqrt(T))
    nd1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
    return nd1 if es_call else nd1 - 1.0


def fetch_trades(start_ms: int, end_ms: int, sleep: float = 0.12):
    """Genera los trades de opciones BTC en [start_ms, end_ms), orden ascendente, sin duplicados."""
    vistos: set = set()
    cursor = start_ms
    while True:
        res = _deribit("get_last_trades_by_currency_and_time", currency="BTC", kind="option",
                       start_timestamp=cursor, end_timestamp=end_ms - 1, count=1000, sorting="asc")
        trades = res.get("trades", [])
        nuevos = [t for t in trades if t["trade_id"] not in vistos]
        vistos.update(t["trade_id"] for t in nuevos)
        yield from nuevos
        if not res.get("has_more") or not trades:
            break
        ultimo = trades[-1]["timestamp"]
        cursor = ultimo + 1 if (ultimo == cursor and not nuevos) else ultimo
        time.sleep(sleep)


def agregar_flujo(trades) -> dict:
    """
    Agrega trades a premios (USD) por cuadrante y delta-notional neto.
    `direction` es la del agresor (taker): buy = el comprador cruzo el spread.
    Delta-notional = signo * delta * monto * indice  (compra de call / venta de put => alcista).
    """
    cb = cs = pb = ps = dn = dg = 0.0
    n = 0
    for t in trades:
        p = parse_instrument(t["instrument_name"])
        if p is None:
            continue
        exp, K, cp = p
        es_call = cp == "C"
        idx = float(t["index_price"])
        usd = float(t["amount"]) * float(t["price"]) * idx
        signo = 1.0 if t["direction"] == "buy" else -1.0
        T = max((exp.timestamp() - t["timestamp"] / 1000.0) / SEG_ANIO, 1e-6)
        iv = float(t.get("iv") or 0.0) / 100.0
        F = float(t.get("underlying_price") or idx)
        delta = _delta_escalar(F, K, T, iv, es_call)
        nocional = float(t["amount"]) * idx * delta * signo
        dn += nocional
        dg += abs(nocional)
        if es_call:
            cb, cs = (cb + usd, cs) if signo > 0 else (cb, cs + usd)
        else:
            pb, ps = (pb + usd, ps) if signo > 0 else (pb, ps + usd)
        n += 1
    return {"call_buy_usd": cb, "call_sell_usd": cs, "put_buy_usd": pb, "put_sell_usd": ps,
            "delta_notional_usd": dn, "delta_gross_usd": dg, "n_trades": n}


# ----------------------------------------------------------------------------
# Binance: spot y futuros
# ----------------------------------------------------------------------------
_KCOLS = ["open_time", "open", "high", "low", "close", "vol_base", "close_time",
          "quote_vol", "n_trades", "taker_base", "taker_quote", "ignore"]


def fetch_spot_daily(pares=SPOT_PAIRS, limit: int = 1000) -> tuple[pd.DataFrame, list[str]]:
    """
    Volumen spot diario (USD aprox.) sumando pares, y taker buy.
    Devuelve (df, pares_usados). La ultima barra, si esta incompleta, queda marcada `parcial`.
    """
    frames, usados = [], []
    for par in pares:
        data = None
        for host in BINANCE_SPOT_HOSTS:
            try:
                data = _get(f"{host}/api/v3/klines", {"symbol": par, "interval": "1d", "limit": limit})
                break
            except Exception:  # noqa: BLE001
                continue
        if not data:
            continue
        d = pd.DataFrame(data, columns=_KCOLS)
        for c in ("close", "quote_vol", "taker_quote"):
            d[c] = pd.to_numeric(d[c])
        d["fecha"] = pd.to_datetime(d["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
        d["parcial"] = d["close_time"] > time.time() * 1000
        d["par"] = par
        frames.append(d[["fecha", "close", "quote_vol", "taker_quote", "parcial", "par"]])
        usados.append(par)
    if not frames:
        raise RuntimeError("No se pudo descargar ningun par spot de Binance")
    al = pd.concat(frames)
    out = al.groupby("fecha").agg(quote_vol=("quote_vol", "sum"), taker_quote=("taker_quote", "sum"),
                                  parcial=("parcial", "max"))
    out["precio"] = al[al["par"] == usados[0]].set_index("fecha")["close"]
    out["taker_share"] = out["taker_quote"] / out["quote_vol"]
    return out.sort_index(), usados


def ratio_mismo_dia(vol: pd.Series, semanas: int = 12) -> pd.Series:
    """Volumen / mediana del mismo dia de la semana en las ultimas `semanas` (excluye el propio dia)."""
    med = vol.groupby(vol.index.dayofweek).transform(
        lambda x: x.shift(1).rolling(semanas, min_periods=4).median())
    return vol / med


def fetch_futures_now() -> dict:
    pi = _get(f"{BINANCE_FAPI}/fapi/v1/premiumIndex", {"symbol": FUT_SYMBOL})
    oi = _get(f"{BINANCE_FAPI}/fapi/v1/openInterest", {"symbol": FUT_SYMBOL})
    return {"funding": float(pi["lastFundingRate"]), "mark": float(pi["markPrice"]),
            "oi_btc": float(oi["openInterest"])}


def fetch_futures_oi_hist(limit: int = 30) -> pd.DataFrame:
    """OI de futuros diario (Binance solo entrega ~30 dias)."""
    d = pd.DataFrame(_get(f"{BINANCE_FAPI}/futures/data/openInterestHist",
                          {"symbol": FUT_SYMBOL, "period": "1d", "limit": limit}))
    d["fecha"] = pd.to_datetime(d["timestamp"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    d["oi_btc"] = pd.to_numeric(d["sumOpenInterest"])
    d["oi_usd"] = pd.to_numeric(d["sumOpenInterestValue"])
    return d.set_index("fecha")[["oi_btc", "oi_usd"]]


def fetch_funding_daily(limit: int = 1000) -> pd.Series:
    """Funding promedio diario (tasa por periodo de 8h, promediada por dia)."""
    d = pd.DataFrame(_get(f"{BINANCE_FAPI}/fapi/v1/fundingRate", {"symbol": FUT_SYMBOL, "limit": limit}))
    d["fecha"] = pd.to_datetime(d["fundingTime"], unit="ms", utc=True).dt.tz_localize(None).dt.normalize()
    d["r"] = pd.to_numeric(d["fundingRate"])
    return d.groupby("fecha")["r"].mean()


# ----------------------------------------------------------------------------
# SQLite (historial propio)
# ----------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots(
  ts INTEGER PRIMARY KEY, fecha TEXT, spot REAL,
  pc_oi REAL, pc_vol REAL, call_oi REAL, put_oi REAL, call_vol REAL, put_vol REAL,
  call_prem_usd REAL, put_prem_usd REAL,
  skew25_7d REAL, skew25_30d REAL, atm_iv_7d REAL, atm_iv_30d REAL, dvol REAL,
  fut_oi_btc REAL, funding REAL);
CREATE TABLE IF NOT EXISTS flow_hourly(
  hour_ts INTEGER PRIMARY KEY,
  call_buy_usd REAL, call_sell_usd REAL, put_buy_usd REAL, put_sell_usd REAL,
  delta_notional_usd REAL, delta_gross_usd REAL, n_trades INTEGER);
"""
_SNAP_COLS = ["ts", "fecha", "spot", "pc_oi", "pc_vol", "call_oi", "put_oi", "call_vol", "put_vol",
              "call_prem_usd", "put_prem_usd", "skew25_7d", "skew25_30d", "atm_iv_7d", "atm_iv_30d",
              "dvol", "fut_oi_btc", "funding"]
_FLOW_COLS = ["hour_ts", "call_buy_usd", "call_sell_usd", "put_buy_usd", "put_sell_usd",
              "delta_notional_usd", "delta_gross_usd", "n_trades"]


def db_connect(path: str | None = None) -> sqlite3.Connection:
    path = path or DB_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")  # el dashboard lee mientras el collector escribe
    con.executescript(_SCHEMA)
    return con


def build_snapshot(log=print) -> dict:
    """Arma un snapshot; cada fuente externa es opcional (si falla se guarda NULL)."""
    spot = fetch_index()
    chain = fetch_chain(spot)
    snap = {"ts": int(time.time()), "fecha": datetime.now(timezone.utc).date().isoformat(), "spot": spot}
    snap.update(chain_metrics(chain))
    ts = term_structure(chain)
    snap["skew25_7d"] = const_maturity(ts, 7, "skew25")
    snap["skew25_30d"] = const_maturity(ts, 30, "skew25")
    snap["atm_iv_7d"] = const_maturity(ts, 7, "atm_iv")
    snap["atm_iv_30d"] = const_maturity(ts, 30, "atm_iv")
    for clave, fn in (("dvol", lambda: float(fetch_dvol(5)["close"].iloc[-1])),
                      ("fut", fetch_futures_now)):
        try:
            v = fn()
            if clave == "dvol":
                snap["dvol"] = v
            else:
                snap["fut_oi_btc"], snap["funding"] = v["oi_btc"], v["funding"]
        except Exception as e:  # noqa: BLE001
            log(f"[aviso] {clave} no disponible: {e}")
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in snap.items()}


def save_snapshot(con: sqlite3.Connection, snap: dict) -> None:
    con.execute(f"INSERT OR REPLACE INTO snapshots({','.join(_SNAP_COLS)}) "
                f"VALUES({','.join('?' * len(_SNAP_COLS))})", [snap.get(c) for c in _SNAP_COLS])
    con.commit()


def load_snapshots(con: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM snapshots ORDER BY ts", con)
    if not df.empty:
        df["dt"] = pd.to_datetime(df["ts"], unit="s")
    return df


def snapshots_diarios(snaps: pd.DataFrame) -> pd.DataFrame:
    """Ultimo snapshot de cada dia (base para percentiles)."""
    if snaps.empty:
        return snaps
    ult = snaps.groupby("fecha").tail(1).copy()
    ult.index = pd.to_datetime(ult["fecha"])
    return ult


def update_flow(con: sqlite3.Connection, dias: int | None = None, sleep: float = 0.12, log=print) -> int:
    """
    Completa flow_hourly con horas COMPLETAS faltantes.
    dias=None -> incremental desde la ultima hora guardada (o 24h si la tabla esta vacia).
    dias=N    -> rellena las ultimas N dias (salta las horas ya guardadas).
    """
    ahora = int(time.time() // 3600 * 3600)
    ultimo = con.execute("SELECT MAX(hour_ts) FROM flow_hourly").fetchone()[0]
    desde = ahora - dias * 86400 if dias else (ultimo + 3600 if ultimo is not None else ahora - 86400)
    existentes = {r[0] for r in con.execute("SELECT hour_ts FROM flow_hourly WHERE hour_ts >= ?", (desde,))}
    horas = [h for h in range(desde, ahora, 3600) if h not in existentes]
    for i, h in enumerate(horas, 1):
        agg = agregar_flujo(fetch_trades(h * 1000, (h + 3600) * 1000, sleep=sleep))
        con.execute(f"INSERT OR REPLACE INTO flow_hourly({','.join(_FLOW_COLS)}) "
                    f"VALUES({','.join('?' * len(_FLOW_COLS))})",
                    [h] + [agg[c] for c in _FLOW_COLS[1:]])
        con.commit()
        if i % 24 == 0 or i == len(horas):
            log(f"  flujo: {i}/{len(horas)} horas")
        time.sleep(sleep)
    return len(horas)


def load_flow(con: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM flow_hourly ORDER BY hour_ts", con)
    if not df.empty:
        df["dt"] = pd.to_datetime(df["hour_ts"], unit="s")
    return df


def flujo_diario(flow: pd.DataFrame) -> pd.DataFrame:
    if flow.empty:
        return flow
    d = flow.set_index("dt").resample("1D").sum(numeric_only=True)
    d["prima_neta_comprada"] = d["call_buy_usd"] - d["put_buy_usd"]
    return d.drop(columns=["hour_ts"], errors="ignore")


# ----------------------------------------------------------------------------
# Percentiles y semaforo
# ----------------------------------------------------------------------------
def percentil(serie: pd.Series, valor, minimo: int = MIN_HIST_DIAS):
    """Percentil (0-100) de `valor` en la serie propia; None si el historial es corto."""
    s = pd.Series(serie).dropna()
    if valor is None or (isinstance(valor, float) and math.isnan(valor)) or len(s) < minimo:
        return None
    return float((s < valor).mean() * 100.0)


UMBRAL_ETIQUETA = 0.25


def puntuar_senales(ctx: dict) -> dict:
    """
    Semaforo transparente: cada senal vale +1 / 0 / -1 (o se omite si falta el dato).
      Posicionamiento (opciones): P/C OI, prima neta comprada 24h, delta-flujo 7d, skew 25d (30d)
      Confirmacion (spot): volumen vs mismo dia de la semana, taker buy share
    ctx: pc_oi, pc_oi_pct, prima_comprada_call, prima_comprada_put, delta_7d, delta_gross_7d,
         skew30, skew30_pct, spot_ratio_7d, taker_share_7d, funding_anual, oi_chg_7d, px_chg_7d
    """
    f = []  # (grupo, nombre, valor_texto, puntaje, regla)

    def add(grupo, nombre, valor, pts, regla):
        f.append({"grupo": grupo, "senal": nombre, "valor": valor, "puntaje": pts, "regla": regla})

    # 1) P/C OI
    pc, pct = ctx.get("pc_oi"), ctx.get("pc_oi_pct")
    if pc is not None and not _nan(pc):
        if pct is not None:
            pts = 1 if pct <= 33 else (-1 if pct >= 67 else 0)
            add("Posicionamiento", "P/C OI", f"{pc:.2f} (pct {pct:.0f})", pts, "pct<=33 alcista, >=67 defensivo")
        else:
            pts = 1 if pc < 0.6 else (-1 if pc > 0.9 else 0)
            add("Posicionamiento", "P/C OI", f"{pc:.2f} (sin historial)", pts, "<0.6 alcista, >0.9 defensivo (umbral fijo)")
    # 2) prima neta comprada 24h
    cb, pb = ctx.get("prima_comprada_call"), ctx.get("prima_comprada_put")
    if cb is not None and pb is not None and (cb + pb) > 0:
        r = (cb - pb) / (cb + pb)
        pts = 1 if r > 0.10 else (-1 if r < -0.10 else 0)
        add("Posicionamiento", "Prima comprada calls vs puts 24h", f"{r:+.0%}", pts, "|dif.|>10% del total")
    # 3) delta-flujo 7d
    dn, dg = ctx.get("delta_7d"), ctx.get("delta_gross_7d")
    if dn is not None and dg and dg > 0:
        r = dn / dg
        pts = 1 if r > 0.05 else (-1 if r < -0.05 else 0)
        add("Posicionamiento", "Delta-flujo neto 7d", f"{r:+.1%} del bruto", pts, "|neto/bruto|>5%")
    # 4) skew 30d (puts caros = defensivo)
    sk, skp = ctx.get("skew30"), ctx.get("skew30_pct")
    if sk is not None and not _nan(sk):
        if skp is not None:
            pts = 1 if skp <= 33 else (-1 if skp >= 67 else 0)
            add("Posicionamiento", "Skew 25d (30d)", f"{sk * 100:+.1f} pts (pct {skp:.0f})", pts, "pct<=33 puts baratos, >=67 puts caros")
        else:
            pts = 1 if sk < -0.01 else (-1 if sk > 0.01 else 0)
            add("Posicionamiento", "Skew 25d (30d)", f"{sk * 100:+.1f} pts (sin historial)", pts, "+-1 pt (umbral fijo)")
    # 5) spot vs mismo dia
    sr = ctx.get("spot_ratio_7d")
    if sr is not None and not _nan(sr):
        pts = 1 if sr >= 1.10 else (-1 if sr <= 0.85 else 0)
        add("Confirmacion", "Volumen spot 7d vs mismo dia", f"{sr:.2f}x", pts, ">=1.10 fuerte, <=0.85 debil")
    # 6) taker share
    ts_ = ctx.get("taker_share_7d")
    if ts_ is not None and not _nan(ts_):
        pts = 1 if ts_ >= 0.52 else (-1 if ts_ <= 0.48 else 0)
        add("Confirmacion", "Taker buy share spot 7d", f"{ts_:.1%}", pts, ">=52% compradora, <=48% vendedora")

    tabla = pd.DataFrame(f, columns=["grupo", "senal", "valor", "puntaje", "regla"])
    pos = tabla.loc[tabla.grupo == "Posicionamiento", "puntaje"].mean() if (tabla.grupo == "Posicionamiento").any() else np.nan
    conf = tabla.loc[tabla.grupo == "Confirmacion", "puntaje"].mean() if (tabla.grupo == "Confirmacion").any() else np.nan

    u = UMBRAL_ETIQUETA
    if _nan(pos) or _nan(conf):
        etiqueta = "DATOS INSUFICIENTES"
    elif pos >= u and conf <= -u:
        etiqueta = "FRAGIL: posicionamiento alcista sin confirmacion spot"
    elif pos >= u and conf >= u:
        etiqueta = "CONFIRMACION: opciones alcistas con demanda spot"
    elif pos <= -u and conf >= u:
        etiqueta = "RALLY CUBIERTO: demanda spot con cobertura en opciones"
    elif pos <= -u and conf <= -u:
        etiqueta = "DEFENSIVO: cobertura y demanda debil (vigilar capitulacion si funding < 0)"
    else:
        etiqueta = "SIN DIVERGENCIA CLARA"

    flags = []
    fa = ctx.get("funding_anual")
    if fa is not None and not _nan(fa):
        if fa > 0.15:
            flags.append(f"Funding anualizado {fa:.0%}: apalancamiento largo elevado")
        elif fa < -0.02:
            flags.append(f"Funding anualizado {fa:.0%}: shorts pagan (sesgo contrario alcista)")
    oi, px = ctx.get("oi_chg_7d"), ctx.get("px_chg_7d")
    if oi is not None and px is not None and not (_nan(oi) or _nan(px)):
        if oi > 0 and px > 0:
            flags.append("OI futuros y precio suben: nuevos largos (tendencia con combustible, mas fragil)")
        elif oi > 0 and px <= 0:
            flags.append("OI sube con precio a la baja: nuevos cortos")
        elif oi <= 0 and px <= 0:
            flags.append("OI y precio bajan: liquidacion de largos (posible capitulacion)")
        else:
            flags.append("OI baja con precio al alza: short squeeze / cierre de cortos")
    return {"tabla": tabla, "pos": pos, "conf": conf, "etiqueta": etiqueta, "flags": flags}


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


# ----------------------------------------------------------------------------
# Cruce macro x opciones
# ----------------------------------------------------------------------------
MIN_OBS_CORR = 20      # observaciones minimas para reportar una correlacion
UMBRAL_VIENTO = 0.5    # z promedio (US10Y, DXY) para considerar viento macro en contra / a favor


def retornos_macro(px: pd.DataFrame) -> pd.DataFrame:
    """
    Transformaciones como en el dashboard macro: BTC y DXY en %, US10Y en cambio absoluto (pp),
    VIX en log. `px` debe estar en dias habiles (sin filas de fin de semana).
    """
    r = pd.DataFrame(index=px.index)
    if "BTC" in px:
        r["BTC"] = px["BTC"].pct_change(fill_method=None)
    if "DXY" in px:
        r["DXY"] = px["DXY"].pct_change(fill_method=None)
    if "US10Y" in px:
        r["US10Y"] = px["US10Y"].diff()
    if "VIX" in px:
        r["VIX"] = np.log(px["VIX"]).diff()
    return r


def senales_opciones(flow: pd.DataFrame | None, dvol: pd.DataFrame | None,
                     diarios: pd.DataFrame | None, fechas) -> pd.DataFrame:
    """
    Series diarias de opciones alineadas a los dias habiles `fechas` (calendario macro).
      * Flujo (aditivo): lo de sabado/domingo se suma al lunes, igual que el cambio macro del lunes.
        Solo cuentan dias UTC con >= 20 horas de datos.
      * Niveles (DVOL, P/C OI, skew): se toma el valor de la fecha y se diferencia entre dias habiles.
    Columnas (NaN donde no hay historia):
      Delta-flujo neto/bruto, Prima neta comprada (C-P)/(C+P), d log P/C prima, d log DVOL,
      d P/C OI, d skew 25d (30d, pts de vol)
    """
    fechas = pd.DatetimeIndex(fechas).normalize()
    out = pd.DataFrame(index=fechas)
    nombres = ["Delta-flujo neto/bruto", "Prima neta comprada (C-P)/(C+P)", "d log P/C prima",
               "d log DVOL", "d P/C OI", "d skew 25d (30d)"]
    for n in nombres:
        out[n] = np.nan

    if flow is not None and len(flow):
        cols = ["call_buy_usd", "call_sell_usd", "put_buy_usd", "put_sell_usd",
                "delta_notional_usd", "delta_gross_usd"]
        f = flow.set_index("dt")
        d = f[cols].resample("1D").sum()
        d["horas"] = f["hour_ts"].resample("1D").count()
        d = d[(d["horas"] >= 20) & (d.index >= fechas[0])]
        if len(d):
            pos = fechas.searchsorted(d.index)          # primer dia habil >= dia
            ok = pos < len(fechas)
            asg = pd.Series(fechas[pos[ok]], index=d.index[ok])
            g = d.loc[asg.index, cols].groupby(asg.values).sum()
            g.index = pd.DatetimeIndex(g.index)
            tot_c = (g["call_buy_usd"] + g["call_sell_usd"]).replace(0, np.nan)
            tot_p = g["put_buy_usd"] + g["put_sell_usd"]
            comp = (g["call_buy_usd"] + g["put_buy_usd"]).replace(0, np.nan)
            out["Delta-flujo neto/bruto"] = (g["delta_notional_usd"] / g["delta_gross_usd"].replace(0, np.nan)).reindex(fechas)
            out["Prima neta comprada (C-P)/(C+P)"] = ((g["call_buy_usd"] - g["put_buy_usd"]) / comp).reindex(fechas)
            pc = (tot_p / tot_c).replace(0, np.nan)
            out["d log P/C prima"] = np.log(pc).reindex(fechas).diff()

    if dvol is not None and len(dvol):
        dv = dvol["close"].copy()
        dv.index = pd.DatetimeIndex(dv.index).normalize()
        out["d log DVOL"] = np.log(dv).reindex(fechas).diff()

    if diarios is not None and len(diarios):
        dd = diarios.copy()
        dd.index = pd.DatetimeIndex(dd.index).normalize()
        out["d P/C OI"] = dd["pc_oi"].astype(float).reindex(fechas).diff()
        out["d skew 25d (30d)"] = (dd["skew25_30d"].astype(float) * 100).reindex(fechas).diff()
    return out


def matriz_correlacion(filas_df: pd.DataFrame, cols_df: pd.DataFrame, n: int, min_obs: int = MIN_OBS_CORR):
    """
    Correlacion de cada columna de `filas_df` con cada una de `cols_df` en las ultimas `n` fechas.
    Devuelve (r, n_obs, signif): signif marca |r| > 2/sqrt(n_obs) (aprox. 95%, ignora autocorrelacion).
    """
    d = filas_df.join(cols_df, how="inner").tail(n)
    r = pd.DataFrame(np.nan, index=filas_df.columns, columns=cols_df.columns)
    nn = pd.DataFrame(0, index=filas_df.columns, columns=cols_df.columns)
    for a in filas_df.columns:
        for b in cols_df.columns:
            par = d[[a, b]].dropna()
            nn.loc[a, b] = len(par)
            if len(par) >= min_obs and par[a].std() > 0 and par[b].std() > 0:
                r.loc[a, b] = par[a].corr(par[b])
    signif = r.abs() > 2.0 / np.sqrt(nn.clip(lower=1))
    return r, nn, signif


def correlacion_rodante(a: pd.Series, b: pd.Series, ventana: int) -> pd.Series:
    return a.rolling(ventana, min_periods=max(MIN_OBS_CORR, int(0.6 * ventana))).corr(b)


def correlacion_rezagos(sig: pd.Series, mac: pd.Series, max_lag: int = 5, min_obs: int = MIN_OBS_CORR) -> pd.DataFrame:
    """
    corr(sig_t, mac_{t+k}). k > 0: la senal de opciones se adelanta al macro; k < 0: el macro se adelanta.
    """
    filas = []
    for k in range(-max_lag, max_lag + 1):
        par = pd.concat([sig, mac.shift(-k)], axis=1).dropna()
        c = par.iloc[:, 0].corr(par.iloc[:, 1]) if len(par) >= min_obs else np.nan
        filas.append({"rezago": k, "corr": c, "n": len(par)})
    return pd.DataFrame(filas)


def regimen_macro(px: pd.DataFrame, ventana: int = 5, hist: int = 250) -> dict | None:
    """
    Viento macro para BTC: z-score del cambio a `ventana` dias habiles de US10Y (pp) y DXY (%),
    contra la distribucion de los ultimos `hist` dias. Promedio > 0: yields/dolar subiendo (en contra).
    px: columnas US10Y y DXY (niveles). Devuelve None si no hay datos suficientes.
    """
    res = {}
    series = {"US10Y": px["US10Y"].dropna().diff(ventana) if "US10Y" in px else None,
              "DXY": px["DXY"].dropna().pct_change(ventana, fill_method=None) if "DXY" in px else None}
    for nombre, s in series.items():
        if s is None:
            return None
        s = s.dropna()
        if len(s) < 60 or s.tail(hist).std() == 0:
            return None
        z = float((s.iloc[-1] - s.tail(hist).mean()) / s.tail(hist).std())
        res[nombre] = {"nivel": float(px[nombre].dropna().iloc[-1]), "cambio": float(s.iloc[-1]), "z": z}
    viento = (res["US10Y"]["z"] + res["DXY"]["z"]) / 2.0
    res["viento"] = viento
    res["etiqueta"] = ("EN CONTRA" if viento >= UMBRAL_VIENTO else "A FAVOR" if viento <= -UMBRAL_VIENTO else "NEUTRO")
    return res


def combinar_macro_opciones(pos, viento) -> str:
    """Cruza el posicionamiento en opciones (-1..+1) con el viento macro (z promedio US10Y/DXY)."""
    if _nan(pos) or _nan(viento):
        return "DATOS INSUFICIENTES"
    u = UMBRAL_ETIQUETA
    if pos >= u and viento >= UMBRAL_VIENTO:
        return "FRAGIL: opciones alcistas contra viento macro (yields/dolar al alza)"
    if pos >= u and viento <= -UMBRAL_VIENTO:
        return "ALINEADO ALCISTA: opciones alcistas con macro a favor"
    if pos <= -u and viento >= UMBRAL_VIENTO:
        return "ALINEADO DEFENSIVO: cobertura coherente con macro adverso"
    if pos <= -u and viento <= -UMBRAL_VIENTO:
        return "SOBRECOBERTURA: cobertura con macro favorable (posible sesgo contrario alcista)"
    return "SIN DIVERGENCIA CLARA"


def ctx_posicionamiento(snaps: pd.DataFrame, diarios: pd.DataFrame, flow: pd.DataFrame, ahora: float | None = None) -> dict:
    """
    Contexto de posicionamiento (sin spot) derivado solo de la base: ultimo snapshot + flujo reciente.
    Sirve como entrada de `puntuar_senales` para obtener el score de posicionamiento.
    """
    ctx: dict = {}
    if snaps is None or snaps.empty:
        return ctx
    ahora = ahora or time.time()
    ult = snaps.iloc[-1]
    n = len(diarios) if diarios is not None else 0
    if pd.notna(ult["pc_oi"]):
        ctx["pc_oi"] = float(ult["pc_oi"])
        ctx["pc_oi_pct"] = percentil(diarios["pc_oi"], float(ult["pc_oi"])) if n else None
    if pd.notna(ult["skew25_30d"]):
        ctx["skew30"] = float(ult["skew25_30d"])
        ctx["skew30_pct"] = percentil(diarios["skew25_30d"], float(ult["skew25_30d"])) if n else None
    if flow is not None and len(flow):
        f24 = flow[flow["hour_ts"] >= ahora - 24 * 3600]
        f7 = flow[flow["hour_ts"] >= ahora - 7 * 86400]
        if len(f24) >= 12:
            ctx["prima_comprada_call"] = float(f24["call_buy_usd"].sum())
            ctx["prima_comprada_put"] = float(f24["put_buy_usd"].sum())
        if len(f7) >= 72:
            ctx["delta_7d"] = float(f7["delta_notional_usd"].sum())
            ctx["delta_gross_7d"] = float(f7["delta_gross_usd"].sum())
    return ctx


# ----------------------------------------------------------------------------
# Extensiones del cruce macro: senales cripto, anticipacion y evidencia historica
# ----------------------------------------------------------------------------
def panel_senales_diario(diarios, dvol_df, spot_df, funding_d, semanas: int = 12) -> pd.DataFrame:
    """
    Niveles diarios (indice fecha UTC, sin tz) de las senales de opciones/cripto.
    Con historia larga desde el dia 1: DVOL, volumen spot vs mediana del mismo dia, taker buy, funding.
    Acumuladas por el collector: P/C OI y skew 25d (NaN antes del primer snapshot).
    """
    s: dict[str, pd.Series] = {}
    if dvol_df is not None and len(dvol_df):
        s["DVOL"] = dvol_df["close"]
    if spot_df is not None and len(spot_df):
        cerr = spot_df[~spot_df["parcial"]]
        s["Vol spot / mediana"] = ratio_mismo_dia(cerr["quote_vol"], semanas)
        s["Taker buy share"] = cerr["taker_share"]
    if funding_d is not None and len(funding_d):
        s["Funding anual."] = funding_d * 3 * 365
    if diarios is not None and len(diarios):
        s["P/C OI"] = diarios["pc_oi"].astype(float)
        s["Skew 25d (pts)"] = diarios["skew25_30d"].astype(float) * 100.0
    if not s:
        return pd.DataFrame()
    panel = pd.DataFrame(s)
    panel.index = pd.to_datetime(panel.index).normalize()
    return panel[~panel.index.duplicated(keep="last")].sort_index()


def senales_cripto(panel: pd.DataFrame | None, fechas) -> pd.DataFrame:
    """
    Senales de spot y futuros alineadas a los dias habiles `fechas` (mismo calendario que senales_opciones).
      Vol spot / mediana : volumen spot de Binance / mediana del mismo dia de la semana (nivel)
      Taker buy share    : fraccion del volumen spot comprada por agresores (nivel)
      d funding anual.   : cambio del funding anualizado entre dias habiles
    """
    fechas = pd.DatetimeIndex(fechas).normalize()
    out = pd.DataFrame(np.nan, index=fechas, columns=["Vol spot / mediana", "Taker buy share", "d funding anual."])
    if panel is None or panel.empty:
        return out
    niv = panel.reindex(panel.index.union(fechas)).ffill(limit=5).reindex(fechas)
    for col in ("Vol spot / mediana", "Taker buy share"):
        if col in niv:
            out[col] = niv[col]
    if "Funding anual." in niv:
        out["d funding anual."] = niv["Funding anual."].diff()
    return out


def correlacion_prediccion(nivel: pd.Series, precio: pd.Series, horizontes=(1, 3, 7), min_obs: int = 60) -> pd.DataFrame:
    """
    Spearman entre el NIVEL de la senal en t y el retorno log de BTC de t a t+h (dias corridos).
    Las ventanas se solapan: n_efectivo ~ n/h es lo que cuenta para juzgar significancia.
    """
    p = precio.asfreq("D").ffill()
    s = nivel.dropna()
    filas = []
    for h in horizontes:
        fwd = np.log(p.shift(-h) / p)
        d = pd.concat([s, fwd], axis=1, keys=["s", "f"], sort=True).dropna()
        rho = float(d["s"].corr(d["f"], method="spearman")) if len(d) >= min_obs else float("nan")
        filas.append({"h": h, "rho": rho, "n": len(d), "n_efectivo": len(d) // h})
    return pd.DataFrame(filas)


def viento_macro_serie(px: pd.DataFrame, ventana: int = 5, hist: int = 250, min_hist: int = 60) -> pd.Series:
    """
    Serie historica del viento macro con la MISMA definicion que regimen_macro: promedio de los z-scores del
    cambio a `ventana` dias de US10Y (pp) y DXY (%), contra los ultimos `hist` dias (sin mirar al futuro).
    NaN hasta tener `min_hist` observaciones de ambos.
    """
    zs = []
    for s in (px["US10Y"].dropna().diff(ventana), px["DXY"].dropna().pct_change(ventana, fill_method=None)):
        s = s.dropna()
        m = s.rolling(hist, min_periods=min_hist).mean()
        sd = s.rolling(hist, min_periods=min_hist).std()
        zs.append((s - m) / sd.replace(0, np.nan))
    return pd.concat(zs, axis=1).mean(axis=1, skipna=False)


def clasificar_viento(v: pd.Series) -> pd.Series:
    """EN CONTRA (v >= UMBRAL_VIENTO), A FAVOR (v <= -UMBRAL_VIENTO), NEUTRO; NaN si falta."""
    est = np.select([v.isna(), v >= UMBRAL_VIENTO, v <= -UMBRAL_VIENTO], ["", "EN CONTRA", "A FAVOR"], default="NEUTRO")
    est = pd.Series(est, index=v.index)
    return est.where(est != "")


def percentil_movil(serie: pd.Series, ventana: int = 365, minimo: int = 120) -> pd.Series:
    """Percentil de cada valor contra los `ventana` previos (sin mirar al futuro)."""
    return serie.rolling(ventana, min_periods=minimo).apply(
        lambda x: float((x[:-1] < x[-1]).mean() * 100.0), raw=True)


def clasificar_percentil(p: pd.Series, bajo: float = 33, alto: float = 67) -> pd.Series:
    """<=bajo COMPLACENCIA (volatilidad baja), >=alto COBERTURA (volatilidad alta), resto NEUTRO."""
    est = np.select([p.isna(), p <= bajo, p >= alto], ["", "COMPLACENCIA", "COBERTURA"], default="NEUTRO")
    est = pd.Series(est, index=p.index)
    return est.where(est != "")


def evento_regimen(est_macro: pd.Series, est_opc: pd.Series, precio: pd.Series, h: int = 7, min_n: int = 15):
    """
    Retorno futuro de BTC (h dias) agrupado por (estado macro, estado opciones).
    Devuelve (tabla, base). tabla: macro, opc, n, mediana, pos (fraccion > 0); solo grupos con n >= min_n.
    """
    p = precio.asfreq("D").ffill()
    fwd = np.log(p.shift(-h) / p)
    cal = est_macro.index
    opc = est_opc.reindex(est_opc.index.union(cal)).ffill(limit=5).reindex(cal)
    d = pd.DataFrame({"macro": est_macro, "opc": opc, "fwd": fwd.reindex(cal)}).dropna()
    if d.empty:
        return (pd.DataFrame(columns=["macro", "opc", "n", "mediana", "pos"]),
                {"n": 0, "mediana": float("nan"), "pos": float("nan")})
    base = {"n": int(len(d)), "mediana": float(d["fwd"].median()), "pos": float((d["fwd"] > 0).mean())}
    g = d.groupby(["macro", "opc"])["fwd"].agg(n="count", mediana="median", pos=lambda x: float((x > 0).mean()))
    return g[g["n"] >= min_n].reset_index(), base
