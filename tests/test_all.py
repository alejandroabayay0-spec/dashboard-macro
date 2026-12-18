"""
Pruebas offline (pytest):  cd opciones_btc && python -m pytest tests -q
Usan tests/fake_api.py: validan logica, parseo y paginacion, NO las APIs reales.
"""
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_api  # noqa: E402
import opciones_lib as ol  # noqa: E402


@pytest.fixture(autouse=True)
def api(monkeypatch):
    monkeypatch.setattr(ol, "_get", fake_api.fake_get)


# ---------------------------------------------------------------- parseo / griegas
def test_parse_instrument():
    exp, k, cp = ol.parse_instrument("BTC-5OCT26-80000-C")
    assert (exp.year, exp.month, exp.day, exp.hour, k, cp) == (2026, 10, 5, 8, 80000.0, "C")
    assert ol.parse_instrument("BTC-27MAR26-100000-P")[2] == "P"
    assert ol.parse_instrument("BTC_USDC-27MAR26-100000-P") is None
    assert ol.parse_instrument("BTC-PERPETUAL") is None


def test_bs_delta():
    c = ol.bs_delta(100, 100, 0.25, 0.5, True)
    p = ol.bs_delta(100, 100, 0.25, 0.5, False)
    assert 0.5 < float(c) < 0.6
    assert float(c) - float(p) == pytest.approx(1.0)           # paridad
    assert float(ol.bs_delta(100, 50, 0.1, 0.4, True)) > 0.99   # call muy ITM
    assert float(ol.bs_delta(100, 100, 0.25, 0.0, True)) == 0.5  # iv=0 -> fallback


def test_max_pain():
    df = pd.DataFrame({"strike": [90, 100, 110, 90, 100, 110],
                       "tipo": ["call"] * 3 + ["put"] * 3,
                       "open_interest": [0, 10, 0, 0, 10, 0]})
    assert ol.max_pain(df) == 100


# ---------------------------------------------------------------- cadena / skew
def test_chain_term_skew():
    chain = ol.fetch_chain(fake_api.SPOT)
    assert {"call", "put"} == set(chain["tipo"])
    assert chain["delta"].between(-1, 1).all()
    ts = ol.term_structure(chain)
    assert len(ts) == 9
    r = ts[ts["dias"].between(25, 35)].iloc[0]
    assert r["atm_iv"] == pytest.approx(0.45, abs=0.02)   # centro de la sonrisa simulada
    assert r["skew25"] > 0                                  # puts mas caros (skew simulado)
    assert 0.0 < ol.const_maturity(ts, 30, "skew25") < 0.2
    assert ol.const_maturity(ts, 30, "atm_iv") == pytest.approx(0.45, abs=0.03)
    m = ol.chain_metrics(chain)
    assert m["pc_oi"] == pytest.approx(m["put_oi"] / m["call_oi"])
    assert m["pc_oi"] < 1.0  # calls inflados en el universo simulado


# ---------------------------------------------------------------- flujo
def _t(nm, direction, amount=1.0, price=0.05, iv=45.0):
    return {"instrument_name": nm, "direction": direction, "amount": amount, "price": price,
            "index_price": 80_000.0, "iv": iv, "underlying_price": 80_000.0,
            "timestamp": int(time.time() * 1000)}


def test_agregar_flujo_direccion():
    exp_name = next(iter(fake_api.universe()))
    base = exp_name.rsplit("-", 2)[0]
    call, put = f"{base}-80000-C", f"{base}-80000-P"
    a = ol.agregar_flujo([_t(call, "buy")])
    assert a["call_buy_usd"] == pytest.approx(1.0 * 0.05 * 80_000) and a["delta_notional_usd"] > 0
    assert ol.agregar_flujo([_t(put, "buy")])["delta_notional_usd"] < 0       # comprar put: bajista
    assert ol.agregar_flujo([_t(put, "sell")])["delta_notional_usd"] > 0      # vender put: alcista
    assert ol.agregar_flujo([_t(call, "sell")])["delta_notional_usd"] < 0     # vender call: bajista
    g = ol.agregar_flujo([_t(call, "buy"), _t(call, "sell")])
    assert g["delta_notional_usd"] == pytest.approx(0, abs=1e-6) and g["delta_gross_usd"] > 0


def test_fetch_trades_paginacion():
    h = int(time.time() // 3600 * 3600) - 7200
    tr = list(ol.fetch_trades(h * 1000, (h + 3600) * 1000, sleep=0))
    assert len(tr) == 1500                                   # 3600000/2400, pagina de a 1000
    assert len({t["trade_id"] for t in tr}) == 1500          # sin duplicados
    assert [t["timestamp"] for t in tr] == sorted(t["timestamp"] for t in tr)


def test_update_flow_idempotente(tmp_path):
    con = ol.db_connect(str(tmp_path / "t.db"))
    n = ol.update_flow(con, dias=1, sleep=0, log=lambda *_: None)
    assert n == 24
    f = ol.load_flow(con)
    assert len(f) == 24 and (f["n_trades"] == 1500).all()
    assert ol.update_flow(con, dias=1, sleep=0, log=lambda *_: None) == 0   # nada que rellenar
    assert ol.update_flow(con, sleep=0, log=lambda *_: None) == 0           # incremental al dia
    d = ol.flujo_diario(f)
    assert d["call_buy_usd"].sum() == pytest.approx(f["call_buy_usd"].sum())


# ---------------------------------------------------------------- spot / futuros / dvol
def test_spot_ratio_futuros_dvol():
    df, usados = ol.fetch_spot_daily()
    assert usados == ["BTCUSDT", "BTCUSDC"]                  # FDUSD simulado como caido
    assert df["parcial"].iloc[-1] and not df["parcial"].iloc[:-1].any()
    cerr = df[~df["parcial"]]["quote_vol"]
    r = ol.ratio_mismo_dia(cerr, 12).dropna()
    assert 0.8 < r.tail(60).mean() < 1.2                     # fin de semana normalizado
    assert df["taker_share"].between(0.4, 0.6).all()
    f = ol.fetch_futures_now()
    assert f["oi_btc"] > 0 and abs(f["funding"]) < 0.01
    assert len(ol.fetch_futures_oi_hist(30)) == 30
    assert len(ol.fetch_funding_daily(200)) >= 60
    dv = ol.fetch_dvol(1100)
    assert len(dv) >= 1000 and dv["close"].between(30, 60).all()


def test_ratio_constante():
    s = pd.Series(100.0, index=pd.date_range("2026-01-01", periods=120))
    assert ol.ratio_mismo_dia(s, 12).dropna().eq(1.0).all()


# ---------------------------------------------------------------- snapshot / senales
def test_snapshot_roundtrip(tmp_path):
    con = ol.db_connect(str(tmp_path / "s.db"))
    snap = ol.build_snapshot(log=lambda *_: None)
    ol.save_snapshot(con, snap)
    s = ol.load_snapshots(con)
    assert len(s) == 1 and s["pc_oi"].iloc[0] == pytest.approx(snap["pc_oi"])
    assert s["dvol"].iloc[0] > 0 and s["fut_oi_btc"].iloc[0] > 0


def test_percentil():
    s = pd.Series(np.arange(100.0))
    assert ol.percentil(s, 25.0) == pytest.approx(25.0)
    assert ol.percentil(s.head(5), 3.0) is None              # historial corto


def _ctx(**kw):
    base = dict(pc_oi=0.5, pc_oi_pct=10, prima_comprada_call=3e6, prima_comprada_put=1e6,
                delta_7d=5e6, delta_gross_7d=50e6, skew30=-0.02, skew30_pct=20,
                spot_ratio_7d=0.7, taker_share_7d=0.47, funding_anual=0.2, oi_chg_7d=0.1, px_chg_7d=0.03)
    base.update(kw)
    return base


def test_senales():
    r = ol.puntuar_senales(_ctx())
    assert r["etiqueta"].startswith("FRAGIL") and r["pos"] > 0 > r["conf"]
    assert any("apalancamiento largo" in f for f in r["flags"])
    r = ol.puntuar_senales(_ctx(spot_ratio_7d=1.3, taker_share_7d=0.55))
    assert r["etiqueta"].startswith("CONFIRMACION")
    r = ol.puntuar_senales(_ctx(pc_oi_pct=90, prima_comprada_call=1e6, prima_comprada_put=3e6,
                                delta_7d=-5e6, skew30_pct=90, spot_ratio_7d=1.3, taker_share_7d=0.55))
    assert r["etiqueta"].startswith("RALLY CUBIERTO")
    r = ol.puntuar_senales(_ctx(pc_oi_pct=90, prima_comprada_call=1e6, prima_comprada_put=3e6,
                                delta_7d=-5e6, skew30_pct=90))
    assert r["etiqueta"].startswith("DEFENSIVO")
    r = ol.puntuar_senales({})
    assert r["etiqueta"] == "DATOS INSUFICIENTES"
    r = ol.puntuar_senales(_ctx(pc_oi_pct=None, skew30_pct=None))   # sin historial: umbrales fijos
    assert "umbral fijo" in " ".join(r["tabla"]["regla"])


# ---------------------------------------------------------------- pagina Streamlit
def _poblar_historial(path, dias=30):
    con = ol.db_connect(path)
    base = ol.build_snapshot(log=lambda *_: None)
    rng = np.random.default_rng(1)
    for i in range(dias, 0, -1):
        s = dict(base)
        s["ts"] = int(time.time()) - i * 86400
        s["fecha"] = (pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=i)).date().isoformat()
        s["pc_oi"] = float(base["pc_oi"] * rng.uniform(0.8, 1.3))
        s["skew25_30d"] = float(base["skew25_30d"] * rng.uniform(0.5, 1.5))
        s["skew25_7d"] = float(base["skew25_7d"] * rng.uniform(0.5, 1.5))
        ol.save_snapshot(con, s)
    ol.save_snapshot(con, base)
    ol.update_flow(con, dias=8, sleep=0, log=lambda *_: None)
    con.close()


def _correr_pagina(db):
    from streamlit.testing.v1 import AppTest
    ol.DB_PATH = db
    at = AppTest.from_file(str(ROOT / "pages" / "2_Opciones_BTC.py"), default_timeout=180)
    at.run()
    return at


def test_pagina_sin_historial(tmp_path):
    at = _correr_pagina(str(tmp_path / "vacia.db"))
    assert not at.exception, at.exception
    etiquetas = [m.label for m in at.metric]
    assert "P/C Open Interest" in etiquetas and "DVOL" in etiquetas
    assert any("acumulando" in c.value for c in at.caption)         # sin percentiles todavia


def test_pagina_con_historial(tmp_path):
    db = str(tmp_path / "llena.db")
    _poblar_historial(db)
    at = _correr_pagina(db)
    assert not at.exception, at.exception
    assert not at.warning or all("Binance" not in w.value for w in at.warning)
    assert any("percentil" in c.value and "acumulando" not in c.value for c in at.caption)
    etq = [m.label for m in at.metric]
    assert "Calls comprados 24h" in etq and "Posicionamiento (opciones)" in etq
