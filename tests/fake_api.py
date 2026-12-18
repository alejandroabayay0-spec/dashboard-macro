"""
API simulada de Deribit + Binance para probar offline.
Reemplaza `opciones_lib._get`; respeta la FORMA de las respuestas reales
(campos y unidades), no sus valores. No valida contra las APIs reales.
"""
import math
import random
import time
from datetime import datetime, timedelta, timezone

SPOT = 83_200.0
_MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
STEP_MS = 2400  # un trade cada 2,4 s => 1500 trades por hora (obliga a paginar: max 1000 por llamada)


def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _iv(k):  # sonrisa con skew de puts: IV sube al bajar el strike
    return 0.45 - 0.10 * k + 0.5 * k * k


def _bs_btc(F, K, T, iv, call):
    """Precio Black-76 en BTC (inverso: USD / forward)."""
    s = iv * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    c = F * _ncdf(d1) - K * _ncdf(d2)
    p = c - F + K
    return (c if call else p) / F


def _expiries(now):
    out = []
    for d in (1, 2, 3, 7, 14, 30, 60, 90, 180):
        e = (now + timedelta(days=d)).replace(hour=8, minute=0, second=0, microsecond=0)
        out.append(e)
    return out


def _name(e, k, cp):
    return f"BTC-{e.day}{_MON[e.month - 1]}{e:%y}-{int(k)}-{cp}"


_UNIVERSE = {}


def universe():
    """{instrument_name: dict(exp, K, cp, iv, mark)} calculado una vez por proceso."""
    if _UNIVERSE:
        return _UNIVERSE
    now = datetime.now(timezone.utc)
    rng = random.Random(7)
    for e in _expiries(now):
        T = max((e - now).total_seconds() / (365 * 86400), 1e-4)
        for K in range(50_000, 130_001, 2_500):
            k = math.log(K / SPOT)
            iv = max(_iv(k), 0.15)
            for cp in ("C", "P"):
                nm = _name(e, K, cp)
                _UNIVERSE[nm] = dict(exp=e, K=K, cp=cp, iv=iv, T=T,
                                     mark=_bs_btc(SPOT, K, T, iv, cp == "C"),
                                     oi=rng.uniform(0, 400) * (1.4 if cp == "C" else 1.0),
                                     vol=rng.uniform(0, 30) * (1.5 if cp == "C" else 1.0))
    return _UNIVERSE


def _trades(start, end, count):
    uni = list(universe().items())
    first = ((start + STEP_MS - 1) // STEP_MS) * STEP_MS
    out, ts = [], first
    while ts <= end and len(out) < count + 1:
        r = random.Random(ts)
        nm, u = uni[r.randrange(len(uni))]
        out.append({
            "trade_id": f"BTC-{ts}", "timestamp": ts, "instrument_name": nm,
            "direction": "buy" if r.random() < 0.55 else "sell",
            "amount": round(r.uniform(0.1, 5.0), 1), "price": u["mark"], "index_price": SPOT,
            "iv": u["iv"] * 100, "underlying_price": SPOT,
        })
        ts += STEP_MS
    has_more = len(out) > count
    return out[:count], has_more


def fake_get(url, params=None, retries=4, timeout=15):
    p = params or {}
    now_ms = int(time.time() * 1000)
    # ---- Deribit ----
    if "deribit.com" in url:
        m = url.rsplit("/", 1)[-1]
        if m == "get_index_price":
            return {"result": {"index_price": SPOT}}
        if m == "get_book_summary_by_currency":
            res = [{"instrument_name": nm, "open_interest": u["oi"], "volume": u["vol"],
                    "mark_price": u["mark"], "mark_iv": u["iv"] * 100, "underlying_price": SPOT,
                    "underlying_index": "SYN.BTC", "bid_price": u["mark"], "ask_price": u["mark"],
                    "creation_timestamp": now_ms} for nm, u in universe().items()]
            return {"result": res}
        if m == "get_volatility_index_data":
            days = 1100
            data = []
            for i in range(days):
                ts = (now_ms // 86_400_000 - (days - 1 - i)) * 86_400_000
                c = 45 + 8 * math.sin(i / 25)
                data.append([ts, c, c + 1, c - 1, c])
            return {"result": {"data": data, "continuation": None}}
        if m == "get_last_trades_by_currency_and_time":
            tr, more = _trades(int(p["start_timestamp"]), int(p["end_timestamp"]), int(p["count"]))
            return {"result": {"trades": tr, "has_more": more}}
        raise RuntimeError(f"metodo Deribit no simulado: {m}")
    # ---- Binance spot ----
    if "/api/v3/klines" in url:
        if p["symbol"] == "BTCFDUSD":
            raise RuntimeError("par no disponible (simulado)")
        rows = []
        today = now_ms // 86_400_000
        for i in range(int(p["limit"])):
            d = today - (int(p["limit"]) - 1 - i)
            ot = d * 86_400_000
            dow = datetime.fromtimestamp(ot / 1000, timezone.utc).weekday()
            base = 2.2e9 * (0.55 if dow >= 5 else 1.0) * (0.8 if p["symbol"] == "BTCUSDC" else 1.0)
            qv = base * (0.9 + 0.2 * random.Random(d).random())
            px = SPOT * (1 + 0.1 * math.sin(i / 40))
            rows.append([ot, "0", "0", "0", str(px), "0", ot + 86_399_999, str(qv), 1000, "0", str(qv * 0.49), "0"])
        return rows
    # ---- Binance futuros ----
    if url.endswith("/fapi/v1/premiumIndex"):
        return {"lastFundingRate": "0.00012", "markPrice": str(SPOT)}
    if url.endswith("/fapi/v1/openInterest"):
        return {"openInterest": "81000.5"}
    if url.endswith("/futures/data/openInterestHist"):
        n = int(p["limit"])
        today = now_ms // 86_400_000
        return [{"timestamp": (today - (n - 1 - i)) * 86_400_000, "sumOpenInterest": str(78000 + i * 100),
                 "sumOpenInterestValue": str((78000 + i * 100) * SPOT)} for i in range(n)]
    if url.endswith("/fapi/v1/fundingRate"):
        n = int(p["limit"])
        return [{"fundingTime": now_ms - (n - 1 - i) * 8 * 3600_000, "fundingRate": str(0.0001 + 0.00005 * math.sin(i / 9))}
                for i in range(n)]
    raise RuntimeError(f"URL no simulada: {url}")
