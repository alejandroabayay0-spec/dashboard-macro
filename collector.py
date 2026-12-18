#!/usr/bin/env python3
"""
collector.py - Recolector de historial para el modulo de opciones BTC.

Comandos:
  python collector.py snapshot            # 1 snapshot (P/C, skew, DVOL, OI/funding futuros)
  python collector.py flow                # completa el flujo por hora (incremental)
  python collector.py run                 # snapshot + flow  (el que va en cron, cada hora)
  python collector.py backfill --days 30  # rellena flujo por hora de los ultimos N dias

Cron sugerido (servidor, cada hora al minuto 7):
  7 * * * * cd /opt/dashboard && /usr/bin/python3 collector.py run >> data/collector.log 2>&1

Variable de entorno OPCIONES_DB para cambiar la ruta de la base (default: ./data/opciones.db).
"""
import argparse
import sys
from datetime import datetime, timezone

import opciones_lib as ol


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z {msg}", flush=True)


def cmd_snapshot(con) -> None:
    snap = ol.build_snapshot(log=log)
    ol.save_snapshot(con, snap)
    log(f"snapshot ok: spot={snap['spot']:.0f} P/C OI={snap['pc_oi']:.3f} "
        f"skew30d={snap.get('skew25_30d')} dvol={snap.get('dvol')}")


def cmd_flow(con, dias=None) -> None:
    n = ol.update_flow(con, dias=dias, log=log)
    log(f"flujo: {n} horas nuevas")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["snapshot", "flow", "run", "backfill"])
    ap.add_argument("--days", type=int, default=30, help="dias para backfill (default 30)")
    ap.add_argument("--db", default=None, help="ruta de la base SQLite")
    a = ap.parse_args()

    con = ol.db_connect(a.db)
    errores = 0
    pasos = {"snapshot": [cmd_snapshot], "flow": [cmd_flow], "run": [cmd_snapshot, cmd_flow],
             "backfill": [lambda c: cmd_flow(c, dias=a.days)]}[a.cmd]
    for paso in pasos:  # un paso que falla no impide los demas
        try:
            paso(con)
        except Exception as e:  # noqa: BLE001
            errores += 1
            log(f"ERROR en {getattr(paso, '__name__', 'backfill')}: {e}")
    return 1 if errores else 0


if __name__ == "__main__":
    sys.exit(main())
