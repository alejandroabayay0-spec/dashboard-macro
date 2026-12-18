# Macro Dashboard: correlaciones macro vs. activos y opciones BTC
![tests](https://github.com/alejandroabayay0-spec/dashboard-macro/actions/workflows/tests.yml/badge.svg)

> **EN (summary):** Streamlit dashboard that measures how macro variables (DXY, VIX, US yields, TIPS real rate, 2s10s curve) co-move with the S&P 500, Nasdaq, Bitcoin and gold. It compares short- vs. long-window correlations and betas, classifies CPI / NFP / FOMC surprises, measures the market reaction from the release time, and adds a BTC options-positioning module (Deribit + Binance) with an hourly collector writing to SQLite. Python, pandas, Plotly, Docker, pytest, GitHub Actions. UI and docs in Spanish.

Tablero propio para leer el **régimen macro** y su relación con los activos que opero: S&P 500, Nasdaq, Bitcoin y oro. Corre 24/7 en un servidor doméstico con Docker.

![Régimen y matrices de correlación](docs/img/01-regimen-correlaciones.png)

## Qué problema resuelve

Una correlación alta no dice cuánto se mueve un activo ante un cambio de la variable macro, y una correlación de 30 días puede estar dominada por una sola jornada extrema. El tablero separa tres preguntas que suelen mezclarse:

1. **¿Qué relación hay de fondo?** Beta de la ventana larga.
2. **¿Está funcionando hoy?** Correlación y beta de la ventana corta, y su diferencia con la larga.
3. **¿Cómo reacciona el mercado a un dato?** Escenario clasificado vs. reacción medida.

## Qué incluye

### 1. Correlación Macro (`app.py`)
- **Régimen:** DXY, VIX, US10Y y oro.
- **Matrices de correlación** de retornos diarios, ventana corta vs. larga, y **cambio de correlación** (corta − larga) para detectar cambios de régimen.
- **Correlación rodante** por activo.
- **Betas** de ventana larga, de ventana corta y **cambio de beta**. La beta corta usa el desvío estándar de la ventana larga como unidad, así la diferencia refleja un cambio de pendiente y no de volatilidad.

![Correlación rodante y betas](docs/img/02-correlacion-rodante.png)

- **Tasa real 10Y (TIPS), curva 2s10s y breakeven** desde FRED.
- **Eventos macro IPC / NFP / FOMC:**
  - Clasificador de escenario según la sorpresa frente al consenso (IPC core y headline; NFP con empleo, desempleo y salarios; FOMC con decisión, tono, disidencias y probabilidad descontada), con el sesgo esperado por activo.
  - **Reacción medida desde la publicación** con barras de 5 minutos, tomando como base la última barra cerrada previa al evento. La hora de cada evento se calcula desde Nueva York.
  - Historial de reacción cierre a cierre en días de FOMC.


### 2. Opciones BTC (`pages/2_Opciones_BTC.py`)
- Posicionamiento en opciones de Deribit: put/call por open interest, skew 25Δ, IV ATM, DVOL, max pain y estructura por vencimiento.
- Flujo por hora según la dirección del agresor, con prima comprada de calls y puts y delta-flujo.
- Confirmación en spot y futuros de Binance: volumen frente al mismo día de la semana, *taker buy share*, open interest y funding.
- **Semáforo transparente:** cada señal vale +1 / 0 / −1 y la regla de cada una se puede ver en pantalla.

![Opciones BTC](docs/img/03-opciones-btc.png)

### 3. Macro × Opciones (`pages/3_Macro_Opciones.py`)
Cruza la señal de opciones con US10Y, DXY y VIX: matriz de correlación, correlación rodante, correlaciones con rezagos (quién se adelanta), nivel de la señal frente al retorno futuro de BTC a 1, 3 y 7 días, y evidencia histórica por régimen.

![Macro x Opciones](docs/img/04-macro-opciones.png)

## Ejemplo de lectura (6/11/2026)

En la ventana larga (90 días) el oro tenía beta **negativa** con los rendimientos: −0,20 % (US10Y), −0,18 % (US5Y) y −0,16 % (TIPS 10Y) por desvío estándar, la relación clásica con la tasa real. A la vez, el cambio de correlación con TIPS 10Y era **+0,37** (corta − larga). Sumado a una base negativa, eso no indica una correlación positiva hoy: indica que el canal de la tasa real se había debilitado. Por eso, ante un IPC, el panel pide confiar más en la **reacción medida** que en la flecha del escenario.

## Arquitectura

```
yfinance (precios)  ─┐
FRED (TIPS, 2Y, 10Y) ─┼─►  app.py / pages/*   (Streamlit + Plotly, caché de 2 a 60 min)
                      │             ▲
Deribit + Binance ─► collector.py ─► data/opciones.db (SQLite)
 (APIs públicas)     (cron, cada hora)
```

- **Datos:** todas las fuentes son públicas y sin clave. La clave de FRED es opcional; sin ella se usa el CSV público.
- **`collector.py`** guarda un snapshot de opciones y el flujo por hora en SQLite. Los percentiles aparecen con al menos 20 días de historial; DVOL, spot, open interest y funding están disponibles desde el primer día.
- **Binance:** el código prueba `api.binance.com` y, si no responde, `data-api.binance.vision`.
- **Pruebas:** 14 pruebas con `pytest` sobre `opciones_lib.py`, con una API simulada (sin red), y CI en GitHub Actions.

## Cómo correrlo

**Con Docker**
```bash
git clone https://github.com/alejandroabayay0-spec/dashboard-macro.git
cd dashboard-macro
cp .env.example .env          # opcional: FRED_API_KEY
docker compose up -d --build  # http://localhost:8501
```
Recolector de opciones (las páginas 2 y 3 lo necesitan para el historial):
```bash
docker exec macro-dashboard python collector.py backfill --days 30
docker exec macro-dashboard python collector.py snapshot
# cron horario (minuto 7):
# 7 * * * * docker exec macro-dashboard python collector.py run >> /RUTA/dashboard-macro/data/collector.log 2>&1
```

**Sin Docker**
```bash
pip install -r requirements.txt
streamlit run main.py
```

**Pruebas**
```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

## Limitaciones

- Los umbrales del semáforo de opciones son un punto de partida y **no están calibrados**.
- Yahoo Finance no es una API oficial y puede cambiar o limitar las respuestas sin aviso.
- El calendario FOMC, su historial y los consensos de cada evento se mantienen a mano en `app.py`.
- Las pruebas cubren `opciones_lib.py`; la página 1 no tiene pruebas automáticas.
- Es una herramienta de análisis personal, no una recomendación de inversión.

## Stack

Python 3.12 · Streamlit · pandas · NumPy · SciPy · Plotly · SQLite · yfinance · Docker · pytest · GitHub Actions

Licencia: MIT
