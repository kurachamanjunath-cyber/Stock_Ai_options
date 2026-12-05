# Stock AI Options

Streamlit decision desk for NSE/BSE indices and MCX futures. The deployed entry point is `app.py`, which runs the UI in `options_app.py`.

The app combines multi-timeframe technical analysis, trained index models, candlestick confirmation, global-news context, live quotes, and Upstox option-chain data. It returns **WAIT** when the data or confirmation is insufficient and does not invent option prices when a live chain is unavailable.

While a Streamlit session is open, the option-chain panel subscribes to Upstox's market-data WebSocket during NSE/BSE market hours. Material tick updates are stored locally and matching contracts are labeled from later prices after 15 minutes. The strike model uses only labeled outcomes from the latest 30 market sessions and starts scoring only after at least 100 labels; it reports a chronological holdout and remains probabilistic. Collection pauses outside market hours. The local SQLite dataset is private training data and should not be exposed to other users.

## Run locally

Install dependencies and start Streamlit:

```bash
python3 -m pip install -r requirements.txt
streamlit run app.py
```

Set `UPSTOX_ACCESS_TOKEN` (or `UPSTOX_ANALYTICS_TOKEN`) to enable direct Upstox market data. The app also reads these variables from a root `.env` file.

## Optional market backend

The FastAPI service can provide quotes and history to the Streamlit app:

```bash
export UPSTOX_ANALYTICS_TOKEN="your-analytics-token"
uvicorn backend:app --host 0.0.0.0 --port 8000
```

In another terminal:

```bash
export STOCK_AI_BACKEND_URL="http://localhost:8000"
streamlit run app.py
```

The backend exposes `GET /api/health`, `GET /api/quote/{symbol}`, `GET /api/history/{symbol}`, and `WS /ws/market`. Keep the token in the backend environment. The Render configuration deploys the Streamlit app and backend as separate services.

## Model training

Use **Train / validate models (all Upstox history)** in the app sidebar, or run:

```bash
python3 train_index_models.py
```

The script fetches all history currently exposed by Upstox V3 for NIFTY, BANKNIFTY, and SENSEX (intraday history from 2022 and daily history from 2000, subject to the instrument/API response). The index model predicts whether the next candle closes up or down and uses candle-shape plus normalized trend/momentum features. Chronological holdouts must beat both a majority-rate baseline and a simple momentum baseline by at least 1 percentage point in accuracy and 0.005 in Brier score before artifacts are used. The app's retraining control runs this full-history process. Index artifacts and exact data-window metrics are stored under `models/`. The separate option-tick learner uses locally collected, outcome-labeled live ticks; it cannot create historical option-chain data that Upstox has not supplied to the app.

Global news context reads recent India/global market headlines from Google News RSS and shows a transparent keyword-based sentiment and event-risk summary. While the app process is running, a collector records five-minute sentiment/spot snapshots and labels them with the subsequent 15-minute index move. A separate news-aware model stays in collection mode until it has at least 300 labels across 30 market sessions and improves on a price-only chronological holdout by the required accuracy and Brier margins. The headline score alone is never treated as a trained probability.

The news-learning SQLite database defaults to `models/market_news_learning.sqlite3`; it is ignored by Git. Set `MARKET_NEWS_DB_PATH` to durable storage when running on a host with an ephemeral filesystem, or collected sentiment history will reset on redeploy.

## Main files

- `app.py`, `options_app.py`: Streamlit entry point and UI
- `analytics/intelligence.py`: multi-timeframe signals and option-chain ranking
- `analytics/upstox_integration.py`: Upstox V3 market data client
- `analytics/live_nse.py`, `analytics/mcx_live.py`: live quote, history, and chain adapters
- `backend.py`: optional FastAPI market service
- `train_index_models.py`: rolling index-model trainer
- `backtest_10d.py`: standalone causal direction backtest

Signals are probabilistic and intended for research. Confirm prices, liquidity, expiry, and risk with your broker before acting.
