# Historical Training and 10-Day Backtest Report

## Important Result

The app cannot be trained to guarantee 100% correctness. Recent, out-of-sample 10-day directional accuracy was approximately:

- NIFTY: 52.63%
- BANKNIFTY: 56.25%
- SENSEX: 57.89%

These results are not future guarantees. Markets are noisy and prior accuracy does not imply live profit.

## Training Completed

Historical ensemble artifacts were trained and saved under `models/` for:

- NIFTY: daily, 1-hour, 15-minute
- BANKNIFTY: daily, 1-hour, 15-minute
- SENSEX: daily, 1-hour, 15-minute

Each artifact contains Random Forest, Gradient Boosting and logistic-regression ensemble models plus rolling holdout accuracy metadata.

## 10-Day Backtest Method

- Source: Yahoo historical intraday candles
- Horizon: next 1-hour candle
- Validation: expanding chronological samples
- No shuffled or future-to-past training
- Accuracy measured only on emitted UP/DOWN predictions
- Neutral predictions excluded from trade accuracy

## Remaining Requirements for Higher Reliability

- Real licensed NSE/BSE live ticks and option chains
- Exact expiry, lot size and market IV
- Executed bid/ask fill prices rather than estimated premiums
- Realistic fees, taxes, margin and slippage
- Purged rolling walk-forward test across at least 12–24 market regimes
- Independent shadow trading for 30–60 sessions
