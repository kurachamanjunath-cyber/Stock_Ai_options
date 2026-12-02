# Intelligence Audit — 3 December 2026

## Overall Status

The app now has a structured, cautious decision engine, but it is **not production-ready for guaranteed or automated options trading**. No model can provide 100% correctness.

## Implemented

- Multi-timeframe 15-minute, 1-hour, and daily analysis
- Causal rolling directional labels
- EMA/SMA, RSI, MACD, ATR, VWAP, return and volume features
- Random Forest, Gradient Boosting and calibrated ensemble-style probability pooling
- Holdout-style directional validation with explicit unavailable-state handling
- Data-quality and quote-freshness gates
- Market-hours and high-confidence WAIT gates
- NSE index and official MCX quote integration
- Liquid option-chain ranking where public/broker chain data is available
- Futures-style entry/target/stop plan for MCX instruments
- Basic Greeks estimation

## Critical Remaining Limitations

1. Public NSE option-chain access is currently unreliable in this environment. Real bid/ask, IV and OI require a licensed/broker feed.
2. App premiums remain estimated by Black-Scholes unless the live chain supplies executable market premiums.
3. MCX history should come from the same Indian contract family and unit as the live MCX quote. Existing foreign futures are fallback history only.
4. Entry and exit are plans, not broker orders or monitored positions.
5. The current holdout test is not a full purged expanding walk-forward backtest.
6. Slippage, brokerage, taxes, margin, rejected orders and bid/ask fills are not included.
7. The app does not include a real-time P&L journal or post-trade reconciliation.

## Required for Professional Deployment

- Broker/NSE/MCX licensed WebSocket feed with exchange timestamps
- Contract master, exact expiry, lot size and IV data
- Purged rolling walk-forward backtesting across at least 12–24 market regimes
- Brier score, log loss, precision, recall, drawdown and profit factor
- Real chain bid/ask entry and premium exits
- Position sizing from actual capital and premium risk
- Kill switch, stale-data shutdown, and no-trade state
- 30–60 session shadow trading before live execution

## Honest Expected Use

Use the app for monitoring, hypothesis generation and risk planning. Require independent confirmation and never enable unattended execution.

## MCX Data Correction — 3 December 2026

Foreign USD futures (`GC=F`, `SI=F`, `CL=F`, `NG=F`) are no longer accepted as MCX India prices. MCX selections now require an official MCX market-watch response and show **UNAVAILABLE** when the official endpoint is blocked. This prevents incorrect units, currency, contract and expiry values from being displayed as MCX data.
