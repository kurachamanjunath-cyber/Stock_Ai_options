"""Smoke tests for the index-options intelligence module."""

import numpy as np
import pandas as pd

from analytics.intelligence import enrich_ohlcv, get_market_intelligence, rank_live_option_chain


def test_intelligence_waits_for_confirmation():
    rng = np.random.default_rng(7)
    n = 260
    close = 25000 * np.exp(np.cumsum(rng.normal(0.0001, 0.002, n)))
    frame = pd.DataFrame({
        "Open": close * (1 + rng.normal(0, 0.001, n)),
        "High": close * (1 + rng.uniform(0.001, 0.005, n)),
        "Low": close * (1 - rng.uniform(0.001, 0.005, n)),
        "Close": close,
        "Volume": rng.integers(10000, 100000, n),
    })
    frames = {name: enrich_ohlcv(frame.copy()) for name in ("15m", "1h", "daily")}
    result = get_market_intelligence(frames, 25000.0)
    assert result["signal"] in {"WAIT", "BUY_CALL", "BUY_PUT"}
    assert 0 <= result["confidence"] <= 92


def test_option_ranker():
    chain = pd.DataFrame({
        "Strike": [24900, 25000, 25100],
        "Option": ["CE", "CE", "CE"],
        "Bid": [120, 150, 90],
        "Ask": [122, 153, 94],
        "LTP": [121, 151, 92],
        "OpenInterest": [1000, 5000, 3000],
        "Volume": [500, 3000, 1200],
    })
    result = rank_live_option_chain(chain, 25020.0, 50.0, "UP")
    assert result["status"] == "AVAILABLE"
    assert len(result["contracts"]) == 3


if __name__ == "__main__":
    test_intelligence_waits_for_confirmation()
    test_option_ranker()
    print("intelligence smoke tests passed")
