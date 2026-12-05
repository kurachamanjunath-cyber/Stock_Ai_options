"""Persistent, outcome-labeled Upstox option-chain learning (15-minute horizon)."""
import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

FEATURES = [
    "moneyness", "spread_pct", "iv", "delta", "gamma", "theta", "vega",
    "log_oi", "log_volume", "log_mid",
]
HORIZON_MINUTES = 15
MIN_TRAINING_ROWS = 100
_stream_lock = threading.RLock()
_streamer = None
_stream_keys = set()
_stream_contracts = {}
_live_ticks = {}
_last_stream_error = None
_last_fit_id = {}
_option_models = {}


def _db_path():
    return os.getenv("OPTION_AI_DB_PATH", os.path.join("models", "option_learning.sqlite3"))


def _connect():
    path = _db_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    connection = sqlite3.connect(path, timeout=20)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("""CREATE TABLE IF NOT EXISTS snapshots (
        id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, expiry TEXT NOT NULL,
        strike REAL NOT NULL, option_type TEXT NOT NULL, captured_at TEXT NOT NULL,
        mid REAL NOT NULL, features TEXT NOT NULL, target INTEGER
    )""")
    connection.execute("CREATE INDEX IF NOT EXISTS snapshot_contract_time ON snapshots(symbol, expiry, strike, option_type, captured_at)")
    return connection


def _recent_labeled_rows(symbol):
    """Select labeled option outcomes from the latest 30 market-session dates only."""
    connection = _connect()
    try:
        sessions = connection.execute(
            "SELECT DISTINCT date(captured_at) AS session_date FROM snapshots WHERE symbol=? ORDER BY session_date DESC LIMIT 30",
            (symbol,),
        ).fetchall()
        session_dates = [row[0] for row in sessions]
        if not session_dates:
            return [], 0, 0
        placeholders = ",".join("?" for _ in session_dates)
        rows = connection.execute(
            f"SELECT id,features,target,captured_at FROM snapshots WHERE symbol=? AND target IS NOT NULL AND date(captured_at) IN ({placeholders}) ORDER BY captured_at,id",
            (symbol, *session_dates),
        ).fetchall()
        labeled_sessions = len({row[3][:10] for row in rows})
        return rows, labeled_sessions, max((row[0] for row in rows), default=0)
    finally:
        connection.close()


def _features(row, spot):
    bid, ask = float(row.get("Bid") or 0), float(row.get("Ask") or 0)
    mid = (bid + ask) / 2 if bid > 0 and ask > 0 else float(row.get("LTP") or 0)
    if mid <= 0:
        return None, None
    return mid, {
        "moneyness": (float(row["Strike"]) - spot) / max(spot, 1e-9),
        "spread_pct": ((ask - bid) / mid) if ask >= bid and bid > 0 else 1.0,
        "iv": float(row.get("IV") or 0),
        "delta": float(row.get("Delta") or 0),
        "gamma": float(row.get("Gamma") or 0),
        "theta": float(row.get("Theta") or 0),
        "vega": float(row.get("Vega") or 0),
        "log_oi": float(np.log1p(max(float(row.get("OpenInterest") or 0), 0))),
        "log_volume": float(np.log1p(max(float(row.get("Volume") or 0), 0))),
        "log_mid": float(np.log(max(mid, 1e-9))),
    }


def train_and_score(symbol, expiry, spot, chain):
    """Fit a conservative classifier from matured snapshots and score contracts."""
    rows, session_count, _ = _recent_labeled_rows(symbol)
    data = [(json.loads(features), int(target), captured_at) for _, features, target, captured_at in rows]
    result = {"status": "COLLECTING", "labeled_rows": len(data), "training_sessions": session_count,
              "training_window_sessions": 30, "horizon_minutes": HORIZON_MINUTES}
    if len(data) < MIN_TRAINING_ROWS or len({target for _, target, _ in data}) < 2:
        result["needed_rows"] = max(0, MIN_TRAINING_ROWS - len(data))
        return result

    frame = pd.DataFrame([features for features, _, _ in data])[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
    labels = np.array([target for _, target, _ in data])
    capture_times = [captured_at for _, _, captured_at in data]
    unique_times = sorted(set(capture_times))
    if len(unique_times) < 10:
        return {**result, "status": "COLLECTING", "needed_ticks": 10 - len(unique_times)}
    split = max(int(len(unique_times) * 0.8), 1)
    cutoff_time = unique_times[split]
    train_mask = np.array([captured_at < cutoff_time for captured_at in capture_times])
    test_mask = ~train_mask
    if int(test_mask.sum()) < 10:
        return {**result, "status": "COLLECTING", "needed_rows": 10}
    validation_model = RandomForestClassifier(n_estimators=250, min_samples_leaf=4, class_weight="balanced_subsample", random_state=42)
    validation_model.fit(frame.loc[train_mask], labels[train_mask])
    accuracy = float(validation_model.score(frame.loc[test_mask], labels[test_mask]))
    validation_classes = list(validation_model.classes_)
    validation_predictions = validation_model.predict_proba(frame.loc[test_mask])
    positive_probabilities = validation_predictions[:, validation_classes.index(1)] if 1 in validation_classes else np.zeros(int(test_mask.sum()))
    validation_labels = labels[test_mask]
    brier_score = float(np.mean((positive_probabilities - validation_labels) ** 2))
    prior_positive_rate = float(np.mean(labels[train_mask]))
    baseline_accuracy = float(max(prior_positive_rate, 1 - prior_positive_rate))
    baseline_brier = float(np.mean((prior_positive_rate - validation_labels) ** 2))
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=4, class_weight="balanced_subsample", random_state=42)
    model.fit(frame, labels)

    scores = []
    for _, row in chain.iterrows():
        built = _features(row, spot)
        if built[0] is None:
            scores.append(np.nan)
            continue
        features = pd.DataFrame([built[1]], columns=FEATURES)
        probability = model.predict_proba(features)[0]
        scores.append(float(probability[list(model.classes_).index(1)]) if 1 in model.classes_ else 0.0)
    has_skill = accuracy > baseline_accuracy and brier_score < baseline_brier
    if has_skill:
        with _stream_lock:
            _option_models[symbol] = model
    else:
        with _stream_lock:
            _option_models.pop(symbol, None)
    result.update({
        "status": "READY" if has_skill else "NO_VALIDATED_EDGE",
        "holdout_accuracy": accuracy, "baseline_accuracy": baseline_accuracy,
        "holdout_brier": brier_score, "baseline_brier": baseline_brier,
        "positive_rate": float(np.mean(labels)), "scores": scores if has_skill else [],
    })
    return result


def score_live_chain(symbol, spot, chain):
    """Score the latest chain snapshot with the validated tick-trained model in memory."""
    if chain is None or chain.empty:
        return []
    with _stream_lock:
        model = _option_models.get(symbol)
    if model is None:
        return []
    scores = []
    for _, row in chain.iterrows():
        mid, features = _features(row, spot)
        if mid is None:
            scores.append(np.nan)
            continue
        probability = model.predict_proba(pd.DataFrame([features], columns=FEATURES))[0]
        classes = list(model.classes_)
        scores.append(float(probability[classes.index(1)]) if 1 in classes else 0.0)
    return scores


def _find_value(node, aliases):
    if isinstance(node, dict):
        for key, value in node.items():
            if key.lower() in aliases and value is not None:
                return value
        for value in node.values():
            found = _find_value(value, aliases)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_value(value, aliases)
            if found is not None:
                return found
    return None


def _record_stream_message(message):
    if not isinstance(message, dict):
        return
    feeds = message.get("feeds") or {}
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    connection = _connect()
    matured_symbols = set()
    try:
        for instrument_key, payload in feeds.items():
            meta = _stream_contracts.get(instrument_key)
            mid = float(_find_value(payload, {"ltp", "last_price"}) or 0)
            if mid > 0:
                previous_close = float(_find_value(payload, {"cp", "previous_close"}) or 0)
                tick = {
                    "price": mid,
                    "change": mid - previous_close if previous_close else 0,
                    "change_percent": ((mid / previous_close) - 1) * 100 if previous_close else 0,
                    "bid": float(_find_value(payload, {"bp", "bid_price"}) or 0),
                    "ask": float(_find_value(payload, {"ap", "ask_price"}) or 0),
                    "volume": float(_find_value(payload, {"volume", "vtt"}) or 0),
                    "oi": float(_find_value(payload, {"oi", "open_interest"}) or 0),
                    "timestamp": now,
                }
                with _stream_lock:
                    _live_ticks[instrument_key] = tick
            if not meta or meta.get("option_type") == "SPOT":
                continue
            bid = float(_find_value(payload, {"bp", "bid_price"}) or 0)
            ask = float(_find_value(payload, {"ap", "ask_price"}) or 0)
            iv = float(_find_value(payload, {"iv"}) or meta.get("IV") or 0)
            delta = float(_find_value(payload, {"delta"}) or meta.get("Delta") or 0)
            gamma = float(_find_value(payload, {"gamma"}) or meta.get("Gamma") or 0)
            theta = float(_find_value(payload, {"theta"}) or meta.get("Theta") or 0)
            vega = float(_find_value(payload, {"vega"}) or meta.get("Vega") or 0)
            oi = float(_find_value(payload, {"oi", "open_interest"}) or meta.get("OpenInterest") or 0)
            volume = float(_find_value(payload, {"volume", "vtt"}) or meta.get("Volume") or 0)
            if mid <= 0:
                continue
            row = {**meta, "LTP": mid, "Bid": bid or meta.get("Bid", 0), "Ask": ask or meta.get("Ask", 0),
                   "IV": iv, "Delta": delta, "Gamma": gamma, "Theta": theta, "Vega": vega,
                   "OpenInterest": oi, "Volume": volume}
            built = _features(row, meta["spot"])
            if not built[0]:
                continue
            contract_key = (meta["symbol"], meta["expiry"], meta["strike"], meta["option_type"])
            matured = connection.execute(
                "SELECT id,mid FROM snapshots WHERE symbol=? AND expiry=? AND strike=? AND option_type=? AND target IS NULL AND captured_at<=?",
                (*contract_key, (now - timedelta(minutes=HORIZON_MINUTES)).isoformat(timespec="seconds")),
            ).fetchall()
            for row_id, old_mid in matured:
                connection.execute("UPDATE snapshots SET target=? WHERE id=?", (int(built[0] > float(old_mid) * 1.01), row_id))
                matured_symbols.add(meta["symbol"])
            latest = connection.execute(
                "SELECT captured_at,mid FROM snapshots WHERE symbol=? AND expiry=? AND strike=? AND option_type=? ORDER BY captured_at DESC LIMIT 1",
                contract_key,
            ).fetchone()
            # Tick-driven sampling: persist only material quote changes, with a 5-second per-contract floor.
            if latest and (now - datetime.fromisoformat(latest[0])).total_seconds() < 5:
                continue
            if latest and abs(built[0] / max(float(latest[1]), 1e-9) - 1) < 0.001:
                continue
            connection.execute(
                "INSERT INTO snapshots(symbol,expiry,strike,option_type,captured_at,mid,features) VALUES(?,?,?,?,?,?,?)",
                (*contract_key, now.isoformat(timespec="seconds"), built[0], json.dumps(built[1])),
            )
        connection.commit()
    finally:
        connection.close()
    for symbol in matured_symbols:
        _fit_model_from_ticks(symbol)


def _fit_model_from_ticks(symbol):
    """Retrain only when new tick outcomes mature, rather than on a timer."""
    rows, session_count, latest_id = _recent_labeled_rows(symbol)
    if len(rows) < MIN_TRAINING_ROWS or latest_id < _last_fit_id.get(symbol, 0) + 50:
        return
    _last_fit_id[symbol] = latest_id
    data = [(json.loads(features), int(target), captured_at) for _, features, target, captured_at in rows]
    labels = np.array([target for _, target, _ in data])
    if len(set(labels.tolist())) < 2:
        return
    frame = pd.DataFrame([features for features, _, _ in data])[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
    capture_times = [captured_at for _, _, captured_at in data]
    unique_times = sorted(set(capture_times))
    if len(unique_times) < 10:
        return
    split = max(int(len(unique_times) * 0.8), 1)
    cutoff_time = unique_times[split]
    train_mask = np.array([captured_at < cutoff_time for captured_at in capture_times])
    test_mask = ~train_mask
    if int(test_mask.sum()) < 10 or len(set(labels[train_mask].tolist())) < 2:
        return
    validation = RandomForestClassifier(n_estimators=200, min_samples_leaf=4, class_weight="balanced_subsample", random_state=42)
    validation.fit(frame.loc[train_mask], labels[train_mask])
    accuracy = float(validation.score(frame.loc[test_mask], labels[test_mask]))
    validation_classes = list(validation.classes_)
    validation_predictions = validation.predict_proba(frame.loc[test_mask])
    positive_probabilities = validation_predictions[:, validation_classes.index(1)] if 1 in validation_classes else np.zeros(int(test_mask.sum()))
    validation_labels = labels[test_mask]
    brier_score = float(np.mean((positive_probabilities - validation_labels) ** 2))
    prior_positive_rate = float(np.mean(labels[train_mask]))
    baseline_accuracy = float(max(prior_positive_rate, 1 - prior_positive_rate))
    baseline_brier = float(np.mean((prior_positive_rate - validation_labels) ** 2))
    if accuracy <= baseline_accuracy or brier_score >= baseline_brier:
        return
    model = RandomForestClassifier(n_estimators=250, min_samples_leaf=4, class_weight="balanced_subsample", random_state=42)
    model.fit(frame, labels)
    with _stream_lock:
        _option_models[symbol] = model
    model_dir = os.path.join("models", "option_ai")
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "labeled_rows": len(rows), "training_sessions": session_count,
                 "training_window_sessions": 30, "holdout_accuracy": accuracy, "baseline_accuracy": baseline_accuracy,
                 "holdout_brier": brier_score, "baseline_brier": baseline_brier,
                 "validation_status": "VALIDATED", "trained_at": datetime.now().isoformat(),
                 "horizon_minutes": HORIZON_MINUTES},
                os.path.join(model_dir, f"{symbol}.joblib"))


def start_live_stream(symbol, expiry, spot, chain):
    """Subscribe selected contracts to Upstox market-data ticks for this app process."""
    global _streamer, _stream_keys, _stream_contracts, _last_stream_error
    try:
        import upstox_client
        token = os.getenv("UPSTOX_ANALYTICS_TOKEN") or os.getenv("UPSTOX_ACCESS_TOKEN")
        if not token:
            return {"status": "TOKEN_MISSING"}
        contracts = {}
        for _, row in chain.iterrows():
            instrument_key = str(row.get("InstrumentKey") or "")
            if not instrument_key:
                continue
            contracts[instrument_key] = {
                "symbol": symbol, "expiry": str(expiry or ""), "strike": float(row["Strike"]),
                "option_type": str(row["Option"]), "spot": float(spot), "Bid": float(row.get("Bid") or 0),
                "Ask": float(row.get("Ask") or 0), "IV": float(row.get("IV") or 0),
                "Delta": float(row.get("Delta") or 0), "Gamma": float(row.get("Gamma") or 0),
                "Theta": float(row.get("Theta") or 0), "Vega": float(row.get("Vega") or 0),
                "OpenInterest": float(row.get("OpenInterest") or 0), "Volume": float(row.get("Volume") or 0),
            }
        if not contracts:
            return {"status": "NO_INSTRUMENT_KEYS"}
        try:
            from analytics.upstox_integration import upstox_client
            for index_symbol in {symbol, "NIFTY", "BANKNIFTY", "SENSEX"}:
                spot_key = upstox_client.get_instrument_key(index_symbol)
                if spot_key:
                    contracts[spot_key] = {"symbol": index_symbol, "option_type": "SPOT", "spot": float(spot)}
        except Exception:
            pass
        with _stream_lock:
            if _streamer is not None and set(contracts).issubset(_stream_keys):
                _stream_contracts.update(contracts)
                return {"status": "CONNECTED", "contracts": len(contracts)}
            config = upstox_client.Configuration()
            config.access_token = token
            streamer = upstox_client.MarketDataStreamerV3(upstox_client.ApiClient(config), list(contracts), "full")
            streamer.on("message", _record_stream_message)
            streamer.on("error", lambda error: _set_stream_error(str(error)))
            streamer.auto_reconnect(True, 5, 100)
            streamer.connect()
            if _streamer is not None:
                try:
                    _streamer.disconnect()
                except Exception:
                    pass
            _streamer = streamer
            _stream_keys = set(contracts)
            _stream_contracts = contracts
            _last_stream_error = None
        return {"status": "CONNECTED", "contracts": len(contracts)}
    except Exception as exc:
        _set_stream_error(str(exc))
        return {"status": "ERROR", "error": str(exc)}


def _set_stream_error(message):
    global _last_stream_error
    _last_stream_error = message


def live_stream_status():
    return {"status": "CONNECTED" if _streamer is not None and not _last_stream_error else "DISCONNECTED",
            "contracts": len(_stream_keys), "error": _last_stream_error}


def get_live_ticks(instrument_keys=None):
    """Return a safe snapshot of the latest WebSocket ticks, keyed by instrument key."""
    with _stream_lock:
        if instrument_keys is None:
            return dict(_live_ticks)
        return {key: _live_ticks[key] for key in instrument_keys if key in _live_ticks}
