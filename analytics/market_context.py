"""Live global-news context and outcome-labeled sentiment learning for index direction."""

import html
import os
import re
import sqlite3
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NEWS_URL = "https://news.google.com/rss/search"
DB_PATH = os.getenv("MARKET_NEWS_DB_PATH", os.path.join("models", "market_news_learning.sqlite3"))
MODEL_DIR = os.path.join("models")
NEWS_SYMBOLS = ("NIFTY", "BANKNIFTY", "SENSEX")
FEATURES = ["price_return_5m", "sentiment_score", "positive_share", "negative_share", "event_risk", "headline_count"]
MIN_LABELS = 300
MIN_SESSIONS = 30
MIN_ACCURACY_EDGE = 0.01
MIN_BRIER_GAIN = 0.005

_POSITIVE = (
    "beats estimates", "profit rises", "earnings growth", "raises guidance", "upgrade", "rate cut",
    "inflation cools", "inflation eases", "ceasefire", "deal reached", "strong demand", "record high",
    "buyback", "dividend", "stimulus", "recovery", "rally", "surge", "gains", "growth accelerates",
)
_NEGATIVE = (
    "misses estimates", "profit falls", "cuts guidance", "downgrade", "rate hike", "inflation rises",
    "inflation hot", "war", "invasion", "attack", "sanctions", "escalation", "recession", "default",
    "bank failure", "crisis", "selloff", "slump", "plunge", "losses", "weak demand", "tariff hike",
)
_EVENT_RISK = (
    "emergency", "war", "invasion", "attack", "sanctions", "escalation", "default", "bank failure",
    "rate decision", "inflation data", "central bank", "tariff", "geopolitical", "crisis",
)
_MARKET_RELEVANCE = (
    "market", "stock", "share", "equity", "nifty", "sensex", "rbi", "reserve bank", "inflation",
    "fed", "federal reserve", "interest rate", "rate hike", "rate cut", "yield", "crude", "oil",
    "vix", "bond", "tariff", "trade", "china", "rupee", "dollar", "economy", "economic",
    "gdp", "central bank", "forex", "investment", "investor", "s&p", "nasdaq", "treasury",
    "wall street", "commodity", "jobs report", "unemployment", "payroll", "employment",
)
_MARKET_EXCLUDE = ("oil theft", "crude oil theft", "arrests over crude", "navy arrests")
_QUERIES = (
    '("Indian stock market" OR Nifty OR Sensex OR RBI OR rupee OR India inflation) when:1d',
    '("global markets" OR Federal Reserve OR "US yields" OR crude oil OR China economy OR tariffs OR VIX) when:1d',
)

_context_lock = threading.Lock()
_context_cache = {"fetched_at": 0.0, "data": None}
_collector_lock = threading.Lock()
_collector_thread = None
_last_train_count = {}


def _sentiment(title):
    text = title.lower()
    positive = sum(1 for phrase in _POSITIVE if phrase in text)
    negative = sum(1 for phrase in _NEGATIVE if phrase in text)
    total = positive + negative
    score = (positive - negative) / max(total, 1)
    return {"score": float(score), "tone": "POSITIVE" if score > 0 else "NEGATIVE" if score < 0 else "NEUTRAL",
            "event_risk": int(any(term in text for term in _EVENT_RISK)),
            "lexicon_hits": total}


def fetch_global_news_context(force=False):
    """Fetch and score current India/global-market headlines from Google News RSS."""
    now = time.time()
    with _context_lock:
        cached = _context_cache["data"]
        if cached and not force and now - _context_cache["fetched_at"] < 300:
            return cached

    headlines = []
    errors = []
    for query in _QUERIES:
        try:
            response = requests.get(NEWS_URL, params={"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
                                    headers={"User-Agent": "StockAIOptions/1.0 (RSS reader)"}, timeout=8)
            response.raise_for_status()
            root = ET.fromstring(response.content)
            for item in root.findall("./channel/item"):
                title = html.unescape((item.findtext("title") or "").strip())
                if not title:
                    continue
                lowered_title = title.lower()
                if (any(term in lowered_title for term in _MARKET_EXCLUDE)
                        or not any(term in lowered_title for term in _MARKET_RELEVANCE)):
                    continue
                published = None
                try:
                    published = parsedate_to_datetime(item.findtext("pubDate") or "")
                    if published.tzinfo is None:
                        published = published.replace(tzinfo=ZoneInfo("UTC"))
                    published = published.astimezone(ZoneInfo("Asia/Kolkata"))
                except Exception:
                    continue
                age_hours = (datetime.now(ZoneInfo("Asia/Kolkata")) - published).total_seconds() / 3600
                if age_hours < -1 or age_hours > 30:
                    continue
                source_node = item.find("source")
                source = (source_node.text or "Google News") if source_node is not None else "Google News"
                scored = _sentiment(title)
                headlines.append({"title": title, "link": item.findtext("link") or "", "source": source,
                                  "published": published.isoformat(), "age_hours": round(max(0, age_hours), 1), **scored})
        except Exception as exc:
            errors.append(str(exc)[:160])

    deduped = {}
    for item in headlines:
        key = re.sub(r"\W+", " ", item["title"].lower()).strip()
        deduped.setdefault(key, item)
    headlines = sorted(deduped.values(), key=lambda item: item["published"], reverse=True)[:30]
    scored_items = [item for item in headlines if item["lexicon_hits"]]
    sentiment_score = float(np.mean([item["score"] for item in headlines])) if headlines else 0.0
    positive = sum(item["tone"] == "POSITIVE" for item in headlines)
    negative = sum(item["tone"] == "NEGATIVE" for item in headlines)
    event_risk = float(np.mean([item["event_risk"] for item in headlines])) if headlines else 0.0
    context = {
        "status": "LIVE" if headlines else "UNAVAILABLE",
        "source": "Google News RSS",
        "as_of": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
        "headline_count": len(headlines),
        "scored_headline_count": len(scored_items),
        "sentiment_score": sentiment_score,
        "sentiment_label": "POSITIVE" if sentiment_score > 0.15 else "NEGATIVE" if sentiment_score < -0.15 else "MIXED / NEUTRAL",
        "positive_share": positive / max(len(headlines), 1),
        "negative_share": negative / max(len(headlines), 1),
        "event_risk": event_risk,
        "headlines": headlines[:12],
        "errors": errors,
        "classifier": "transparent headline keyword score; not an LLM probability",
    }
    with _context_lock:
        _context_cache["fetched_at"] = now
        _context_cache["data"] = context
    return context


def _connection():
    Path(os.path.dirname(DB_PATH) or ".").mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.execute("""CREATE TABLE IF NOT EXISTS news_observations (
        symbol TEXT NOT NULL, bucket INTEGER NOT NULL, observed_at TEXT NOT NULL, spot REAL NOT NULL,
        sentiment_score REAL NOT NULL, positive_share REAL NOT NULL, negative_share REAL NOT NULL,
        event_risk REAL NOT NULL, headline_count INTEGER NOT NULL, price_return_5m REAL NOT NULL DEFAULT 0,
        label INTEGER, label_at TEXT, PRIMARY KEY(symbol, bucket))""")
    conn.commit()
    return conn


def record_news_observation(symbol, spot, context):
    """Store five-minute sentiment/price snapshots and label matured 15-minute outcomes."""
    if not context or context.get("status") != "LIVE" or float(spot or 0) <= 0:
        return {"status": "COLLECTING", "labeled_rows": 0, "training_sessions": 0, "price_return_5m": 0.0}
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    bucket = int(now.timestamp() // 300 * 300)
    conn = _connection()
    try:
        previous = conn.execute("SELECT spot FROM news_observations WHERE symbol=? AND bucket BETWEEN ? AND ? ORDER BY bucket DESC LIMIT 1",
                                (symbol, bucket - 600, bucket - 300)).fetchone()
        ret5 = float(spot) / float(previous[0]) - 1 if previous and previous[0] else 0.0
        conn.execute("""INSERT OR IGNORE INTO news_observations
            (symbol,bucket,observed_at,spot,sentiment_score,positive_share,negative_share,event_risk,headline_count,price_return_5m)
            VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (symbol, bucket, now.isoformat(), float(spot), context.get("sentiment_score", 0),
             context.get("positive_share", 0), context.get("negative_share", 0), context.get("event_risk", 0),
             context.get("headline_count", 0), ret5))
        pending = conn.execute("SELECT bucket,spot FROM news_observations WHERE symbol=? AND label IS NULL AND bucket<=?",
                               (symbol, bucket - 900)).fetchall()
        for source_bucket, source_spot in pending:
            target = conn.execute("SELECT bucket,spot FROM news_observations WHERE symbol=? AND bucket BETWEEN ? AND ? ORDER BY bucket LIMIT 1",
                                  (symbol, source_bucket + 900, source_bucket + 1200)).fetchone()
            if target and source_spot:
                conn.execute("UPDATE news_observations SET label=?,label_at=? WHERE symbol=? AND bucket=?",
                             (int(float(target[1]) > float(source_spot)), datetime.fromtimestamp(target[0], ZoneInfo("Asia/Kolkata")).isoformat(), symbol, source_bucket))
        conn.commit()
        return _learning_status(conn, symbol, ret5)
    finally:
        conn.close()


def _learning_status(conn, symbol, ret5=0.0):
    rows = conn.execute("SELECT observed_at,label FROM news_observations WHERE symbol=? AND label IS NOT NULL ORDER BY bucket", (symbol,)).fetchall()
    sessions = set()
    for observed_at, _ in rows:
        try:
            timestamp = pd.Timestamp(observed_at).tz_convert("Asia/Kolkata")
            sessions.add(timestamp.date())
        except Exception:
            pass
    artifact_path = os.path.join(MODEL_DIR, f"news_context_{symbol}.joblib")
    ready = False
    if os.path.exists(artifact_path):
        try:
            artifact = joblib.load(artifact_path)
            trained_at = pd.Timestamp(artifact["trained_at"])
            ready = artifact.get("status") == "VALIDATED" and (pd.Timestamp.now(tz="Asia/Kolkata") - trained_at).total_seconds() <= 3 * 86400
        except Exception:
            ready = False
    return {"status": "READY" if ready else "COLLECTING", "labeled_rows": len(rows),
            "training_sessions": len(sessions), "training_window_sessions": 30,
            "required_rows": MIN_LABELS, "required_sessions": MIN_SESSIONS,
            "price_return_5m": ret5}


def train_news_context_model(symbol):
    """Train only if news features add walk-forward value beyond a price-only baseline."""
    conn = _connection()
    try:
        rows = conn.execute("""SELECT observed_at,price_return_5m,sentiment_score,positive_share,negative_share,event_risk,headline_count,label
                              FROM news_observations WHERE symbol=? AND label IS NOT NULL ORDER BY bucket""", (symbol,)).fetchall()
    finally:
        conn.close()
    if len(rows) < MIN_LABELS:
        return {"status": "COLLECTING", "labeled_rows": len(rows), "training_sessions": 0}
    data = pd.DataFrame(rows, columns=["observed_at", *FEATURES, "target"])
    local_dates = pd.to_datetime(data["observed_at"], utc=True).dt.tz_convert("Asia/Kolkata").dt.date
    last_dates = list(dict.fromkeys(local_dates))[-MIN_SESSIONS:]
    data = data.loc[local_dates.isin(last_dates)].replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["target"]).reset_index(drop=True)
    if len(last_dates) < MIN_SESSIONS or len(data) < MIN_LABELS or data["target"].nunique() < 2:
        return {"status": "COLLECTING", "labeled_rows": len(data), "training_sessions": len(last_dates)}

    edges = []
    baseline_edges = []
    briers = []
    baseline_briers = []
    for start, end in ((0.60, 0.75), (0.75, 0.90), (0.90, 1.0)):
        train_end, test_end = int(len(data) * start), int(len(data) * end)
        if test_end <= train_end:
            continue
        train, test = data.iloc[:train_end], data.iloc[train_end:test_end]
        if len(train) < 100 or len(test) < 25 or train["target"].nunique() < 2:
            continue
        price_model = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", C=0.1, max_iter=500, random_state=42))
        news_model = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", C=0.1, max_iter=500, random_state=42))
        try:
            price_model.fit(train[["price_return_5m"]], train["target"])
            news_model.fit(train[FEATURES], train["target"])
            y = test["target"].to_numpy()
            p_base = price_model.predict_proba(test[["price_return_5m"]])[:, 1]
            p_news = news_model.predict_proba(test[FEATURES])[:, 1]
            baseline_edges.append(float(np.mean((p_news >= 0.5) == y) - np.mean((p_base >= 0.5) == y)))
            edges.append(float(np.mean((p_news >= 0.5) == y)))
            briers.append(float(np.mean((p_news - y) ** 2)))
            baseline_briers.append(float(np.mean((p_base - y) ** 2)))
        except Exception:
            continue
    if not edges:
        return {"status": "INSUFFICIENT_VALIDATION_DATA", "labeled_rows": len(data), "training_sessions": len(last_dates)}
    accuracy = float(np.mean(edges))
    baseline_accuracy = float(np.mean([edge - delta for edge, delta in zip(edges, baseline_edges)]))
    brier = float(np.mean(briers))
    baseline_brier = float(np.mean(baseline_briers))
    edge = accuracy - baseline_accuracy
    gain = baseline_brier - brier
    if not np.isfinite(accuracy + baseline_accuracy + brier + baseline_brier + edge + gain):
        return {"status": "MODEL_ERROR", "labeled_rows": len(data), "training_sessions": len(last_dates)}
    result = {"status": "NO_VALIDATED_EDGE", "labeled_rows": len(data), "training_sessions": len(last_dates),
              "accuracy": round(accuracy * 100, 2), "baseline_accuracy": round(baseline_accuracy * 100, 2),
              "accuracy_edge": round(edge * 100, 2), "brier": round(brier, 4),
              "baseline_brier": round(baseline_brier, 4), "brier_gain": round(gain, 4)}
    if edge < MIN_ACCURACY_EDGE or gain < MIN_BRIER_GAIN:
        try:
            os.remove(os.path.join(MODEL_DIR, f"news_context_{symbol}.joblib"))
        except FileNotFoundError:
            pass
        return result

    final = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", C=0.1, max_iter=500, random_state=42))
    final.fit(data[FEATURES], data["target"])
    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
    artifact = {"model": final, "features": FEATURES, "status": "VALIDATED", "symbol": symbol,
                "trained_at": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
                "training_sessions": len(last_dates), "labeled_rows": len(data), "accuracy": accuracy,
                "baseline_accuracy": baseline_accuracy, "accuracy_edge": edge, "brier": brier,
                "baseline_brier": baseline_brier, "brier_gain": gain,
                "training_end": data["observed_at"].iloc[-1]}
    joblib.dump(artifact, os.path.join(MODEL_DIR, f"news_context_{symbol}.joblib"))
    result["status"] = "READY"
    return result


def learn_and_score_news(symbol, spot, context):
    learning = record_news_observation(symbol, spot, context)
    count = learning.get("labeled_rows", 0)
    if count >= MIN_LABELS and _last_train_count.get(symbol) != count:
        result = train_news_context_model(symbol)
        _last_train_count[symbol] = count
        learning.update(result)
    artifact_path = os.path.join(MODEL_DIR, f"news_context_{symbol}.joblib")
    if os.path.exists(artifact_path):
        try:
            artifact = joblib.load(artifact_path)
            trained_at = pd.Timestamp(artifact["trained_at"])
            now = pd.Timestamp.now(tz="Asia/Kolkata")
            if (now - trained_at).total_seconds() <= 3 * 86400:
                x = pd.DataFrame([{
                    "price_return_5m": learning.get("price_return_5m", 0.0),
                    "sentiment_score": context.get("sentiment_score", 0.0),
                    "positive_share": context.get("positive_share", 0.0),
                    "negative_share": context.get("negative_share", 0.0),
                    "event_risk": context.get("event_risk", 0.0),
                    "headline_count": context.get("headline_count", 0),
                }])[artifact["features"]]
                learning["probability_up"] = float(artifact["model"].predict_proba(x)[0][1])
                learning["status"] = "READY"
                learning["holdout_accuracy"] = artifact["accuracy"]
        except Exception:
            learning["status"] = "COLLECTING"
    context["learning"] = learning
    return context


def _collector_loop():
    try:
        from .upstox_integration import UpstoxClient
        client = UpstoxClient()
    except Exception:
        return
    while True:
        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        market_open = now.weekday() < 5 and 9 * 60 + 15 <= now.hour * 60 + now.minute < 15 * 60 + 30
        backend_url = os.getenv("STOCK_AI_BACKEND_URL", "").rstrip("/")
        if market_open and (client.is_configured() or backend_url):
            context = fetch_global_news_context(force=True)
            if context.get("status") == "LIVE":
                for symbol in NEWS_SYMBOLS:
                    try:
                        quote = client.get_live_quote(symbol) if client.is_configured() else None
                        if not quote and backend_url:
                            response = requests.get(f"{backend_url}/api/quote/{symbol}", timeout=8)
                            quote = response.json() if response.status_code == 200 else None
                        spot = float((quote or {}).get("price") or 0)
                        if spot > 0:
                            learn_and_score_news(symbol, spot, dict(context))
                    except Exception:
                        continue
        time.sleep(300)


def start_market_news_collector():
    """Start one process-local background collector while the app server stays running."""
    global _collector_thread
    with _collector_lock:
        if _collector_thread and _collector_thread.is_alive():
            return
        _collector_thread = threading.Thread(target=_collector_loop, name="market-news-learner", daemon=True)
        _collector_thread.start()


def get_market_news_context(symbol=None):
    context = fetch_global_news_context()
    if symbol:
        context = dict(context)
        conn = _connection()
        try:
            learning = _learning_status(conn, symbol)
        finally:
            conn.close()
        learning.update({"required_rows": MIN_LABELS, "required_sessions": MIN_SESSIONS})
        context["learning"] = learning
        artifact_path = os.path.join(MODEL_DIR, f"news_context_{symbol}.joblib")
        if os.path.exists(artifact_path):
            try:
                artifact = joblib.load(artifact_path)
                trained_at = pd.Timestamp(artifact["trained_at"])
                age_seconds = (pd.Timestamp.now(tz="Asia/Kolkata") - trained_at).total_seconds()
                if artifact.get("status") == "VALIDATED" and age_seconds <= 3 * 86400:
                    context["learning"].update({"status": "READY", "labeled_rows": artifact.get("labeled_rows", 0),
                                                "training_sessions": artifact.get("training_sessions", 0),
                                                "holdout_accuracy": artifact.get("accuracy", 0)})
            except Exception:
                pass
    return context
