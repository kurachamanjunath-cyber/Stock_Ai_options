"""Lightweight online correction trainer for completed forecast outcomes.

This module collects completed forecast rows and fits a simple linear
correction y = m*x + b mapping forecast_price -> actual_price per asset.
The resulting multiplier (m) and intercept (b) are saved to a JSON file
and can be used as an external bias multiplier in the main forecast loop.
"""
from typing import Dict
import csv
import json
import os
from collections import defaultdict

import numpy as np


def train_corrections_from_csv(csv_path: str, out_json: str) -> Dict[str, Dict]:
    """Train per-asset linear corrections from a CSV of completed outcomes.

    CSV expected columns: asset, timestamp, Interval, Forecast Price, Actual Price, Model Base, Target Met, Confidence, Model
    """
    if not os.path.exists(csv_path):
        return {}

    data = defaultdict(lambda: {"x": [], "y": []})
    try:
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                asset = row.get("asset") or row.get("Asset")
                try:
                    fx = float(row.get("Forecast Price") or row.get("forecast_price") or 0.0)
                    ay = float(row.get("Actual Price") or row.get("actual_price") or 0.0)
                except Exception:
                    continue
                if fx > 0:
                    data[asset]["x"].append(fx)
                    data[asset]["y"].append(ay)
    except Exception:
        return {}

    corrections = {}
    for asset, series in data.items():
        x = np.array(series["x"])
        y = np.array(series["y"])
        if len(x) < 6:
            continue
        # Fit linear regression y = m*x + b
        A = np.vstack([x, np.ones_like(x)]).T
        try:
            m, b = np.linalg.lstsq(A, y, rcond=None)[0]
            corrections[asset] = {"m": float(m), "b": float(b), "samples": int(len(x))}
        except Exception:
            continue

    try:
        with open(out_json, "w") as f:
            json.dump(corrections, f)
    except Exception:
        pass

    return corrections


def load_corrections(json_path: str) -> Dict[str, Dict]:
    try:
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                return json.load(f) or {}
    except Exception:
        pass
    return {}


def apply_correction(forecast_price: float, corrections: Dict, asset: str) -> float:
    if forecast_price is None or forecast_price <= 0:
        return forecast_price
    c = corrections.get(asset)
    if not c:
        return forecast_price
    m = float(c.get("m", 1.0))
    b = float(c.get("b", 0.0))
    return float(m * forecast_price + b)
