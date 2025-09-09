from __future__ import annotations
import pandas as pd
from typing import Dict

class MeanReversionStrategy:
    """
    Z-score mean reversion: go long the most oversold (z < -1),
    flat otherwise. Equal-weight active names.
    """
    def __init__(self, prices: pd.DataFrame, params: Dict):
        self.prices = prices
        self.lookback = int(params.get("lookback", 20))
        self.z_entry = float(params.get("z_entry", -1.0))

    def generate_signals(self, max_gross_leverage: float=1.0) -> pd.DataFrame:
        r = self.prices.pct_change()
        mu = r.rolling(self.lookback).mean()
        sd = r.rolling(self.lookback).std()
        z = (r - mu) / sd
        raw = (z < self.z_entry).astype(int)
        longs = raw.div(raw.sum(axis=1).replace(0, pd.NA), axis=0).fillna(0.0)
        weights = longs * max_gross_leverage
        return weights
