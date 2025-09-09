from __future__ import annotations
import pandas as pd
from typing import Dict

class MomentumStrategy:
    """
    Long/flat cross-sectional momentum:
    - Compute moving average crossover (fast > slow) per symbol.
    - Normalize weights to max gross leverage.
    """
    def __init__(self, prices: pd.DataFrame, params: Dict):
        self.prices = prices
        self.fast = int(params.get("fast", 50))
        self.slow = int(params.get("slow", 200))

    def generate_signals(self, max_gross_leverage: float=1.0) -> pd.DataFrame:
        px = self.prices
        f = px.rolling(self.fast).mean()
        s = px.rolling(self.slow).mean()
        raw = (f > s).astype(int)  # 1 if uptrend else 0
        # Cross-sectional equal weight on active longs
        longs = raw.div(raw.sum(axis=1).replace(0, pd.NA), axis=0).fillna(0.0)
        weights = longs * max_gross_leverage
        return weights
