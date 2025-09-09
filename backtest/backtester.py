from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Tuple

@dataclass
class BacktestConfig:
    initial_capital: float
    fee_bps: float
    slippage_bps: float
    rebalance: str
    max_gross_leverage: float

class Backtester:
    """
    Vectorized daily backtester with realistic costs:
    - Lag signals by 1 day (trade next open/close assumption).
    - Fees + slippage charged on turnover (|Δweights|).
    - Cash tracked; portfolio fully invested to target weights.
    """
    def __init__(self, prices: pd.DataFrame, weights: pd.DataFrame, cfg: BacktestConfig):
        self.prices = prices
        self.weights = weights.reindex(prices.index).fillna(0.0)
        self.cfg = cfg

    def _resample_weights(self, w: pd.DataFrame) -> pd.DataFrame:
        if self.cfg.rebalance == "daily":
            return w
        rule = {"weekly": "W-FRI", "monthly": "M"}.get(self.cfg.rebalance)
        if not rule:
            return w
        return w.resample(rule).last().reindex(w.index).ffill()

    def run(self) -> Tuple[pd.Series, Dict[str, float], pd.Series]:
        px = self.prices
        ret = px.pct_change().fillna(0.0)

        w = self._resample_weights(self.weights)
        w_target = w.shift(1).fillna(0.0)  # trade at next period

        # constrain leverage
        gross = w_target.abs().sum(axis=1).clip(lower=1e-12)
        w_target = w_target.div(gross, axis=0) * self.cfg.max_gross_leverage

        # turnover & costs (bps -> decimal)
        dw = w_target.diff().abs().fillna(w_target.abs())
        turnover = dw.sum(axis=1)
        cost_rate = (self.cfg.fee_bps + self.cfg.slippage_bps) / 1e4
        cost = turnover * cost_rate

        strat_ret = (w_target * ret).sum(axis=1) - cost
        equity = (1.0 + strat_ret).cumprod() * (self.cfg.initial_capital)

        # stats
        ann_factor = 252
        mean = strat_ret.mean() * ann_factor
        vol = strat_ret.std(ddof=0) * np.sqrt(ann_factor)
        sharpe = mean / vol if vol > 0 else 0.0
        dd = (equity / equity.cummax() - 1.0)
        max_dd = dd.min()
        calmar = (-mean / max_dd) if max_dd < 0 else np.nan

        stats = {
            "CAGR": (equity.iloc[-1]/equity.iloc[0])**(ann_factor/len(equity)) - 1,
            "Sharpe": sharpe,
            "Volatility": vol,
            "MaxDrawdown": max_dd,
            "Calmar": calmar,
            "Turnover_annual": turnover.mean()*ann_factor
        }
        return equity, stats, strat_ret
