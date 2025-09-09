from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict

class RiskManager:
    def __init__(self, equity_curve: pd.Series, returns: pd.Series):
        self.eq = equity_curve
        self.rets = returns

    def sharpe_ratio(self, rf: float=0.0) -> float:
        ann = 252
        ex = self.rets - rf/ann
        mu = ex.mean() * ann
        vol = ex.std(ddof=0) * np.sqrt(ann)
        return float(mu/vol) if vol>0 else 0.0

    def max_drawdown(self) -> float:
        return float((self.eq/self.eq.cummax()-1.0).min())

    def var_es(self, alpha: float=0.95) -> Dict[str, float]:
        q = np.quantile(self.rets.dropna(), 1-alpha)
        es = self.rets[self.rets<=q].mean()
        return {"VaR": float(q), "ES": float(es)}
