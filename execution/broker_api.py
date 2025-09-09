from __future__ import annotations
import pandas as pd
from typing import Dict
from utils.helpers import get_logger

class BrokerAPI:
    """
    Paper broker that logs target weights as orders.
    Replace with real broker (e.g., Interactive Brokers) when ready.
    """
    def __init__(self, paper: bool=True):
        self.paper = paper
        self.log = get_logger(self.__class__.__name__)
        self.current_weights: Dict[str, float] = {}

    def execute(self, latest_weights: pd.Series) -> None:
        latest_weights = latest_weights.dropna()
        orders = (latest_weights - pd.Series(self.current_weights)).fillna(latest_weights)
        for sym, tgt in latest_weights.items():
            chg = orders.get(sym, tgt)
            if abs(chg) > 1e-6:
                side = "BUY" if chg>0 else "SELL"
                self.log.info(f"{side} to reach target weight {tgt:.3f} on {sym}")
        self.current_weights = latest_weights.to_dict()

    # Placeholder for live trading:
    # def connect_ibkr(...): ...
    # def place_order(...): ...
