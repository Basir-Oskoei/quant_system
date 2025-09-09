from __future__ import annotations
import pandas as pd
from utils.helpers import load_config, get_logger, ensure_dir
from data.data_handler import DataHandler
from strategies.momentum import MomentumStrategy
from strategies.mean_reversion import MeanReversionStrategy
from backtest.backtester import Backtester, BacktestConfig
from risk.risk_manager import RiskManager

def build_strategy(name: str, prices: pd.DataFrame, params: dict):
    if name.lower() == "momentum":
        return MomentumStrategy(prices, params)
    if name.lower() == "mean_reversion":
        return MeanReversionStrategy(prices, params)
    raise ValueError(f"Unknown strategy: {name}")

def main():
    cfg = load_config("config.yaml")
    log = get_logger("MAIN", cfg["project"]["log_level"])
    ensure_dir(cfg["project"]["data_dir"])

    # 1) Data (first run: force_refresh=True to rebuild clean caches)
    symbols = cfg["universe"]["symbols"]
    dh = DataHandler(
        symbols,
        cfg["universe"]["start"],
        cfg["universe"]["end"],
        cfg["project"]["data_dir"],
        force_refresh=True
    )
    prices = dh.get_data()

    # 2) Strategy -> target weights in [0..1], equal-weighted longs
    strat = build_strategy(cfg["strategy"]["name"], prices, cfg["strategy"]["params"])
    weights = strat.generate_signals(max_gross_leverage=cfg["backtest"]["max_gross_leverage"])

    # 3) Backtest
    bt_cfg = BacktestConfig(
        initial_capital=cfg["backtest"]["initial_capital"],
        fee_bps=cfg["backtest"]["fee_bps"],
        slippage_bps=cfg["backtest"]["slippage_bps"],
        rebalance=cfg["backtest"]["rebalance"],
        max_gross_leverage=cfg["backtest"]["max_gross_leverage"],
    )
    bt = Backtester(prices, weights, bt_cfg)
    equity, stats, returns = bt.run()

    # 4) Risk
    rm = RiskManager(equity, returns)
    stats["Sharpe_RM"] = rm.sharpe_ratio()
    stats["MaxDD_RM"]  = rm.max_drawdown()
    stats.update(rm.var_es())

    # 5) Persist artifacts for dashboard/inspection
    weights.tail(1).T.rename(columns={weights.index[-1]:"target_weight"}).to_csv("latest_signals.csv")
    pd.Series(stats).to_csv("latest_metrics.csv")
    equity.to_frame("equity").to_csv("equity_curve.csv")

    # 6) Report
    log.info(f"Final Equity: ${equity.iloc[-1]:,.2f}")
    for k, v in stats.items():
        try:
            log.info(f"{k}: {float(v):.4f}")
        except Exception:
            log.info(f"{k}: {v}")

    # 7) (Optional) Execution — enable after paper-testing
    # from execution.broker_api import BrokerAPI
    # broker = BrokerAPI(paper=True)
    # broker.execute(weights.iloc[-1])

if __name__ == "__main__":
    main()
