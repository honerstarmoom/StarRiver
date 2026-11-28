"""回测模块（SPEC 3.4）。"""
from .engine import BTConfig, BTResult, BacktestCancelled, run_backtest

__all__ = ["run_backtest", "BTConfig", "BTResult", "BacktestCancelled"]
