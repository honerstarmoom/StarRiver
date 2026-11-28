"""StarRiver 策略模块：策略基类、信号与自动发现注册表。"""
from .base import Signal, StrategyBase, register
from .registry import load_strategies

__all__ = ["Signal", "StrategyBase", "register", "load_strategies"]
