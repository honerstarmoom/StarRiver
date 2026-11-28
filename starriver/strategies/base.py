"""策略基类、信号数据类与注册装饰器（接口契约见 SPEC 3.3）。"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import pandas as pd

# 全局策略注册表：name -> 策略类
_REGISTRY: dict[str, type["StrategyBase"]] = {}


@dataclass
class Signal:
    """单策略评分结果。

    score: 0~100，越大越值得买；<30 视为无信号。
    reason: 中文一句话理由，须含关键数值。
    side: 预留字段，默认 "buy"。
    holding_days: 建议持仓天数（缠论级别折算），0 表示不适用。
    profit_target_pct: 预估盈利目标（%），0 表示不适用。
    """

    score: float
    reason: str
    side: str = "buy"
    holding_days: int = 0
    profit_target_pct: float = 0.0

    def __post_init__(self) -> None:
        self.score = float(min(100.0, max(0.0, self.score)))


class StrategyBase:
    """策略基类。所有策略必须实现 score(df, ctx) -> Signal。"""

    name: str = "base"               # 唯一标识（注册表 key）
    desc: str = ""                   # GUI 展示的一句话说明
    category: str = "经典"           # 经典/缠论/资金/自定义
    weight: float = 1.0              # 组合评分权重
    asset_types: tuple = ("stock", "etf")  # 适用资产类型

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:  # pragma: no cover
        """对单标的打分。df 为 SPEC 2.1 日线（末行=最新交易日），只读。"""
        raise NotImplementedError


def register(cls: type[StrategyBase]) -> type[StrategyBase]:
    """策略注册装饰器：@register 标注的策略类会被 load_strategies 自动发现。

    name 重复时后者覆盖前者并发出警告（方便用户在 custom/ 中覆盖内置策略）。
    """
    if not issubclass(cls, StrategyBase):
        raise TypeError(f"@register 只能用于 StrategyBase 子类，收到: {cls!r}")
    if cls.name in _REGISTRY:
        warnings.warn(f"策略名 '{cls.name}' 重复注册，后者覆盖前者", stacklevel=2)
    _REGISTRY[cls.name] = cls
    return cls


def _registered() -> dict[str, type[StrategyBase]]:
    """返回当前注册表的副本（供 registry 使用）。"""
    return dict(_REGISTRY)
