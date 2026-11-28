"""策略自动发现与加载（接口契约见 SPEC 3.3）。

load_strategies 自动 import 本包下所有 builtin_*.py 与 custom/*.py，
模块内用 @register 装饰的策略类即完成注册。
单个文件 import 失败仅警告，不中断其余策略加载。
"""
from __future__ import annotations

import importlib
import pkgutil
import warnings
from pathlib import Path

from .base import StrategyBase, _registered

_PKG_DIR = Path(__file__).resolve().parent
_CUSTOM_DIR = _PKG_DIR / "custom"


def _import_strategy_modules() -> None:
    """扫描并 import 内置与自定义策略模块（幂等，已加载的模块会跳过）。"""
    # 1) 内置：本目录下 builtin_*.py
    for info in pkgutil.iter_modules([str(_PKG_DIR)]):
        if info.name.startswith("builtin_"):
            _safe_import(f"{__package__}.{info.name}")
    # 2) 自定义：custom/*.py（排除 __init__ 与下划线开头）
    if _CUSTOM_DIR.is_dir():
        for info in pkgutil.iter_modules([str(_CUSTOM_DIR)]):
            if not info.name.startswith("_"):
                _safe_import(f"{__package__}.custom.{info.name}")


def _safe_import(modname: str) -> None:
    try:
        importlib.import_module(modname)
    except Exception as exc:  # 单文件失败仅警告
        warnings.warn(f"策略模块 '{modname}' 加载失败，已跳过: {exc}", stacklevel=2)


def load_strategies(
    enabled: list[str] | None = None,
    weights: dict | None = None,
) -> list[StrategyBase]:
    """加载全部已注册策略并实例化。

    enabled: None 或含 "all" 表示全部启用；否则按策略 name 白名单过滤。
    weights: 可选 {策略名: 权重}，覆盖实例的 weight 属性。
    返回按 name 排序的策略实例列表。
    """
    _import_strategy_modules()
    registry = _registered()
    use_all = enabled is None or "all" in enabled
    out: list[StrategyBase] = []
    for name in sorted(registry):
        if not use_all and name not in enabled:
            continue
        try:
            inst = registry[name]()
        except Exception as exc:
            warnings.warn(f"策略 '{name}' 实例化失败，已跳过: {exc}", stacklevel=2)
            continue
        if weights and name in weights:
            try:
                inst.weight = float(weights[name])
            except (TypeError, ValueError):
                warnings.warn(f"策略 '{name}' 权重非法: {weights[name]!r}，保留默认值")
        out.append(inst)
    return out
