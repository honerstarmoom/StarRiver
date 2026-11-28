# =============================================================================
#                    ★★★  加 策 略 三 步  ★★★
#
#  第一步：复制本文件到 starriver/strategies/custom/ 目录下，改个文件名
#          （如 my_rsi_strategy.py，不要以下划线 _ 开头）。
#  第二步：把下面类里的 name 改成全系统唯一的英文标识，desc 写一句话说明。
#  第三步：实现 score(self, df, ctx)，返回 Signal(0~100 分, 中文理由)。
#
#  保存后重启程序即自动加载（@register 装饰器 + load_strategies 自动发现），
#  无需改动任何其他代码。import 出错只会警告跳过，不影响其他策略。
# =============================================================================
"""自定义策略模板：继承 StrategyBase、实现 score、加 @register 即生效。

数据契约（SPEC 2.1 / 3.3）：
- df：日线 DataFrame，按 date 升序，最后一行是最新交易日；
  列为 ts_code/date/open/high/low/close/pre_close/vol/amount/pct_chg。
- ctx：{'date': 'YYYYMMDD', 'asset_type': 'stock'|'etf',
        'moneyflow': DataFrame|None, 'top_list': DataFrame|None}；
  高权限数据可能为 None，用到时必须判空降级，不能抛异常。
- 只读 df（用 .copy()），只能使用最后一行及之前的数据（无未来函数）。
- 数据行数不足时返回 Signal(0, "原因说明")。
"""
from __future__ import annotations

import pandas as pd

from ..base import Signal, StrategyBase, register
from ...factors import ma, vol_ma  # 指标库还有更多：macd/kdj/rsi/boll/atr 等


@register
class MyStrategyTemplate(StrategyBase):
    """示例：20 日均量放大且收盘价创 20 日新高时打高分。"""

    name = "my_strategy_template"     # 唯一标识，改成你自己的策略名
    desc = "模板示例：放量创20日新高"
    category = "自定义"               # 经典/缠论/资金/自定义
    weight = 1.0
    asset_types = ("stock", "etf")    # 适用的资产类型

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        # 1) 数据量检查：不足时返回 0 分并说明
        if df is None or len(df) < 25:
            return Signal(0.0, f"数据不足（需≥25行，实际{0 if df is None else len(df)}行）")

        # 2) 计算指标（只读副本，全部基于最后一行及之前的数据）
        d = df.copy()
        close = d["close"].iloc[-1]
        high20 = d["high"].iloc[-21:-1].max()      # 前20日最高（不含今日）
        m20 = ma(d["close"], 20).iloc[-1]
        v5 = vol_ma(d["vol"], 5).iloc[-1]
        v20 = vol_ma(d["vol"], 20).iloc[-1]
        vol_ratio = v5 / v20 if v20 > 0 else 1.0

        # 3) 条件不满足 → 低分（<30 视为无信号），理由含关键数值
        if not (close > high20 and close > m20):
            return Signal(
                0.0,
                f"未创20日新高（收盘{close:.2f}，前20日最高{high20:.2f}，MA20={m20:.2f}）",
            )

        # 4) 满足 → 按强度打分（0~100），理由写中文并含关键数值
        score = 60.0 + min(25.0, (vol_ratio - 1.0) * 20.0)
        break_pct = (close - high20) / high20 * 100
        score += min(10.0, break_pct)
        return Signal(
            score,
            f"放量创20日新高：收盘{close:.2f}>前高{high20:.2f}（+{break_pct:.2f}%），"
            f"量比(5/20日){vol_ratio:.2f}",
        )
