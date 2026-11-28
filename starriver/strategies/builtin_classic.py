"""内置经典策略（8 个）。

ma_golden_cross / macd_second_cross / kdj_boll_rebound /
box_breakout / pullback_ma / rsi_divergence /
multi_ma_alignment / vol_price_health

统一约定：只读 df（内部 .copy()），只用最后一行及之前的数据；数据不足返回 score=0。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..factors import boll, kdj, ma, macd, rolling_high, rolling_low, rsi, vol_ma, ema
from .base import Signal, StrategyBase, register


def _no_data(reason: str) -> Signal:
    return Signal(0.0, reason)


@register
class MaGoldenCross(StrategyBase):
    """5/20 日均线金叉 + 量能放大确认。"""

    name = "ma_golden_cross"
    desc = "5日均线上穿20日均线（金叉）且放量，趋势转多"
    category = "经典"

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 25:
            return _no_data(f"数据不足（需≥25行，实际{0 if df is None else len(df)}行），无法计算MA5/MA20金叉")
        d = df.copy()
        m5, m20 = ma(d["close"], 5), ma(d["close"], 20)
        v5, v20 = vol_ma(d["vol"], 5), vol_ma(d["vol"], 20)
        # 最近 3 天内是否发生金叉（m5 上穿 m20）
        cross = (m5 > m20) & (m5.shift(1) <= m20.shift(1))
        recent = cross.iloc[-3:]
        days_ago = int((len(recent) - 1) - np.flatnonzero(recent.to_numpy())[0]) if recent.any() else -1
        if days_ago < 0:
            gap = (m5.iloc[-1] - m20.iloc[-1]) / m20.iloc[-1] * 100
            return _no_data(
                f"近3日无金叉（MA5={m5.iloc[-1]:.2f}，MA20={m20.iloc[-1]:.2f}，偏离{gap:+.2f}%），无信号"
            )
        vol_ratio = v5.iloc[-1] / v20.iloc[-1] if v20.iloc[-1] > 0 else 1.0
        score = 60.0 - days_ago * 8.0            # 金叉越近分越高
        if vol_ratio >= 1.5:
            score += 20.0
        elif vol_ratio >= 1.0:
            score += 10.0
        else:
            score -= 10.0                        # 缩量金叉可信度低
        if d["close"].iloc[-1] > m20.iloc[-1] and m20.iloc[-1] > m20.iloc[-6]:
            score += 10.0                        # 价在20日线上且20日线向上
        return Signal(
            score,
            f"{days_ago}日前MA5({m5.iloc[-1]:.2f})上穿MA20({m20.iloc[-1]:.2f})现金叉，"
            f"量比(5日/20日){vol_ratio:.2f}，{'放量确认' if vol_ratio >= 1.0 else '量能偏弱'}",
        )


@register
class MacdSecondCross(StrategyBase):
    """零轴上 MACD 二次金叉：多头趋势中洗盘后再启动。"""

    name = "macd_second_cross"
    desc = "DIF/DEA 在零轴上方出现第二次金叉，主升浪延续信号"
    category = "经典"

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 40:
            return _no_data(f"数据不足（需≥40行，实际{0 if df is None else len(df)}行），无法计算MACD二次金叉")
        d = df.copy()
        m = macd(d["close"])
        dif, dea = m["dif"], m["dea"]
        cross = (dif > dea) & (dif.shift(1) <= dea.shift(1))  # 金叉
        above0 = dif > 0
        # 近 5 日内的零轴上金叉
        recent_idx = np.flatnonzero((cross & above0).iloc[-5:].to_numpy())
        if len(recent_idx) == 0:
            return _no_data(
                f"近5日零轴上无金叉（DIF={dif.iloc[-1]:.4f}，DEA={dea.iloc[-1]:.4f}），无信号"
            )
        last_cross_pos = len(d) - 5 + int(recent_idx[-1])
        days_ago = len(d) - 1 - last_cross_pos
        # 前 35 个交易日内须存在更早的一次零轴上金叉 → "二次"
        prev_crosses = np.flatnonzero((cross & above0).iloc[max(0, last_cross_pos - 35):last_cross_pos].to_numpy())
        if len(prev_crosses) == 0:
            return _no_data(
                f"{days_ago}日前现零轴上首次金叉（DIF={dif.iloc[-1]:.4f}），非二次金叉，无信号"
            )
        hist_turn = m["hist"].iloc[-1] > m["hist"].iloc[-2]  # 红柱重新放大
        score = 62.0 - days_ago * 4.0 + (12.0 if hist_turn else 0.0)
        if dif.iloc[-1] > 0 and dea.iloc[-1] > 0:
            score += 8.0
        return Signal(
            score,
            f"{days_ago}日前MACD零轴上二次金叉（DIF={dif.iloc[-1]:.4f}，DEA={dea.iloc[-1]:.4f}，"
            f"柱{m['hist'].iloc[-1]:.4f}{'放大' if hist_turn else '未放大'}），多头延续",
        )


@register
class KdjBollRebound(StrategyBase):
    """KDJ 超卖 + 布林下轨附近企稳反弹。"""

    name = "kdj_boll_rebound"
    desc = "KDJ进入超卖区后拐头，且股价在布林下轨附近获得支撑反弹"
    category = "经典"

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 30:
            return _no_data(f"数据不足（需≥30行，实际{0 if df is None else len(df)}行），无法计算KDJ/BOLL")
        d = df.copy()
        kd = kdj(d)
        bb = boll(d["close"], 20, 2.0)
        k_now, j_now = kd["k"].iloc[-1], kd["j"].iloc[-1]
        k_prev, j_prev = kd["k"].iloc[-2], kd["j"].iloc[-2]
        low_rail, close, low_p = bb["low"].iloc[-1], d["close"].iloc[-1], d["low"].iloc[-1]
        if np.isnan(low_rail):
            return _no_data("布林带数据不足（下轨为NaN），无信号")
        near_low_rail = low_p <= low_rail * 1.03          # 盘中触及/接近下轨
        above_rail = close >= low_rail                     # 收盘收回下轨之上
        oversold = min(kd["k"].iloc[-6:].min(), kd["j"].iloc[-6:].min()) < 25  # 近6日曾超卖
        turning = k_now > k_prev or j_now > j_prev         # K/J 拐头向上
        if not (near_low_rail and above_rail and oversold and turning):
            return _no_data(
                f"未满足超卖反弹（K={k_now:.1f}，J={j_now:.1f}，收盘{close:.2f}，"
                f"布林下轨{low_rail:.2f}），无信号"
            )
        rebound_pct = (close - low_rail) / low_rail * 100
        score = 55.0
        score += min(20.0, max(0.0, (25 - min(k_now, j_now))))   # 越超卖越高分
        score += min(15.0, rebound_pct * 3.0)                     # 收盘离下轨越远反弹越强
        if d["vol"].iloc[-1] < vol_ma(d["vol"], 5).iloc[-1]:
            score += 5.0                                          # 缩量探底更佳
        return Signal(
            score,
            f"KDJ超卖拐头（K={k_now:.1f}，J={j_now:.1f}），股价触及布林下轨{low_rail:.2f}后收于{close:.2f}"
            f"（高出{rebound_pct:.2f}%），超跌反弹信号",
        )


@register
class BoxBreakout(StrategyBase):
    """N 日箱体放量突破。"""

    name = "box_breakout"
    desc = "放量突破近20日箱体上沿，平台突破信号"
    category = "经典"

    BOX_N = 20

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < self.BOX_N + 10:
            return _no_data(
                f"数据不足（需≥{self.BOX_N + 10}行，实际{0 if df is None else len(df)}行），无法计算箱体"
            )
        d = df.copy()
        # 箱体取之前 BOX_N 日（不含当日），避免用未来/当日数据定义箱体
        box_high = rolling_high(d["high"].shift(1), self.BOX_N).iloc[-1]
        box_low = rolling_low(d["low"].shift(1), self.BOX_N).iloc[-1]
        close, vol = d["close"].iloc[-1], d["vol"].iloc[-1]
        v20 = vol_ma(d["vol"], 20).iloc[-1]
        box_h = (box_high - box_low) / box_low * 100 if box_low > 0 else 999.0
        if box_h > 40:
            return _no_data(f"近{self.BOX_N}日箱体高度{box_h:.1f}%过大，非横盘平台，无信号")
        if close <= box_high:
            dist = (close - box_high) / box_high * 100
            return _no_data(
                f"未突破箱体（收盘{close:.2f}，箱顶{box_high:.2f}，差距{dist:+.2f}%），无信号"
            )
        vol_ratio = vol / v20 if v20 > 0 else 1.0
        break_pct = (close - box_high) / box_high * 100
        score = 58.0
        score += min(22.0, (vol_ratio - 1.0) * 15.0) if vol_ratio > 1.0 else -15.0  # 突破须放量
        score += min(12.0, break_pct * 2.0)
        return Signal(
            score,
            f"放量突破{self.BOX_N}日箱体：收盘{close:.2f}>箱顶{box_high:.2f}（+{break_pct:.2f}%），"
            f"量比{vol_ratio:.2f}，箱体高度{box_h:.1f}%",
        )


@register
class PullbackMa(StrategyBase):
    """上升趋势中缩量回踩均线企稳。"""

    name = "pullback_ma"
    desc = "均线多头趋势中缩量回踩10/20日均线企稳，低吸信号"
    category = "经典"

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 65:
            return _no_data(f"数据不足（需≥65行，实际{0 if df is None else len(df)}行），无法判断趋势与回踩")
        d = df.copy()
        m10, m20, m60 = ma(d["close"], 10), ma(d["close"], 20), ma(d["close"], 60)
        close, low_p, vol = d["close"].iloc[-1], d["low"].iloc[-1], d["vol"].iloc[-1]
        if np.isnan(m60.iloc[-1]):
            return _no_data("MA60为NaN（数据不足），无信号")
        uptrend = close > m60.iloc[-1] and m20.iloc[-1] >= m20.iloc[-6]
        if not uptrend:
            return _no_data(
                f"非上升趋势（收盘{close:.2f}，MA60={m60.iloc[-1]:.2f}），不适用回踩低吸"
            )
        near10 = abs(low_p - m10.iloc[-1]) / m10.iloc[-1] <= 0.02
        near20 = abs(low_p - m20.iloc[-1]) / m20.iloc[-1] <= 0.02
        touched = "MA10" if near10 else ("MA20" if near20 else None)
        if touched is None:
            return _no_data(
                f"未回踩均线（最低{low_p:.2f}，MA10={m10.iloc[-1]:.2f}，MA20={m20.iloc[-1]:.2f}），无信号"
            )
        v5 = vol_ma(d["vol"], 5).iloc[-1]
        vol_ratio = vol / v5 if v5 > 0 else 1.0
        stable = close >= d["open"].iloc[-1] or d["pct_chg"].iloc[-1] > 0  # 当日企稳
        score = 50.0
        score += 12.0 if vol_ratio <= 0.8 else (4.0 if vol_ratio <= 1.0 else -12.0)  # 缩量回踩才健康
        score += 15.0 if stable else -5.0
        score += 8.0 if close > m20.iloc[-1] else 0.0
        score += 6.0 if m10.iloc[-1] > m20.iloc[-1] else 0.0  # 短期均线未走坏
        return Signal(
            score,
            f"上升趋势缩量回踩{touched}企稳：最低{low_p:.2f}≈{touched}({m10.iloc[-1] if touched == 'MA10' else m20.iloc[-1]:.2f})，"
            f"量比(对5日){vol_ratio:.2f}，收盘{close:.2f}{'翻红企稳' if stable else '仍偏弱'}",
        )


@register
class RsiDivergence(StrategyBase):
    """RSI 底背离：价格创新低而 RSI 不创新低。"""

    name = "rsi_divergence"
    desc = "股价创新低但RSI(14)低点抬高的底背离，下跌衰竭信号"
    category = "经典"

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 45:
            return _no_data(f"数据不足（需≥45行，实际{0 if df is None else len(df)}行），无法判断RSI背离")
        d = df.copy()
        r = rsi(d["close"], 14)
        close = d["close"]
        # 近端低点窗口（最近10日） vs 前序低点窗口（之前10~35日）
        recent = close.iloc[-10:]
        prior = close.iloc[-35:-10]
        if recent.empty or prior.empty or r.iloc[-25:].isna().all():
            return _no_data("有效数据窗口不足，无法比较前后低点")
        i_recent = int(np.argmin(recent.to_numpy()))          # 近端窗口内位置
        i_prior = int(np.argmin(prior.to_numpy()))
        pos_recent = len(d) - 10 + i_recent                   # 绝对位置
        pos_prior = len(d) - 35 + i_prior
        c_new, c_old = close.iloc[pos_recent], close.iloc[pos_prior]
        r_new, r_old = r.iloc[pos_recent], r.iloc[pos_prior]
        if np.isnan(r_new) or np.isnan(r_old):
            return _no_data("低点处RSI为NaN，无信号")
        price_lower = c_new < c_old * 0.995                    # 价格明显创新低
        rsi_higher = r_new > r_old + 1.0                       # RSI 低点抬高
        if not (price_lower and rsi_higher):
            return _no_data(
                f"无底背离：近低{c_new:.2f}(RSI={r_new:.1f}) vs 前低{c_old:.2f}(RSI={r_old:.1f})，无信号"
            )
        score = 55.0
        score += min(20.0, (r_new - r_old) * 1.5)              # RSI 抬高越多越可靠
        score += min(15.0, (c_old - c_new) / c_old * 100 * 2)  # 价格跌幅越深反弹空间越大
        if r.iloc[-1] > r_new:                                 # 当前 RSI 已自低点回升
            score += 8.0
        return Signal(
            score,
            f"RSI底背离：价格近低{c_new:.2f}低于前低{c_old:.2f}，但RSI由{r_old:.1f}抬升至{r_new:.1f}"
            f"（当前{r.iloc[-1]:.1f}），下跌动能衰竭",
        )


# ---------------------------------------------------------------------------
# 新增经典策略
# ---------------------------------------------------------------------------

@register
class MultiMaAlignment(StrategyBase):
    """多均线多头排列：MA5>MA10>MA20>MA60，且价格站上所有均线。"""

    name = "multi_ma_alignment"
    desc = "多均线多头排列：MA5/10/20/60完全多头，中期趋势强劲"
    category = "经典"

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 65:
            return _no_data(f"数据不足（需≥65行，实际{0 if df is None else len(df)}行），无法计算MA60")
        d = df.copy()
        close = d["close"]
        m5, m10, m20, m60 = ma(close, 5), ma(close, 10), ma(close, 20), ma(close, 60)
        if np.isnan(m60.iloc[-1]):
            return _no_data("MA60为NaN，无信号")
        c_now = close.iloc[-1]
        # 多头排列检查
        m5v, m10v, m20v, m60v = m5.iloc[-1], m10.iloc[-1], m20.iloc[-1], m60.iloc[-1]
        aligned = m5v > m10v > m20v > m60v
        above_all = c_now > m5v
        if not aligned:
            return _no_data(
                f"均线非多头排列：MA5={m5v:.2f} MA10={m10v:.2f} MA20={m20v:.2f} MA60={m60v:.2f}，无信号"
            )
        score = 48.0
        # 均线发散程度
        spread = (m5v - m60v) / m60v * 100
        score += min(15.0, max(0.0, spread * 1.5))     # 均线越发散趋势越强
        score += 10.0 if above_all else -5.0
        # 短期均线斜率
        m5_slope = (m5v - m5.iloc[-6]) / m5.iloc[-6] * 100 if len(m5) > 6 else 0.0
        score += 8.0 if m5_slope > 0 else -4.0
        # 量能
        v20 = vol_ma(d["vol"], 20).iloc[-1]
        vol_ratio = d["vol"].iloc[-1] / v20 if v20 > 0 else 1.0
        score += 6.0 if 0.8 <= vol_ratio <= 2.5 else 0.0
        # 近期涨幅不过热
        ret10 = c_now / close.iloc[-11] - 1.0 if len(close) > 11 else 0.0
        if ret10 > 0.20:
            score -= 12.0
            note = "（近10日涨{:.1f}%，短线过热）".format(ret10 * 100)
        else:
            note = ""
        return Signal(
            score,
            f"多均线多头排列：MA5({m5v:.2f})>MA10({m10v:.2f})>MA20({m20v:.2f})>MA60({m60v:.2f})，"
            f"发散度{spread:.1f}%，现价{c_now:.2f}{'站上所有均线' if above_all else '略低于MA5'}，"
            f"MA5斜率{m5_slope:+.2f}%{note}",
        )


@register
class VolPriceHealth(StrategyBase):
    """量价健康度：评估量价配合关系——放量上涨+缩量下跌=健康，反之异常。"""

    name = "vol_price_health"
    desc = "量价健康度：涨放量跌缩量为健康，综合评估近20日的量价配合"
    category = "经典"

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 25:
            return _no_data(f"数据不足（需≥25行，实际{0 if df is None else len(df)}行），无法评估量价配合")
        d = df.copy()
        n = 20
        recent = d.tail(n)
        up_days = recent[recent["pct_chg"] > 0]
        down_days = recent[recent["pct_chg"] < 0]
        v_avg = recent["vol"].mean()
        if v_avg <= 0:
            return _no_data("成交量数据异常，无信号")
        # 涨放量：上涨日平均量 / 全期平均量
        up_vol_ratio = up_days["vol"].mean() / v_avg if len(up_days) > 0 else 0.0
        down_vol_ratio = down_days["vol"].mean() / v_avg if len(down_days) > 0 else 0.0
        healthy = up_vol_ratio > 1.05 and down_vol_ratio < 0.95   # 涨放量 + 跌缩量
        suspicious = up_vol_ratio < 0.95 and down_vol_ratio > 1.05  # 涨缩量 + 跌放量（出货）
        if suspicious:
            return _no_data(
                f"量价异常：上涨缩量（量比{up_vol_ratio:.2f}）+下跌放量（量比{down_vol_ratio:.2f}），疑似出货"
            )
        close = d["close"]
        ret20 = close.iloc[-1] / close.iloc[-21] - 1.0 if len(close) > 21 else 0.0
        m20 = ma(close, 20).iloc[-1]
        score = 42.0
        score += 20.0 if healthy else 5.0
        score += min(10.0, up_vol_ratio * 5.0) if up_vol_ratio > 1.0 else 0.0
        score += 8.0 if ret20 > 0 else -4.0             # 中期正收益
        score += 8.0 if close.iloc[-1] > m20 else -6.0  # 站稳20日线
        # 换手率评估（vol单位手，总股本约10亿股为中盘，换手率=vol*100/总股本）
        # 用成交额/收盘价/100估算可交易股数，量越大越活跃
        amt_ratio = d["amount"].iloc[-20:].mean() / 1e5   # 千元→亿元
        score += 6.0 if amt_ratio >= 1.0 else 0.0
        return Signal(
            score,
            f"量价健康度：近20日涨放量（{up_vol_ratio:.2f}倍）跌缩量（{down_vol_ratio:.2f}倍），"
            f"{'量价配合健康' if healthy else '量价中性'}，20日收益{ret20:+.2%}，"
            f"现价{close.iloc[-1]:.2f}{'在' if close.iloc[-1] > m20 else '跌破'}20日线{m20:.2f}",
        )
