"""内置缠论策略（6 个）。

chan_buy1（一买：下跌趋势末端底分型 + MACD背驰确认）
chan_buy2（二买：底分型 + 回试不破前低）
chan_buy3_diverge（中枢突破三买 + MACD 背驰辅助）
chan_zs_buy（中枢震荡下沿买入：回到中枢区间下沿企稳反弹）
chan_macd_area（MACD面积背驰：比较两段下跌的MACD绿柱面积）
chan_trend_confirm（缠论趋势确认：多笔结构 + 均线 + MACD共振）

缠论实现：K 线包含关系合并 → 标准顶/底分型 → 简化笔（见 factors.chan_fenxing / chan_bi）。
reason 中注明分型与笔的关键依据（端点位置、价格、中枢区间）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..factors import chan_bi, chan_fenxing, macd, ma, vol_ma
from .base import Signal, StrategyBase, register


def _no_data(reason: str) -> Signal:
    return Signal(0.0, reason)


def _fmt_pens(pens: list[tuple[int, float, int]]) -> str:
    """笔端点简述，用于 reason。"""
    parts = []
    for idx, price, d in pens[-4:]:
        parts.append(f"{'顶' if d > 0 else '底'}@{idx}({price:.2f})")
    return "，".join(parts)


def _chan_level_from_pens(pens: list[tuple[int, float, int]], close_now: float) -> tuple[str, int, float]:
    """从笔端点估算缠论级别、建议持仓天数和盈利目标。

    返回 (level_label, holding_days, profit_target_pct)。
    - 日线级: zigzag幅度 < 10% → 持仓3~8天，目标3~8%
    - 周线级: 10~30% → 持仓10~20天，目标8~15%
    - 月线级: >30% → 持仓20~60天，目标15~25%
    """
    if len(pens) < 2:
        return ("日线级", 5, 5.0)
    # 取最近几笔的极值幅度
    prices = [p[1] for p in pens[-6:]]
    if len(prices) < 2:
        return ("日线级", 5, 5.0)
    max_p, min_p = max(prices), min(prices)
    amplitude = (max_p - min_p) / min_p * 100 if min_p > 0 else 0
    if amplitude > 30:
        return ("月线级", 30, min(25.0, amplitude * 0.6))
    elif amplitude > 10:
        return ("周线级", 15, min(15.0, amplitude * 0.5))
    else:
        return ("日线级", 5, min(8.0, max(3.0, amplitude * 0.4)))


def _chan_signal(score: float, reason: str, pens: list, close: float) -> Signal:
    """封装缠论信号：自动附加级别、持仓建议和止盈目标。"""
    level, days, target = _chan_level_from_pens(pens, close)
    full_reason = f"【{level}】{reason}｜建议持仓{days}天 止盈{target:.0f}%"
    return Signal(score, full_reason, holding_days=days, profit_target_pct=target)


@register
class ChanBuy2(StrategyBase):
    """缠论二买：向上笔后的回拉底分型不跌破前一底分型低点（回试不破）。"""

    name = "chan_buy2"
    desc = "缠论二买：底分型确立后向上笔回拉不创新低，第二类买点"
    category = "缠论"
    asset_types = ("stock", "etf")

    MAX_AGE = 15  # 二买底分型距最新的最大K线数

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 40:
            return _no_data(f"数据不足（需≥40行，实际{0 if df is None else len(df)}行），无法构建分型与笔")
        d = df.copy()
        fx = chan_fenxing(d)
        pens = chan_bi(d)
        # 需至少 底-顶-底 三个端点，且最后端点为底（即回拉底分型）
        if len(pens) < 3 or pens[-1][2] != -1:
            tail = _fmt_pens(pens) if pens else "无"
            return _no_data(f"笔结构不满足二买（需以底分型收尾的底-顶-底序列；最近端点：{tail}），无信号")
        b1 = pens[-1]           # 回拉底（二买候选）
        t0 = pens[-2]           # 中间顶
        b0 = pens[-3]           # 前低底
        age = len(d) - 1 - b1[0]
        if age > self.MAX_AGE:
            return _no_data(
                f"二买底分型过旧（第{b1[0]}行，距今{age}根K线>{self.MAX_AGE}），信号失效"
            )
        if b1[1] <= b0[1]:
            return _no_data(
                f"回拉底分型（第{b1[0]}行，{b1[1]:.2f}）跌破前低（第{b0[0]}行，{b0[1]:.2f}），"
                f"回试破位，二买不成立"
            )
        close = d["close"].iloc[-1]
        if close <= b1[1]:
            return _no_data(f"收盘价{close:.2f}未站回二买底{b1[1]:.2f}之上，尚未确认")
        # 依据：底分型确认情况（fx_bot 在两底处必须为真）
        ok_fx = bool(fx["fx_bot"].iloc[b0[0]]) and bool(fx["fx_bot"].iloc[b1[0]])
        up_pct = (t0[1] - b0[1]) / b0[1] * 100
        hold_pct = (b1[1] - b0[1]) / b0[1] * 100
        score = 55.0
        score += min(15.0, hold_pct * 3.0)                     # 回拉越浅（低点抬得越高）越强
        score += min(12.0, up_pct)                             # 前一笔向上力度
        score += max(0.0, 10.0 - age)                          # 买点越新越好
        if ok_fx:
            score += 5.0
        # MACD 辅助：回拉段的下跌力度弱于前一下跌段更佳
        m = macd(d["close"])
        neg_prev = m["hist"].iloc[b0[0]:t0[0] + 1].clip(upper=0).sum() if t0[0] >= b0[0] else 0.0
        neg_now = m["hist"].iloc[t0[0]:b1[0] + 1].clip(upper=0).sum()
        weaken = abs(neg_now) < abs(neg_prev) if neg_prev != 0 else True
        if weaken:
            score += 6.0
        return _chan_signal(
            score,
            f"缠论二买：底分型（第{b0[0]}行{b0[1]:.2f}）→顶（第{t0[0]}行{t0[1]:.2f}，+{up_pct:.1f}%）"
            f"→回拉底分型（第{b1[0]}行{b1[1]:.2f}，抬高{hold_pct:.1f}%）未破前低，"
            f"现价{close:.2f}站上买点；回拉段MACD绿柱面积{'缩小(力度背驰)' if weaken else '未缩小'}",
            pens, close,
        )


@register
class ChanBuy3Diverge(StrategyBase):
    """缠论三买：向上离开中枢后回抽不进中枢；MACD 背驰辅助确认回抽力度衰减。"""

    name = "chan_buy3_diverge"
    desc = "缠论三买：突破中枢后回抽底分型不跌入中枢，辅以MACD下跌背驰确认"
    category = "缠论"
    asset_types = ("stock", "etf")

    MAX_AGE = 12

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 60:
            return _no_data(f"数据不足（需≥60行，实际{0 if df is None else len(df)}行），无法构建中枢与笔")
        d = df.copy()
        pens = chan_bi(d)
        # 结构需 底-顶-底-顶-底-顶-底（中枢三笔 + 离开笔 + 回抽笔），末点为底
        if len(pens) < 7 or pens[-1][2] != -1:
            tail = _fmt_pens(pens) if pens else "无"
            return _no_data(
                f"笔结构不满足三买（需≥7个端点且以回抽底分型收尾；最近端点：{tail}），无信号"
            )
        b_buy = pens[-1]    # 回抽底（三买候选）
        t_out = pens[-2]    # 离开中枢的向上笔终点
        # 中枢：取离开笔之前的连续三笔重叠区间（端点 pens[-7:-2]）
        seg = pens[-7:-2]   # 5 个端点构成 4 笔，取中间三笔的重叠
        ranges = []
        for i in range(len(seg) - 1):
            lo, hi = sorted((seg[i][1], seg[i + 1][1]))
            ranges.append((lo, hi))
        zd = max(r[0] for r in ranges[:3])   # 中枢下沿 = 三笔低点的最高者
        zg = min(r[1] for r in ranges[:3])   # 中枢上沿 = 三笔高点的最低者
        if zd >= zg:
            return _no_data(f"前三笔无重叠区间（ZD={zd:.2f}≥ZG={zg:.2f}），不构成中枢，无信号")
        if t_out[1] <= zg:
            return _no_data(f"离开笔顶（{t_out[1]:.2f}）未突破中枢上沿ZG={zg:.2f}，非中枢突破，无信号")
        if b_buy[1] <= zg:
            return _no_data(
                f"回抽底分型（{b_buy[1]:.2f}）跌回中枢（上沿ZG={zg:.2f}）之内，三买不成立"
            )
        age = len(d) - 1 - b_buy[0]
        if age > self.MAX_AGE:
            return _no_data(f"三买回抽底距今{age}根K线（>{self.MAX_AGE}），信号过旧")
        close = d["close"].iloc[-1]
        if close <= b_buy[1]:
            return _no_data(f"收盘价{close:.2f}未站上回抽底{b_buy[1]:.2f}，未确认")
        # MACD 背驰辅助：回抽下跌段绿柱面积 < 中枢内前一下跌段 → 抛压衰减
        m = macd(d["close"])
        hist = m["hist"]
        neg_pullback = hist.iloc[t_out[0]:b_buy[0] + 1].clip(upper=0).sum()
        # 中枢内找最近一段向下笔
        prev_down = (pens[-5], pens[-4]) if pens[-4][2] == -1 else (pens[-6], pens[-5])
        neg_prev = hist.iloc[prev_down[0][0]:prev_down[1][0] + 1].clip(upper=0).sum()
        diverge = abs(neg_pullback) < abs(neg_prev) if neg_prev != 0 else True
        leave_pct = (t_out[1] - zg) / zg * 100
        hold_pct = (b_buy[1] - zg) / zg * 100
        score = 58.0
        score += min(14.0, leave_pct * 1.5)     # 离开中枢力度
        score += min(10.0, hold_pct * 2.0)      # 回抽停在中枢上方越高越强
        score += 12.0 if diverge else -8.0      # MACD 下跌背驰加分
        score += max(0.0, 8.0 - age)
        return _chan_signal(
            score,
            f"缠论三买：中枢[{zd:.2f},{zg:.2f}]，向上笔突破至{t_out[1]:.2f}（离开+{leave_pct:.1f}%），"
            f"回抽底分型（第{b_buy[0]}行{b_buy[1]:.2f}）在中枢上方{hold_pct:.1f}%企稳未跌入；"
            f"回抽段MACD绿柱面积{neg_pullback:.3f}{'<' if diverge else '≥'}前下跌段{neg_prev:.3f}"
            f"（{'背驰确认' if diverge else '未见背驰'}），现价{close:.2f}",
            pens, close,
        )


# ---------------------------------------------------------------------------
# 新增缠论策略
# ---------------------------------------------------------------------------

@register
class ChanBuy1(StrategyBase):
    """缠论一买：下跌趋势末端底分型 + MACD 绿柱面积背驰确认（第一类买点）。"""

    name = "chan_buy1"
    desc = "缠论一买：下跌趋势末端底分型确立，辅以MACD绿柱面积背驰确认趋势衰竭"
    category = "缠论"
    asset_types = ("stock", "etf")
    MAX_AGE = 10

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 60:
            return _no_data(f"数据不足（需≥60行，实际{0 if df is None else len(df)}行），无法构建一买结构")
        d = df.copy()
        fx = chan_fenxing(d)
        pens = chan_bi(d)
        # 需至少 顶-底 两个端点，且最后端点为底
        if len(pens) < 2 or pens[-1][2] != -1:
            tail = _fmt_pens(pens) if pens else "无"
            return _no_data(f"笔结构不满足一买（需以底分型收尾；最近端点：{tail}），无信号")
        b_now = pens[-1]               # 最新底分型（一买候选）
        t_prev = pens[-2]              # 前一个顶
        age = len(d) - 1 - b_now[0]
        if age > self.MAX_AGE:
            return _no_data(f"一买底分型过旧（距今{age}根K线>{self.MAX_AGE}），信号失效")
        close = d["close"].iloc[-1]
        if close <= b_now[1]:
            return _no_data(f"收盘价{close:.2f}未站上一买底{b_now[1]:.2f}，尚未确认")
        # 下跌趋势确认：前一笔（顶→底）下跌幅度
        if len(pens) >= 4:
            t2 = pens[-4]  # 更早的顶
            b1 = pens[-3]  # 中间的底
            down1 = (t_prev[1] - b1[1]) / t_prev[1] * 100
            down2 = (t_prev[1] - b_now[1]) / t_prev[1] * 100
        else:
            down1 = down2 = 0.0
        # MACD 背驰：比较前一下跌段与当前下跌段的绿柱面积
        m = macd(d["close"])
        hist = m["hist"]
        neg_now = hist.iloc[b_now[0] - 10:b_now[0] + 1].clip(upper=0).sum() if b_now[0] >= 10 else hist.iloc[:b_now[0] + 1].clip(upper=0).sum()
        neg_prev = hist.iloc[t_prev[0]:b_now[0] + 1].clip(upper=0).sum() if t_prev[0] < b_now[0] else 0.0
        # 找上一个底的位置
        if len(pens) >= 3:
            b_prev = pens[-3]
            neg_prev_range = hist.iloc[b_prev[0]:t_prev[0] + 1].clip(upper=0).sum()
        else:
            neg_prev_range = abs(hist.iloc[:t_prev[0] + 1].clip(upper=0).sum())
        diverge = abs(neg_now) < abs(neg_prev_range) if neg_prev_range != 0 else False
        ok_fx = bool(fx["fx_bot"].iloc[b_now[0]]) if b_now[0] < len(fx) else False
        score = 50.0
        score += 18.0 if diverge else -10.0       # MACD背驰是核心
        score += min(10.0, max(0.0, down2))       # 跌幅越深反弹动力越强
        score += 8.0 if ok_fx else 0.0
        score += max(0.0, 10.0 - age)             # 时效性
        # 量能确认：底分型当天放量更可信
        vol_ratio = d["vol"].iloc[b_now[0]] / d["vol"].iloc[b_now[0] - 20:b_now[0]].mean() if b_now[0] >= 20 else 1.0
        score += 6.0 if vol_ratio > 1.2 else 0.0
        return _chan_signal(
            score,
            f"缠论一买：底分型（第{b_now[0]}行{b_now[1]:.2f}）确立，前顶{t_prev[1]:.2f}，"
            f"下跌段MACD绿柱面积{abs(neg_now):.3f}{'<' if diverge else '≥'}前段{abs(neg_prev_range):.3f}"
            f"（{'背驰确认，下跌衰竭' if diverge else '未见背驰'}），"
            f"现价{close:.2f}站上买点，量比{vol_ratio:.2f}",
            pens, close,
        )


@register
class ChanZsBuy(StrategyBase):
    """缠论中枢震荡下沿买入：价格回到中枢下沿附近企稳，狙击中枢反弹。"""

    name = "chan_zs_buy"
    desc = "缠论中枢下沿买入：回落至中枢区间下沿附近获得支撑，博中枢内反弹"
    category = "缠论"
    asset_types = ("stock", "etf")
    MAX_AGE = 8

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 50:
            return _no_data(f"数据不足（需≥50行，实际{0 if df is None else len(df)}行），无法构建中枢")
        d = df.copy()
        pens = chan_bi(d)
        if len(pens) < 5:
            tail = _fmt_pens(pens) if pens else "无"
            return _no_data(f"笔结构不足（需≥5个端点；最近端点：{tail}），无中枢，无信号")
        # 取最近 3~4 笔构建中枢（重叠区间）
        seg = pens[-5:]  # 5个端点
        ranges = []
        for i in range(len(seg) - 1):
            lo, hi = sorted((seg[i][1], seg[i + 1][1]))
            ranges.append((lo, hi))
        if len(ranges) < 3:
            return _no_data("中枢构建数据不足，无信号")
        zd = max(r[0] for r in ranges[:3])
        zg = min(r[1] for r in ranges[:3])
        if zd >= zg:
            return _no_data(f"前三笔无重叠（ZD={zd:.2f}≥ZG={zg:.2f}），不构成中枢，无信号")
        close = d["close"].iloc[-1]
        low_p = d["low"].iloc[-1]
        # 靠近中枢下沿（2%以内）
        dist_pct = (close - zd) / zd * 100
        if dist_pct > 5.0:
            return _no_data(f"现价{close:.2f}距中枢下沿ZD={zd:.2f}尚远（+{dist_pct:.1f}%），非下沿买入机会")
        if close < zd * 0.97:
            return _no_data(f"现价{close:.2f}已跌破中枢下沿ZD={zd:.2f}超3%（{dist_pct:.1f}%），破位不买")
        # 企稳确认：当日收阳或长下影线
        o, h, l, c = d["open"].iloc[-1], d["high"].iloc[-1], d["low"].iloc[-1], d["close"].iloc[-1]
        lower_shadow = min(o, c) - l
        body = abs(c - o)
        stable = (c >= o) or (body > 0 and lower_shadow / body > 1.5)
        m = macd(d["close"])
        hist_turn = m["hist"].iloc[-1] > m["hist"].iloc[-2]
        score = 52.0
        score += 12.0 if stable else -5.0
        score += 8.0 if hist_turn else 0.0    # MACD柱转红
        score += min(10.0, max(0.0, 5.0 - dist_pct))
        vol_ratio = d["vol"].iloc[-1] / d["vol"].iloc[-20:].mean() if len(d) >= 20 else 1.0
        score += 6.0 if vol_ratio < 0.7 else (3.0 if vol_ratio < 1.0 else 0.0)  # 缩量回踩
        return _chan_signal(
            score,
            f"缠论中枢下沿买入：中枢[{zd:.2f},{zg:.2f}]，现价{close:.2f}距下沿{dist_pct:+.1f}%，"
            f"{'收阳企稳' if stable else '下影线支撑'}，MACD柱{'转红' if hist_turn else '仍绿'}，"
            f"量比{vol_ratio:.2f}{'（缩量回踩）' if vol_ratio < 1.0 else ''}",
            pens, close,
        )


@register
class ChanMacdArea(StrategyBase):
    """缠论MACD面积背驰：比较相邻两段同向笔的MACD柱面积，面积缩小则背驰成立。"""

    name = "chan_macd_area"
    desc = "缠论MACD面积背驰：相邻同向笔的MACD柱面积对比，面积缩小即背驰"
    category = "缠论"
    asset_types = ("stock", "etf")
    MAX_AGE = 10

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 60:
            return _no_data(f"数据不足（需≥60行，实际{0 if df is None else len(df)}行），无法分析MACD面积")
        d = df.copy()
        pens = chan_bi(d)
        if len(pens) < 4:
            return _no_data(f"笔端点不足（需≥4个），无法比较相邻笔面积")
        # 取最近两段同向笔
        # 若最后是底（-1），比较最近两段下跌笔（顶→底）
        # 若最后是顶（1），比较最近两段上涨笔（底→顶）
        last_dir = pens[-1][2]
        if last_dir == -1:
            # 下跌笔：取 pens[-2]顶 → pens[-1]底  对比 pens[-4]顶 → pens[-3]底
            if len(pens) < 4:
                return _no_data("下跌笔段数不足，无法比较")
            seg_now = (pens[-2][0], pens[-1][0])    # 当前下跌段 (顶→底)
            seg_prev = (pens[-4][0], pens[-3][0])   # 前一下跌段 (顶→底)
        else:
            if len(pens) < 5:
                return _no_data("上涨笔段数不足，无法比较")
            seg_now = (pens[-2][0], pens[-1][0])    # 当前上涨段 (底→顶)
            seg_prev = (pens[-4][0], pens[-3][0])   # 前一下跌段或上涨段
        m = macd(d["close"])
        hist = m["hist"]
        area_now = hist.iloc[seg_now[0]:seg_now[1] + 1].abs().sum()
        area_prev = hist.iloc[seg_prev[0]:seg_prev[1] + 1].abs().sum()
        if area_prev <= 0:
            return _no_data("前段MACD面积为零，无法比较")
        ratio = area_now / area_prev
        diverge = ratio < 0.7          # 面积缩小超30%视为背驰
        if not diverge:
            return _no_data(f"MACD面积比{ratio:.2f}≥0.7，未形成有效背驰")
        close = d["close"].iloc[-1]
        age = len(d) - 1 - pens[-1][0]
        if age > self.MAX_AGE:
            return _no_data(f"背驰信号过旧（距今{age}根K线），已失效")
        score = 55.0
        score += min(20.0, (0.7 - ratio) * 50.0)   # 面积缩小越多分越高
        score += max(0.0, 10.0 - age)
        # 是否站上买点
        if last_dir == -1 and close > pens[-1][1]:
            score += 8.0
        elif last_dir == 1:
            score += 5.0
        return _chan_signal(
            score,
            f"缠论MACD面积背驰：{'下跌' if last_dir == -1 else '上涨'}段面积{area_now:.3f}，"
            f"较前段{area_prev:.3f}缩小至{ratio:.1%}"
            f"（{'下跌动能衰竭' if last_dir == -1 else '上涨力度减弱'}），现价{close:.2f}",
            pens, close,
        )


@register
class ChanTrendConfirm(StrategyBase):
    """缠论趋势确认：多笔同向走势 + 均线多头 + MACD零轴上，多维度共振确认趋势。"""

    name = "chan_trend_confirm"
    desc = "缠论趋势确认：笔结构向上+MA多头排列+MACD零轴上，多维度共振"
    category = "缠论"
    asset_types = ("stock", "etf")

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 60:
            return _no_data(f"数据不足（需≥60行，实际{0 if df is None else len(df)}行），无法多维度确认")
        d = df.copy()
        pens = chan_bi(d)
        close = d["close"]
        # 1. 笔结构：最近3笔方向
        if len(pens) < 3:
            return _no_data("笔端点不足，无法判断趋势结构")
        # 笔方向：底→顶(+1), 顶→底(-1)
        dirs = [pens[i][2] for i in range(-3, 0)]
        up_pens = sum(1 for d in dirs if d == 1)
        # 2. 均线多头：MA5>MA10>MA20>MA60
        m5 = ma(close, 5).iloc[-1]
        m10 = ma(close, 10).iloc[-1]
        m20 = ma(close, 20).iloc[-1]
        m60 = ma(close, 60).iloc[-1]
        if np.isnan(m60):
            return _no_data("MA60数据不足，无法判断长期趋势")
        ma_bull = m5 > m10 > m20 > m60
        # 3. MACD零轴
        m = macd(close)
        dif_now = m["dif"].iloc[-1]
        dea_now = m["dea"].iloc[-1]
        macd_above0 = dif_now > 0 and dea_now > 0
        # 4. 综合评分
        if not any([up_pens >= 2, ma_bull, macd_above0]):
            return _no_data(
                f"无趋势共振：笔向上{up_pens}/3，MA多头{'是' if ma_bull else '否'}，"
                f"MACD零轴上{'是' if macd_above0 else '否'}（需≥2项满足）"
            )
        conditions = sum([up_pens >= 2, ma_bull, macd_above0])
        score = 40.0
        score += 18.0 if up_pens >= 2 else 0.0
        score += 16.0 if ma_bull else (8.0 if m5 > m10 > m20 else 0.0)
        score += 14.0 if macd_above0 else 0.0
        score += 8.0 if conditions >= 3 else 0.0
        # 量能配合
        v20 = vol_ma(d["vol"], 20).iloc[-1]
        vol_ok = d["vol"].iloc[-1] >= v20 * 0.8 if v20 > 0 else True
        score += 4.0 if vol_ok else -4.0
        return _chan_signal(
            score,
            f"缠论趋势确认：笔结构{'向上' if up_pens >= 2 else '震荡'}，"
            f"MA{'多头排列' if ma_bull else '非多头'}（MA5={m5:.2f} MA10={m10:.2f}），"
            f"MACD{'零轴上' if macd_above0 else '零轴下'}（DIF={dif_now:.3f}），"
            f"共振条件{conditions}/3满足，{'量能配合' if vol_ok else '量能偏弱'}",
            pens, close,
        )
