"""内置资金/情绪类策略（5 个，含高权限数据降级）。

limit_up_follow / main_force_inflow / hot_money_seat / steady_dividend / momentum_rotation

降级约定（SPEC 3.3）：ctx['moneyflow'] / ctx['top_list'] 为 None（无权限/接口失败）时，
一律改用量价近似算法，reason 注明"近似"，且评分上限打折，绝不抛异常。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..factors import ma, vol_ma
from .base import Signal, StrategyBase, register

LIMIT_PCT = 9.8  # 主板涨停幅度（近似判定）


def _no_data(reason: str) -> Signal:
    return Signal(0.0, reason)


def _obv(d: pd.DataFrame) -> pd.Series:
    """OBV 能量潮（量价近似用）。"""
    direction = np.sign(d["close"].diff().fillna(0.0))
    return (direction * d["vol"]).cumsum()


@register
class LimitUpFollow(StrategyBase):
    """涨停情绪跟随：昨日首板今日承接良好，或连板走强（以涨幅与收盘价近似判定涨停）。"""

    name = "limit_up_follow"
    desc = "首板/连板涨停情绪跟随（涨停由涨幅≥9.8%且收最高近似判定）"
    category = "资金"
    asset_types = ("stock", "etf")

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 25:
            return _no_data(f"数据不足（需≥25行，实际{0 if df is None else len(df)}行），无法判断涨停情绪")
        d = df.copy()
        p1, p0 = d.iloc[-2], d.iloc[-1]  # 昨日 / 今日
        limit_y = p1["pct_chg"] >= LIMIT_PCT and p1["close"] >= p1["high"] * 0.999
        limit_t = p0["pct_chg"] >= LIMIT_PCT and p0["close"] >= p0["high"] * 0.999
        one_word_t = (p0["open"] == p0["high"] == p0["low"] == p0["close"]) and limit_t
        v20 = vol_ma(d["vol"], 20).iloc[-1]
        if limit_y and limit_t:
            # 连板：情绪强但需非一字（一字买不进，回测也会过滤）
            if one_word_t:
                return _no_data("今日一字涨停（开=高=低=收），无法买入，不给信号")
            # 近30日内的第几板（近似）
            boards = int(((d["pct_chg"] >= LIMIT_PCT) & (d["close"] >= d["high"] * 0.999)).iloc[-10:].sum())
            score = 72.0 if boards <= 2 else 55.0  # 高位连板衰减
            score += min(10.0, (p0["vol"] / v20 - 1.0) * 5.0) if v20 > 0 else 0.0
            return Signal(
                score,
                f"近似涨停连板：昨{p1['pct_chg']:+.2f}%→今{p0['pct_chg']:+.2f}%收最高，"
                f"近10日约{boards}板，量比(对20日){p0['vol'] / v20:.2f}，短线情绪强（近似判定）",
            )
        if limit_y:
            hold = p0["pct_chg"] > -3.0                       # 今日未被核按钮
            strong = p0["pct_chg"] > 0 and p0["close"] >= p0["open"]
            if not hold:
                return _no_data(
                    f"昨日近似涨停（{p1['pct_chg']:+.2f}%）但今日大跌{p0['pct_chg']:+.2f}%，承接失败，无信号"
                )
            vol_ratio = p0["vol"] / p1["vol"] if p1["vol"] > 0 else 1.0
            score = 52.0
            score += 15.0 if strong else 0.0
            score += min(13.0, max(0.0, (1.5 - vol_ratio) * 10.0))  # 缩量整理更佳
            return Signal(
                score,
                f"昨日近似首板涨停（{p1['pct_chg']:+.2f}%收最高），今日{p0['pct_chg']:+.2f}%"
                f"{'红盘承接' if strong else '横盘整理'}，量比(对昨日){vol_ratio:.2f}（近似判定）",
            )
        return _no_data(
            f"近2日无近似涨停（昨{p1['pct_chg']:+.2f}%，今{p0['pct_chg']:+.2f}%），无情绪信号"
        )


@register
class MainForceInflow(StrategyBase):
    """主力大单净流入；无 moneyflow 权限时用"放量上涨 + OBV 上行"近似（上限 70 分）。"""

    name = "main_force_inflow"
    desc = "主力大单净流入；无权限时以放量上涨+OBV近似"
    category = "资金"
    asset_types = ("stock", "etf")
    APPROX_CAP = 70.0

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 25:
            return _no_data(f"数据不足（需≥25行，实际{0 if df is None else len(df)}行），无法判断主力流向")
        d = df.copy()
        mf = (ctx or {}).get("moneyflow")
        if isinstance(mf, pd.DataFrame) and len(mf) > 0:
            row = mf.iloc[-1]
            if "net_mf_amount" in mf.columns:
                net = float(row["net_mf_amount"])  # 万元
            elif {"buy_lg_amount", "sell_lg_amount", "buy_elg_amount", "sell_elg_amount"} <= set(mf.columns):
                net = float(row["buy_lg_amount"] + row["buy_elg_amount"] - row["sell_lg_amount"] - row["sell_elg_amount"])
            else:
                return _no_data("moneyflow 缺少大单净额字段，无法计算主力净流入")
            amt_now = d["amount"].iloc[-1] / 10.0  # 千元 → 万元
            net_ratio = net / amt_now * 100 if amt_now > 0 else 0.0
            if net <= 0:
                return _no_data(f"主力大单净流出{net:.0f}万元（占比{net_ratio:.1f}%），无信号")
            score = 55.0 + min(35.0, net_ratio * 2.0)
            if d["pct_chg"].iloc[-1] > 0:
                score += 8.0
            return Signal(
                score,
                f"主力大单净流入{net:.0f}万元，占成交额{net_ratio:.1f}%，"
                f"当日{d['pct_chg'].iloc[-1]:+.2f}%，资金驱动",
            )
        # ---- 降级：量价近似 ----
        v5 = vol_ma(d["vol"], 5).iloc[-1]
        v20 = vol_ma(d["vol"], 20).iloc[-1]
        vol_ratio = v5 / v20 if v20 > 0 else 1.0
        obv = _obv(d)
        obv_up = obv.iloc[-1] > obv.iloc[-6]      # OBV 近5日上行
        up_days = int((d["pct_chg"].iloc[-5:] > 0).sum())
        pct_now = d["pct_chg"].iloc[-1]
        if not (obv_up and vol_ratio > 1.1 and up_days >= 3):
            return _no_data(
                f"近似主力流入不成立：量比(5/20日){vol_ratio:.2f}，近5日{up_days}天上涨，"
                f"OBV{'上行' if obv_up else '下行'}（近似），无信号"
            )
        score = min(self.APPROX_CAP, 45.0 + (vol_ratio - 1.0) * 20.0 + up_days * 3.0)
        return Signal(
            score,
            f"近似主力流入（无moneyflow权限，量价近似）：放量上涨，量比{vol_ratio:.2f}，"
            f"近5日{up_days}天收阳，今日{pct_now:+.2f}%，OBV上行（近似，上限{self.APPROX_CAP:.0f}分）",
        )


@register
class HotMoneySeat(StrategyBase):
    """龙虎榜游资席位净买入；无 top_list 权限时用量价异动近似（上限 60 分）。"""

    name = "hot_money_seat"
    desc = "龙虎榜知名游资席位净买入；无权限时以量价异动近似"
    category = "资金"
    asset_types = ("stock", "etf")
    APPROX_CAP = 60.0

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 25:
            return _no_data(f"数据不足（需≥25行，实际{0 if df is None else len(df)}行），无法判断游资动向")
        d = df.copy()
        tl = (ctx or {}).get("top_list")
        if isinstance(tl, pd.DataFrame) and len(tl) > 0:
            row = tl.iloc[-1]
            net = float(row.get("net_amount", 0.0) or 0.0)       # 龙虎榜净买入额（元）
            net_rate = float(row.get("net_rate", 0.0) or 0.0)    # 净买额占成交比 %
            reason_txt = str(row.get("reason", "龙虎榜"))
            if net <= 0:
                return _no_data(f"龙虎榜席位净卖出{net:.0f}元（{reason_txt}），无信号")
            score = 60.0 + min(30.0, max(0.0, net_rate) * 3.0)
            if d["pct_chg"].iloc[-1] > 3:
                score += 8.0
            return Signal(
                score,
                f"龙虎榜上游资净买入{net / 1e4:.0f}万元（净买率{net_rate:.2f}%，上榜原因：{reason_txt}），"
                f"当日{d['pct_chg'].iloc[-1]:+.2f}%",
            )
        # ---- 降级：量价异动近似 ----
        v20 = vol_ma(d["vol"], 20).iloc[-1]
        pct_now = d["pct_chg"].iloc[-1]
        vol_ratio = d["vol"].iloc[-1] / v20 if v20 > 0 else 1.0
        abnormal = pct_now >= 5.0 and vol_ratio >= 2.0
        if not abnormal:
            return _no_data(
                f"无量价异动：今日{pct_now:+.2f}%，量比(对20日){vol_ratio:.2f}"
                f"（无龙虎榜权限，近似口径需涨幅≥5%且量比≥2），无信号"
            )
        score = min(self.APPROX_CAP, 40.0 + (vol_ratio - 2.0) * 8.0 + pct_now)
        return Signal(
            score,
            f"近似游资异动（无top_list权限，量价近似）：今日{pct_now:+.2f}%，"
            f"量比{vol_ratio:.2f}倍巨量拉升，疑似席位资金介入（近似，上限{self.APPROX_CAP:.0f}分）",
        )


@register
class SteadyDividend(StrategyBase):
    """低波稳健型：低波动、回撤小、价格在 60 日线上方的蓝筹/ETF 打底配置。"""

    name = "steady_dividend"
    desc = "低波动+低回撤+站稳60日线的稳健蓝筹/ETF，适合打底仓"
    category = "资金"
    asset_types = ("stock", "etf")

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < 70:
            return _no_data(f"数据不足（需≥70行，实际{0 if df is None else len(df)}行），无法评估波动与回撤")
        d = df.copy()
        close = d["close"]
        pct = d["pct_chg"].iloc[-60:]
        vol_daily = float(pct.std())                          # 日波动率 %
        vol_ann = vol_daily * np.sqrt(252)
        m60 = ma(close, 60).iloc[-1]
        # 近 120 日（或全部）最大回撤
        win = close.iloc[-120:]
        drawdown = (win / win.cummax() - 1.0).min() * 100
        amt20 = d["amount"].iloc[-20:].mean() / 1e5           # 千元 → 亿元
        above60 = close.iloc[-1] > m60
        score = 30.0
        score += max(0.0, (2.0 - vol_daily) * 18.0)           # 日波动<1%约+18，<2%线性递减
        score += max(0.0, (drawdown + 20.0))                  # 回撤越小加分（-20%为0分）
        score += 12.0 if above60 else -10.0
        score += 8.0 if amt20 >= 1.0 else 0.0                 # 流动性及格
        ret20 = close.iloc[-1] / close.iloc[-21] - 1.0 if len(close) > 21 else 0.0
        if ret20 < -0.05:
            score -= 12.0                                     # 稳健策略不追下跌中的票
        if score < 30.0:
            return _no_data(
                f"稳健度不足：年化波动{vol_ann:.1f}%，近120日最大回撤{drawdown:.1f}%，"
                f"{'站上' if above60 else '跌破'}60日线，无信号"
            )
        return Signal(
            score,
            f"低波稳健：日波动{vol_daily:.2f}%（年化{vol_ann:.1f}%），近120日最大回撤{drawdown:.1f}%，"
            f"现价{close.iloc[-1]:.2f}{'站上' if above60 else '跌破'}60日线{m60:.2f}，"
            f"20日日均成交额{amt20:.2f}亿元",
        )


@register
class MomentumRotation(StrategyBase):
    """20 日动量轮动：股/ETF 通用，跟随中期相对强势。"""

    name = "momentum_rotation"
    desc = "20日动量为正且温和时跟随，动量过热则降分（股/ETF通用）"
    category = "资金"
    asset_types = ("stock", "etf")

    MOM_N = 20

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < self.MOM_N + 25:
            return _no_data(
                f"数据不足（需≥{self.MOM_N + 25}行，实际{0 if df is None else len(df)}行），无法计算20日动量"
            )
        d = df.copy()
        close = d["close"]
        mom = close.iloc[-1] / close.iloc[-self.MOM_N - 1] - 1.0   # 20 日动量
        mom60 = close.iloc[-1] / close.iloc[-61] - 1.0 if len(close) > 61 else mom
        if mom <= 0:
            return _no_data(f"20日动量{mom * 100:+.2f}%为负，非强势标的，无信号")
        score = 45.0
        if mom <= 0.15:
            score += mom / 0.15 * 30.0            # 0~15% 线性加分，温和强势最佳
        elif mom <= 0.30:
            score += 30.0 - (mom - 0.15) / 0.15 * 12.0   # 过热缓慢降分
        else:
            score += 8.0                          # 暴涨透支，仅保底
        score += 8.0 if mom60 > 0 else -5.0       # 中期趋势配合
        m20 = ma(close, 20).iloc[-1]
        score += 7.0 if close.iloc[-1] > m20 else -5.0
        return Signal(
            score,
            f"20日动量{mom * 100:+.2f}%（60日{mom60 * 100:+.2f}%），现价{close.iloc[-1]:.2f}"
            f"{'在' if close.iloc[-1] > m20 else '跌破'}20日线{m20:.2f}，"
            f"{'温和走强' if mom <= 0.15 else '动量偏热'}",
        )
