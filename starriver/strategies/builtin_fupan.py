"""缠论复盘策略（1 个）：把用户历年个股复盘经验固化为可计算的多周期共振买点。

策略名：chan_fupan（缠论复盘·多周期共振）

经验来源（个股复盘总览：经验股 / 交易复盘 / 遗漏个股 / 技术不够个股）归纳：
1. 大级别定方向，次级别定买点——「周线背驰1买上 + 次龙门3买/次登高3买」是最高效组合；
   月线3买作支撑时次之；日线单独买点成功率明显更低。
2. 中枢要「干净、整齐」：次级别中枢幅度尽量 <20%（最多不超过 25%~28%），
   中枢内下跌需连续、不墨迹，且缩量见底。
3. 脱离左侧成本区、上方无长期套牢区；已走完明显主升浪的不做。
4. 均线是辅助不是教条：回踩 MA20 不有效跌破最易直接起涨；
   回踩 MA60/MA120 往往需要次级别买点配合；确认反转阳线即可介入，不必等突破 MA20。
5. 辅助 K 线预兆起涨：N 只乌鸦、双探 K 线、3 只喜鹊、极致缩量、
   跳空不回补、河堤崩溃（大阴后次日大涨）、确定 K 线。
6. 排雷红线（复盘里反复出现的失败原因）：一字板上涨不买；连续 2 个跌停不幻想；
   墨迹、K 线乱、左侧套牢多的不买；不背驰不做（次级别背驰是走出来的，不是幻想出来的）。

实现：
- 周线（resample W）跑笔+MACD面积背驰，判定「大级别买点/上升途中/破位」；
- 日线跑笔构建次级别中枢，评估中枢幅度与缩量质量；
- 日线评估回踩 MA20/MA60、辅助 K 线预兆、排雷红线；
- 多档加权合成 0~100 分，理由里逐项写出判断依据与关键数值。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..factors import chan_bi, ma, macd, vol_ma
from .base import Signal, StrategyBase, register


def _no_data(reason: str) -> Signal:
    return Signal(0.0, reason)


def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """日线降采样为周线（缠论大级别：周线背驰1买/周线3买）。

    返回 date/open/high/low/close/vol/amount/pct_chg，按时间升序。

    实现说明：语义**等价于**
        df.resample("W").agg({open:"first", high:"max", low:"min",
                              close:"last", vol:"sum", amount:"sum"})
          .dropna(subset=["close"]).reset_index()
    （W-SUN，closed/label 均为 right），但改用 numpy 手工按「周结束日」分桶。

    为什么不用 pandas 的 resample：回测里每只票每 240 个交易日都要重算一次周线，
    而 resample 每次都重建 binner / date_range、再走多层 agg 派发 —— 实测这套
    **机械开销**占本策略总耗时的 60%（`chan_fupan` 又是全部策略里最贵的一个，
    约占回测总耗时的 1/3）。分桶结果逐行一致，`test_to_weekly_matches_resample`
    会拿参考实现做等价性断言。
    """
    cols = ["date", "open", "high", "low", "close", "vol", "amount", "pct_chg"]
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=cols)
    dates = pd.to_datetime(df["date"]).to_numpy()
    # 每个交易日所属的「周结束日」（周日）：date + (6 - weekday) 天
    weekday = pd.DatetimeIndex(dates).weekday.to_numpy()
    week_end = dates + (6 - weekday).astype("timedelta64[D]").astype(
        "timedelta64[ns]")
    uniq, starts = np.unique(week_end, return_index=True)
    bounds = np.append(starts, len(week_end))

    def _col(name):
        if name not in df.columns:
            return None
        return df[name].to_numpy(dtype=float)

    open_ = _col("open")
    high = _col("high")
    low = _col("low")
    close = _col("close")
    vol = _col("vol")
    amount = _col("amount")

    def _first(arr):
        return arr[starts] if arr is not None else np.zeros(len(uniq))

    def _last(arr):
        return arr[bounds[1:] - 1] if arr is not None else np.zeros(len(uniq))

    def _reduce(func, arr):
        return func.reduceat(arr, starts) if arr is not None else \
            np.zeros(len(uniq))

    out = pd.DataFrame({
        "date": pd.DatetimeIndex(uniq).strftime("%Y%m%d"),
        "open": _first(open_),
        "high": _reduce(np.maximum, high),
        "low": _reduce(np.minimum, low),
        "close": _last(close),
    })
    if vol is not None:
        out["vol"] = _reduce(np.add, vol)
    if amount is not None:
        out["amount"] = _reduce(np.add, amount)
    if len(out) > 1:
        out["pct_chg"] = out["close"].pct_change() * 100.0
    return out


def _neg_area(hist: pd.Series, i0: int, i1: int) -> float:
    """MACD 绿柱（负值）面积绝对值，用于比较两段下跌的力度。"""
    if i1 <= i0 or i0 < 0 or i1 > len(hist):
        return 0.0
    return float(hist.iloc[i0:i1 + 1].clip(upper=0).abs().sum())


def level_buy_state(dfx: pd.DataFrame, min_pens: int = 4):
    """判定某一级别（周线/日线）的买点状态。

    返回 (state, detail, diverge_ratio)：
    - state: "diverge_bottom" 背驰一买｜"plain_bottom" 无背驰底（盘背/不背驰见底）
             "pullback_up" 上升途中回踩｜"rising" 上升途中｜"broken" 破位/下跌中
    - detail: 中文描述（含关键数值）
    - diverge_ratio: 本段下跌 MACD 面积 / 前段下跌面积（<1 表示力度衰竭）
    """
    pens = chan_bi(dfx)
    if len(pens) < min_pens:
        return "unknown", f"笔端点不足({len(pens)}个)", 1.0

    hist = macd(dfx["close"])["hist"]
    last = pens[-1]
    n = len(dfx)

    # 末端为底 → 考察一买（背驰 / 盘背）
    if last[2] == -1 and len(pens) >= 5:
        b_now, t_prev = pens[-1], pens[-2]
        b_prev, t_prev2 = pens[-3], pens[-4]
        # 两段下跌：t_prev2→b_prev（前段），t_prev→b_now（本段）
        area_prev = _neg_area(hist, t_prev2[0], b_prev[0])
        area_now = _neg_area(hist, t_prev[0], b_now[0])
        ratio = (area_now / area_prev) if area_prev > 0 else 1.0
        age = n - 1 - b_now[0]
        new_low = b_now[1] < b_prev[1]
        if new_low and area_prev > 0 and ratio < 0.85:
            return ("diverge_bottom",
                    f"末端底分型{cur_price(b_now)}创新低且MACD面积由{area_prev:.2f}缩至{area_now:.2f}"
                    f"（{ratio:.0%}，力度衰竭），距今{age}根",
                    ratio)
        if age <= 8:
            return ("plain_bottom",
                    f"末端底分型{cur_price(b_now)}已确立但无背驰（盘背/不背驰见底），距今{age}根",
                    ratio)

    # 末端为顶或结构不满足一买 → 判断是上升途中还是破位
    closes = dfx["close"]
    m20 = ma(closes, 20)
    m60 = ma(closes, 60)
    c = float(closes.iloc[-1])
    if len(closes) > 60 and not np.isnan(m60.iloc[-1]):
        above60 = c > m60.iloc[-1]
        above20 = c > m20.iloc[-1] if not np.isnan(m20.iloc[-1]) else False
        if above60 and above20:
            return "rising", f"价{c:.2f}站上周/中均线（上升途中）", 1.0
        if above60 and not above20:
            return "pullback_up", f"价{c:.2f}在MA60上方回踩MA20（上升途中回踩）", 1.0
        return "broken", f"价{c:.2f}跌破MA60（{m60.iloc[-1]:.2f}），破位/下跌中", 1.0
    return "unknown", "均线数据不足", 1.0


def cur_price(p) -> str:
    return f"({p[1]:.2f})"


def zhongshu_quality(df: pd.DataFrame):
    """评估日线（次级别）中枢质量：幅度越窄越"干净"，缩量见底越标准。

    返回 (amp_pct|None, shrink, detail)。
    """
    pens = chan_bi(df)
    if len(pens) < 5:
        return None, False, "笔端点不足，无法构建次级别中枢"
    seg = pens[-5:]
    lows, highs = [], []
    for i in range(len(seg) - 1):
        lo, hi = sorted((seg[i][1], seg[i + 1][1]))
        lows.append(lo)
        highs.append(hi)
    zd = max(lows[:3])
    zg = min(highs[:3])
    if zd >= zg:
        return None, False, f"前三笔无重叠（无次级别中枢）"
    amp = (zg - zd) / zd * 100.0
    v5 = vol_ma(df["vol"], 5).iloc[-1]
    v20 = vol_ma(df["vol"], 20).iloc[-1]
    shrink = (v20 > 0 and v5 < v20 * 0.85)
    return amp, shrink, f"次级别中枢[{zd:.2f},{zg:.2f}]，幅度{amp:.1f}%，量能{'阶梯缩量' if shrink else '未明显缩量'}"


def _limit_up_count(df: pd.DataFrame, n: int = 10) -> int:
    """近 n 日一字板（涨停且开高低收四价合一）数量——复盘红线：一字板上涨不买。"""
    tail = df.tail(n)
    cnt = 0
    for _, r in tail.iterrows():
        o, h, l, c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
        pct = float(r.get("pct_chg", 0) or 0)
        if pct >= 9.0 and abs(h - l) < 1e-6 and abs(o - c) < 1e-6:
            cnt += 1
    return cnt


def _limit_down_streak(df: pd.DataFrame, n: int = 5) -> int:
    """近 n 日连续跌停天数——复盘红线：连续 2 个跌停不要幻想。"""
    tail = df.tail(n)
    streak = 0
    for _, r in tail.iterrows():
        pct = float(r.get("pct_chg", 0) or 0)
        if pct <= -9.0:
            streak += 1
        else:
            streak = 0
    return streak


def _crows(df: pd.DataFrame) -> tuple[int, bool]:
    """N 只乌鸦：连续阴线且成交量递减（缩量洗盘，常是最后一跌）。"""
    n = len(df)
    if n < 5:
        return 0, False
    vols = df["vol"].astype(float)
    streak, shrink = 0, True
    for k in range(1, 5):
        i = n - k
        if i < 1:
            break
        row = df.iloc[i]
        if float(row["close"]) < float(row["open"]):
            streak += 1
            if vols.iloc[i] > vols.iloc[i - 1]:
                shrink = False
        else:
            break
    return streak, (streak >= 3 and shrink)


def _magpies(df: pd.DataFrame) -> bool:
    """3 只喜鹊：连续 3 根缩量阳线（与 3 只乌鸦相反，常预示第 2 天变盘）。"""
    n = len(df)
    if n < 4:
        return False
    vols = df["vol"].astype(float)
    for k in range(1, 4):
        i = n - k
        if i < 1:
            return False
        row = df.iloc[i]
        if float(row["close"]) <= float(row["open"]) or vols.iloc[i] > vols.iloc[i - 1]:
            return False
    return True


def _double_probe(df: pd.DataFrame) -> bool:
    """双探 K 线：两根相邻小实体 K 线带一上一下长影线，常预示次日变盘。"""
    if len(df) < 3:
        return False
    a, b = df.iloc[-2], df.iloc[-1]
    def shadow(row):
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        body = max(abs(c - o), 1e-9)
        up = h - max(o, c)
        dn = min(o, c) - l
        return body, up, dn
    b1, u1, d1 = shadow(a)
    b2, u2, d2 = shadow(b)
    small = (b1 < (a["high"] - a["low"]) * 0.45) and (b2 < (b["high"] - b["low"]) * 0.45)
    cross = (u1 > b1 and d2 > b2) or (d1 > b1 and u2 > b2)
    return bool(small and cross)


def _gap_unfilled(df: pd.DataFrame, lookback: int = 12) -> bool:
    """跳空不回补：近 lookback 日出现向上跳空，且此后最低价未回补缺口。"""
    n = len(df)
    if n < lookback + 2:
        return False
    for i in range(n - lookback, n - 1):
        if i < 1:
            continue
        prev_high = float(df["high"].iloc[i - 1])
        cur_low = float(df["low"].iloc[i])
        if cur_low > prev_high:
            after = df["low"].iloc[i + 1:]
            if after.empty or float(after.min()) > prev_high:
                return True
    return False


def _thin_volume(df: pd.DataFrame) -> tuple[float, bool]:
    """买点位置极致缩量（常预示涨停 K 线反转）。返回 (量比, 是否极致缩量)。"""
    v20 = vol_ma(df["vol"], 20).iloc[-1]
    v = float(df["vol"].iloc[-1])
    ratio = v / v20 if v20 > 0 else 1.0
    return ratio, bool(ratio < 0.55)


def _reversal_yang(df: pd.DataFrame) -> bool:
    """反转阳线 / 确定 K 线：近 2 日出现放量中阳收复前一日阴线实体。"""
    if len(df) < 2:
        return False
    prev, cur = df.iloc[-2], df.iloc[-1]
    prev_bear = float(prev["close"]) < float(prev["open"])
    cur_bull = float(cur["close"]) > float(cur["open"])
    recover = float(cur["close"]) > (float(prev["open"]) + float(prev["close"])) / 2.0
    return bool(prev_bear and cur_bull and recover)


@register
class ChanFupan(StrategyBase):
    """缠论复盘·多周期共振：周线定级别 + 日线次级别买点 + 辅助K线预兆 + 排雷。"""

    name = "chan_fupan"
    desc = "缠论复盘：周线背驰一买+次日级别3买共振，含中枢质量/回踩均线/辅助K线/排雷"
    category = "复盘"
    weight = 1.6                    # 复盘经验权重略高于普通策略
    asset_types = ("stock",)        # 个股复盘经验，不适用于 ETF

    MIN_BARS = 120

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < self.MIN_BARS:
            return _no_data(
                f"数据不足（需≥{self.MIN_BARS}行日线，实际{0 if df is None else len(df)}行），"
                f"无法做周线+日线多周期判定"
            )
        d = df.copy()
        close = d["close"].astype(float)
        c = float(close.iloc[-1])

        # ---------------- 0. 排雷红线（优先，命中直接淘汰）----------------
        yizi = _limit_up_count(d)
        if yizi >= 1:
            return _no_data(f"排雷：近10日出现{yizi}个一字板，一字板上涨不做")
        ld = _limit_down_streak(d)
        if ld >= 2:
            return _no_data(f"排雷：出现连续{ld}个跌停，不幻想反弹")
        ret60 = c / float(close.iloc[-61]) - 1.0 if len(close) > 61 else 0.0
        if ret60 > 0.60:
            return _no_data(f"排雷：近60日已涨{ret60*100:.0f}%，主升浪已走完，不追")

        # ---------------- 1. 大级别（周线）定位 ----------------
        wk = to_weekly(d)
        wstate, wdetail, wratio = level_buy_state(wk)
        if wstate == "broken":
            return _no_data(f"周线{wdetail}，大级别破位，无买点")
        if wstate == "unknown":
            return _no_data(f"周线{wdetail}，无法判定大级别位置")
        if wstate == "diverge_bottom":
            big = 30.0
        elif wstate == "plain_bottom":
            big = 16.0
        elif wstate == "pullback_up":
            big = 22.0
        else:                       # rising
            big = 8.0

        # ---------------- 2. 次级别中枢质量 ----------------
        amp, shrink, zdetail = zhongshu_quality(d)
        if amp is None:
            mid = 5.0
        elif amp <= 20.0:
            mid = 15.0
        elif amp <= 28.0:
            mid = 10.0
        elif amp <= 33.0:
            mid = 5.0
        else:
            mid = 0.0
        if shrink:
            mid += 3.0

        # ---------------- 3. 回踩均线（MA20/MA60）----------------
        m20 = ma(close, 20)
        m60 = ma(close, 60)
        mv20, mv60 = m20.iloc[-1], m60.iloc[-1]
        if np.isnan(mv20) or np.isnan(mv60):
            return _no_data("MA20/MA60 数据不足，无法判定回踩位置")
        low_p = float(d["low"].iloc[-1])
        dist20 = (c - mv20) / mv20 * 100.0
        dist60 = (c - mv60) / mv60 * 100.0
        touch20 = abs(low_p - mv20) / mv20 <= 0.02
        touch60 = abs(low_p - mv60) / mv60 <= 0.02
        above20, above60 = c > mv20, c > mv60
        if above20 and touch20:
            ma_part, ma_note = 20.0, f"回踩MA20({mv20:.2f})未破，现价{c:.2f}（{dist20:+.1f}%）"
        elif above60 and touch60:
            ma_part, ma_note = 15.0, f"回踩MA60({mv60:.2f})未破，现价{c:.2f}（{dist60:+.1f}%）"
        elif above20:
            ma_part, ma_note = 12.0, f"站上MA20({mv20:.2f})，距MA20 {dist20:+.1f}%"
        elif above60:
            ma_part, ma_note = 6.0, f"跌破MA20但仍守MA60({mv60:.2f})，{dist20:+.1f}%，需次级别确认"
        else:
            ma_part, ma_note = -8.0, f"有效跌破MA60({mv60:.2f})，{dist60:+.1f}%，需先修复"

        # ---------------- 4. 辅助 K 线预兆 ----------------
        pre, pre_notes = 0.0, []
        crows, crows_ok = _crows(d)
        if crows_ok:
            pre += 8.0
            pre_notes.append(f"{crows}只乌鸦(缩量)")
        vratio, thin = _thin_volume(d)
        if thin:
            pre += 8.0
            pre_notes.append(f"极致缩量(量比{vratio:.2f})")
        if _gap_unfilled(d):
            pre += 6.0
            pre_notes.append("跳空未回补")
        if _double_probe(d):
            pre += 6.0
            pre_notes.append("双探K线")
        if _magpies(d):
            pre += 5.0
            pre_notes.append("3只喜鹊")
        if _reversal_yang(d):
            pre += 8.0
            pre_notes.append("反转阳线")
        pre = min(pre, 22.0)

        # ---------------- 5. 上方空间：脱离成本区、无长期套牢 ----------------
        hi120 = float(d["high"].tail(120).max())
        room = (hi120 - c) / c * 100.0
        if room <= 3.0:
            space, space_note = -6.0, f"上方120日高点{hi120:.2f}仅{room:.1f}%空间，套牢区压顶"
        elif room >= 40.0:
            space, space_note = 6.0, f"上方空间充足（距120日高点{room:.0f}%）"
        else:
            space, space_note = 2.0, f"上方空间{room:.0f}%"

        # ---------------- 合成 ----------------
        base = big + mid + ma_part + pre + space
        # 共振加成：大级别背驰底 + 日线站上MA20 + 有辅助K线 → 才重仓
        resonance = (wstate in ("diverge_bottom", "pullback_up")
                     and above20 and pre >= 8.0)
        if resonance:
            base += 10.0
        # 大级别上升途中 + 中枢过大（>33%）→ 容易背驰，减分
        if wstate == "rising" and amp is not None and amp > 33.0:
            base -= 8.0

        score = float(max(0.0, min(100.0, base)))
        if score < 30.0:
            return _no_data(
                f"共振不足（大级{big:.0f}/中枢{mid:.0f}/均线{ma_part:.0f}/预兆{pre:.0f}/空间{space:.0f}"
                f"={base:.0f}分<30）：周线{wstate}｜{zdetail}｜{ma_note}"
            )

        level = "周线级" if wstate == "diverge_bottom" else "日线级"
        days = 15 if level == "周线级" else 7
        target = 15.0 if level == "周线级" else 8.0
        reason = (
            f"【{level}】周线{wstate}（{wdetail}"
            + (f"，面积比{wratio:.0%}" if wstate == "diverge_bottom" else "") + "）；"
            f"{zdetail}；{ma_note}；"
            + (f"预兆：{'、'.join(pre_notes)}；" if pre_notes else "无明显辅助K线；")
            + f"{space_note}"
            + ("；★多周期共振（可重点跟踪）" if resonance else "")
            + f"｜合计{score:.0f}分"
        )
        return Signal(score, reason, holding_days=days, profit_target_pct=target)
