"""机构操作法（1 个）：把「机构坐庄全流程」拆成可观测的量价痕迹，用于跟庄与避庄。

策略名：inst_trace（机构痕迹·低位吸筹识别与派发排雷）

材料来源：用户提供的《机构操作法》。原文完整描述了机构操作一只股票的全过程
（选票 → 拜票 → 砸盘吸筹 → 散布消息 → 拉升派发 → 规避监管），并给出针对不同
投资者类型的应对方式。其中真正能落到公开日线数据上的只有「痕迹」这一层：
无论吸筹还是派发，都必然在 K 线形态、量能与影线分布上留下可统计的特征。

本策略只做痕迹识别，不推断、也不涉及任何操纵行为，把原文各阶段映射为可计算特征：

1. 砸盘吸筹：原文「连跌数天后猛然大涨，次日低开」「逐步用单托底」
   「边托边砸、高抛低吸、大幅度振荡」「长时间低位横盘，业绩不配合让散户恐惧」
   → 低位 + 宽幅箱体震荡（振幅大而净位移小，说明反复换手却不推高价格）
     + 长下影（托底）与长上影（高抛）并存 + 量能沉淀；
2. 洗盘：「快速下杀不破关键位、缩量见底」→ 近 12 日出现下杀后收回，
   且期间未放量、当前守住 MA20 或 60 日箱底；
3. 拉升初期：「拉起来毫不费力，也无需多大成本」→ 缩量上行，
   或放量突破 60 日箱体上沿（突破型）；
4. 派发（红线）：「在高位逐步减仓」「第二天冲高回落，第三天猛然下跌」「长上影」
   → 高位 + 放量滞涨 / 冲高回落密集 → 一票否决（避庄是本策略的核心价值之一）；
5. 原文点名的失败模式（一字板、连续跌停、短期暴涨后接盘）沿用既有排雷口径。

局限：痕迹识别是概率判断，主力行为无法被确证，也无法区分「机构吸筹」与
「无人问津的长期阴跌」。本策略仅用于研究，不构成任何投资建议。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..factors import ma, vol_ma
from .base import Signal, StrategyBase, register


def _no_data(reason: str) -> Signal:
    return Signal(0.0, reason)


# ---------------------------------------------------------------- 排雷（红线）

def _limit_up_count(df: pd.DataFrame, n: int = 10) -> int:
    """近 n 日一字板（涨停且开高低收四价合一）数量——一字板上涨不做。"""
    cnt = 0
    for _, r in df.tail(n).iterrows():
        o, h, l, c = (float(r["open"]), float(r["high"]),
                      float(r["low"]), float(r["close"]))
        pct = float(r.get("pct_chg", 0) or 0)
        if pct >= 9.0 and abs(h - l) < 1e-6 and abs(o - c) < 1e-6:
            cnt += 1
    return cnt


def _limit_down_streak(df: pd.DataFrame, n: int = 5) -> int:
    """近 n 日连续跌停天数——连续 2 个跌停不幻想反弹。"""
    streak = 0
    for _, r in df.tail(n).iterrows():
        if float(r.get("pct_chg", 0) or 0) <= -9.0:
            streak += 1
        else:
            streak = 0
    return streak


# ---------------------------------------------------------------- 痕迹特征

def _pos_in_range(d: pd.DataFrame, n: int = 250):
    """现价在近 n 日高低区间中的相对位置（0=区间最低，1=区间最高）。

    返回 (位置, 区间高点, 区间低点, 实际窗口长度)。
    """
    win = min(n, len(d))
    tail = d.tail(win)
    hi = float(tail["high"].max())
    lo = float(tail["low"].min())
    c = float(d["close"].iloc[-1])
    if hi <= lo:
        return 0.5, hi, lo, win
    return (c - lo) / (hi - lo), hi, lo, win


def _shadow_stats(d: pd.DataFrame, n: int = 40):
    """近 n 日长下影（托底）与长上影（高抛）的出现频率。

    长下影：下影 ≥ 实体，且 ≥ 全幅的 45%；长上影同理。两者同时高频出现，
    正对应原文「边托边砸、高抛低吸」。
    """
    dn = up = total = 0
    for _, r in d.tail(n).iterrows():
        o, h, l, c = (float(r["open"]), float(r["high"]),
                      float(r["low"]), float(r["close"]))
        rng = h - l
        if rng <= 0:
            continue
        total += 1
        body = abs(c - o)
        if (min(o, c) - l) >= max(body, rng * 0.45):
            dn += 1
        if (h - max(o, c)) >= max(body, rng * 0.45):
            up += 1
    if total == 0:
        return 0.0, 0.0
    return dn / total, up / total


def _box(d: pd.DataFrame, n: int = 60):
    """近 n 日箱体特征：振幅、净位移、震荡比（振幅/净位移）。"""
    tail = d.tail(n)
    hi = float(tail["high"].max())
    lo = float(tail["low"].min())
    first = float(tail["close"].iloc[0])
    last = float(tail["close"].iloc[-1])
    if lo <= 0 or first <= 0:
        return 0.0, 0.0, 0.0
    amp = (hi - lo) / lo
    net = abs(last - first) / first
    return amp, net, amp / (net + 0.02)


def _vol_phase(d: pd.DataFrame) -> float:
    """量能阶段：近 20 日均量 / 之前 60 日均量（<1 沉淀，>1 放大）。"""
    v = d["vol"].astype(float)
    if len(v) < 90:
        return 1.0
    v20 = float(v.tail(20).mean())
    base = float(v.iloc[-80:-20].mean())
    return v20 / base if base > 0 else 1.0


def _shakeout_done(d: pd.DataFrame):
    """洗盘结束：先有一次真实下杀，再缩量收回并守住 MA20/箱底。

    只有「下杀后收回」才算洗盘；单边上涨过程中的小影线不算。
    下杀判定：近 12 日内出现单日跌幅 ≤ -3.5%，或自近 20 日高点回撤 ≥ 8%。
    """
    if len(d) < 70:
        return False, ""
    tail = d.tail(12)
    m20 = float(ma(d["close"], 20).iloc[-1])
    c = float(d["close"].iloc[-1])
    box_lo = float(d["low"].tail(60).min())
    hi20 = float(d["high"].tail(20).max())
    drop_lo = float(d["low"].tail(12).min())
    drawdown = (hi20 - drop_lo) / hi20 if hi20 > 0 else 0.0
    big_drop_days = int((tail["pct_chg"].astype(float) <= -3.5).sum())
    if big_drop_days == 0 and drawdown < 0.08:
        return False, ""                      # 压根没下杀，谈不上洗盘结束
    # 收回：重新站上 MA20，或已回到 20 日高点 3% 以内
    recovered = ((not np.isnan(m20)) and c > m20) or (hi20 > 0 and c >= hi20 * 0.97)
    hold_box = box_lo > 0 and (c - box_lo) / box_lo > 0.03
    quiet = float(tail["vol"].mean()) < float(vol_ma(d["vol"], 20).iloc[-1]) * 1.15
    if recovered and hold_box and quiet:
        return True, (f"下杀{drawdown:.0%}后缩量收回"
                      f"（{'站回MA20' if c > m20 else '回到20日高点附近'}，未放量）")
    return False, ""


def _markup_start(d: pd.DataFrame, n: int = 60):
    """拉升初期：今日放量突破近 n 日（不含今日）箱体上沿。"""
    if len(d) < n + 5:
        return False, ""
    prior_hi = float(d["high"].iloc[-(n + 1):-1].max())
    c = float(d["close"].iloc[-1])
    v20 = float(vol_ma(d["vol"], 20).iloc[-1])
    vr = float(d["vol"].iloc[-1]) / v20 if v20 > 0 else 1.0
    if prior_hi > 0 and c > prior_hi and vr >= 1.4:
        return True, f"放量突破60日箱体上沿{prior_hi:.2f}（量比{vr:.2f}）"
    return False, ""


def _distribution(d: pd.DataFrame):
    """派发痕迹（红线）：高位放量滞涨 / 冲高回落密集。"""
    pos, _hi, _lo, _win = _pos_in_range(d, 250)
    c = float(d["close"].iloc[-1])
    v20 = float(vol_ma(d["vol"], 20).iloc[-1])
    vr = float(d["vol"].iloc[-1]) / v20 if v20 > 0 else 1.0
    ret5 = c / float(d["close"].iloc[-6]) - 1.0 if len(d) > 6 else 0.0
    if pos >= 0.75 and vr >= 1.5 and ret5 <= 0.02:
        return True, (f"高位（区间{pos:.0%}）放量滞涨：量比{vr:.2f}、"
                      f"近5日{ret5 * 100:+.1f}%")
    cnt = 0
    for _, r in d.tail(5).iterrows():
        o, h, l, cl = (float(r["open"]), float(r["high"]),
                       float(r["low"]), float(r["close"]))
        rng = h - l
        if rng <= 0:
            continue
        if (h - max(o, cl)) >= rng * 0.45 and cl < o:
            cnt += 1
    if pos >= 0.60 and cnt >= 3:
        return True, f"高位（区间{pos:.0%}）近5日{cnt}天冲高回落（长上影收阴）"
    return False, ""


@register
class InstTrace(StrategyBase):
    """机构痕迹：低位吸筹 + 洗盘结束 + 拉升初期，含高位派发排雷。"""

    name = "inst_trace"
    desc = "机构操作法：低位吸筹痕迹+洗盘结束识别，高位放量派发排雷"
    category = "机构"
    weight = 1.2                     # 材料为用户新提炼的方法，略高于常规策略
    asset_types = ("stock",)         # 描述的是个股坐庄全过程，不适用于 ETF

    MIN_BARS = 200

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        if df is None or len(df) < self.MIN_BARS:
            return _no_data(
                f"数据不足（需≥{self.MIN_BARS}行日线，实际"
                f"{0 if df is None else len(df)}行），无法识别吸筹痕迹"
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
            return _no_data(f"排雷：近60日已涨{ret60 * 100:.0f}%，主升浪已走完，不追")
        dist, dist_note = _distribution(d)
        if dist:
            return _no_data(f"排雷：{dist_note}，疑似高位派发，回避")

        # ---------------- 1. 均线结构（提前算，用于下跌中继判定）----------------
        m20 = ma(close, 20)
        m60 = ma(close, 60)
        mv20, mv60 = float(m20.iloc[-1]), float(m60.iloc[-1])
        if np.isnan(mv20) or np.isnan(mv60):
            return _no_data("MA20/MA60 数据不足，无法判定均线结构")
        ret20 = c / float(close.iloc[-21]) - 1.0 if len(close) > 21 else 0.0
        ret10 = c / float(close.iloc[-11]) - 1.0 if len(close) > 11 else 0.0
        # 下跌中继 ≠ 低位横盘吸筹：价在 MA60 下方、MA20 明显低于 MA60（真下跌趋势，
        # 而非箱体里 MA20/MA60 基本贴合）、中期明显下跌且近 20 日仍在下行 → 还没跌完。
        # 用 MA20/MA60 的间距而不是单纯「价<MA60」来区分：箱体震荡时两条均线是贴着的。
        if (c < mv60 and mv20 < mv60 * 0.97
                and ret60 <= -0.15 and ret20 <= -0.05):
            return _no_data(
                f"排雷：仍在下跌趋势（近60日{ret60 * 100:+.1f}%、近20日{ret20 * 100:+.1f}%，"
                f"现价{c:.2f}低于MA60 {mv60:.2f}且MA20({mv20:.2f})低于MA60逾3%），"
                f"属下跌中继而非低位横盘，不做"
            )

        # ---------------- 2. 低位程度（吸筹区判定）----------------
        pos, hi, lo, win = _pos_in_range(d, 250)
        # 突破型买点刚脱离低位箱体，用 20 日前的基准位置判断是否属于吸筹区
        base_close = float(close.iloc[-21]) if len(close) > 21 else c
        pos_base = (base_close - lo) / (hi - lo) if hi > lo else 0.5
        pos_ref = min(pos, pos_base)
        if pos_ref <= 0.15:
            low_part = 22.0
        elif pos_ref <= 0.30:
            low_part = 18.0
        elif pos_ref <= 0.45:
            low_part = 12.0
        elif pos_ref <= 0.60:
            low_part = 6.0
        elif pos_ref <= 0.75:
            low_part = -4.0
        else:
            low_part = -12.0
        if pos_ref <= 0.45:
            low_note = (f"现价{c:.2f}处于近{win}日区间[{lo:.2f},{hi:.2f}]的"
                        f"{pos_ref:.0%}位置（低位吸筹区）")
        elif pos_ref <= 0.60:
            low_note = (f"现价{c:.2f}处于近{win}日区间的{pos_ref:.0%}位置"
                        f"（中位，非典型吸筹区）")
        else:
            low_note = (f"现价{c:.2f}处于近{win}日区间的{pos_ref:.0%}位置"
                        f"（中高位，非吸筹区）")
        if pos > pos_ref + 0.15:
            low_note += f"；20日前仅{pos_base:.0%}（近期已脱离低位）"

        # ---------------- 2. 箱体震荡（换手充分但不推高）----------------
        amp, net, _osc = _box(d, 60)
        if amp >= 0.18 and net <= 0.12:
            box_part, box_note = 20.0, f"60日振幅{amp * 100:.0f}%而净位移仅{net * 100:.0f}%（反复换手不推高）"
        elif amp >= 0.12 and net <= 0.18:
            box_part, box_note = 13.0, f"60日振幅{amp * 100:.0f}%、净位移{net * 100:.0f}%（箱体整理）"
        elif amp >= 0.08:
            box_part, box_note = 6.0, f"60日振幅{amp * 100:.0f}%（震荡偏弱）"
        else:
            box_part, box_note = 0.0, f"60日振幅仅{amp * 100:.0f}%（窄幅无换手）"

        # ---------------- 3. 影线痕迹（托底 + 高抛）----------------
        dn_rate, up_rate = _shadow_stats(d, 40)
        trace_part = 0.0
        notes = []
        if dn_rate >= 0.20:
            trace_part += 9.0
            notes.append(f"长下影{dn_rate:.0%}(托底)")
        elif dn_rate >= 0.10:
            trace_part += 5.0
            notes.append(f"长下影{dn_rate:.0%}")
        if up_rate >= 0.20:
            trace_part += 9.0
            notes.append(f"长上影{up_rate:.0%}(高抛)")
        elif up_rate >= 0.10:
            trace_part += 5.0
            notes.append(f"长上影{up_rate:.0%}")
        trace_note = "、".join(notes) if notes else "无明显托底/高抛影线"

        # ---------------- 4. 量能阶段 ----------------
        vp = _vol_phase(d)
        if vp < 0.75:
            vol_part, vol_note = 14.0, f"量能沉淀（近20日/前60日={vp:.2f}，缩量横盘）"
        elif vp < 0.95:
            vol_part, vol_note = 9.0, f"量能温和收敛（{vp:.2f}）"
        elif vp <= 1.50:
            vol_part, vol_note = 7.0, f"量能温和放大（{vp:.2f}）"
        else:
            vol_part, vol_note = -6.0, f"量能异常放大（{vp:.2f}），需警惕派发"

        # ---------------- 5. 洗盘结束 / 拉升初期 ----------------
        phase_part, phase_note, holding, target = 0.0, "无明确洗盘结束或突破信号", 15, 15.0
        shake, shake_note = _shakeout_done(d)
        markup, markup_note = _markup_start(d)
        if markup:
            phase_part, phase_note = 16.0, markup_note
            holding, target = 20, 20.0
        elif shake:
            phase_part, phase_note = 12.0, shake_note
            holding, target = 15, 15.0

        # ---------------- 7. 均线结构（吸筹期本就常在均线下方，只看是否已止跌）----------------
        above20 = c > mv20
        ma_up = (not np.isnan(m20.iloc[-6])) and mv20 > float(m20.iloc[-6])
        low20 = float(d["low"].tail(20).min())
        still_falling = (c <= low20 * 1.005) or (c < mv60 and ret10 <= -0.08)
        if above20 and ma_up:
            ma_part, ma_note = 10.0, f"站上MA20({mv20:.2f})且20日线走平向上"
        elif above20:
            ma_part, ma_note = 6.0, f"站上MA20({mv20:.2f})"
        elif still_falling:
            ma_part, ma_note = -8.0, (f"仍在下跌（现价{c:.2f}贴近20日低点{low20:.2f}，"
                                      f"近10日{ret10 * 100:+.1f}%）")
        else:
            ma_part, ma_note = 2.0, f"在MA20({mv20:.2f})下方但已止跌横盘（吸筹期常态）"

        # ---------------- 8. 上方空间 ----------------
        room = (hi - c) / c * 100.0
        if room <= 8.0:
            space, space_note = -6.0, f"上方区间高点{hi:.2f}仅{room:.0f}%空间，套牢区压顶"
        elif room >= 40.0:
            space, space_note = 8.0, f"上方空间充足（距区间高点{room:.0f}%）"
        else:
            space, space_note = 3.0, f"上方空间{room:.0f}%"

        # ---------------- 合成 ----------------
        base = low_part + box_part + trace_part + vol_part + phase_part + ma_part + space
        # 共振：低位吸筹区 + 充分换手箱体 + 影线痕迹明显 + 已出现洗盘/突破 → 重点跟踪
        resonance = (pos_ref <= 0.45 and box_part >= 13.0
                     and trace_part >= 10.0 and phase_part >= 12.0)
        if resonance:
            base += 10.0
        # 低位 + 放量突破箱体（拉升初期）额外加成
        if markup and pos_ref <= 0.45:
            base += 6.0

        score = float(max(0.0, min(100.0, base)))
        if score < 30.0:
            return _no_data(
                f"吸筹痕迹不足（低位{low_part:.0f}/箱体{box_part:.0f}/影线{trace_part:.0f}"
                f"/量能{vol_part:.0f}/阶段{phase_part:.0f}/均线{ma_part:.0f}/空间{space:.0f}"
                f"={base:.0f}分<30）：{low_note}｜{box_note}｜{phase_note}"
            )

        level = "拉升初期" if markup else ("洗盘结束" if shake else "吸筹观察")
        reason = (
            f"【{level}】{low_note}；{box_note}；"
            f"痕迹：{trace_note}；{vol_note}；{phase_note}；{ma_note}；{space_note}"
            + ("；★吸筹共振（可重点跟踪）" if resonance else "")
            + f"｜合计{score:.0f}分"
        )
        return Signal(score, reason, holding_days=holding,
                      profit_target_pct=target)
