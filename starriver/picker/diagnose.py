"""个股诊断报告（用户输入名称/代码 → 多策略体检 + 买卖与风控建议）。

设计目标（对应用户需求）：
1. 输入股票名称或代码（如「浦发银行」「600000」「600000.SH」），自动识别标的；
2. 用系统全部内置策略逐一体检，给出「是否该买」的结论与综合分；
3. 给出**买入成本控制**：回踩买点区间 / 突破买点 / 追高上限 / 分批建仓计划；
4. 给出**卖出建议**：止损位、止盈目标、建议持仓天数、趋势/共识退出条件；
5. 给出**持仓与风险控制**：建议仓位、股数、单笔最大亏损、风险等级、风险提示。

本模块为纯计算（不依赖 GUI），便于单元测试；所有价位只使用历史数据，无未来函数。
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ..factors import atr, boll, ma, rolling_high, rolling_low

logger = logging.getLogger(__name__)

# 与 picker 保持一致的组合评分口径
_SIGNAL_FLOOR = 30.0   # 单策略 <30 分视为无信号
_SCORE_FLOOR = 60.0    # 系统买入门槛
_MIN_BARS = 30         # 诊断所需的最少 K 线

# 风格阈值
_STRONG_SCORE = 75.0   # 强买阈值
_BUY_SCORE = 60.0      # 可买阈值
_WATCH_SCORE = 45.0    # 观望阈值（低于此判为回避）

_VERDICT_LABEL = {
    "buy_strong": "建议买入（信号较强）",
    "buy": "可考虑买入",
    "watch": "暂缓 / 观望",
    "avoid": "不建议买入",
}


# ---------------------------------------------------------------- 标的识别

def resolve_target(dm, query: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """把用户输入解析为 (ts_code, name, asset_type)。

    支持三种输入：完整代码 '600000.SH'、纯数字代码 '600000'、股票名称 '浦发银行'。
    找不到返回 (None, None, None)。
    """
    q = str(query or "").strip()
    if not q:
        return None, None, None
    try:
        pool = dm.get_stock_pool()
    except Exception:  # noqa: BLE001
        logger.warning("获取股票池失败", exc_info=True)
        return None, None, None
    if pool is None or pool.empty:
        return None, None, None

    codes = pool["ts_code"].astype(str)
    # 1) 完整代码（含交易所后缀）
    if "." in q:
        m = pool[codes.str.upper() == q.upper()]
        if not m.empty:
            r = m.iloc[0]
            return str(r["ts_code"]), str(r["name"]), str(r.get("asset_type", "stock"))
    # 2) 纯数字代码：补后缀匹配
    if q.isdigit():
        cand = codes[codes.str.split(".").str[0] == q]
        if not cand.empty:
            r = pool.loc[cand.index[0]]
            return str(r["ts_code"]), str(r["name"]), str(r.get("asset_type", "stock"))
    # 3) 名称精确匹配 → 去空格包含匹配
    names = pool["name"].astype(str)
    m = pool[names.str.strip() == q]
    if m.empty:
        m = pool[names.str.contains(q, case=False, na=False, regex=False)]
    if not m.empty:
        r = m.iloc[0]
        return str(r["ts_code"]), str(r["name"]), str(r.get("asset_type", "stock"))
    return None, None, None


# ---------------------------------------------------------------- 组合评分

def _strategy_weight(st, weights: Optional[dict]) -> float:
    if weights and getattr(st, "name", None) in weights:
        try:
            w = float(weights[st.name])
        except (TypeError, ValueError):
            w = 1.0
    else:
        try:
            w = float(getattr(st, "weight", 1.0))
        except (TypeError, ValueError):
            w = 1.0
    return w if w > 0 else 0.0


def _combine(scores: list[tuple[float, float, float]]):
    """scores: [(weight, score, ...)] 仅用 weight/score。返回 (total|None, n_active, n_app)。"""
    n_app = len(scores)
    if n_app == 0:
        return None, 0, 0
    active = [s for _, s in scores if s >= _SIGNAL_FLOOR]
    n_active = len(active)
    if n_active == 0:
        return 0.0, 0, n_app
    num = sum(w * s for w, s in scores if s >= _SIGNAL_FLOOR)
    den = sum(w for w, s in scores if s >= _SIGNAL_FLOOR)
    return (num / den if den > 0 else 0.0), n_active, n_app


# ---------------------------------------------------------------- 价位计算

def _safe(x, default=0.0) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _last(series: pd.Series, default=0.0) -> float:
    try:
        return _safe(series.iloc[-1], default)
    except Exception:  # noqa: BLE001
        return default


def compute_levels(df: pd.DataFrame) -> dict:
    """从日线计算关键价位（均线 / 支撑阻力 / 布林 / ATR）。"""
    close = df["close"].astype(float)
    c = float(close.iloc[-1])
    out = {"close": c}
    for n in (5, 10, 20, 60, 120):
        out[f"ma{n}"] = _last(ma(close, n), c)
    out["low20"] = _last(rolling_low(df["low"], min(20, len(df))), c)
    out["low60"] = _last(rolling_low(df["low"], min(60, len(df))), c)
    out["high20"] = _last(rolling_high(df["high"], min(20, len(df))), c)
    out["high60"] = _last(rolling_high(df["high"], min(60, len(df))), c)
    try:
        bb = boll(close, 20, 2.0)
        out["boll_up"] = _last(bb["up"], c)
        out["boll_low"] = _last(bb["low"], c)
    except Exception:  # noqa: BLE001
        out["boll_up"], out["boll_low"] = c, c
    a = _last(atr(df, 14), 0.0)
    out["atr"] = a
    out["atr_pct"] = (a / c * 100.0) if c > 0 else 0.0
    # 20 日波动率（收益率标准差）
    try:
        out["vol20"] = float(close.pct_change().tail(20).std() * 100.0)
    except Exception:  # noqa: BLE001
        out["vol20"] = 0.0
    return out


def build_buy_plan(levels: dict, verdict_level: str) -> dict:
    """买入成本控制：回踩区间 / 突破买点 / 追高上限 / 分批计划。"""
    c = levels["close"]
    ma20, ma60 = levels["ma20"], levels["ma60"]
    low20, low60 = levels["low20"], levels["low60"]
    high20, high60 = levels["high20"], levels["high60"]

    # 下方支撑：取低于现价的最近一条（MA20/MA60/近20低/近60低）
    below = [v for v in (ma20, ma60, low20, low60) if 0 < v < c]
    support = max(below) if below else c * 0.95
    # 上方阻力：取高于现价的最近一条
    above = [v for v in (high20, high60) if v > c]
    resistance = min(above) if above else c * 1.15

    # 回踩买入区间（稳健）
    ideal_low = support * 0.99
    ideal_high = min(c, support * 1.03)
    if ideal_high <= ideal_low:          # 现价已跌破全部支撑，退化为现价附近
        ideal_low, ideal_high = c * 0.975, c * 1.005

    breakout = resistance * 1.01        # 突破买点
    chase_limit = min(c * 1.05, resistance * 1.06)   # 追高上限（超过即放弃）
    chase_limit = max(chase_limit, c * 1.01)

    # 分批计划：首批建仓 / 回踩补仓 / 突破加仓
    batches = []
    if verdict_level in ("buy_strong", "buy"):
        batches.append({"price": round(ideal_high, 2), "pct": 40,
                        "note": "首批建仓（现价附近/轻仓试探）"})
        batches.append({"price": round(ideal_low, 2), "pct": 40,
                        "note": "回踩支撑补仓（若回踩不破）"})
        batches.append({"price": round(breakout, 2), "pct": 20,
                        "note": "放量突破阻力加仓（不破不追）"})

    return {
        "support": round(support, 2),
        "resistance": round(resistance, 2),
        "ideal_low": round(ideal_low, 2),
        "ideal_high": round(ideal_high, 2),
        "breakout": round(breakout, 2),
        "chase_limit": round(chase_limit, 2),
        "batches": batches,
    }


def build_sell_plan(levels: dict, holding_days: int, profit_target_pct: float) -> dict:
    """卖出建议：止损 / 止盈 / 持仓天数 / 退出条件。"""
    c = levels["close"]
    support = levels["_support"] if "_support" in levels else levels.get("ma20", c * 0.95)
    resistance = levels.get("_resistance", levels.get("high20", c * 1.15))
    tp_pct = profit_target_pct if profit_target_pct > 0 else 15.0

    # 止损：结构支撑下方 2%，但不超过 -8%（与回测默认 stop_loss 一致）
    stop = max(support * 0.98, c * 0.92)

    # 止盈：第一目标取近期阻力，阻力太近则用 +tp_pct%；第二目标 +25% 或前高之上
    tp1 = resistance if resistance > c * 1.05 else c * (1 + tp_pct / 100.0)
    tp2 = max(c * 1.25, levels.get("high60", c) * 1.05)

    days = int(holding_days) if holding_days and holding_days > 0 else 10
    return {
        "stop_loss": round(stop, 2),
        "stop_loss_pct": round((stop / c - 1.0) * 100.0, 1),
        "take_profit_1": round(tp1, 2),
        "take_profit_2": round(tp2, 2),
        "holding_days": days,
        "exits": [
            f"跌破止损价 {stop:.2f}（约 {round((stop/c-1)*100,1)}%）无条件离场",
            f"达到第一目标 {tp1:.2f} 减半仓，第二目标 {tp2:.2f} 全部了结",
            f"持有约 {days} 个交易日仍未上攻 → 时间止损，换股不恋战",
            "日内跌破 MA20 且收盘未收回 → 趋势走坏，减仓",
            "综合评分跌破 30（共识瓦解）→ 清仓",
        ],
    }


def _position_plan(verdict_level: str, score: float, levels: dict,
                   close: float, capital: float, stop_loss: float) -> dict:
    """持仓与风险控制：建议仓位、股数、单笔最大亏损、风险等级。"""
    base = {"buy_strong": 0.50, "buy": 0.35, "watch": 0.15, "avoid": 0.0}[verdict_level]

    # 波动率调整：ATR% 越高仓位越低
    atr_pct = levels.get("atr_pct", 0.0)
    if atr_pct >= 8.0:
        base *= 0.5
    elif atr_pct >= 5.0:
        base *= 0.7
    elif atr_pct <= 2.5:
        base *= 1.1
    base = float(min(max(base, 0.0), 0.5))   # 单票不超过 50%

    shares = 0
    if close > 0 and base > 0:
        shares = int((capital * base) // (close * 100.0)) * 100
    amount = shares * close
    max_loss = shares * max(close - stop_loss, 0.0)

    # 风险等级：结合波动率与评分
    if atr_pct >= 8.0 or score < _BUY_SCORE:
        risk = "高"
    elif atr_pct >= 4.5:
        risk = "中"
    else:
        risk = "低"

    return {
        "suggested_pct": round(base, 4),
        "suggested_pct_text": f"{base*100:.0f}%",
        "shares": shares,
        "amount": round(amount, 2),
        "max_loss_amount": round(max_loss, 2),
        "max_loss_text": f"若触发止损，单笔最大亏损约 {max_loss:,.0f} 元",
        "risk_level": risk,
    }


# ---------------------------------------------------------------- 主函数

def diagnose_stock(dm, strategies: list, query: str, capital: float = 200000.0,
                   weights: Optional[dict] = None,
                   stop_loss_pct: float = 0.08,
                   progress_cb: Optional[Callable] = None) -> dict:
    """生成单只标的的诊断报告。

    返回 dict（ok=False 时含 error），成功时字段见模块 docstring。
    纯计算、无副作用，可在后台线程调用。
    """
    if progress_cb:
        progress_cb(0.05, f"识别标的 {query}")
    code, name, asset_type = resolve_target(dm, query)
    if code is None:
        return {"ok": False, "error": f"未找到「{query}」：请检查代码或名称（仅支持沪深主板股票与合规 ETF）。"}

    if progress_cb:
        progress_cb(0.2, f"读取 {code} 行情")
    try:
        df = dm.get_daily(code)
    except Exception as exc:  # noqa: BLE001
        logger.warning("读取 %s 行情失败: %s", code, exc)
        return {"ok": False, "error": f"读取 {code} 行情失败：{exc}"}
    if df is None or df.empty:
        return {"ok": False, "error": f"{code} 无行情数据（可能尚未更新，请先点【更新数据】）。"}
    df = df.sort_values("date").reset_index(drop=True)
    if len(df) < _MIN_BARS:
        return {"ok": False, "error": f"{code} 历史数据不足（{len(df)} 根 < {_MIN_BARS}），无法诊断。"}

    last = df.iloc[-1]
    close = _safe(last["close"])
    date = str(last["date"])[:10] if "date" in df.columns else ""
    industry = ""
    is_st = False
    try:
        pool = dm.get_stock_pool()
        m = pool[pool["ts_code"] == code]
        if not m.empty:
            industry = str(m.iloc[0].get("industry", "") or "")
            is_st = bool(m.iloc[0].get("is_st", False))
    except Exception:  # noqa: BLE001
        pass

    # ---- 行情快照 ----
    vol = _safe(last.get("vol", 0))
    v20 = _safe(df["vol"].tail(20).mean(), 0.0)
    amount_yi = _safe(last.get("amount", 0)) / 1e5
    ret20 = (close / _safe(df["close"].iloc[-21], close) - 1.0) * 100.0 if len(df) > 21 else 0.0
    ret60 = (close / _safe(df["close"].iloc[-61], close) - 1.0) * 100.0 if len(df) > 61 else 0.0
    snapshot = {
        "close": round(close, 2),
        "pct_chg": round(_safe(last.get("pct_chg", 0)), 2),
        "vol_ratio": round(vol / v20, 2) if v20 > 0 else 1.0,
        "amount_yi": round(amount_yi, 2),
        "ret20": round(ret20, 1),
        "ret60": round(ret60, 1),
        "bars": len(df),
    }

    # ---- 逐策略体检 ----
    if progress_cb:
        progress_cb(0.45, f"运行 {len(strategies)} 个策略体检")
    # 基本面快照（股息率/PE/PB/市值/换手率）：无权限时为 None，策略自行降级
    basic_row = None
    try:
        basic_row = (dm.get_basic_map() or {}).get(code)
    except Exception:
        basic_row = None
    ctx = {"date": date.replace("-", ""), "asset_type": asset_type,
           "moneyflow": None, "top_list": None, "basic": basic_row,
           "industry": industry or ""}
    details, scored = [], []
    holding_days, tp_pcts = [], []
    for st in strategies or []:
        if asset_type not in getattr(st, "asset_types", ("stock", "etf")):
            continue
        w = _strategy_weight(st, weights)
        if w <= 0:
            continue
        try:
            sig = st.score(df, ctx)
        except Exception as exc:  # noqa: BLE001
            logger.warning("策略 %s 评分异常: %s", getattr(st, "name", "?"), exc)
            continue
        s = _safe(sig.score)
        scored.append((w, s))
        active = s >= _SIGNAL_FLOOR
        details.append({
            "name": getattr(st, "name", "?"),
            "category": getattr(st, "category", ""),
            "score": round(s, 1),
            "weight": round(w, 2),
            "active": active,
            "reason": str(getattr(sig, "reason", "")),
        })
        if active:
            hd = int(getattr(sig, "holding_days", 0) or 0)
            if hd > 0:
                holding_days.append(hd)
            tp = _safe(getattr(sig, "profit_target_pct", 0))
            if tp > 0:
                tp_pcts.append(tp)

    total, n_active, n_app = _combine([(w, s) for w, s in scored])
    if total is None:
        return {"ok": False, "error": f"{code} 无适用策略（资产类型 {asset_type}）。"}
    consensus = n_active >= min(2, n_app) if n_app > 0 else False

    # ---- 结论判定 ----
    score = round(float(total), 1)
    if not consensus:
        level = "watch" if score >= _WATCH_SCORE else "avoid"
    elif score >= _STRONG_SCORE:
        level = "buy_strong"
    elif score >= _BUY_SCORE:
        level = "buy"
    elif score >= _WATCH_SCORE:
        level = "watch"
    else:
        level = "avoid"

    # ---- 价位 / 买卖计划 / 持仓 ----
    if progress_cb:
        progress_cb(0.75, "计算买卖与风控")
    levels = compute_levels(df)
    buy_plan = build_buy_plan(levels, level)
    levels["_support"] = buy_plan["support"]
    levels["_resistance"] = buy_plan["resistance"]
    hd_default = int(np.median(holding_days)) if holding_days else 10
    tp_default = float(np.median(tp_pcts)) if tp_pcts else 15.0
    sell_plan = build_sell_plan(levels, hd_default, tp_default)

    position = _position_plan(level, score, levels, close, capital,
                              sell_plan["stop_loss"])

    # ---- 风险提示 ----
    risks = []
    if is_st:
        risks.append("该标的带 ST 标记，退市/波动风险高，谨慎参与。")
    if snapshot["ret60"] > 50:
        risks.append(f"近 60 日已涨 {snapshot['ret60']:.0f}%，谨防主升浪后接盘。")
    if levels["atr_pct"] >= 8:
        risks.append(f"波动极大（ATR≈{levels['atr_pct']:.1f}%），务必小仓位。")
    if not consensus:
        risks.append(f"共识不足（仅 {n_active} 个策略有信号），分歧大，优先观望。")
    if close < levels["ma60"]:
        risks.append(f"现价 {close:.2f} 位于 MA60（{levels['ma60']:.2f}）下方，趋势偏弱。")
    if snapshot["vol_ratio"] < 0.6:
        risks.append(f"极度缩量（量比 {snapshot['vol_ratio']:.2f}），关注能否止跌。")
    if not risks:
        risks.append("未发现明显风险项，但仍需按止损纪律执行。")

    summary = (
        f"{name}({code}) 综合评分 {score:.1f}，{n_active}/{n_app} 个策略有信号，"
        f"结论：{_VERDICT_LABEL[level]}。"
    )

    return {
        "ok": True,
        "code": code, "name": name, "asset_type": asset_type,
        "industry": industry, "date": date,
        "snapshot": snapshot,
        "verdict": {
            "level": level, "label": _VERDICT_LABEL[level],
            "score": score, "consensus": consensus,
            "n_active": n_active, "n_applicable": n_app,
        },
        "strategy_scores": sorted(details, key=lambda d: -d["score"]),
        "levels": {k: round(v, 3) if isinstance(v, float) else v
                   for k, v in levels.items() if not k.startswith("_")},
        "buy_plan": buy_plan,
        "sell_plan": sell_plan,
        "position": position,
        "risks": risks,
        "summary": summary,
    }


# ---------------------------------------------------------------- 文本报告

def render_report_text(rep: dict) -> str:
    """把诊断报告渲染为纯文本（GUI 文本框 / 导出 / 复制用）。"""
    if not rep or not rep.get("ok"):
        return f"【诊断失败】{rep.get('error', '未知错误') if rep else '未知错误'}"
    L = []
    L.append("=" * 64)
    L.append(f"个股诊断报告 —— {rep['name']}（{rep['code']}）")
    L.append(f"数据日期：{rep['date']}    类型：{'ETF' if rep['asset_type']=='etf' else '股票'}"
             + (f"    行业：{rep['industry']}" if rep.get("industry") else ""))
    L.append("=" * 64)

    s = rep["snapshot"]
    L.append("")
    L.append("【行情快照】")
    L.append(f"  现价 {s['close']:.2f}  涨跌 {s['pct_chg']:+.2f}%  量比 {s['vol_ratio']:.2f}  "
             f"成交额 {s['amount_yi']:.2f} 亿")
    L.append(f"  近20日 {s['ret20']:+.1f}%   近60日 {s['ret60']:+.1f}%   （共 {s['bars']} 根K线）")

    v = rep["verdict"]
    L.append("")
    L.append("【诊断结论】")
    L.append(f"  ▶ {v['label']}    综合评分 {v['score']:.1f}    "
             f"信号 {v['n_active']}/{v['n_applicable']}    "
             f"共识 {'成立' if v['consensus'] else '不足'}")

    L.append("")
    L.append("【策略体检（越靠前越看好）】")
    for d in rep["strategy_scores"][:12]:
        flag = "●" if d["active"] else "○"
        L.append(f"  {flag} [{d['category']}] {d['name']}  {d['score']:.0f} 分")
        if d["active"] and d["reason"]:
            L.append(f"      {d['reason']}")

    lv = rep["levels"]
    L.append("")
    L.append("【关键价位】")
    L.append(f"  MA5 {lv['ma5']:.2f}  MA10 {lv['ma10']:.2f}  MA20 {lv['ma20']:.2f}  "
             f"MA60 {lv['ma60']:.2f}  MA120 {lv['ma120']:.2f}")
    L.append(f"  近20低 {lv['low20']:.2f}  近20高 {lv['high20']:.2f}  "
             f"近60低 {lv['low60']:.2f}  近60高 {lv['high60']:.2f}")
    L.append(f"  布林下轨 {lv['boll_low']:.2f}  布林上轨 {lv['boll_up']:.2f}  "
             f"ATR {lv['atr']:.2f}（{lv['atr_pct']:.1f}%）")

    b = rep["buy_plan"]
    L.append("")
    L.append("【买入成本控制】")
    L.append(f"  回踩买点区间：{b['ideal_low']:.2f} ~ {b['ideal_high']:.2f}"
             f"（支撑 {b['support']:.2f}）")
    L.append(f"  突破买点：{b['breakout']:.2f}（放量站稳阻力 {b['resistance']:.2f} 上方）")
    L.append(f"  ⚠ 追高上限：{b['chase_limit']:.2f}（超过此价不建议买入）")
    if b["batches"]:
        L.append("  分批计划：")
        for bt in b["batches"]:
            L.append(f"    · {bt['pct']}% @ {bt['price']:.2f}  {bt['note']}")

    sp = rep["sell_plan"]
    L.append("")
    L.append("【卖出建议】")
    L.append(f"  止损价：{sp['stop_loss']:.2f}（{sp['stop_loss_pct']:+.1f}%）")
    L.append(f"  止盈目标：第一 {sp['take_profit_1']:.2f} / 第二 {sp['take_profit_2']:.2f}")
    L.append(f"  建议持仓：约 {sp['holding_days']} 个交易日")
    for e in sp["exits"]:
        L.append(f"    · {e}")

    p = rep["position"]
    L.append("")
    L.append("【持仓与风险控制】")
    L.append(f"  建议仓位：{p['suggested_pct_text']}（约 {p['shares']} 股 / {p['amount']:,.0f} 元）")
    L.append(f"  单笔风险：{p['max_loss_text']}")
    L.append(f"  风险等级：{p['risk_level']}")

    L.append("")
    L.append("【风险提示】")
    for r in rep["risks"]:
        L.append(f"  · {r}")

    L.append("")
    L.append(f"小结：{rep['summary']}")
    L.append("=" * 64)
    L.append("本诊断基于历史量价与内置策略自动生成，不构成投资建议，决策请自行判断。")
    return "\n".join(L)
