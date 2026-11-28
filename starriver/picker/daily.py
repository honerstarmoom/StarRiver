"""每日选股（SPEC 3.5）。

流程：候选预过滤（非 ST、流动性、当日有行情）→ 多策略加权打分 →
仅保留 total_score>=60 → Top N → 仓位建议。

组合评分规则（集成校准修正，见 daily_pick docstring）：
- SPEC 3.3 定义 score<30 为"无信号"。无信号策略不参与加权平均
  （否则 14 个策略中大量稀疏事件策略恒为 0 分，把任何强形态的
  加权平均压到 60 以下，系统将永远无输出——集成测试实测证实）。
- total_score = Σ(有信号策略分×weight)/Σ(有信号策略weight)。
- 共识门槛：有信号策略数 >= min(2, 适用策略数)，防止单一策略
  孤立信号直接出票；无信号策略数不足时该标的不出票（总分为 None）。

全程使用 logging，不 print；progress_cb 可选，签名 progress_cb(frac: float, msg: str)。
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# amount 列为千元；1 亿元 = 1e5 千元
_YI_TO_QIAN = 1e5
_SCORE_FLOOR = 60.0
_SIGNAL_FLOOR = 30.0  # SPEC 3.3：score<30 视为无信号
_MIN_BARS = 20  # 计算 20 日日均成交额所需的最少K线数


def combine_scores(scored):
    """多策略组合评分（picker 与 backtest 共用同一规则，保持一致）。

    scored: [(strategy, weight, score), ...] 已通过资产类型过滤且 weight>0。
    返回 (total_score|None, n_active, n_applicable)：
    - 无适用策略 -> (None, 0, 0)；
    - 有适用策略但均无信号 -> (0.0, 0, n_app)（供回测触发"共识瓦解"卖出）；
    - 有信号 -> (有信号策略的加权平均分, n_active, n_app)。
    """
    n_app = len(scored)
    if n_app == 0:
        return None, 0, 0
    num = sum(s * w for _, w, s in scored if s >= _SIGNAL_FLOOR)
    den = sum(w for _, w, s in scored if s >= _SIGNAL_FLOOR)
    n_active = sum(1 for _, _, s in scored if s >= _SIGNAL_FLOOR)
    if n_active == 0:
        return 0.0, 0, n_app
    return num / den, n_active, n_app


def consensus_ok(n_active: int, n_applicable: int) -> bool:
    """共识门槛：至少 2 个策略有信号；适用策略不足 2 个时退化为 1。"""
    if n_applicable <= 0:
        return False
    return n_active >= min(2, n_applicable)

_PICK_COLS = ["ts_code", "name", "asset_type", "close", "total_score",
              "rank", "reasons", "suggested_position_pct",
              "turnover_rate", "pct_chg", "vol_ratio"]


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


def daily_pick(dm, strategies: list, date: Optional[str] = None, top_n: int = 5,
               min_amount_yi: float = 1.0, weights: Optional[dict] = None,
               progress_cb: Optional[Callable] = None,
               asset_types: Optional[tuple] = ("stock",)) -> pd.DataFrame:
    """返回列: ts_code, name, asset_type, close, total_score, rank, reasons,
    suggested_position_pct, turnover_rate, pct_chg, vol_ratio。
    仅输出 total_score>=60 且通过共识门槛的标的；
    不足 top_n 时如实少给，并在最后一行 reasons 注明"今日无更多达标标的"。

    total_score 为"有信号策略（score>=30，SPEC 3.3）的加权平均分"，
    无信号策略不参与平均（稀疏事件策略恒 0 会系统性压低总分，见模块 docstring）。

    asset_types 默认 ("stock",) —— 今日选股只出个股；ETF 有独立的筛选池
    （picker.multi_asset.etf_pick 与 GUI 的「ETF筛选」页），不混入选股结果，
    避免同一标的在两个页面重复出现、口径不一致。
    """
    strategies = list(strategies or [])
    if date is None:
        date = dm.get_latest_trade_date()
    date = str(date)

    # 拉取龙虎榜数据（实盘有权限时可用，失败不阻塞）
    top_list_df = None
    try:
        top_list_df = dm.get_top_list(date)
        if top_list_df is None:
            top_list_df = dm.fetch_top_list(date)
    except Exception:
        pass

    target = pd.Timestamp(pd.to_datetime(date))

    pool = dm.get_stock_pool()
    if pool is None or pool.empty:
        logger.warning("股票池为空")
        return pd.DataFrame(columns=_PICK_COLS)
    pool = pool[~pool["is_st"].astype(bool)].reset_index(drop=True)
    # 资产类型过滤：默认只保留个股（ETF 走独立筛选池）
    if asset_types and "asset_type" in pool.columns:
        total = len(pool)
        pool = pool[pool["asset_type"].isin(tuple(asset_types))].reset_index(drop=True)
        logger.info("选股池资产类型过滤 %s：%d → %d", tuple(asset_types),
                    total, len(pool))
        if pool.empty:
            return pd.DataFrame(columns=_PICK_COLS)

    amount_floor = float(min_amount_yi) * _YI_TO_QIAN
    # 基本面快照（股息率 / PE / PB / 市值 / 换手率），供依赖基本面的策略读取；
    # 无权限或首次运行时为空 dict，策略侧会自行降级。
    try:
        basic_map = dm.get_basic_map()
    except Exception:
        basic_map = {}
    rows = []
    n = len(pool)
    for i, r in enumerate(pool.itertuples(index=False)):
        if progress_cb:
            progress_cb((i + 1) / max(n, 1), f"选股 {r.ts_code}")
        df = dm.get_daily(r.ts_code, None, date)
        if df is None or df.empty:
            continue
        df = df.sort_values("date").reset_index(drop=True)
        last_date = pd.Timestamp(df["date"].iloc[-1])
        if last_date != target:
            continue  # 当日无行情
        if len(df) < _MIN_BARS:
            continue
        if float(df["amount"].tail(_MIN_BARS).mean()) < amount_floor:
            continue  # 流动性不足

        # 构建 ctx：嵌入龙虎榜数据
        tl_row = None
        if top_list_df is not None and not top_list_df.empty:
            matched = top_list_df[top_list_df["ts_code"] == r.ts_code]
            if not matched.empty:
                tl_row = matched.iloc[0]
        ctx = {"date": date, "asset_type": r.asset_type,
               "moneyflow": None, "top_list": tl_row,
               "basic": basic_map.get(r.ts_code),
               "industry": getattr(r, "industry", "") or ""}

        scored = []
        parts = []
        for st in strategies:
            if r.asset_type not in getattr(st, "asset_types", ("stock", "etf")):
                continue
            w = _strategy_weight(st, weights)
            if w <= 0:
                continue
            sig = st.score(df, ctx)
            scored.append((st, w, float(sig.score)))
            parts.append(f"{getattr(st, 'name', type(st).__name__)}:"
                         f"{float(sig.score):.0f}({sig.reason})")
        total_score, n_active, n_app = combine_scores(scored)
        if total_score is None:
            continue
        if not consensus_ok(n_active, n_app):
            continue  # 有信号策略不足，共识不成立
        if total_score >= _SCORE_FLOOR:
            # 计算换手率等关键指标
            last = df.iloc[-1]
            vol = float(last["vol"])
            amount_val = float(last["amount"])
            close_p = float(last["close"])
            pct_chg_val = float(last.get("pct_chg", 0) or 0)
            # 换手率字段实际用「20 日量比」近似（无需流通股本，低积分账号也能算）
            vol_ratio_20 = vol / df["vol"].tail(20).mean() if len(df) >= 20 and df["vol"].tail(20).mean() > 0 else 1.0
            rows.append({
                "ts_code": r.ts_code,
                "name": r.name,
                "asset_type": r.asset_type,
                "close": close_p,
                "total_score": round(total_score, 2),
                "reasons": "; ".join(parts),
                "turnover_rate": round(vol_ratio_20, 2),  # 用20日量比近似
                "pct_chg": round(pct_chg_val, 2),
                "vol_ratio": round(vol_ratio_20, 2),
            })

    rows.sort(key=lambda x: -x["total_score"])
    out = rows[: max(int(top_n), 0)]
    if len(out) < top_n:
        note = "今日无更多达标标的"
        if out:
            out[-1]["reasons"] = f"{out[-1]['reasons']}；{note}"
        else:
            logger.info("%s %s", date, note)
    for rank, row in enumerate(out, start=1):
        row["rank"] = rank
        row["suggested_position_pct"] = _position_pct(top_n)

    result = pd.DataFrame(out, columns=_PICK_COLS)
    logger.info("%s 选股完成: 达标 %d 只，输出 %d 只", date, len(rows), len(result))
    return result


def _position_pct(top_n: int) -> float:
    """单票建议仓位：均分且不超过 0.5（与回测 per_position_pct 默认一致）。"""
    if top_n <= 0:
        return 0.0
    return round(min(1.0 / top_n, 0.5), 4)


def position_advice(close: float, capital: float, position_pct: float) -> dict:
    """{'alloc': 元, 'shares': 整百股, 'est_cost': 元}。est_cost 为市值（不含费用）。"""
    alloc = float(capital) * float(position_pct)
    shares = 0
    if close and close > 0:
        shares = int(alloc // (float(close) * 100.0)) * 100
    return {"alloc": alloc, "shares": shares, "est_cost": shares * float(close or 0.0)}
