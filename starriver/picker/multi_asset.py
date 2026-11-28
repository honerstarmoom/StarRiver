"""ETF 与板块/行业筛选模块。

etf_pick: 从 ETF 池中按动量/趋势/量能打分选出推荐 ETF
sector_pick: 按行业聚合成员股策略分，选出强势板块及代表标的
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .daily import combine_scores, _strategy_weight

logger = logging.getLogger(__name__)

_YI_TO_QIAN = 1e5
_MIN_BARS = 20

ETF_PICK_COLS = ["ts_code", "name", "close", "total_score", "rank",
                 "reasons", "pct_chg", "vol_ratio", "suggested_position_pct"]

SECTOR_PICK_COLS = ["sector_code", "sector", "avg_score", "n_stocks",
                    "top_stocks", "rank", "reasons"]


def etf_pick(dm, strategies: list, date: Optional[str] = None,
             top_n: int = 5, min_amount_yi: float = 0.05,
             weights: Optional[dict] = None,
             progress_cb: Optional[Callable] = None) -> pd.DataFrame:
    """ETF 筛选：直接按总分排序取 top N，无阈值过滤，确保总是有输出。"""
    strategies = list(strategies or [])
    if date is None:
        date = dm.get_latest_trade_date()
    date = str(date)
    target = pd.Timestamp(pd.to_datetime(date))

    pool = dm.get_stock_pool()
    if pool is None or pool.empty:
        return pd.DataFrame(columns=ETF_PICK_COLS)
    pool = pool[pool["asset_type"] == "etf"].reset_index(drop=True)
    if pool.empty:
        logger.warning("ETF 池为空")
        return pd.DataFrame(columns=ETF_PICK_COLS)

    amount_floor = float(min_amount_yi) * _YI_TO_QIAN
    # 基本面快照（ETF 一般无股息率/PE，缺失时策略自行降级）
    try:
        basic_map = dm.get_basic_map()
    except Exception:
        basic_map = {}
    all_rows = []
    n = len(pool)
    for i, r in enumerate(pool.itertuples(index=False)):
        if progress_cb:
            progress_cb((i + 1) / max(n, 1), f"ETF {r.ts_code}")
        df = dm.get_daily(r.ts_code, None, date)
        if df is None or df.empty:
            continue
        df = df.sort_values("date").reset_index(drop=True)
        if pd.Timestamp(df["date"].iloc[-1]) != target:
            continue
        if len(df) < _MIN_BARS:
            continue
        if float(df["amount"].tail(_MIN_BARS).mean()) < amount_floor:
            continue

        ctx = {"date": date, "asset_type": "etf",
               "moneyflow": None, "top_list": None,
               "basic": basic_map.get(r.ts_code),
               "industry": getattr(r, "industry", "") or ""}
        scored = []
        parts = []
        for st in strategies:
            ats = getattr(st, "asset_types", ("stock", "etf"))
            if "etf" not in ats:
                continue
            w = _strategy_weight(st, weights)
            if w <= 0:
                continue
            sig = st.score(df, ctx)
            scored.append((st, w, float(sig.score)))
            parts.append(f"{getattr(st, 'name', '?')}:{float(sig.score):.0f}")

        total_score, n_active, n_app = combine_scores(scored)
        if total_score is None:
            total_score = 0.0
        last = df.iloc[-1]
        vol = float(last["vol"])
        vol_20 = df["vol"].tail(20).mean()
        all_rows.append({
            "ts_code": r.ts_code, "name": r.name,
            "close": float(last["close"]),
            "total_score": round(total_score, 2),
            "reasons": "; ".join(parts),
            "pct_chg": round(float(last.get("pct_chg", 0) or 0), 2),
            "vol_ratio": round(vol / vol_20, 2) if vol_20 > 0 else 1.0,
        })

    all_rows.sort(key=lambda x: -x["total_score"])
    out = all_rows[:max(int(top_n), 0)]
    for rank, row in enumerate(out, start=1):
        row["rank"] = rank
        row["suggested_position_pct"] = round(min(1.0 / max(top_n, 1), 0.5), 4)
    logger.info("ETF 筛选完成: 共 %d 只，输出 top %d", len(all_rows), len(out))
    return pd.DataFrame(out, columns=ETF_PICK_COLS)


def sector_pick(dm, strategies: list, date: Optional[str] = None,
                top_n: int = 5, min_amount_yi: float = 1.0,
                progress_cb: Optional[Callable] = None) -> pd.DataFrame:
    """板块/行业筛选：按行业聚合打分，返回强势板块及代表股。

    每个行业取成员股的策略总分均值作为行业得分，截取 top_n。
    """
    strategies = list(strategies or [])
    if date is None:
        date = dm.get_latest_trade_date()
    date = str(date)
    target = pd.Timestamp(pd.to_datetime(date))

    pool = dm.get_stock_pool()
    if pool is None or pool.empty:
        return pd.DataFrame(columns=SECTOR_PICK_COLS)
    pool = pool[(~pool["is_st"].astype(bool)) & (pool["asset_type"] == "stock")].reset_index(drop=True)

    amount_floor = float(min_amount_yi) * _YI_TO_QIAN
    # 基本面快照（板块由个股构成，可复用个股基本面）
    try:
        basic_map = dm.get_basic_map()
    except Exception:
        basic_map = {}
    # 逐股打分，按行业聚合
    sector_scores: dict[str, list[float]] = {}
    sector_stocks: dict[str, list[tuple[str, str, float]]] = {}  # sector -> [(code, name, score)]
    sector_codes: dict[str, str] = {}      # sector_name -> sector_code

    n = len(pool)
    for i, r in enumerate(pool.itertuples(index=False)):
        if progress_cb:
            progress_cb((i + 1) / max(n, 1), f"板块分析 {r.ts_code}")
        df = dm.get_daily(r.ts_code, None, date)
        if df is None or df.empty:
            continue
        df = df.sort_values("date").reset_index(drop=True)
        last_date = pd.Timestamp(df["date"].iloc[-1])
        if last_date != target:
            continue
        if len(df) < _MIN_BARS:
            continue
        if float(df["amount"].tail(_MIN_BARS).mean()) < amount_floor:
            continue

        ctx = {"date": date, "asset_type": "stock",
               "moneyflow": None, "top_list": None,
               "basic": basic_map.get(r.ts_code),
               "industry": getattr(r, "industry", "") or ""}
        scored = []
        for st in strategies:
            ats = getattr(st, "asset_types", ("stock", "etf"))
            if r.asset_type not in ats:
                continue
            w = _strategy_weight(st, None)
            if w <= 0:
                continue
            sig = st.score(df, ctx)
            scored.append((st, w, float(sig.score)))

        total_score, n_active, n_app = combine_scores(scored)
        if total_score is None:
            continue

        sector = str(r.industry or "其他")
        sector_scores.setdefault(sector, []).append(total_score)
        sector_stocks.setdefault(sector, []).append(
            (r.ts_code, r.name, total_score))
        # 提取行业代码（取 ts_code 的前3位数字部分作为行业代码）
        if sector not in sector_codes:
            try:
                # ts_code 如 600000.SH → 行业代码取前3位
                sec_code = r.ts_code[:3] if r.ts_code else ""
            except Exception:
                sec_code = ""
            sector_codes[sector] = sec_code

    # 行业排名
    rankings = []
    for sector, scores in sector_scores.items():
        if len(scores) < 2:
            continue
        avg = np.mean(scores)
        # 取行业内top3代表股
        top_stocks = sorted(sector_stocks[sector], key=lambda x: -x[2])[:3]
        stock_names = "、".join(f"{c}({s:.0f})" for c, n, s in top_stocks)
        rankings.append({
            "sector_code": sector_codes.get(sector, ""),
            "sector": sector, "avg_score": round(avg, 2),
            "n_stocks": len(scores), "top_stocks": stock_names,
            "reasons": f"{sector}板块平均分{avg:.1f}，共{len(scores)}只标的参与评分",
        })

    rankings.sort(key=lambda x: -x["avg_score"])
    out = rankings[:max(int(top_n), 0)]
    for rank, row in enumerate(out, start=1):
        row["rank"] = rank
    logger.info("板块筛选完成: 共 %d 个行业，输出 top %d", len(rankings), len(out))
    return pd.DataFrame(out, columns=SECTOR_PICK_COLS)
