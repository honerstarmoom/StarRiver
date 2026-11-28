"""股票池过滤函数（SPEC 第 0 节口径，单一事实源）。

- 主板股票：600/601/603/605.SH、000/001/002/003.SZ
- ETF：510/511/512/513/515/516/517/518/560/561/562/563.SH、159.SZ（剔除 588 科创类）
- 剔除：科创板(688/689)、创业板(300/301)、北交所(8/4/920 开头)
"""
from __future__ import annotations

import pandas as pd

MAIN_BOARD_SH_PREFIXES = ("600", "601", "603", "605")
MAIN_BOARD_SZ_PREFIXES = ("000", "001", "002", "003")
ETF_SH_PREFIXES = ("510", "511", "512", "513", "515", "516", "517", "518",
                   "560", "561", "562", "563")
ETF_SZ_PREFIXES = ("159",)
# 明确排除的代码前缀（科创板/创业板/北交所等）
EXCLUDE_PREFIXES = ("688", "689", "300", "301", "920", "8", "4")

POOL_COLUMNS = ["ts_code", "name", "asset_type", "industry", "is_st"]


def _split_code(ts_code: str) -> tuple[str, str]:
    """拆分 '600000.SH' -> ('600000', 'SH')。"""
    code, _, exch = str(ts_code).strip().partition(".")
    return code, exch.upper()


def is_excluded(ts_code: str) -> bool:
    """科创板/创业板/北交所等明确剔除的标的。"""
    code, _ = _split_code(ts_code)
    return code.startswith(EXCLUDE_PREFIXES)


def is_main_board(ts_code: str) -> bool:
    """沪深主板股票（600/601/603/605.SH、000/001/002/003.SZ）。"""
    code, exch = _split_code(ts_code)
    if exch == "SH":
        return code.startswith(MAIN_BOARD_SH_PREFIXES)
    if exch == "SZ":
        return code.startswith(MAIN_BOARD_SZ_PREFIXES)
    return False


def is_etf(ts_code: str) -> bool:
    """场内 ETF（510-518/560-563.SH、159.SZ，已天然剔除 588 科创类）。"""
    code, exch = _split_code(ts_code)
    if exch == "SH":
        return code.startswith(ETF_SH_PREFIXES)
    if exch == "SZ":
        return code.startswith(ETF_SZ_PREFIXES)
    return False


def asset_type_of(ts_code: str) -> str:
    """返回 'stock' | 'etf' | 'other'。"""
    if is_etf(ts_code):
        return "etf"
    if is_main_board(ts_code):
        return "stock"
    return "other"


def filter_pool(df: pd.DataFrame) -> pd.DataFrame:
    """过滤股票池：仅保留主板股票与合规 ETF。

    输入至少包含 ts_code 列；缺省的 name/industry/is_st/asset_type 列会自动补齐。
    返回列固定为 POOL_COLUMNS（is_st 为 bool）。
    """
    df = df.copy()
    if "ts_code" not in df.columns:
        raise ValueError("filter_pool: 输入必须包含 ts_code 列")
    if "name" not in df.columns:
        df["name"] = ""
    if "industry" not in df.columns:
        df["industry"] = ""
    if "is_st" not in df.columns:
        # 池信息保留 ST 标记：从名称推断
        df["is_st"] = df["name"].astype(str).str.contains("ST", case=False, na=False)
    if "asset_type" not in df.columns:
        df["asset_type"] = df["ts_code"].map(asset_type_of)
    mask = df["ts_code"].map(lambda c: is_main_board(c) or is_etf(c))
    df = df[mask].copy()
    df["is_st"] = df["is_st"].astype(bool)
    return df[POOL_COLUMNS].reset_index(drop=True)
