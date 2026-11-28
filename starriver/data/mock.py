"""无 token 离线演示(mock)数据生成器。

- 固定随机种子：同一标的多次生成结果完全一致（确定性），
  配合 SQLite 主键约束可实现幂等的增量更新；
- 覆盖 ~30 只主板股票 + 5 只 ETF，最近 800 个交易日（按工作日近似）；
- 模拟主板 ±10% 涨跌停限制（含偶发的触板行情），价格/量能正相关。

所有行情均为本地合成数据，仅供功能演示，绝不构成投资建议。
"""
from __future__ import annotations

import zlib
from functools import lru_cache

import numpy as np
import pandas as pd

from .universe import asset_type_of

MASTER_SEED = 20250601
N_DAYS = 800
PRICE_LIMIT = 0.10  # 主板 ±10% 涨跌停

# (ts_code, name, industry) —— 30 只主板股票
_MOCK_STOCKS = [
    ("600000.SH", "浦发银行", "银行"),
    ("600009.SH", "上海机场", "交通运输"),
    ("600028.SH", "中国石化", "石油化工"),
    ("600030.SH", "中信证券", "证券"),
    ("600036.SH", "招商银行", "银行"),
    ("600048.SH", "保利发展", "房地产"),
    ("600104.SH", "上汽集团", "汽车"),
    ("600276.SH", "恒瑞医药", "医药"),
    ("600519.SH", "贵州茅台", "食品饮料"),
    ("600585.SH", "海螺水泥", "建材"),
    ("600690.SH", "海尔智家", "家电"),
    ("600703.SH", "三安光电", "电子"),
    ("600887.SH", "伊利股份", "食品饮料"),
    ("601012.SH", "隆基绿能", "电力设备"),
    ("601088.SH", "中国神华", "煤炭"),
    ("601166.SH", "兴业银行", "银行"),
    ("601318.SH", "中国平安", "非银金融"),
    ("601398.SH", "工商银行", "银行"),
    ("601668.SH", "中国建筑", "建筑装饰"),
    ("601888.SH", "中国中免", "商贸零售"),
    ("603259.SH", "药明康德", "医药"),
    ("603288.SH", "海天味业", "食品饮料"),
    ("605499.SH", "东鹏饮料", "食品饮料"),
    ("000001.SZ", "平安银行", "银行"),
    ("000002.SZ", "万科A", "房地产"),
    ("000063.SZ", "中兴通讯", "通信"),
    ("000333.SZ", "美的集团", "家电"),
    ("000651.SZ", "格力电器", "家电"),
    ("000858.SZ", "五粮液", "食品饮料"),
    ("002415.SZ", "海康威视", "电子"),
]

# (ts_code, name) —— 5 只 ETF
_MOCK_ETFS = [
    ("510300.SH", "沪深300ETF"),
    ("510500.SH", "中证500ETF"),
    ("512880.SH", "证券ETF"),
    ("518880.SH", "黄金ETF"),
    ("159915.SZ", "创业板ETF"),
]


@lru_cache(maxsize=1)
def get_trade_dates() -> list[str]:
    """最近 N_DAYS 个交易日（工作日近似），'YYYYMMDD' 升序。"""
    days = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=N_DAYS)
    return [d.strftime("%Y%m%d") for d in days]


def mock_pool() -> pd.DataFrame:
    """mock 股票池：ts_code, name, asset_type, industry, is_st。"""
    rows = [
        (code, name, "stock", industry, False)
        for code, name, industry in _MOCK_STOCKS
    ]
    rows += [(code, name, "etf", "ETF", False) for code, name in _MOCK_ETFS]
    return pd.DataFrame(
        rows, columns=["ts_code", "name", "asset_type", "industry", "is_st"]
    )


def _rng_for(ts_code: str) -> np.random.Generator:
    """按标的代码派生确定性随机源（与生成顺序无关）。"""
    seed = MASTER_SEED + zlib.crc32(str(ts_code).encode("utf-8"))
    return np.random.default_rng(seed)


# 各行业的基础面中枢：(pb, pe_ttm, 股息率%)，用于生成确定性的合成基本面
_INDUSTRY_BASIC = {
    "银行":     (0.60, 6.0, 5.2),
    "煤炭":     (1.40, 9.0, 6.4),
    "石油化工": (1.00, 11.0, 5.0),
    "建筑装饰": (0.65, 6.5, 3.6),
    "房地产":   (0.75, 9.0, 4.4),
    "交通运输": (1.20, 14.0, 2.8),
    "非银金融": (1.30, 13.0, 2.5),
    "证券":     (1.50, 18.0, 1.8),
    "建材":     (1.10, 12.0, 3.0),
    "汽车":     (1.50, 15.0, 3.2),
    "家电":     (2.60, 14.0, 4.0),
    "商贸零售": (3.00, 20.0, 2.0),
    "食品饮料": (6.00, 25.0, 2.4),
    "电力设备": (2.50, 22.0, 1.6),
    "通信":     (2.80, 28.0, 1.5),
    "医药":     (4.50, 30.0, 1.2),
    "电子":     (3.50, 40.0, 0.8),
}
_DEFAULT_BASIC = (2.00, 18.0, 2.2)


def mock_basic() -> pd.DataFrame:
    """mock 基本面快照（确定性）：ts_code, trade_date, pe, pe_ttm, pb,
    dv_ratio, dv_ttm, total_mv, circ_mv, turnover_rate。

    数值由「行业中枢 + 按代码派生的确定性扰动」生成，仅为让演示模式下
    依赖基本面的策略也能跑通，不是真实财务数据。
    """
    trade_date = get_trade_dates()[-1]
    rows = []
    for code, _name, industry in _MOCK_STOCKS:
        rng = _rng_for("basic:" + code)
        pb0, pe0, dv0 = _INDUSTRY_BASIC.get(industry, _DEFAULT_BASIC)
        pb = round(max(0.2, pb0 * float(rng.uniform(0.85, 1.18))), 3)
        pe = round(max(2.0, pe0 * float(rng.uniform(0.82, 1.22))), 3)
        dv = round(max(0.0, dv0 * float(rng.uniform(0.85, 1.18))), 3)
        # 市值（万元）：30 亿 ~ 3000 亿
        total_mv = round(float(rng.uniform(3e5, 3e7)), 1)
        circ_mv = round(total_mv * float(rng.uniform(0.55, 1.0)), 1)
        turnover = round(float(rng.uniform(0.2, 4.5)), 3)
        rows.append((code, trade_date, pe, pe, pb, dv, dv,
                     total_mv, circ_mv, turnover))
    return pd.DataFrame(rows, columns=[
        "ts_code", "trade_date", "pe", "pe_ttm", "pb", "dv_ratio",
        "dv_ttm", "total_mv", "circ_mv", "turnover_rate",
    ])


def gen_daily(ts_code: str) -> pd.DataFrame:
    """生成某标的 800 天合成日线（确定性）。

    返回列：trade_date('YYYYMMDD' 升序), open, high, low, close,
    pre_close, vol, amount, pct_chg。任意 ts_code 均可生成
    （非池内代码按代码前缀推断 stock/etf），供实盘降级补数据使用。
    """
    dates = get_trade_dates()
    n = len(dates)
    rng = _rng_for(ts_code)
    etf = asset_type_of(ts_code) == "etf"

    mu, sigma = (0.0001, 0.012) if etf else (0.0002, 0.022)
    r = rng.normal(mu, sigma, n)
    if not etf:
        # 偶发涨/跌停附近行情（约 1.2% 交易日）
        shock = rng.random(n) < 0.012
        signs = rng.choice([-1.0, 1.0], size=n)
        r = np.where(shock, signs * rng.uniform(0.096, 0.104, size=n), r)
    r = np.clip(r, -PRICE_LIMIT, PRICE_LIMIT)

    base = rng.uniform(0.8, 3.0) if etf else rng.uniform(5.0, 60.0)
    close = np.round(base * np.cumprod(1.0 + r), 2)
    pre_close = np.concatenate([[close[0] / (1.0 + r[0])], close[:-1]])
    pre_close = np.round(pre_close, 2)

    open_ = np.round(pre_close * (1.0 + rng.normal(0.0, 0.004, n)), 2)
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.004, 0.004, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.004, 0.004, n)))
    # 涨跌停价格约束
    limit_up = np.round(pre_close * (1.0 + PRICE_LIMIT), 2)
    limit_dn = np.round(pre_close * (1.0 - PRICE_LIMIT), 2)
    high = np.minimum(np.round(high, 2), limit_up)
    low = np.maximum(np.round(low, 2), limit_dn)
    open_ = np.clip(open_, low, high)
    close = np.clip(close, low, high)

    base_vol = rng.uniform(5e5, 5e6) if etf else rng.uniform(2e4, 3e5)
    vol = base_vol * (1.0 + 8.0 * np.abs(r)) * rng.lognormal(0.0, 0.3, n)
    vol = np.round(vol, 0)  # 手
    amount = np.round(vol * (open_ + close) / 2.0 * 100.0 / 1000.0, 2)  # 千元

    pct_chg = np.round((close / pre_close - 1.0) * 100.0, 2)

    return pd.DataFrame(
        {
            "trade_date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "pre_close": pre_close,
            "vol": vol,
            "amount": amount,
            "pct_chg": pct_chg,
        }
    )
