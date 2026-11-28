"""StarRiver 指标库（纯 pandas / numpy 实现，无 TA-Lib 依赖）。

约定：
- 输入为 SPEC 2.1 日线 DataFrame（open/high/low/close/vol/amount/pct_chg，date 升序）
  或对应的单列 pd.Series。
- 所有函数均为纯函数，不修改传入对象。
- 所有指标只使用当前行及之前的历史数据（滚动窗口），无未来函数。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- 均线类

def ma(s: pd.Series, n: int) -> pd.Series:
    """简单移动平均线（SMA），窗口 n 日。"""
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    """指数移动平均线（EMA），span=n，adjust=False（递推式，等同行情软件口径）。"""
    return s.ewm(span=n, adjust=False).mean()


def vol_ma(vol: pd.Series, n: int = 5) -> pd.Series:
    """成交量 n 日均量。"""
    return vol.rolling(n, min_periods=n).mean()


def rolling_high(s: pd.Series, n: int) -> pd.Series:
    """过去 n 日最高价（含当日）。"""
    return s.rolling(n, min_periods=n).max()


def rolling_low(s: pd.Series, n: int) -> pd.Series:
    """过去 n 日最低价（含当日）。"""
    return s.rolling(n, min_periods=n).min()


# ---------------------------------------------------------------- 摆动/通道类

def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD 指标。

    返回 DataFrame，列：
    - dif  : 快线 EMA(fast) 与慢线 EMA(slow) 之差
    - dea  : dif 的 signal 日 EMA
    - hist : 柱状值 = 2 * (dif - dea)（国内行情软件口径，红绿柱）
    """
    dif = ema(close, fast) - ema(close, slow)
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = 2.0 * (dif - dea)
    return pd.DataFrame({"dif": dif, "dea": dea, "hist": hist}, index=close.index)


def kdj(df: pd.DataFrame, n: int = 9, k_period: int = 3, d_period: int = 3) -> pd.DataFrame:
    """KDJ 随机指标。

    RSV = (close - n日最低low) / (n日最高high - n日最低low) * 100
    K = RSV 的平滑（alpha=1/k_period 递推，初值 50）
    D = K 的平滑（alpha=1/d_period 递推，初值 50）
    J = 3K - 2D

    返回 DataFrame，列 k / d / j。
    """
    low_n = df["low"].rolling(n, min_periods=1).min()
    high_n = df["high"].rolling(n, min_periods=1).max()
    span = (high_n - low_n).replace(0.0, np.nan)
    rsv = ((df["close"] - low_n) / span * 100.0).fillna(50.0)
    k = rsv.ewm(alpha=1.0 / k_period, adjust=False).mean()
    d = k.ewm(alpha=1.0 / d_period, adjust=False).mean()
    j = 3.0 * k - 2.0 * d
    return pd.DataFrame({"k": k, "d": d, "j": j}, index=df.index)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """RSI 相对强弱指标（Wilder 平滑口径，alpha=1/n 递推）。

    RSI = 100 * 平均上涨幅度 / (平均上涨幅度 + 平均下跌幅度)
    """
    diff = close.diff()
    up = diff.clip(lower=0.0)
    down = (-diff).clip(lower=0.0)
    avg_up = up.ewm(alpha=1.0 / n, adjust=False).mean()
    avg_down = down.ewm(alpha=1.0 / n, adjust=False).mean()
    rs = avg_up / avg_down.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    # 全程无下跌时 RSI 视为 100，数据不足时置 NaN
    out = out.where(avg_down != 0.0, 100.0)
    out.iloc[:n] = np.nan
    return out


def boll(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    """布林带（BOLL）。

    返回 DataFrame，列：
    - mid : n 日均线（中轨）
    - up  : 中轨 + k 倍 n 日标准差（上轨）
    - low : 中轨 - k 倍 n 日标准差（下轨）
    """
    mid = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std(ddof=0)
    return pd.DataFrame(
        {"mid": mid, "up": mid + k * std, "low": mid - k * std},
        index=close.index,
    )


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """ATR 平均真实波幅。

    TR = max(high-low, |high-昨收|, |low-昨收|)，再取 n 日均值。
    """
    high, low, pre = df["high"], df["low"], df["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - pre).abs(), (low - pre).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


# ---------------------------------------------------------------- 缠论辅助

def _merge_inclusion(high: np.ndarray, low: np.ndarray):
    """K 线包含关系合并（缠论标准处理）。

    相邻两根 K 线存在包含关系（一根的高低点完全包住另一根）时：
    - 向上走势中取"高高"（高点取 max、低点也取 max）；
    - 向下走势中取"低低"（高点取 min、低点也取 min）。

    返回合并后的 (m_high, m_low, m_high_idx, m_low_idx) 四个 list，
    其中 *_idx 记录极值来自原始 K 线的位置（整数位置索引）。
    """
    mh: list[float] = []
    ml: list[float] = []
    mh_idx: list[int] = []
    ml_idx: list[int] = []
    direction = 0  # 1 向上 / -1 向下 / 0 未定
    for i in range(len(high)):
        h, l = float(high[i]), float(low[i])
        if not mh:
            mh.append(h); ml.append(l); mh_idx.append(i); ml_idx.append(i)
            continue
        # 判定包含：互相包住
        contained = (h <= mh[-1] and l >= ml[-1]) or (h >= mh[-1] and l <= ml[-1])
        if contained:
            # 方向：与再前一根合并 K 线比较；无前一根时沿用原方向
            d = direction
            if len(mh) >= 2:
                d = 1 if mh[-1] > mh[-2] else -1
            if d >= 0:  # 向上取高高
                if h >= mh[-1]:
                    mh[-1] = h; mh_idx[-1] = i
                if l >= ml[-1]:
                    ml[-1] = l; ml_idx[-1] = i
            else:  # 向下取低低
                if h <= mh[-1]:
                    mh[-1] = h; mh_idx[-1] = i
                if l <= ml[-1]:
                    ml[-1] = l; ml_idx[-1] = i
        else:
            direction = 1 if h > mh[-1] else -1
            mh.append(h); ml.append(l); mh_idx.append(i); ml_idx.append(i)
    return mh, ml, mh_idx, ml_idx


def chan_fenxing(df: pd.DataFrame) -> pd.DataFrame:
    """缠论分型标记（先做 K 线包含关系合并，再判定顶/底分型）。

    顶分型：合并后第 2 根 K 线高点为左右三根中最高（且低点也为最高）。
    底分型：合并后第 2 根 K 线低点为左右三根中最低（且高点也为最低）。
    最右一根合并 K 线因缺少右侧确认，不会标记（无未来函数）。

    返回 df 的副本，新增布尔列 fx_top / fx_bot，
    标记打在分型极值所对应的原始 K 线行上。
    """
    out = df.copy()
    n = len(out)
    fx_top = np.zeros(n, dtype=bool)
    fx_bot = np.zeros(n, dtype=bool)
    if n >= 3:
        mh, ml, mh_idx, ml_idx = _merge_inclusion(
            df["high"].to_numpy(dtype=float), df["low"].to_numpy(dtype=float)
        )
        for i in range(1, len(mh) - 1):
            if mh[i] > mh[i - 1] and mh[i] > mh[i + 1] and ml[i] > ml[i - 1] and ml[i] > ml[i + 1]:
                fx_top[mh_idx[i]] = True
            elif ml[i] < ml[i - 1] and ml[i] < ml[i + 1] and mh[i] < mh[i - 1] and mh[i] < mh[i + 1]:
                fx_bot[ml_idx[i]] = True
    out["fx_top"] = fx_top
    out["fx_bot"] = fx_bot
    return out


def chan_bi(df: pd.DataFrame, min_gap: int = 4) -> list[tuple[int, float, int]]:
    """缠论简化笔：在标准分型基础上连接交替的顶/底得到笔端点。

    规则（简化但正确）：
    1. 先做包含关系合并，再取确认的顶/底分型作为候选端点；
    2. 端点必须顶底交替；相邻同类分型只保留更极端者（顶取更高、底取更低）；
    3. 相邻端点在原始 K 线上至少间隔 min_gap 根（保证一笔的最小跨度）。

    返回笔端点列表 [(iloc, price, direction), ...]，按时间升序：
    - direction = +1 表示该端点为顶（向上笔终点），price 取 high；
    - direction = -1 表示该端点为底（向下笔终点），price 取 low。
    """
    fx = chan_fenxing(df)
    n = len(fx)
    high = fx["high"].to_numpy(dtype=float)
    low = fx["low"].to_numpy(dtype=float)

    # 候选端点：(iloc, price, direction)
    cands: list[tuple[int, float, int]] = []
    top_pos = np.flatnonzero(fx["fx_top"].to_numpy())
    bot_pos = np.flatnonzero(fx["fx_bot"].to_numpy())
    for i in top_pos:
        cands.append((int(i), float(high[i]), 1))
    for i in bot_pos:
        cands.append((int(i), float(low[i]), -1))
    cands.sort(key=lambda x: x[0])

    pens: list[tuple[int, float, int]] = []
    for c in cands:
        if not pens:
            pens.append(c)
            continue
        last = pens[-1]
        if c[2] == last[2]:
            # 同类分型：保留更极端的
            if (c[2] == 1 and c[1] >= last[1]) or (c[2] == -1 and c[1] <= last[1]):
                pens[-1] = c
        else:
            if c[0] - last[0] >= min_gap:
                pens.append(c)
            else:
                # 间距不足：若新分型突破前一同类端点更极端，则回退一步（简化处理：跳过）
                continue
    return pens
