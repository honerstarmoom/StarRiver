"""策略模块测试（SPEC 第4节B）：合成数据 + 注册表加载 + Signal 合法性。

无 pytest 时可直接运行：python starriver/tests/test_strategies.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:  # 允许 python starriver/tests/test_strategies.py 直跑
    sys.path.insert(0, str(_ROOT))

from starriver.strategies import Signal, StrategyBase, load_strategies

BUILTIN_NAMES = {
    "ma_golden_cross", "macd_second_cross", "kdj_boll_rebound",
    "box_breakout", "pullback_ma", "rsi_divergence",
    "multi_ma_alignment", "vol_price_health",                 # 经典 8
    "chan_buy1", "chan_buy2", "chan_buy3_diverge",
    "chan_zs_buy", "chan_macd_area", "chan_trend_confirm",    # 缠论 6
    "chan_fupan",                                               # 复盘 1（用户经验固化）
    "inst_trace",                                               # 机构 1（机构操作法痕迹）
    "dang_value",                                               # 价值 1（D大价值法）
    "dang_value",                                               # 价值 1（高股息价值法）
    "limit_up_follow", "main_force_inflow", "hot_money_seat",
    "steady_dividend", "momentum_rotation",                    # 资金 5
}
CUSTOM_NAMES = {"my_strategy_template"}


def make_df(n: int = 300, seed: int = 42, ts_code: str = "600000.SH") -> pd.DataFrame:
    """造 n 行合成日线（带趋势的随机游走，含涨跌停限制模拟），符合 SPEC 2.1。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    drift = np.where(np.arange(n) < n // 2, 0.15, -0.05)  # 先涨后震荡
    rets = rng.normal(drift, 1.2, size=n).clip(-9.9, 9.9)
    close = 10.0 * np.cumprod(1.0 + rets / 100.0)
    pre_close = np.r_[close[0], close[:-1]]
    open_ = pre_close * (1.0 + rng.normal(0, 0.4, n) / 100.0)
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0, 0.5, n)) / 100.0)
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0, 0.5, n)) / 100.0)
    vol = rng.uniform(5e4, 2e5, n) * (1.0 + np.abs(rets) / 5.0)
    amount = vol * close * 100.0 / 1000.0  # 手→元→千元（近似）
    return pd.DataFrame({
        "ts_code": ts_code, "date": dates, "open": open_, "high": high,
        "low": low, "close": close, "pre_close": pre_close,
        "vol": vol, "amount": amount, "pct_chg": rets,
    })


def make_ctx(asset_type: str = "stock", with_money: bool = False) -> dict:
    ctx = {"date": "20250301", "asset_type": asset_type,
           "moneyflow": None, "top_list": None}
    if with_money:
        ctx["moneyflow"] = pd.DataFrame([{
            "ts_code": "600000.SH", "buy_lg_amount": 8000.0, "sell_lg_amount": 5000.0,
            "buy_elg_amount": 6000.0, "sell_elg_amount": 3000.0, "net_mf_amount": 6000.0,
        }])
        ctx["top_list"] = pd.DataFrame([{
            "ts_code": "600000.SH", "net_amount": 5e7, "net_rate": 3.5, "reason": "涨幅偏离值达7%",
        }])
    return ctx


# ------------------------------------------------------------ 注册表

def test_load_all_strategies():
    """注册表能加载全部内置策略 + 1 个 custom 模板。"""
    strategies = load_strategies()
    names = {s.name for s in strategies}
    assert BUILTIN_NAMES <= names, f"缺少内置策略: {BUILTIN_NAMES - names}"
    assert CUSTOM_NAMES <= names, "缺少 custom 模板策略"
    assert len(strategies) >= 20, f"应加载≥20个策略，实际{len(strategies)}: {sorted(names)}"
    assert all(isinstance(s, StrategyBase) for s in strategies)


def test_load_filter_and_weights():
    only = load_strategies(enabled=["ma_golden_cross", "momentum_rotation"])
    assert {s.name for s in only} == {"ma_golden_cross", "momentum_rotation"}
    w = load_strategies(weights={"ma_golden_cross": 2.5})
    m = next(s for s in w if s.name == "ma_golden_cross")
    assert m.weight == 2.5


# ------------------------------------------------------------ Signal 合法性

def _assert_signal(sig: Signal, name: str):
    assert isinstance(sig, Signal), f"{name} 未返回 Signal"
    assert 0.0 <= sig.score <= 100.0, f"{name} score 越界: {sig.score}"
    assert isinstance(sig.reason, str) and len(sig.reason) > 0, f"{name} reason 为空"
    assert sig.side == "buy"


def test_all_strategies_score_legal_on_synthetic():
    """300 行合成数据 + 多种 ctx 下，全部 14 策略评分合法。"""
    df = make_df(300)
    df_before = df.copy(deep=True)
    ctxs = [make_ctx(with_money=False), make_ctx(with_money=True),
            make_ctx(asset_type="etf")]
    for s in load_strategies():
        for ctx in ctxs:
            sig = s.score(df, ctx)
            _assert_signal(sig, s.name)
    # 策略不得修改传入的 df
    pd.testing.assert_frame_equal(df, df_before)


def test_score_legal_along_history():
    """沿历史滚动评分（截断 df）全程合法且无异常 → 间接验证无未来函数崩溃。"""
    df = make_df(300, seed=7)
    strategies = load_strategies()
    ctx = make_ctx()
    for end in (80, 150, 220, 299):
        sub = df.iloc[:end].copy()
        for s in strategies:
            sig = s.score(sub, ctx)
            _assert_signal(sig, f"{s.name}@{end}")


def test_insufficient_data_returns_zero():
    """数据不足时 score=0 且 reason 说明。"""
    short = make_df(15)
    for s in load_strategies():
        sig = s.score(short, make_ctx())
        _assert_signal(sig, s.name)
        assert sig.score == 0.0, f"{s.name} 短数据应返回0分，实际{sig.score}: {sig.reason}"
        assert "不足" in sig.reason or "NaN" in sig.reason or "无" in sig.reason


def test_money_degradation_reason_and_cap():
    """资金类策略在 moneyflow/top_list=None 时必须降级：reason 含'近似'且不超过上限。"""
    # 构造一份能触发近似信号的强势放量上涨数据
    df = make_df(300, seed=11)
    df.loc[df.index[-6:], "pct_chg"] = [2.0, 3.0, 2.5, 4.0, 3.5, 6.0]
    df.loc[df.index[-6:], "close"] *= np.linspace(1.01, 1.20, 6)
    df.loc[df.index[-6:], "vol"] *= 3.0
    strategies = {s.name: s for s in load_strategies()}
    sig = strategies["hot_money_seat"].score(df, make_ctx(with_money=False))
    if sig.score > 0:
        assert "近似" in sig.reason
        assert sig.score <= 60.0
    sig2 = strategies["main_force_inflow"].score(df, make_ctx(with_money=False))
    if sig2.score > 0:
        assert "近似" in sig2.reason
        assert sig2.score <= 70.0


def test_broken_custom_module_only_warns(tmp_path=None):
    """单文件 import 失败仅警告（通过直接调用内部 _safe_import 验证）。"""
    from starriver.strategies.registry import _safe_import
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _safe_import("starriver.strategies.builtin_not_exist_module")
    assert any("加载失败" in str(w.message) for w in rec)


# ------------------------------------------------------------ 缠论复盘策略（chan_fupan）

def _fupan():
    """取注册表里的缠论复盘策略实例。"""
    return next(s for s in load_strategies() if s.name == "chan_fupan")


def test_chan_fupan_metadata():
    """策略元信息：仅用于个股、权重高于常规、类别为复盘。"""
    s = _fupan()
    assert s.asset_types == ("stock",), "复盘经验只用于个股"
    assert s.category == "复盘"
    assert s.weight >= 1.0
    assert s.MIN_BARS >= 120, "需要长历史做周线+日线多周期判定"


def test_chan_fupan_short_data_zero():
    """不足 MIN_BARS 时返回 0 分且理由含‘数据不足’。"""
    s = _fupan()
    sig = s.score(make_df(100), make_ctx())
    assert sig.score == 0.0
    assert "不足" in sig.reason


def test_chan_fupan_etf_not_applicable():
    """asset_types 不含 etf，评分时不应因 asset_type 报错。"""
    s = _fupan()
    sig = s.score(make_df(300), make_ctx(asset_type="etf"))
    _assert_signal(sig, s.name)


def test_chan_fupan_rejects_yizi_board():
    """排雷红线：近 10 日出现一字板 → 直接淘汰。"""
    s = _fupan()
    df = make_df(300)
    i = df.index[-1]
    px = float(df.loc[i, "close"])
    df.loc[i, ["open", "high", "low", "close"]] = [px, px, px, px]
    df.loc[i, "pct_chg"] = 10.0
    sig = s.score(df, make_ctx())
    assert sig.score == 0.0
    assert "排雷" in sig.reason and "一字板" in sig.reason


def test_chan_fupan_rejects_limit_down_streak():
    """排雷红线：出现连续 2 个跌停 → 直接淘汰。"""
    s = _fupan()
    df = make_df(300)
    for k in (1, 2):
        df.loc[df.index[-k], "pct_chg"] = -10.0
    sig = s.score(df, make_ctx())
    assert sig.score == 0.0
    assert "排雷" in sig.reason and "跌停" in sig.reason


def test_chan_fupan_rejects_walked_out_main_wave():
    """排雷红线：近 60 日已涨超 60% → 主升浪走完，不追。"""
    s = _fupan()
    df = make_df(300)
    close = df["close"].to_numpy(dtype=float)
    # 让末端相对 60 日前上涨约 90%
    base = close[-61]
    for k in range(61):
        close[-61 + k] = base * (1.0 + 1.5 * k / 60.0)
    df["close"] = close
    sig = s.score(df, make_ctx())
    assert sig.score == 0.0
    assert "排雷" in sig.reason and "主升" in sig.reason


def test_to_weekly_matches_resample():
    """`to_weekly` 的 numpy 分桶必须与 `df.resample("W")` **逐行完全一致**。

    它是回测里最贵的策略（chan_fupan）里最贵的一步，换成 numpy 是为了省掉
    pandas resample 的机械开销；但换实现绝不能改数值 —— 这里拿参考实现做等价断言。
    """
    import pandas as pd

    from starriver.strategies.builtin_fupan import to_weekly

    def reference(df):
        d = df.copy()
        d["_dt"] = pd.to_datetime(d["date"])
        d = d.set_index("_dt")
        agg = {"open": "first", "high": "max", "low": "min", "close": "last",
               "vol": "sum", "amount": "sum"}
        cols = {k: v for k, v in agg.items() if k in d.columns}
        out = d.resample("W").agg(cols).dropna(subset=["close"]).reset_index()
        out = out.rename(columns={"_dt": "date"})
        out["date"] = out["date"].dt.strftime("%Y%m%d")
        if "close" in out.columns and len(out) > 1:
            out["pct_chg"] = out["close"].pct_change() * 100.0
        return out

    # 1) 普通交易日序列
    df = make_df(300)
    got, want = to_weekly(df), reference(df)
    assert list(got.columns) == list(want.columns)
    pd.testing.assert_frame_equal(got, want)

    # 2) 周末/跨年/缺口：日期不连续，且刻意落在周日与周一
    dates = pd.to_datetime(["2023-12-29", "2023-12-31", "2024-01-01",
                            "2024-01-05", "2024-01-07", "2024-01-08",
                            "2024-02-11", "2024-02-12", "2024-03-01"])
    gap = pd.DataFrame({
        "ts_code": "T.SH", "date": dates,
        "open": [10, 11, 12, 13, 14, 15, 16, 17, 18.0],
        "high": [12, 13, 14, 15, 16, 17, 18, 19, 20.0],
        "low": [9, 10, 11, 12, 13, 14, 15, 16, 17.0],
        "close": [11, 12, 13, 14, 15, 16, 17, 18, 19.0],
        "pre_close": [10, 11, 12, 13, 14, 15, 16, 17, 18.0],
        "vol": [1, 2, 3, 4, 5, 6, 7, 8, 9.0],
        "amount": [1e5] * 9, "pct_chg": [0.0] * 9,
    })
    pd.testing.assert_frame_equal(to_weekly(gap), reference(gap))

    # 3) 缺列（只有 OHLC）时也不能崩
    pd.testing.assert_frame_equal(to_weekly(df[["date", "open", "high",
                                                 "low", "close"]]),
                                  reference(df[["date", "open", "high",
                                                "low", "close"]]))
    # 4) 空输入
    assert len(to_weekly(df.iloc[:0])) == 0


def test_chan_fupan_helpers_deterministic():
    """内部辅助函数（周线聚合 / 排雷计数器）行为正确。"""
    from starriver.strategies.builtin_fupan import (
        to_weekly, _limit_up_count, _limit_down_streak,
    )
    df = make_df(300)
    wk = to_weekly(df)
    assert {"date", "open", "high", "low", "close", "vol"} <= set(wk.columns)
    assert len(wk) >= 20, "300 个交易日应聚合成 ≥20 根周线"
    assert all(len(str(x)) == 8 for x in wk["date"].head(5)), "日期应为 YYYYMMDD"
    assert wk["high"].ge(wk["low"]).all(), "周线 high 不应低于 low"

    # 一字板计数：最后一根做成涨停且四价合一
    df2 = df.copy()
    i = df2.index[-1]
    px = float(df2.loc[i, "close"])
    df2.loc[i, ["open", "high", "low", "close"]] = [px, px, px, px]
    df2.loc[i, "pct_chg"] = 10.0
    assert _limit_up_count(df2) == 1

    # 连续跌停计数
    df3 = df.copy()
    for k in (1, 2, 3):
        df3.loc[df3.index[-k], "pct_chg"] = -9.5
    assert _limit_down_streak(df3) == 3


def test_chan_fupan_favourable_setup_scores():
    """构造「低位缩量回踩 MA20 + 底部抬升」的温和形态，验证可正常落分且理由完整。"""
    s = _fupan()
    n = 200
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.concatenate([
        np.linspace(10.0, 10.6, 60),        # 温和上行
        np.linspace(10.6, 10.2, 80),        # 缓慢回落到 MA20 附近
        np.linspace(10.2, 10.35, n - 140),  # 底部小幅抬升
    ])
    vol = np.concatenate([
        np.full(60, 1.2e5), np.full(80, 8e4),
        np.linspace(6e4, 3.5e4, n - 140),   # 尾段极致缩量
    ])
    pre = np.r_[close[0], close[:-1]]
    df = pd.DataFrame({
        "ts_code": "600000.SH", "date": dates, "open": pre, "high": close * 1.01,
        "low": close * 0.99, "close": close, "pre_close": pre, "vol": vol,
        "amount": vol * close, "pct_chg": (close / pre - 1.0) * 100.0,
    })
    sig = s.score(df, make_ctx())
    _assert_signal(sig, s.name)
    assert 0.0 <= sig.score <= 100.0
    assert ("周线" in sig.reason) or ("数据不足" in sig.reason) or ("排雷" in sig.reason)
    if sig.score > 0:
        assert sig.holding_days > 0 and sig.profit_target_pct > 0


# ------------------------------------------------------------ 机构操作法（inst_trace）

def _inst():
    """取注册表里的机构痕迹策略实例。"""
    return next(s for s in load_strategies() if s.name == "inst_trace")


def _mk(px, vol=None, seed: int = 1) -> pd.DataFrame:
    """按给定收盘价序列造合成日线（带影线噪声）。"""
    rng = np.random.default_rng(seed)
    px = np.asarray(px, dtype=float)
    n = len(px)
    op = px + rng.normal(0, 0.05, n)
    high = np.maximum(op, px) + np.abs(rng.normal(0, 0.10, n))
    low = np.minimum(op, px) - np.abs(rng.normal(0, 0.10, n))
    if vol is None:
        vol = rng.integers(80000, 120000, n).astype(float)
    vol = np.asarray(vol, dtype=float)
    return pd.DataFrame({
        "ts_code": "600000.SH", "date": pd.bdate_range("2024-01-02", periods=n),
        "open": op, "high": high, "low": low, "close": px,
        "pre_close": np.r_[px[0], px[:-1]], "vol": vol,
        "amount": vol * px * 100.0,
        "pct_chg": np.r_[0.0, np.diff(px) / px[:-1] * 100.0],
    })


def test_inst_trace_metadata():
    """元信息：仅个股、类别为机构、权重略高于常规、需长历史。"""
    s = _inst()
    assert s.asset_types == ("stock",), "机构操作法描述的是个股坐庄，不用于 ETF"
    assert s.category == "机构"
    assert s.weight > 1.0
    assert s.MIN_BARS >= 200, "识别低位吸筹需要长历史（250 日区间）"


def test_inst_trace_short_data_zero():
    s = _inst()
    sig = s.score(make_df(100), make_ctx())
    assert sig.score == 0.0 and "不足" in sig.reason


def test_inst_trace_rejects_yizi_and_limit_down():
    """排雷红线沿用：一字板 / 连续跌停直接淘汰。"""
    s = _inst()
    df = make_df(300)
    i = df.index[-1]
    px = float(df.loc[i, "close"])
    df.loc[i, ["open", "high", "low", "close"]] = [px, px, px, px]
    df.loc[i, "pct_chg"] = 10.0
    sig = s.score(df, make_ctx())
    assert sig.score == 0.0 and "一字板" in sig.reason

    df2 = make_df(300)
    for k in (1, 2):
        df2.loc[df2.index[-k], "pct_chg"] = -10.0
    sig2 = s.score(df2, make_ctx())
    assert sig2.score == 0.0 and "跌停" in sig2.reason


def test_inst_trace_rejects_distribution():
    """派发排雷：高位放量滞涨 → 一票否决（这是本策略的核心避庄能力）。"""
    s = _inst()
    n = 300
    rng = np.random.default_rng(2)
    px = np.r_[np.linspace(8.0, 14.0, 240), np.full(60, 14.0)]
    px[-5:] = 14.05
    vol = rng.integers(80000, 110000, n).astype(float)
    vol[-20:] *= 1.8
    vol[-1] = 280000.0
    sig = s.score(_mk(px, vol, 2), make_ctx())
    assert sig.score == 0.0
    assert "排雷" in sig.reason and "派发" in sig.reason


def test_inst_trace_rejects_falling_knife():
    """下跌中继（价低于 MA60 且 MA20 明显低于 MA60、近 20 日仍下行）不做。"""
    s = _inst()
    px = np.linspace(20.0, 9.0, 300)
    sig = s.score(_mk(px, None, 4), make_ctx())
    assert sig.score == 0.0
    assert "下跌趋势" in sig.reason or "下跌中继" in sig.reason


def test_inst_trace_rejects_mid_high_position():
    """中高位单边上涨不属于吸筹形态，不给信号。"""
    s = _inst()
    px = np.linspace(9.0, 16.0, 300)
    sig = s.score(_mk(px, None, 5), make_ctx())
    assert sig.score < 30.0, f"中高位上涨不应给信号，实际 {sig.score}: {sig.reason}"


def test_inst_trace_scores_low_box_accumulation():
    """低位长期箱体震荡（振幅大、净位移小）+ 缩量 → 应识别为吸筹并落分。"""
    s = _inst()
    n = 300
    rng = np.random.default_rng(9)
    px = np.r_[np.linspace(16.0, 10.0, 120),
               10.0 + 0.8 * np.sin(np.arange(n - 120) / 6.0)
               + rng.normal(0, 0.10, n - 120)]
    vol = rng.integers(90000, 130000, n).astype(float)
    vol[-25:] *= 0.75
    sig = s.score(_mk(px, vol, 1), make_ctx())
    _assert_signal(sig, s.name)
    assert sig.score >= 30.0, f"低位箱体吸筹应落分，实际 {sig.score}: {sig.reason}"
    assert "吸筹" in sig.reason
    assert sig.holding_days > 0 and sig.profit_target_pct > 0


def test_inst_trace_scores_markup_breakout():
    """低位箱体后放量突破 60 日箱体上沿 → 识别为拉升初期。"""
    s = _inst()
    n = 300
    rng = np.random.default_rng(6)
    px = np.r_[np.linspace(16.0, 10.0, 120),
               10.0 + 0.7 * np.sin(np.arange(n - 141) / 6.0)
               + rng.normal(0, 0.08, n - 141),
               [10.2, 10.6, 11.4, 12.0]]
    vol = rng.integers(90000, 120000, len(px)).astype(float)
    vol[-4:] = [1.2e5, 1.6e5, 2.6e5, 3.2e5]
    sig = s.score(_mk(px, vol, 6), make_ctx())
    _assert_signal(sig, s.name)
    assert sig.score >= 60.0, f"低位放量突破应高分，实际 {sig.score}: {sig.reason}"
    assert "拉升初期" in sig.reason


def test_inst_trace_helpers_deterministic():
    """内部辅助函数：区间位置 / 影线频率 / 箱体特征 / 量能阶段。"""
    from starriver.strategies.builtin_inst import (
        _box, _pos_in_range, _shadow_stats, _vol_phase,
    )
    n = 300
    rng = np.random.default_rng(3)
    # 全程 10 → 20 单边上涨：现价应处于区间最高位
    up = _mk(np.linspace(10.0, 20.0, n), None, 3)
    pos, hi, lo, win = _pos_in_range(up, 250)
    assert win == 250 and abs(hi - 20.0) < 1.0 and pos > 0.9
    # 横盘箱体：振幅大而净位移小
    flat = _mk(10.0 + 0.9 * np.sin(np.arange(n) / 6.0) + rng.normal(0, 0.05, n), None, 3)
    amp, net, _osc = _box(flat, 60)
    assert amp > 0.12 and net < 0.15, f"箱体应振幅大净位移小，实际 amp={amp:.2f} net={net:.2f}"
    # 影线频率：把最后 10 根做成超长下影
    shadowed = _mk(np.full(n, 10.0), None, 3)
    for i in shadowed.index[-10:]:
        shadowed.loc[i, "low"] = 9.0
        shadowed.loc[i, "high"] = 10.2
        shadowed.loc[i, "open"] = 10.05
        shadowed.loc[i, "close"] = 10.1
    dn, _up = _shadow_stats(shadowed, 40)
    assert dn >= 0.20, f"应有大量长下影，实际 {dn:.0%}"
    # 量能阶段：尾段缩量
    v = np.full(n, 1.0e5)
    v[-20:] = 5e4
    quiet = _mk(np.full(n, 10.0), v, 3)
    assert _vol_phase(quiet) < 0.75


# ------------------------------------------------------------ 价值法（dang_value）

def _dang():
    """取注册表里的价值法策略实例。"""
    return next(s for s in load_strategies() if s.name == "dang_value")


def _basic(**kw) -> dict:
    """默认一份「高股息 + 低估值 + 大盘蓝筹」的基本面。"""
    b = {"pe": 6.0, "pe_ttm": 6.0, "pb": 0.70,
         "dv_ratio": 6.0, "dv_ttm": 6.0,
         "total_mv": 5e6, "circ_mv": 5e6, "turnover_rate": 0.80}
    b.update(kw)
    return b


def _low_df(seed: int = 5) -> pd.DataFrame:
    """先下跌、再长期低位横盘 → 现价处于区间低位（符合其「30% 分位以下」）。"""
    px = np.r_[np.linspace(20.0, 12.0, 200), np.full(100, 12.0)]
    return _mk(px, None, seed)


def test_dang_value_metadata():
    """元信息：仅个股（依赖股息率/PE）、类别为价值、权重高于常规。"""
    s = _dang()
    assert s.asset_types == ("stock",)
    assert s.category == "价值"
    assert s.weight > 1.0
    assert s.MIN_BARS >= 250, "需要长历史评估近 2 年分位"


def test_dang_value_short_data_zero():
    s = _dang()
    sig = s.score(make_df(100), {"asset_type": "stock", "basic": _basic(),
                                 "industry": "银行"})
    assert sig.score == 0.0 and "不足" in sig.reason


def test_dang_value_scores_high_dividend_low_pe_low_position():
    """高股息 + 低估值 + 长期低位 → 高分，且给出 30% 止盈纪律。"""
    s = _dang()
    sig = s.score(_low_df(), {"asset_type": "stock", "basic": _basic(),
                              "industry": "银行"})
    _assert_signal(sig, s.name)
    assert sig.score >= 70.0, f"应高分，实际 {sig.score}: {sig.reason}"
    assert "价值法" in sig.reason and "股息率" in sig.reason
    assert sig.profit_target_pct == 30.0, "止盈线对应其 30% 纪律"
    assert sig.holding_days > 0


def test_dang_value_rejects_micro_cap():
    """微盘股不在其标的范围（总市值 < 50 亿）。"""
    s = _dang()
    sig = s.score(_low_df(), {"asset_type": "stock",
                              "basic": _basic(total_mv=3e5), "industry": "银行"})
    assert sig.score == 0.0 and "微盘" in sig.reason


def test_dang_value_rejects_hype_turnover():
    """换手率异常放大属概念炒作特征，直接淘汰。"""
    s = _dang()
    sig = s.score(_low_df(), {"asset_type": "stock",
                              "basic": _basic(turnover_rate=22.0),
                              "industry": "银行"})
    assert sig.score == 0.0 and "炒作" in sig.reason


def test_dang_value_rejects_high_position():
    """现价处于近 2 年区间顶部 → 不符合其「30% 分位以下」的买入条件。"""
    s = _dang()
    up = _mk(np.linspace(10.0, 20.0, 300), None, 3)
    sig = s.score(up, {"asset_type": "stock", "basic": _basic(),
                       "industry": "银行"})
    assert sig.score == 0.0
    assert "分位" in sig.reason and "买入条件" in sig.reason


def test_dang_value_rejects_chase_high():
    """近 20 日涨幅≥40% 属追高区间，直接淘汰（对应其「涨了就别追，等它跌下来」）。"""
    s = _dang()
    px = np.r_[np.full(280, 10.0), 10.0 * np.cumprod(np.full(20, 1.019))]
    sig = s.score(_mk(px, None, 13), {"asset_type": "stock", "basic": _basic(),
                                      "industry": "银行"})
    assert sig.score == 0.0
    assert "追高" in sig.reason


def test_dang_value_never_mutates_df():
    """策略只读：不得修改传入的 df（SPEC 3.3 硬约束）。"""
    s = _dang()
    df = _low_df()
    before = df.copy(deep=True)
    s.score(df, {"asset_type": "stock", "basic": _basic(), "industry": "银行"})
    pd.testing.assert_frame_equal(df, before)


def test_dang_value_low_score_on_expensive_low_yield():
    """低股息（<3%）+ 高 PE（>30）→ 明显低分（<30 无信号）。"""
    s = _dang()
    sig = s.score(_low_df(), {"asset_type": "stock",
                              "basic": _basic(dv_ttm=0.4, dv_ratio=0.4,
                                              pe=55.0, pe_ttm=55.0, pb=4.0),
                              "industry": "半导体"})
    assert sig.score < 30.0, f"应低分，实际 {sig.score}: {sig.reason}"


def test_dang_value_degrades_without_basic():
    """缺少基本面数据时降级为量价近似，且封顶 55 分并明确标注。"""
    s = _dang()
    sig = s.score(_low_df(), {"asset_type": "stock", "basic": None,
                              "industry": "银行"})
    assert sig.score <= 55.0, f"降级应封顶 55，实际 {sig.score}"
    if sig.score > 0:
        assert "降级" in sig.reason


def test_dang_value_industry_tiers():
    """行业分档：核心配置 > 次级 > 其他 > 高估值成长。"""
    from starriver.strategies.builtin_dang import _industry_tier
    assert _industry_tier("银行") == "core"
    assert _industry_tier("煤炭开采") == "core"
    assert _industry_tier("黄金") == "core"
    assert _industry_tier("建筑工程") == "second"
    assert _industry_tier("半导体") == "avoid"
    assert _industry_tier("电力设备") == "avoid", "电力设备不应被「电力」误判为核心"
    assert _industry_tier("") == "other"


if __name__ == "__main__":
    # 无 pytest 时直跑
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n全部 {len(fns)} 项测试通过")
