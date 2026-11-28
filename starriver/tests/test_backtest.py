"""Agent C 自测：FakeDM（内存字典版 DataManager 鸭子类型）+ 合成数据 + 假策略。

覆盖：
- BTResult 字段齐全（equity/trades/metrics/yearly）
- 无未来函数：T 日收盘信号，T+1 开盘成交（成交日期严格晚于信号日期）
- T+1：当日买入当日不可卖（卖出日严格晚于买入日）
- 费用正确：佣金 max(rate*金额, 5)、卖出印花税、滑点、100 股整手
- 一字涨停不可买
- 止损触发
- daily_pick 列齐全、排序正确、不足 top_n 时注明；position_advice 整百股

无 pytest 时可直接运行：python starriver/tests/test_backtest.py
"""
import os
import sys
from dataclasses import dataclass

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from starriver.backtest import BTConfig, BTResult, run_backtest  # noqa: E402
from starriver.picker import daily_pick, position_advice  # noqa: E402


# ---------------------------------------------------------------- FakeDM ----
class FakeDM:
    """内存字典版 DataManager 鸭子类型（SPEC 3.1 契约的最小实现）。"""

    mock_mode = True

    def __init__(self, data: dict, pool: pd.DataFrame):
        self._data = {k: v.sort_values("date").reset_index(drop=True)
                      for k, v in data.items()}
        self._pool = pool

    def get_stock_pool(self):
        return self._pool.copy()

    def get_daily(self, ts_code, start=None, end=None):
        df = self._data[ts_code]
        if start is not None:
            df = df[df["date"] >= pd.Timestamp(pd.to_datetime(str(start)))]
        if end is not None:
            df = df[df["date"] <= pd.Timestamp(pd.to_datetime(str(end)))]
        return df.reset_index(drop=True).copy()

    def get_latest_trade_date(self):
        d = max(df["date"].max() for df in self._data.values())
        return d.strftime("%Y%m%d")

    def list_dates(self, start, end):
        s = sorted({d for df in self._data.values() for d in df["date"]
                    if pd.Timestamp(pd.to_datetime(str(start))) <= d
                    <= pd.Timestamp(pd.to_datetime(str(end)))})
        return [d.strftime("%Y%m%d") for d in s]

    def try_api(self, api_name, **kwargs):
        return None

    def close(self):
        pass


# ------------------------------------------------------------- 假策略 -------
@dataclass
class FakeSignal:
    score: float
    reason: str
    side: str = "buy"


class ConstStrategy:
    """恒定打分策略（默认 80 分，恒过买入阈值）。"""

    name = "const80"
    weight = 1.0
    asset_types = ("stock", "etf")

    def __init__(self, score=80.0):
        self._score = score

    def score(self, df, ctx):
        return FakeSignal(self._score, f"恒{self._score:.0f}分")


class DateStrategy:
    """仅在指定日期给高分、其余日期低分（用于验证 T->T+1 与卖出时点）。"""

    name = "date_strat"
    weight = 1.0
    asset_types = ("stock", "etf")

    def __init__(self, score_map: dict, default=0.0):
        self._map = score_map  # 'YYYYMMDD' -> score
        self._default = default

    def score(self, df, ctx):
        s = self._map.get(ctx["date"], self._default)
        return FakeSignal(s, f"日期策略分{s:.0f}")


# --------------------------------------------------------- 合成数据 ---------
DATES = pd.bdate_range("2024-01-02", periods=30)  # 30 个交易日


def make_flat_df(ts_code, price=10.0, dates=DATES, amount=2e5):
    """价格恒定 price 的日线（amount 单位：千元，2e5 千元 = 2 亿元）。"""
    n = len(dates)
    return pd.DataFrame({
        "ts_code": ts_code, "date": dates,
        "open": price, "high": price, "low": price, "close": price,
        "pre_close": price, "vol": 1e5, "amount": amount, "pct_chg": 0.0,
    })


def make_pool(rows):
    return pd.DataFrame(rows, columns=["ts_code", "name", "asset_type",
                                       "industry", "is_st"])


def d(i):
    return DATES[i].strftime("%Y%m%d")


CFG_KW = dict(start=d(0), end=d(len(DATES) - 1), init_cash=200000,
              max_positions=2, per_position_pct=0.5)

# ------------------------------------------------------------- 回测测试 -----

def test_result_schema_and_t1():
    """恒 80 分策略：字段齐全；信号 T 日、成交 T+1；当日买不可当日卖。"""
    dm = FakeDM({"600000.SH": make_flat_df("600000.SH")},
                make_pool([["600000.SH", "PF银行", "stock", "银行", False]]))
    res = run_backtest(dm, [ConstStrategy(80)], ["600000.SH"], BTConfig(**CFG_KW))
    assert isinstance(res, BTResult)
    assert list(res.equity.columns) == ["date", "cash", "pos_value", "total"]
    assert list(res.trades.columns) == ["ts_code", "buy_date", "buy_price",
                                        "sell_date", "sell_price", "shares",
                                        "pnl", "pnl_pct", "reason"]
    for k in ["total_return", "annual_return", "max_drawdown", "sharpe",
              "win_rate", "trade_count"]:
        assert k in res.metrics, k
    assert isinstance(res.yearly, pd.Series)
    assert len(res.equity) == len(DATES)
    # 恒 80 分：T0 收盘首个信号 -> T1 开盘买入并一直持有（评分不跌破、不触发止盈止损）
    eq = res.equity.set_index("date")
    assert eq.loc[pd.Timestamp(DATES[0]), "pos_value"] == 0.0  # 信号日当天不得有持仓（无未来函数）
    assert eq.loc[pd.Timestamp(DATES[1]), "pos_value"] > 0.0   # T+1 开盘成交
    assert eq["pos_value"].iloc[-1] > 0.0
    assert eq["cash"].iloc[-1] < 200000  # 现金已用于买入
    # 本场景无平仓（trades 为空属正常）；已平仓交易须满足 T+1
    if len(res.trades):
        assert (res.trades["buy_date"] > d(0)).all()
        assert (res.trades["sell_date"] > res.trades["buy_date"]).all()
    assert res.metrics["trade_count"] == len(res.trades)


def test_no_future_and_fees():
    """仅 d(2) 给 80 分、其余 0 分：必须 d(3) 买、d(4) 卖，费用逐分手工核对。"""
    dm = FakeDM({"600000.SH": make_flat_df("600000.SH", price=10.0)},
                make_pool([["600000.SH", "PF银行", "stock", "银行", False]]))
    strat = DateStrategy({d(2): 80.0}, default=0.0)
    cfg = BTConfig(**CFG_KW)
    res = run_backtest(dm, [strat], ["600000.SH"], cfg)

    assert len(res.trades) == 1, res.trades
    tr = res.trades.iloc[0]
    # 无未来函数：信号日 d(2)，成交必须严格晚于信号日
    assert tr["buy_date"] == d(3) and tr["buy_date"] > d(2)
    # d(3) 收盘评分 0 < exit_threshold => d(4) 开盘卖出（当日买当日不可卖）
    assert tr["sell_date"] == d(4) and tr["sell_date"] > tr["buy_date"]

    buy_px = 10.0 * (1 + cfg.slippage)
    sell_px = 10.0 * (1 - cfg.slippage)
    assert abs(tr["buy_price"] - buy_px) < 1e-9
    assert abs(tr["sell_price"] - sell_px) < 1e-9
    # 100 股整手 & 单票 50% 仓位
    assert tr["shares"] % 100 == 0
    exp_shares = int((0.5 * 200000) // (buy_px * 100)) * 100
    assert tr["shares"] == exp_shares
    # 费用：买佣金 max(rate*amt, 5)；卖佣金 + 印花税
    buy_amt = exp_shares * buy_px
    sell_amt = exp_shares * sell_px
    buy_fee = max(cfg.commission * buy_amt, cfg.min_commission)
    sell_fee = max(cfg.commission * sell_amt, cfg.min_commission) + cfg.stamp_tax * sell_amt
    exp_pnl = (sell_amt - sell_fee) - (buy_amt + buy_fee)
    assert abs(tr["pnl"] - exp_pnl) < 1e-6
    assert abs(tr["pnl_pct"] - exp_pnl / (buy_amt + buy_fee)) < 1e-9
    # 期末现金 = 初始 + pnl（已平仓）
    assert abs(res.equity["cash"].iloc[-1] - (cfg.init_cash + exp_pnl)) < 1e-6
    assert res.metrics["trade_count"] == 1
    assert res.metrics["win_rate"] == 0.0  # 滑点+费用 => 必亏


def test_one_word_limit_up_not_buyable():
    """一字涨停日（open==high==low==close 且 pct>=9.8%）不可买。"""
    dates = DATES
    df = make_flat_df("600001.SH", price=10.0, dates=dates)
    # d(3)：一字涨停（信号在 d(2) 收盘产生，d(3) 应被过滤）
    df.loc[3, ["open", "high", "low", "close"]] = 11.0
    df.loc[3, "pre_close"] = 10.0
    df.loc[3, "pct_chg"] = 10.0
    dm = FakeDM({"600001.SH": df},
                make_pool([["600001.SH", "测试股", "stock", "测试", False]]))
    strat = DateStrategy({d(2): 80.0}, default=0.0)
    res = run_backtest(dm, [strat], ["600001.SH"], BTConfig(**CFG_KW))
    assert len(res.trades) == 0, "一字涨停日不应成交"
    assert res.metrics["trade_count"] == 0


def test_stop_loss():
    """买入后跌幅超 8% 触发止损，次一交易日开盘卖出。"""
    dates = DATES
    df = make_flat_df("600002.SH", price=10.0, dates=dates)
    for i in range(4, len(dates)):  # d(3) 买入，d(4) 起跌到 9.0（-10%）
        df.loc[i, ["open", "high", "low", "close"]] = 9.0
    dm = FakeDM({"600002.SH": df},
                make_pool([["600002.SH", "止损股", "stock", "测试", False]]))
    strat = ConstStrategy(80)  # 恒 80 分，不会触发评分卖出
    res = run_backtest(dm, [strat], ["600002.SH"], BTConfig(**CFG_KW))
    assert len(res.trades) >= 1
    tr = res.trades.iloc[0]
    assert tr["buy_date"] == d(1)  # 首个信号 d(0) 收盘 -> d(1) 开盘买
    assert "止损" in tr["reason"], tr["reason"]
    # d(4) 收盘确认跌破止损 -> d(5) 开盘成交
    assert tr["sell_date"] == d(5)
    assert tr["pnl"] < 0


def test_max_positions_and_universe():
    """持仓上限：3 只候选同时达标时最多持有 max_positions 只。"""
    codes = ["600010.SH", "600011.SH", "600012.SH"]
    dm = FakeDM({c: make_flat_df(c) for c in codes},
                make_pool([[c, f"股{c[:6]}", "stock", "测试", False] for c in codes]))
    res = run_backtest(dm, [ConstStrategy(80)], codes,
                       BTConfig(**{**CFG_KW, "max_positions": 2}))
    held = res.trades["ts_code"].nunique() if len(res.trades) else 0
    assert held <= 2
    # 逐日盯市：持仓市值列存在且权益=现金+市值
    eq = res.equity
    assert ((eq["cash"] + eq["pos_value"] - eq["total"]).abs() < 1e-6).all()


# ------------------------------------------------------------- 选股测试 -----

def _pick_dm():
    good = make_flat_df("600100.SH", price=20.0)            # 达标
    st = make_flat_df("600101.SH", price=20.0)              # ST，应剔除
    illiq = make_flat_df("600102.SH", price=20.0, amount=5e3)  # 流动性不足
    etf = make_flat_df("510300.SH", price=4.0)              # ETF 达标
    pool = make_pool([
        ["600100.SH", "好股票", "stock", "测试", False],
        ["600101.SH", "ST股", "stock", "测试", True],
        ["600102.SH", "僵尸股", "stock", "测试", False],
        ["510300.SH", "300ETF", "etf", "ETF", False],
    ])
    return FakeDM({"600100.SH": good, "600101.SH": st,
                   "600102.SH": illiq, "510300.SH": etf}, pool)


def test_daily_pick_schema_sort_filter():
    dm = _pick_dm()
    out = daily_pick(dm, [ConstStrategy(80)], date=None, top_n=2,
                     min_amount_yi=1.0, asset_types=("stock", "etf"))
    assert list(out.columns) == ["ts_code", "name", "asset_type", "close",
                                 "total_score", "rank", "reasons",
                                 "suggested_position_pct",
                                 "turnover_rate", "pct_chg", "vol_ratio"]
    assert len(out) == 2  # ST 与低流动性被过滤
    assert set(out["ts_code"]) == {"600100.SH", "510300.SH"}
    assert (out["total_score"] >= 60).all()
    assert (out["total_score"].values[:-1] >= out["total_score"].values[1:]).all()  # 降序
    assert list(out["rank"]) == [1, 2]
    assert out["close"].iloc[0] == 20.0
    assert "const80" in out["reasons"].iloc[0]


def test_daily_pick_excludes_etf_by_default():
    """今日选股默认只出个股：ETF 走独立筛选池，不混进结果。

    显式传 asset_types 时仍可包含 ETF（回测等内部调用保持原口径）。
    """
    dm = _pick_dm()
    out = daily_pick(dm, [ConstStrategy(80)], date=None, top_n=5,
                     min_amount_yi=1.0)
    assert len(out) == 1
    assert set(out["ts_code"]) == {"600100.SH"}
    assert "510300.SH" not in set(out["ts_code"])
    # 显式放开资产类型后 ETF 才会回来
    out_all = daily_pick(dm, [ConstStrategy(80)], date=None, top_n=5,
                         min_amount_yi=1.0, asset_types=("stock", "etf"))
    assert "510300.SH" in set(out_all["ts_code"])


def test_daily_pick_weighted_score_and_short_note():
    """加权打分正确；不足 top_n 时如实少给并注明'今日无更多达标标的'。"""
    dm = _pick_dm()
    # 两策略权重 1:3，分数 80/40 -> total = (80+120)/4 = 50 < 60 => 空结果
    class W(ConstStrategy):
        def __init__(self, name, score):
            super().__init__(score)
            self.name = name
    out = daily_pick(dm, [W("s1", 80), W("s2", 40)], date=None, top_n=2,
                     weights={"s1": 1.0, "s2": 3.0})
    assert len(out) == 0
    assert list(out.columns) == ["ts_code", "name", "asset_type", "close",
                                 "total_score", "rank", "reasons",
                                 "suggested_position_pct",
                                 "turnover_rate", "pct_chg", "vol_ratio"]
    # 只有 1 只达标、top_n=2：如实少给 + 注明
    out2 = daily_pick(dm, [ConstStrategy(80)], date=None, top_n=2,
                      weights=None, asset_types=("stock", "etf"))
    # 改为只保留一只：用 weights 让 ETF 不适用策略失效不易，直接验证注明逻辑
    dm1 = FakeDM({"600100.SH": make_flat_df("600100.SH", price=20.0)},
                 make_pool([["600100.SH", "好股票", "stock", "测试", False]]))
    out3 = daily_pick(dm1, [ConstStrategy(80)], date=None, top_n=3)
    assert len(out3) == 1
    assert "今日无更多达标标的" in out3["reasons"].iloc[-1]
    assert len(out2) == 2  # 满额时不加注明
    assert "今日无更多达标标的" not in out2["reasons"].iloc[-1]


def test_position_advice():
    adv = position_advice(close=10.5, capital=200000, position_pct=0.5)
    assert adv["alloc"] == 100000
    assert adv["shares"] % 100 == 0
    assert adv["shares"] == int(100000 // (10.5 * 100)) * 100
    assert abs(adv["est_cost"] - adv["shares"] * 10.5) < 1e-9
    # 资金不足一手
    adv2 = position_advice(close=100.0, capital=5000, position_pct=1.0)
    assert adv2["shares"] == 0 and adv2["est_cost"] == 0


def test_progress_cb_optional():
    """progress_cb 可选；提供时应被调用且不报错。"""
    calls = []
    dm = FakeDM({"600000.SH": make_flat_df("600000.SH")},
                make_pool([["600000.SH", "PF银行", "stock", "银行", False]]))
    run_backtest(dm, [ConstStrategy(80)], ["600000.SH"], BTConfig(**CFG_KW),
                 progress_cb=lambda f, m: calls.append((f, m)))
    assert calls and all(0.0 <= f <= 1.0 for f, _ in calls)
    calls2 = []
    daily_pick(dm, [ConstStrategy(80)], progress_cb=lambda f, m: calls2.append(f))
    assert calls2


# --------------------------------------------- 回测提速（并行 / 抽稀 / 停止）----

def test_eval_step_thins_decisions_only():
    """eval_step>1 只抽稀「决策日」：净值曲线仍是逐日，成交口径不变。"""
    dm = FakeDM({"600000.SH": make_flat_df("600000.SH")},
                make_pool([["600000.SH", "PF银行", "stock", "银行", False]]))
    # 信号只在 d(1) 出现：step=1 时 d(2) 买入；step=3 的采样日是 d(0)/d(3)/…，
    # 看不到 d(1) 的信号，因此不产生交易。
    strat = DateStrategy({d(1): 80.0}, default=0.0)
    r1 = run_backtest(dm, [strat], ["600000.SH"], BTConfig(**CFG_KW))
    assert len(r1.trades) == 1 and r1.trades.iloc[0]["buy_date"] == d(2)
    r3 = run_backtest(dm, [strat], ["600000.SH"],
                      BTConfig(**{**CFG_KW, "eval_step": 3}))
    assert len(r3.trades) == 0, r3.trades
    # 净值曲线长度与交易日数一致（盯市仍逐日）
    assert len(r1.equity) == len(DATES) == len(r3.equity)

    # 采样日上的信号仍然正常成交：d(0) 是 step=3 的采样日
    strat0 = DateStrategy({d(0): 80.0}, default=0.0)
    r3b = run_backtest(dm, [strat0], ["600000.SH"],
                       BTConfig(**{**CFG_KW, "eval_step": 3}))
    assert len(r3b.trades) == 1 and r3b.trades.iloc[0]["buy_date"] == d(1)


def test_backtest_can_be_cancelled():
    """should_stop 返回 True 时抛 BacktestCancelled（供界面「停止回测」用）。"""
    from starriver.backtest import BacktestCancelled
    dm = FakeDM({"600000.SH": make_flat_df("600000.SH")},
                make_pool([["600000.SH", "PF银行", "stock", "银行", False]]))
    try:
        run_backtest(dm, [ConstStrategy(80)], ["600000.SH"], BTConfig(**CFG_KW),
                     should_stop=lambda: True)
    except BacktestCancelled:
        pass
    else:
        raise AssertionError("should_stop 为 True 时应抛 BacktestCancelled")


def test_combined_score_reasons_optional():
    """回测逐日调用不拼理由串（几十万条 × 1KB 会吃掉上 GB 内存）。"""
    from starriver.backtest.engine import _combined_score
    df = make_flat_df("600000.SH")
    ctx = {"date": d(0), "asset_type": "stock", "moneyflow": None,
           "top_list": None, "basic": None, "industry": ""}
    total, n_active, n_app, reasons = _combined_score([ConstStrategy(80)], df,
                                                      ctx, "stock",
                                                      want_reasons=True)
    assert total == 80.0 and n_active == 1 and n_app == 1
    assert "const80" in reasons
    # 默认（回测逐日调用）不拼理由串，省掉几十万条 × 1KB 的内存
    total2, _, _, reasons2 = _combined_score([ConstStrategy(80)], df, ctx,
                                             "stock")
    assert total2 == 80.0 and reasons2 == ""


def test_resolve_workers():
    """并行度决策：标的太少或显式 workers=1 时退回单进程。"""
    from starriver.backtest.engine import _PARALLEL_MIN_STOCKS, _resolve_workers
    assert _resolve_workers(1, 5000) == 1
    assert _resolve_workers(0, _PARALLEL_MIN_STOCKS - 1) == 1
    assert _resolve_workers(4, 5000) == 4
    assert _resolve_workers(0, 5000) >= 2          # 自动并行
    assert _resolve_workers(0, 5000) <= 16         # 上限
    assert _resolve_workers(999, 5000) <= 16


def test_parallel_ok_requires_registry_strategies():
    """并行路径靠策略名在子进程重建实例：注册表外的策略必须退回单进程。"""
    from starriver.backtest.engine import _parallel_ok
    assert _parallel_ok([]) is False
    assert _parallel_ok([ConstStrategy(80)]) is False      # 测试里的假策略

    from starriver.strategies import load_strategies
    real = load_strategies(enabled=["all"])
    if not real:
        return
    assert _parallel_ok(real) is True
    # 权重被改过的实例：子进程按注册表重建不出来，必须退回单进程
    st = real[0]
    old = st.weight
    try:
        st.weight = float(old) * 2.0 + 0.5
        assert _parallel_ok(real) is False
    finally:
        st.weight = old


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {name}: {exc}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
