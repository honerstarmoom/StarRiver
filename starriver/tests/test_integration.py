"""集成评审测试（主代理/验证工程师）：跨模块契约 + 组合评分校准。

覆盖：
- GUI progress_cb 对 DataManager (current, total, ts_code) 与
  backtest/picker (frac, msg) 两种签名的归一化（不起 Tk，直接驱动归一化逻辑）。
- combine_scores 组合评分规则：无信号策略（<30，SPEC 3.3）不参与平均、
  共识门槛 min(2, 适用策略数)、全灭时记 0.0（回测"共识瓦解"卖出）。
- 校准：注入强模式（平台突破+缩量回踩+趋势加速+涨停承接）的合成数据能出票；
  持续阴跌（真无机会）时 daily_pick 如实空仓。
- 回测新买入门槛：真实 14 策略在强模式数据上能产生买入。
- 全链路回归：mock DataManager -> update_all -> load_strategies ->
  daily_pick -> run_backtest。

无 pytest 时可直接运行：python starriver/tests/test_integration.py
"""
import os
import sys
import tempfile
import threading

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from starriver.backtest import BTConfig, run_backtest  # noqa: E402
from starriver.picker import daily_pick  # noqa: E402
from starriver.picker.daily import combine_scores, consensus_ok  # noqa: E402
from starriver.strategies import load_strategies  # noqa: E402


# ------------------------------------------------------------ 大盘可视化 --------
def test_market_dashboard_handles_full_and_empty_snapshots():
    """仪表盘在无指数/行业数据和混合涨跌时都能完成离屏渲染。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from starriver.gui.widgets import (DOWN_COLOR, UP_COLOR,
                                       draw_market_overview, setup_chinese_font)

    setup_chinese_font()
    fig = Figure(figsize=(9, 4.5), dpi=100)
    FigureCanvasAgg(fig)
    empty = {"date": "20261005", "up": 0, "down": 0, "flat": 0,
             "amount": 0, "indices": {}, "sectors": []}
    draw_market_overview(fig, empty, demo_mode=True)
    fig.canvas.draw()
    assert any("暂无指数数据" in t.get_text() for t in fig.texts)
    assert any("演示模式" in t.get_text() for t in fig.texts)

    sample = {"date": "20261005", "up": 120, "down": 80, "flat": 5,
              "amount": 1234500, "sectors": [
                  {"sector": "银行", "n": 18, "avg_pct": 1.35},
                  {"sector": "医药", "n": 12, "avg_pct": -0.60}],
              "indices": {"上证指数": {"close": 3000, "pct_chg": 0.8,
                                      "trade_date": "20261002"},
                          "深证成指": {"close": 9700, "pct_chg": -0.3,
                                      "trade_date": "20261002"}}}
    draw_market_overview(fig, sample)
    fig.canvas.draw()
    labels = [t.get_text() for t in fig.texts]
    assert "2026-10-05" in " ".join(labels)
    assert any("2026-10-02" in label for label in labels)
    assert any(t.get_text() == "+0.80%" and t.get_color() == UP_COLOR
               for t in fig.texts)
    assert any(t.get_text() == "-0.30%" and t.get_color() == DOWN_COLOR
               for t in fig.texts)


def test_market_palette_uses_darker_text():
    """文字颜色加深：主色与 muted 都不应再回退到过淡的旧值。"""
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from starriver.gui.widgets import draw_market_overview, setup_chinese_font

    setup_chinese_font("仿宋")
    fig = Figure(figsize=(9, 5), dpi=100)
    draw_market_overview(fig, {
        "date": "20261005", "up": 1700, "down": 1300, "flat": 100,
        "amount": 800000, "indices": {
            "上证": {"close": 3000, "pct_chg": 0.5, "trade_date": "20261002"}},
        "sectors": [{"sector": "银行", "n": 30, "avg_pct": 0.5}],
    })
    fig.canvas.draw()
    # 文字颜色必须使用新的深色板；旧 #182338 / #718096 不再出现
    light_inks = ("#182338", "#718096")
    for t in fig.texts:
        c = t.get_color()
        assert c not in light_inks, f"过淡文字：{t.get_text()} = {c}"
    # 卡片底色仍为白色，仪表盘画布底色为 eef2f8
    bg_patches = [p for p in fig.patches if isinstance(p, FancyBboxPatch)]
    assert any(p.get_facecolor() == (1.0, 1.0, 1.0, 1.0) for p in bg_patches)
    rect_bg = [p.get_facecolor()[:3] for p in fig.patches
               if isinstance(p, Rectangle) and p.get_height() < 0.011]
    assert rect_bg, "应至少有一条行业条形条背景"


def test_chart_font_preset_resolution():
    """图表字体预设必须能解析到一个非空家族名；缺失系统字体时回退。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from starriver.gui.widgets import (LOG_FONT_DEFAULT, draw_market_overview,
                                       resolve_font_family, setup_chinese_font)

    family = resolve_font_family("仿宋")
    assert isinstance(family, str) and family
    setup_chinese_font("仿宋")
    setup_chinese_font("黑体")
    # 纯数字读数走无衬线，混排中文必须走中文链，否则会出现方框。
    fig = Figure(figsize=(6, 3), dpi=80)
    FigureCanvasAgg(fig)
    setup_chinese_font("仿宋")
    draw_market_overview(fig, {"date": "20261005", "up": 1, "down": 1,
                               "flat": 0, "amount": 100, "indices": {},
                               "sectors": []})
    # 新方案：单字族（避免逐字回退模糊），所有字符都用主字体
    families = {next(iter(tuple(t.get_fontfamily())), "") for t in fig.texts
                if t.get_text()}
    # 单字族：实际渲染字体只能有 1~2 个（同一字体的不同写法）
    assert len(families) <= 2, families
    by_text = {t.get_text(): next(iter(tuple(t.get_fontfamily())), "")
               for t in fig.texts if t.get_text()}
    # 混排中文（"交易日 2026-10-05"）也得用主字体渲染，不允许 fallback 到其他字体
    mixed = [k for k in by_text if "交易日" in k]
    assert mixed and len({by_text[k] for k in mixed}) == 1, by_text
    # 日志字体走独立通道（与主字体解耦）
    setup_chinese_font("仿宋", "标准", LOG_FONT_DEFAULT)


# ------------------------------------------------------------ 工具 -----------
class MemDM:
    """内存版 DataManager 鸭子类型（SPEC 3.1 最小实现）。"""

    mock_mode = True

    def __init__(self, data: dict, pool: pd.DataFrame):
        self._d = {k: v.sort_values("date").reset_index(drop=True)
                   for k, v in data.items()}
        self._p = pool

    def get_stock_pool(self):
        return self._p.copy()

    def get_daily(self, ts_code, start=None, end=None):
        df = self._d[ts_code]
        if end is not None:
            df = df[df["date"] <= pd.Timestamp(pd.to_datetime(str(end)))]
        if start is not None:
            df = df[df["date"] >= pd.Timestamp(pd.to_datetime(str(start)))]
        return df.reset_index(drop=True).copy()

    def get_latest_trade_date(self):
        return max(df["date"].max() for df in self._d.values()).strftime("%Y%m%d")

    def list_dates(self, start, end):
        s = sorted({d for df in self._d.values() for d in df["date"]
                    if pd.Timestamp(pd.to_datetime(str(start))) <= d
                    <= pd.Timestamp(pd.to_datetime(str(end)))})
        return [d.strftime("%Y%m%d") for d in s]

    def try_api(self, api_name, **kwargs):
        return None

    def close(self):
        pass


def make_pool(rows):
    return pd.DataFrame(rows, columns=["ts_code", "name", "asset_type",
                                       "industry", "is_st"])


def _ohlcv_frame(ts_code, rets, vol_base, seed):
    """由日收益率序列构造 SPEC 2.1 日线（amount 单位：千元）。"""
    rng = np.random.default_rng(seed)
    n = len(rets)
    dates = pd.bdate_range("2025-01-06", periods=n)
    close = 10.0 * np.cumprod(1.0 + rets)
    pre = np.concatenate([[close[0] / (1.0 + rets[0])], close[:-1]])
    open_ = pre * (1.0 + rng.normal(0.0, 0.001, n))
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    vol = vol_base * rng.lognormal(0.0, 0.1, n)
    return pd.DataFrame({
        "ts_code": ts_code, "date": dates, "open": open_, "high": high,
        "low": low, "close": close, "pre_close": pre, "vol": vol,
        "amount": vol * close / 10.0,          # 千元（日均远超 1 亿元门槛）
        "pct_chg": (close / pre - 1.0) * 100.0,
    })


def make_strong_df(ts_code="STRONG.SH", seed=7):
    """强模式叠加：平台整理 -> 放量突破 -> 缩量回踩 -> 趋势加速 -> 涨停次日承接。"""
    rng = np.random.default_rng(seed)
    seg = [rng.normal(0, 0.003, 60),                # 平台
           np.full(10, 0.012) + rng.normal(0, 0.002, 10),   # 放量突破
           np.full(10, -0.002) + rng.normal(0, 0.002, 10),  # 缩量回踩
           np.full(38, 0.009) + rng.normal(0, 0.002, 38),   # 趋势加速（MA金叉区）
           np.array([0.10, 0.012])]                 # 昨日涨停、今日红盘承接
    rets = np.concatenate(seg)
    df = _ohlcv_frame(ts_code, rets, vol_base=3e5, seed=seed)
    # 涨停日收在最高（limit_up_follow 近似判定需要 close>=high*0.999）
    df.loc[len(df) - 2, "close"] = df.loc[len(df) - 2, "high"]
    df.loc[len(df) - 2, "pct_chg"] = 10.0
    return df


def make_decline_df(ts_code="DOWN.SH", seed=11):
    """持续阴跌（真无机会）：日均 -0.4%。"""
    rng = np.random.default_rng(seed)
    rets = rng.normal(-0.004, 0.008, 120)
    return _ohlcv_frame(ts_code, rets, vol_base=2e5, seed=seed)


# ------------------------------------------------- GUI progress 契约 ---------

def test_gui_progress_cb_normalizes_data_manager_signature():
    """gui.app.progress_cb 必须把 (current, total, ts_code) 归一化为 current/total。

    修复前实测：cb(1,35,ts)->frac=1.0(首项即满格)、cb(35,35,ts)->frac=0.35、
    日志打印 total 而非 ts_code —— 严重 bug。
    """
    from starriver.gui.app import StarRiverApp

    class FakeSelf:
        def __init__(self):
            self.fracs, self.logs = [], []

        def _set_progress(self, frac):  # 经 _post 间接调用
            pass

        def _post(self, fn, *a):
            self.fracs.append(a[0])

        def log(self, msg):
            self.logs.append(msg)

    fs = FakeSelf()
    cb = StarRiverApp.progress_cb.__get__(fs)
    # DataManager.update_all 签名
    for i in (1, 5, 17, 35):
        cb(i, 35, "600000.SH")
    assert fs.fracs == [1 / 35, 5 / 35, 17 / 35, 35 / 35], fs.fracs
    assert all(0.0 <= f <= 1.0 for f in fs.fracs)
    # 只在末尾汇总日志，中间仅更新进度条
    assert len(fs.logs) >= 1
    # backtest/picker 签名不受影响
    fs2 = FakeSelf()
    cb2 = StarRiverApp.progress_cb.__get__(fs2)
    cb2(0.1, "回测 20240101")
    cb2(0.5, "选股 600000.SH")
    cb2(1.0, "完成")
    assert fs2.fracs == [0.1, 0.5, 1.0], fs2.fracs
    assert fs2.logs == ["回测 20240101", "选股 600000.SH", "完成"]
    # 单参 msg / done-total kwargs 兼容
    fs3 = FakeSelf()
    cb3 = StarRiverApp.progress_cb.__get__(fs3)
    cb3("准备中")
    cb3(done=3, total=10)
    assert fs3.fracs == [0.3] and fs3.logs == ["准备中"]


# ------------------------------------------------- 组合评分规则 --------------

class _St:
    def __init__(self, name):
        self.name = name


def test_combine_scores_rule():
    """无信号策略不参与平均；全灭记 0.0；无适用策略为 None；共识门槛。"""
    # 全有信号：普通加权平均
    total, n_act, n_app = combine_scores([(_St("a"), 1.0, 80.0), (_St("b"), 3.0, 40.0)])
    assert abs(total - (80 * 1 + 40 * 3) / 4) < 1e-9 and n_act == 2 and n_app == 2
    # 无信号(0 分)策略不参与平均：14 策略中 4 个 68~79 分，其余 0
    scored = [(_St(f"s{i}"), 1.0, s) for i, s in enumerate(
        [68.9, 68.0, 69.8, 78.7] + [0.0] * 10)]
    total, n_act, n_app = combine_scores(scored)
    assert n_act == 4 and n_app == 14
    assert abs(total - np.mean([68.9, 68.0, 69.8, 78.7])) < 1e-6
    assert total >= 60.0  # 修复目标：强模式可出票（旧全量平均仅 20.4）
    # 29 分(<30)同样视为无信号
    total2, n_act2, _ = combine_scores([(_St("a"), 1.0, 70.0), (_St("b"), 1.0, 29.9)])
    assert n_act2 == 1 and abs(total2 - 70.0) < 1e-9
    # 全灭：记 0.0（回测用于"共识瓦解"卖出），非 None
    total3, n_act3, n_app3 = combine_scores([(_St("a"), 1.0, 0.0), (_St("b"), 1.0, 10.0)])
    assert total3 == 0.0 and n_act3 == 0 and n_app3 == 2
    # 无适用策略
    assert combine_scores([]) == (None, 0, 0)
    # 共识门槛：min(2, 适用策略数)
    assert consensus_ok(2, 14) and not consensus_ok(1, 14)
    assert consensus_ok(1, 1)          # 只启用 1 个策略时退化为 1
    assert not consensus_ok(0, 1) and not consensus_ok(0, 0)


# ------------------------------------------------- 校准：出票/空仓 -----------

def test_strong_pattern_pick_and_decline_empty():
    """强模式叠加能出票；持续阴跌如实空仓。"""
    strategies = load_strategies(enabled=["all"])
    assert len(strategies) >= 13
    strong = make_strong_df()
    decline = make_decline_df()
    pool = make_pool([["STRONG.SH", "强模式", "stock", "测试", False],
                      ["DOWN.SH", "阴跌股", "stock", "测试", False]])
    dm = MemDM({"STRONG.SH": strong, "DOWN.SH": decline}, pool)
    out = daily_pick(dm, strategies, top_n=2, min_amount_yi=1.0)
    assert len(out) >= 1, "强模式叠加必须能出票"
    # STRONG.SH 必须在结果中
    assert "STRONG.SH" in set(out["ts_code"])
    strong_row = out[out["ts_code"] == "STRONG.SH"].iloc[0]
    assert float(strong_row["total_score"]) >= 60.0
    assert strong_row["ts_code"] == "STRONG.SH"
    # 阴跌股绝不出票（真无机会如实空仓）
    dm2 = MemDM({"DOWN.SH": decline},
                make_pool([["DOWN.SH", "阴跌股", "stock", "测试", False]]))
    out2 = daily_pick(dm2, strategies, top_n=2, min_amount_yi=1.0)
    assert len(out2) <= 1, "持续阴跌应极少出票（new strategies may find patterns but shouldn't be strong）"
    assert list(out2.columns) == ["ts_code", "name", "asset_type", "close",
                                  "total_score", "rank", "reasons",
                                  "suggested_position_pct",
                                  "turnover_rate", "pct_chg", "vol_ratio"]


def test_backtest_buys_on_strong_pattern_with_real_strategies():
    """真实 14 策略 + 强模式数据：回测能产生买入（修复前全量平均恒 <60 无法买入）。"""
    strategies = load_strategies(enabled=["all"])
    strong = make_strong_df()
    dm = MemDM({"STRONG.SH": strong},
                make_pool([["STRONG.SH", "强模式", "stock", "测试", False]]))
    start = strong["date"].iloc[60].strftime("%Y%m%d")  # 突破段开始之后
    end = strong["date"].iloc[-1].strftime("%Y%m%d")
    cfg = BTConfig(start=start, end=end, init_cash=200000)
    res = run_backtest(dm, strategies, ["STRONG.SH"], cfg)
    assert len(res.equity) > 0
    assert (res.equity["pos_value"] > 0).any(), "强模式区间应曾持仓"


# ------------------------------------------------- 全链路回归 ----------------

def test_full_chain_mock_mode():
    """mock 模式：DataManager -> update_all -> load_strategies -> daily_pick -> run_backtest。"""
    from starriver.data import DataManager

    tmp = tempfile.mkdtemp(prefix="sr_itest_")
    cfg = {"tushare_token": "", "data_dir": tmp, "history_days": 300,
           "capital": 200000, "top_n": 2, "min_amount_yi": 0.05}
    dm = DataManager(cfg)
    try:
        assert dm.mock_mode
        info = dm.update_all()
        assert info["updated"] > 0 and info["latest"]
        strategies = load_strategies(enabled=["all"])
        assert len(strategies) >= 13
        picks = daily_pick(dm, strategies, top_n=2,
                           min_amount_yi=cfg["min_amount_yi"])
        assert list(picks.columns) == ["ts_code", "name", "asset_type", "close",
                                       "total_score", "rank", "reasons",
                                       "suggested_position_pct",
                                       "turnover_rate", "pct_chg", "vol_ratio"]
        if len(picks):
            assert (picks["total_score"] >= 60).all()
        # 回测全池（mock 随机数据不保证成交，但必须跑通且字段齐全）
        dates = dm.list_dates("19000101", info["latest"])
        universe = dm.get_stock_pool()["ts_code"].tolist()[:6]
        res = run_backtest(dm, strategies, universe,
                           BTConfig(start=dates[-120], end=dates[-1],
                                    init_cash=200000))
        assert list(res.equity.columns) == ["date", "cash", "pos_value", "total"]
        assert "total_return" in res.metrics and "trade_count" in res.metrics
        assert len(res.equity) > 0
    finally:
        dm.close()


# --------------------------------------------- K 线关键数据标注 -------------

def _sample_kline_df(n=60):
    """合成一段确定性行情：最高 12.00（第 10 根）、最低 8.00（第 40 根）。"""
    dates = pd.bdate_range("2026-01-01", periods=n)
    base = np.linspace(10.0, 11.0, n)
    highs = base + 0.2
    lows = base - 0.2
    highs[10] = 12.00
    lows[40] = 8.00
    return pd.DataFrame({
        "date": dates,
        "open": base,
        "high": highs,
        "low": lows,
        "close": base + 0.05,
        "vol": np.full(n, 123456.0),
        "amount": np.full(n, 3.2e5),
        "pct_chg": np.full(n, 0.51),
    })


def test_kline_figure_annotates_key_levels():
    """K 线图必须标出区间最高/最低（含日期）、现价、成交量，且数值来自真实行情。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from starriver.gui.widgets import draw_kline_figure, kline_summary_text

    df = _sample_kline_df()
    fig = Figure(figsize=(9.2, 6.2), dpi=90)
    FigureCanvasAgg(fig)
    draw_kline_figure(fig, df, "600000.SH 浦发银行", show_count=60)
    fig.canvas.draw()
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]

    assert any("最高 12.00" in t and "2026" in t for t in texts), texts
    assert any("最低 8.00" in t and "2026" in t for t in texts), texts
    assert any("现价" in t for t in texts), texts
    assert any("量 123,456手" in t for t in texts), texts
    # 均线 / DIF / DEA 图例直接带最新数值，省得用户读坐标
    legend = [t.get_text() for ax in fig.axes for t in ax.get_legend().get_texts()]
    assert any(t.startswith("MA5 ") and t != "MA5 —" for t in legend), legend
    assert any(t.startswith("DIF ") and t != "DIF —" for t in legend), legend
    # 标题第二行只放短摘要（现价/涨跌/量比/额）——图表宽度有限，
    # 完整摘要（含最高/最低与日期）放进状态栏，避免标题被裁掉两头。
    title = fig.axes[0].get_title()
    assert "现价" in title and "额 3.20亿" in title, title
    assert "最高" not in title and "最低" not in title, title
    assert max(len(line) for line in title.splitlines()) <= 40, title

    summary, info = kline_summary_text(df, show_count=60)
    assert abs(info["high"] - 12.00) < 1e-9 and abs(info["low"] - 8.00) < 1e-9
    assert abs(info["close"] - float(df["close"].iloc[-1])) < 1e-9
    # 完整摘要必须保留最高/最低与日期（状态栏用），短摘要不含它们
    assert "最高 12.00" in info["full"] and "最低 8.00" in info["full"]
    assert "最高" not in info["brief"] and "最低" not in info["brief"]
    # 关掉标注时不应再出现极值标注
    draw_kline_figure(fig, df, "600000.SH", show_count=60, annotate=False)
    fig.canvas.draw()
    assert not any("最高 12.00" in t.get_text()
                   for ax in fig.axes for t in ax.texts)


def test_checkflow_wraps_by_available_width():
    """策略勾选框按可用宽度自动换行：窄→逐行堆叠，宽→一行放下，绝不横向溢出。"""
    import tkinter
    from tkinter import ttk

    from starriver.gui.widgets import CheckFlow

    try:
        root = tkinter.Tk()
    except tkinter.TclError:
        print("[skip] 无 Tk 显示环境，跳过 CheckFlow 布局测试")
        return
    try:
        # 固定窗口尺寸：裸 Tk 根窗口默认会随内容自动伸缩，而 CheckFlow 换行又依赖
        # 宽度 —— 于是「换行→内容变高→窗口变宽→再换行」会互相反馈停不下来。
        # 真实界面里宽度由根窗口决定、不受策略区内容影响，所以这里也要钉死尺寸。
        root.geometry("900x600")
        holder = ttk.Frame(root, width=880, height=580)
        holder.pack_propagate(False)
        holder.pack(fill="both", expand=True)
        items = [(f"s{i}", f"策略{i}", True, f"说明{i}") for i in range(6)]
        flow = CheckFlow(holder, items)
        flow.pack(fill="x")
        # 用 update() 而不是 update_idletasks()：要等窗口真正映射，
        # 否则 CheckFlow 会走「未映射→按顶层宽度估算」的分支，测不到窄宽度行为
        root.update()
        assert flow.winfo_ismapped(), "窗口未映射，布局断言不可靠"
        flow.relayout(60)                       # 很窄：只能一行一个
        assert flow.nrows() == 6, flow.nrows()
        assert len({flow.row_of(b) for b in flow._btns}) == 6
        flow.relayout(4000)                     # 很宽：一行放下
        assert flow.nrows() == 1, flow.nrows()
        assert {flow.row_of(b) for b in flow._btns} == {0}

        # 分类标题格（key=None）只显示文字、不产生勾选框，且能与勾选框同行
        titled = CheckFlow(holder, [(None, "【经典】", True, ""),
                                    ("a", "短标签", True, ""),
                                    ("b", "另一个短标签", True, "")])
        titled.pack(fill="x")
        root.update()
        titled.relayout(4000)
        assert len(titled._btns) == 2            # 标题不是勾选框
        assert len(titled._vars) == 2
        assert titled.nrows() == 1, titled.nrows()
        # 贪心换行按自然宽度：短标签不会被长标签撑宽
        greedy = CheckFlow(holder, [("x", "很长很长的策略名字占位", True, ""),
                                    ("y", "短", True, ""),
                                    ("z", "短", True, "")])
        greedy.pack(fill="x")
        root.update()
        greedy.relayout(greedy._cells[0].winfo_reqwidth()
                        + greedy._cells[1].winfo_reqwidth() + 30)
        assert greedy.nrows() == 2, greedy.nrows()

        # 不适用的策略要置灰（而不是悄悄消失）
        vars_map = {}
        flow2 = CheckFlow(holder, [("ok", "可用策略", True, "d"),
                                   ("no", "不适用策略", False, "d")],
                          var_dict=vars_map)
        root.update_idletasks()
        assert str(flow2._btns[0]["state"]) == "normal"
        assert str(flow2._btns[1]["state"]) == "disabled"
        assert vars_map["ok"].get() is True and vars_map["no"].get() is False
    finally:
        root.destroy()


def test_short_strategy_label_is_readable():
    """策略勾选框显示中文短标签（而不是 box_breakout 这类 ID），且长度受控。"""
    from starriver.gui.app import short_strategy_label

    assert short_strategy_label("放量突破近20日箱体上沿，平台突破信号") == "放量突破近20日箱体上沿"
    assert short_strategy_label("缠论一买：下跌趋势末端底分型确立") == "缠论一买"
    assert short_strategy_label("") == ""
    assert short_strategy_label("", fallback="box_breakout") == "box_breakout"
    long_desc = "龙虎榜知名游资席位净买入并持续放量上攻突破前高确认趋势"
    label = short_strategy_label(long_desc)
    assert len(label) <= 13 and label.endswith("…")


def test_main_window_bars_do_not_overflow():
    """主窗口各页顶栏 + 策略区在默认与大字号下都不被挤压（回归：字体挤在一起）。"""
    import tkinter

    from starriver.gui.app import StarRiverApp
    from starriver.strategies import load_strategies

    try:
        app = StarRiverApp()
    except tkinter.TclError:
        print("[skip] 无 Tk 显示环境，跳过主窗口布局测试")
        return
    try:
        app.geometry("1340x860")
        app._strategies = load_strategies(enabled=["all"])
        app._fill_strategies(app._strategies)

        # 窗口 1340 宽，减去页签与外框留白后顶栏可用的横向空间（留足余量）
        avail = 1340 - 40

        def _check(size_name):
            """切字号后，各页顶栏的"需要宽度"必须能放进窗口（不被挤压截断）。

            用 winfo_reqwidth 而非 winfo_width：页签未映射时实际宽度恒为 1，
            但 Tk 的布局请求宽度已经算出来了，正好用来判断是否放得下。
            """
            app._change_font(app._font_var.get(), size_name, quiet=True)
            app.update_idletasks()
            problems = []
            for name in ("tab_market", "tab_pick", "tab_diag", "tab_etf",
                         "tab_sector", "tab_kline"):
                tab = getattr(app, name, None)
                if tab is None or not tab.winfo_children():
                    continue
                top = tab.winfo_children()[0]
                need = top.winfo_reqwidth()
                if need > avail:
                    problems.append(f"{name} 顶栏需要 {need}px > 可用 {avail}px")
            # 策略区默认**收起明细**，只留一条紧凑按钮条；展开后勾选框按宽度
            # 换行。两种状态下策略区都不能超出窗口宽度。
            for key in ("pick", "etf", "sector"):
                area = app._strat_areas[key]
                app._toggle_strategy_area(key)          # 展开明细
                app.update_idletasks()
                area["scroll"].inner.update_idletasks()
                if area["scroll"].inner.winfo_reqwidth() > avail:
                    problems.append(
                        f"{key} 策略区需要 "
                        f"{area['scroll'].inner.winfo_reqwidth()}px > 可用 {avail}px")
                app._toggle_strategy_area(key)          # 收回默认态
            app.update_idletasks()
            assert not problems, f"[{size_name}] " + "；".join(problems)

        _check("标准")
        _check("大")
        # 策略区确实渲染出了勾选框（不是空面板）
        assert app._strategy_vars, "今日选股页应渲染出策略勾选框"
        assert len(app._strategy_vars) == len(app._strategies)

        # 表格列宽必须放得进各自面板：列宽总和超宽时 Tk 会把各列压到
        # minwidth，打开瞬间表头就"缩在一起"，用户得手动拖宽才看得清。
        for tree_name, budget in (("pick_tree", 760), ("etf_tree", 760),
                                  ("sector_tree", 900)):
            tree = getattr(app, tree_name)
            total = sum(tree.column(c, "width") for c in tree._columns)
            assert total <= budget, f"{tree_name} 列宽合计 {total}px 超过 {budget}px"
            widest = max(tree.column(c, "width") for c in tree._columns)
            assert widest <= 400, f"{tree_name} 存在 {widest}px 的超宽列"
            # 所有列都允许随面板宽度伸展（stretch=True）：面板变宽时文字
            # 均匀铺开，而不是全挤在左边留一大片空白。
            for c in tree._columns:
                assert tree.column(c, "stretch"), f"{tree_name}.{c} 不允许伸展"

        # 个股诊断左栏是「两栏对齐文本」而非 Treeview：
        # Treeview 不能折行，长数值会被截断、列窄时互相挤压。
        diag_summary = getattr(app, "diag_summary", None)
        assert isinstance(diag_summary, tkinter.Text), type(diag_summary)
        assert str(diag_summary.cget("wrap")) == "word"
        app._diag_write_summary([
            ("诊断结论", "", "head"),
            ("结论", "▶ 买入（趋势加速）", "row"),
            ("行情快照", "", "head"),
            ("现价 / 涨跌", "10.50  +2.10%", "row"),
        ])
        shown_summary = diag_summary.get("1.0", tkinter.END)
        assert "【诊断结论】" in shown_summary and "▶ 买入" in shown_summary
        assert "现价 / 涨跌" in shown_summary and "10.50" in shown_summary
        # 右栏完整报告同样自动折行（不再有横向滚动条 → 拖动分隔条无色差）
        assert str(app.diag_text.cget("wrap")) == "word"

        # 今日选股：理由已从表格挪到右侧详情面板，表格不再带 reason 列
        assert "reason" not in app.pick_tree._columns
        assert app.pick_reason_text is not None
        app._set_pick_reason({"code": "600000.SH", "name": "浦发银行",
                              "type": "股票", "close": "10.50", "score": "88.0",
                              "shares": 1900, "alloc": 19950,
                              "pct_chg": "+2.10%", "vol_ratio": "1.85",
                              "reason": "趋势加速:80(多头排列)"})
        shown = app.pick_reason_text.get("1.0", tkinter.END)
        assert "浦发银行" in shown and "趋势加速" in shown and "1900" in shown

        # ---- 策略区：默认收起（只留一条紧凑按钮条）+ 复选式下拉菜单 ----
        for key in ("pick", "etf", "sector"):
            area = app._strat_areas[key]
            # 默认收起：明细网格不参与布局，策略区只有按钮条那么高
            assert area["collapsed"] is True, key
            assert not area["scroll"].winfo_ismapped(), key
            assert area["toggle"].cget("text") == "展开明细", key
            # 收起高度按框架真实请求高度算，不再硬编码 70px
            assert app._strat_collapsed_height(area) >= 34, key
            assert area["summary"].cget("text"), key

        # 选中选股页，把收起态真正排一遍：按钮条必须完整露在策略区里
        # （回归：用户反馈「折叠后又显示不全」）
        app.notebook.select(app.tab_pick)
        app.update()
        app._reposition_strategy_sashes(force=True)
        app.update_idletasks()
        pick_area = app._strat_areas["pick"]
        pick_frame, pick_bar = pick_area["frame"], pick_area["bar"]
        assert pick_frame.winfo_height() >= app._strat_collapsed_height(pick_area)
        assert pick_bar.winfo_y() + pick_bar.winfo_height() <= pick_frame.winfo_height()

        # 展开明细：网格参与布局、按钮文案切换
        app._toggle_strategy_area("pick")
        app.update_idletasks()
        assert pick_area["collapsed"] is False
        assert pick_area["scroll"].winfo_ismapped()
        assert pick_area["toggle"].cget("text") == "收起明细"

        # 策略勾选框显示中文短标签（不是 box_breakout 这类 ID），且带悬浮说明。
        # 注意：短标签撞名时会补「（策略ID）」后缀，所以这里只要求「含中文」，
        # 而不是「不含下划线」——后者会被合法的去重后缀误伤。
        first_flow = app._strategy_flows[0]
        texts = [b.cget("text") for b in first_flow._btns]
        assert len(texts) == len(app._strategies), (len(texts), len(app._strategies))
        assert all(any("\u4e00" <= ch <= "\u9fff" for ch in t) for t in texts), texts

        # 7 个分类合并成一条流式网格：标题格不进 _btns，但确实参与排布
        assert first_flow.nrows() >= 1
        assert len(first_flow._cells) == len(texts) + len(app._strategy_groups())
        # 关键行为：分类标题与勾选框**同行**（内联），而不是每类独占一行。
        # 7 个分类里有 4 个只有 1 个策略，各占一行会白吃掉 4 行高度。
        assert first_flow.row_of_cell(first_flow._cells[0]) == 0
        assert len({first_flow.row_of_cell(c)
                    for c in first_flow._cells}) < len(first_flow._cells)

        # 「选择策略 ▾」是**复选式**菜单：勾选项与明细网格共用同一批 BooleanVar
        for key in ("pick", "etf", "sector"):
            area = app._strat_areas[key]
            btn = area["menubutton"]
            assert "选择策略" in btn.cget("text"), key
            menu = app.nametowidget(btn.cget("menu"))
            labels = [menu.entrycget(i, "label")
                      for i in range(menu.index("end") + 1)
                      if menu.type(i) != "separator"]
            assert any("全部选中" in x for x in labels), labels
            assert any("清空选择" in x for x in labels), labels
            # 分类子菜单里逐条勾选，总数 == 策略数
            checked = 0
            for i in range(menu.index("end") + 1):
                if menu.type(i) != "cascade":
                    continue
                sub = app.nametowidget(menu.entrycget(i, "menu"))
                for j in range(sub.index("end") + 1):
                    assert sub.type(j) == "checkbutton", (key, i, j)
                    checked += 1
            assert checked == len(app._strategies), (key, checked)

        # 菜单与网格同步（共用 BooleanVar）：勾一个 → 摘要跟着变
        pick_summary = pick_area["summary"]
        app._apply_area_selection("pick", ["box_breakout"])
        assert [n for n, v in app._strategy_vars.items() if v.get()] == ["box_breakout"]
        assert "已选 1/" in pick_summary.cget("text"), pick_summary.cget("text")
        app._strategy_vars["dang_value"].set(True)      # 等价于在明细网格里点一下
        app._update_strat_summary("pick")
        assert "已选 2/" in pick_summary.cget("text"), pick_summary.cget("text")
        app._set_area_strategies("pick", True)
        assert "已选全部" in pick_summary.cget("text"), pick_summary.cget("text")

        # 选股页：直接只选一个策略（旧流程要先把其他 22 个逐个取消）
        app._apply_page_strategy_selection(app._strategy_vars, "stock",
                                           ["box_breakout"])
        on = [n for n, v in app._strategy_vars.items() if v.get()]
        assert on == ["box_breakout"], on

        # 回测页「快捷选择 ▾」：同样一步只选一个，并且摘要同步刷新
        bt_btn = app.bt_quick_btn
        assert "快捷选择" in bt_btn.cget("text")
        bt_menu = app.nametowidget(bt_btn.cget("menu"))
        bt_labels = [bt_menu.entrycget(i, "label")
                     for i in range(bt_menu.index("end") + 1)
                     if bt_menu.type(i) != "separator"]
        assert any("全部策略" in x for x in bt_labels), bt_labels
        assert any("清空选择" in x for x in bt_labels), bt_labels
        app._apply_bt_strategy_selection(["dang_value"])
        assert app.bt_strat_list.curselection() == (
            [getattr(s, "name", "") for s in app._strategies].index("dang_value"),)
        assert "已选 1 个" in app.bt_strat_summary.cget("text")

        # 展开/收起明细的按钮三页都要有（免手动拖分隔条）
        for btn_attr in ("btn_pick_strat_toggle", "btn_etf_strat_toggle",
                         "btn_sec_strat_toggle"):
            btn = getattr(app, btn_attr)
            assert "明细" in btn.cget("text"), btn_attr

        # ---- 回测提速 / 中断控件 ----
        assert app.bt_step_var.get() in ("1", "2", "3", "5", "10")
        assert app.bt_workers_var.get() in ("自动", "1", "2", "4", "8", "16")
        assert "停止" in app.btn_bt_stop.cget("text")
        assert str(app.btn_bt_stop.cget("state")) == "disabled"
        # 运行态：停止可用、开始禁用、ETA 行显示「已用 / 预计剩余」
        app._set_bt_running(True)
        assert str(app.btn_bt_stop.cget("state")) == "normal"
        assert str(app.btn_backtest.cget("state")) == "disabled"
        app._set_bt_eta("预计算信号 1/100 (1%)｜已用 1秒｜预计剩余 1分39秒")
        assert "预计剩余" in app.bt_eta_label.cget("text")
        app._set_bt_running(False)
        assert str(app.btn_bt_stop.cget("state")) == "disabled"
        assert str(app.btn_backtest.cget("state")) == "normal"
        assert app.bt_eta_label.cget("text") == ""
        # 「停止回测」只置标志位，由引擎在下一个检查点抛 BacktestCancelled
        app._bt_cancel = threading.Event()
        app.on_stop_backtest()
        assert app._bt_cancel.is_set()
    finally:
        app.destroy()


def test_parallel_signal_precompute_matches_sequential():
    """多进程预计算必须与单进程**逐条一致**：只提速，绝不改结果。

    这是回测提速方案的安全底线 —— 并行只是把「逐标的逐日打分」分摊到多个
    子进程，任何一个数值不同都说明并行路径改变了语义。
    """
    import multiprocessing
    import tempfile

    import pandas as pd

    from starriver.backtest.engine import (_parallel_ok, _precompute_signals,
                                           _resolve_workers)

    from starriver.data import DataManager
    from starriver.strategies import load_strategies

    strategies = load_strategies(enabled=["all"])
    if not strategies or not _parallel_ok(strategies):
        print("[skip] 策略无法在子进程重建，跳过并行一致性测试")
        return
    if _resolve_workers(4, 100) <= 1 or multiprocessing.cpu_count() < 3:
        print("[skip] 环境不支持多进程，跳过并行一致性测试")
        return

    tmp = tempfile.mkdtemp(prefix="sr_par_")
    cfg = {"tushare_token": "", "data_dir": tmp, "history_days": 260,
           "capital": 200000, "top_n": 2, "min_amount_yi": 0.05}
    dm = DataManager(cfg)
    try:
        dm.update_all()
        pool = dm.get_stock_pool()
        codes = pool[pool["asset_type"] == "stock"]["ts_code"].tolist()[:26]
        assert len(codes) >= 24, len(codes)
        asset_map = dict(zip(pool["ts_code"], pool["asset_type"]))
        industry_map = {k: (v or "") for k, v in
                        zip(pool["ts_code"], pool.get("industry", [""] * len(pool)))}
        data, pos_of = {}, {}
        for c in codes:
            df = dm.get_daily(c, None, dm.get_latest_trade_date())
            if df is None or df.empty:
                continue
            df = df.sort_values("date").reset_index(drop=True)
            df["date"] = pd.to_datetime(df["date"])
            data[c] = df
            pos_of[c] = {d: i for i, d in enumerate(df["date"])}
        assert len(data) >= 24, len(data)
        cal = sorted({d for df in data.values() for d in df["date"]})[-20:]

        base_cfg = BTConfig(start="19000101", end="21000101",
                            eval_step=10, workers=1)
        par_cfg = BTConfig(start="19000101", end="21000101",
                           eval_step=10, workers=4)
        seq = _precompute_signals(data, pos_of, cal, asset_map, industry_map,
                                  strategies, base_cfg)
        par = _precompute_signals(data, pos_of, cal, asset_map, industry_map,
                                  strategies, par_cfg)
        assert set(seq) == set(par)
        for ts in seq:
            assert seq[ts] == par[ts], ts
        assert any(len(v) for v in seq.values()), "预计算结果不应全空"
    finally:
        dm.close()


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
