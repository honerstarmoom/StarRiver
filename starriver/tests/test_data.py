"""数据层自测（SPEC 第 4 节 A 项）。

mock 模式下：建库 → update_all 两次（幂等）→ get_daily 格式/升序/无重复断言
→ pool 过滤断言（不含 300/688/8 开头）。

用法：
    python -m pytest starriver/tests/test_data.py -q   # 有 pytest 时
    python starriver/tests/test_data.py                # 无 pytest 时直跑断言
"""
import os
import shutil
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from starriver.data import DataManager  # noqa: E402
from starriver.data.manager import DAILY_COLUMNS  # noqa: E402
from starriver.data.universe import (  # noqa: E402
    asset_type_of,
    filter_pool,
    is_etf,
    is_excluded,
    is_main_board,
)

_TMP = tempfile.mkdtemp(prefix="sr_test_data_")


def _new_dm() -> DataManager:
    # 每个用例独立 data_dir，保证测试间相互隔离、与执行顺序无关
    cfg = {
        "tushare_token": "YOUR_TOKEN",  # 无效 token -> mock 模式
        "data_dir": tempfile.mkdtemp(prefix="sr_dm_", dir=_TMP),
        "history_days": 800,
    }
    return DataManager(cfg)


def test_mock_mode_and_lazy_tushare():
    dm = _new_dm()
    try:
        assert dm.mock_mode is True, "无效 token 应进入 mock 模式"
        assert "tushare" not in sys.modules, "mock 模式不得 import tushare"
    finally:
        dm.close()


def test_update_all_and_idempotent():
    dm = _new_dm()
    try:
        r1 = dm.update_all()
        assert set(r1.keys()) == {"updated", "latest"}
        assert isinstance(r1["latest"], str) and len(r1["latest"]) == 8
        pool = dm.get_stock_pool()
        assert r1["updated"] == len(pool), "首次更新应覆盖全池"

        cnt1 = dm._conn.execute("SELECT COUNT(*) FROM daily_bar").fetchone()[0]
        assert cnt1 == len(pool) * 800

        r2 = dm.update_all()  # 幂等：不产生重复行
        cnt2 = dm._conn.execute("SELECT COUNT(*) FROM daily_bar").fetchone()[0]
        assert r2["updated"] == 0, "第二次 update_all 应无新增"
        assert cnt1 == cnt2, "重复运行不得产生重复行"
        assert r2["latest"] == r1["latest"]
    finally:
        dm.close()


def test_get_daily_format():
    dm = _new_dm()
    try:
        dm.update_all()
        df = dm.get_daily("600519.SH")
        # 列与顺序严格符合 SPEC 2.1
        assert list(df.columns) == DAILY_COLUMNS
        assert len(df) == 800
        assert pd.api.types.is_datetime64_any_dtype(df["date"]), "date 必须为 Timestamp"
        assert df["date"].is_monotonic_increasing, "date 必须升序"
        assert not df.duplicated(subset=["date"]).any(), "不得有重复日期"
        for col in ("open", "high", "low", "close", "pre_close", "vol", "amount", "pct_chg"):
            assert pd.api.types.is_float_dtype(df[col]), f"{col} 必须为 float"
        # 涨跌停限制模拟：|pct_chg| 不超过 10%（四舍五入容差 0.01）
        assert df["pct_chg"].abs().max() <= 10.01
        assert (df["high"] >= df["low"]).all()
        # 区间切片
        dates = dm.list_dates("19900101", "29991231")
        sub = dm.get_daily("600519.SH", start=dates[-10], end=dates[-1])
        assert len(sub) == 10
        sub2 = dm.get_daily("600519.SH", start=dates[-10][:4] + "-" + dates[-10][4:6] + "-" + dates[-10][6:])
        assert len(sub2) == 10, "start 应兼容 'YYYY-MM-DD' 写法"
        # 未更新标的 -> 空表但列结构正确
        empty = dm.get_daily("600999.SH")
        assert list(empty.columns) == DAILY_COLUMNS and len(empty) == 0
    finally:
        dm.close()


def test_pool_filter():
    dm = _new_dm()
    try:
        dm.update_all()
        pool = dm.get_stock_pool()
        assert list(pool.columns) == ["ts_code", "name", "asset_type", "industry", "is_st"]
        assert pool["asset_type"].isin(["stock", "etf"]).all()
        assert pool["is_st"].dtype == bool
        assert (pool["asset_type"] == "stock").sum() == 30
        assert (pool["asset_type"] == "etf").sum() == 5
        # 不含 300/301/688/689/8/4/920 开头
        bad = pool["ts_code"].str.split(".").str[0].str.startswith(
            ("300", "301", "688", "689", "8", "4", "920")
        )
        assert not bad.any(), "股票池不得包含创业板/科创板/北交所代码"
    finally:
        dm.close()

    # 过滤函数单元断言
    assert is_main_board("600000.SH") and is_main_board("000001.SZ")
    assert is_main_board("601398.SH") and is_main_board("603288.SH")
    assert is_main_board("605499.SH") and is_main_board("002415.SZ")
    assert not is_main_board("300750.SZ")   # 创业板
    assert not is_main_board("688981.SH")   # 科创板
    assert not is_main_board("830799.BJ")   # 北交所
    assert is_etf("510300.SH") and is_etf("159915.SZ") and is_etf("518880.SH")
    assert not is_etf("588000.SH")          # 科创类 ETF 剔除
    assert is_excluded("300750.SZ") and is_excluded("688981.SH")
    assert is_excluded("430047.BJ") and is_excluded("830799.BJ") and is_excluded("920001.BJ")
    assert asset_type_of("600000.SH") == "stock"
    assert asset_type_of("510300.SH") == "etf"
    assert asset_type_of("300750.SZ") == "other"

    # filter_pool 对脏数据的过滤
    dirty = pd.DataFrame(
        {
            "ts_code": ["600000.SH", "300750.SZ", "688981.SH", "830799.BJ",
                        "510300.SH", "000001.SZ"],
            "name": ["浦发银行", "宁德时代", "中芯国际", "北证标的", "沪深300ETF", "平安银行"],
        }
    )
    clean = filter_pool(dirty)
    assert sorted(clean["ts_code"]) == ["000001.SZ", "510300.SH", "600000.SH"]
    assert clean["is_st"].dtype == bool


def test_calendar_and_latest():
    dm = _new_dm()
    try:
        latest = dm.get_latest_trade_date()
        assert isinstance(latest, str) and len(latest) == 8
        assert dm.list_dates(latest, latest) == [latest]
        all_dates = dm.list_dates("19900101", "29991231")
        assert len(all_dates) == 800 and all_dates[-1] == latest
        assert all_dates == sorted(all_dates)
    finally:
        dm.close()


def test_try_api_never_raises():
    dm = _new_dm()
    try:
        assert dm.try_api("moneyflow", ts_code="600000.SH") is None
        assert dm.try_api("top_list", trade_date="20250101") is None
        assert dm.try_api("nonexistent_api") is None
        assert "tushare" not in sys.modules, "try_api 在 mock 模式不得 import tushare"
    finally:
        dm.close()


def test_market_snapshot_aggregates():
    """大盘快照：一条聚合 SQL 出涨跌家数/成交额/板块榜，不再逐股遍历。

    回归点：旧实现逐只 get_daily 遍历 3000+ 只（约 13 秒），且成交额只累加
    head(200)（少报约 14 倍）；板块部分逐股跑策略（约 130 秒）。
    """
    dm = _new_dm()
    try:
        dm.update_all()
        pool = dm.get_stock_pool()
        stocks = pool[pool["asset_type"] == "stock"]
        snap = dm.market_snapshot(top_sectors=5)

        assert snap["date"] == dm.get_latest_trade_date()
        assert snap["up"] + snap["down"] + snap["flat"] == snap["total"]
        assert snap["total"] == len(stocks), "全池主板股当日均有数据"
        assert snap["amount"] > 0

        # 与「逐只遍历」口径交叉校验（mock 池仅 30 只，可全量遍历）
        up = down = flat = 0
        amount = 0.0
        for _, r in stocks.iterrows():
            df = dm.get_daily(r.ts_code, None, snap["date"])
            if df is None or df.empty:
                continue
            last = df.iloc[-1]
            pct = float(last.get("pct_chg", 0) or 0)
            if pct > 0:
                up += 1
            elif pct < 0:
                down += 1
            else:
                flat += 1
            amount += float(last.get("amount", 0) or 0)
        assert (up, down, flat) == (snap["up"], snap["down"], snap["flat"])
        assert abs(amount - snap["amount"]) < 1e-6, "成交额必须是全池合计"

        # 板块涨幅榜：结构完整、按均涨幅降序、条数受 top_sectors 约束
        assert snap["sectors"], "应至少有 1 个满足 min_sector_size 的行业"
        pcts = [s["avg_pct"] for s in snap["sectors"]]
        assert pcts == sorted(pcts, reverse=True)
        for s in snap["sectors"]:
            assert set(s) == {"sector", "n", "avg_pct", "up", "amount"}
            assert s["n"] >= 3 and 0 <= s["up"] <= s["n"]
        assert len(snap["sectors"]) <= 5
        assert len(dm.market_snapshot(top_sectors=1)["sectors"]) <= 1

        # ST 必须被板块榜剔除（与 sector_pick 口径一致）
        dm._conn.execute(
            "UPDATE pool SET is_st=1 WHERE ts_code IN"
            " (SELECT ts_code FROM pool WHERE industry='家电'"
            "  AND asset_type='stock' LIMIT 1)")
        dm._conn.commit()
        strict = dm.market_snapshot(top_sectors=20, min_sector_size=3)
        assert "家电" not in [s["sector"] for s in strict["sectors"]], \
            "剔除 ST 后仅剩 2 只，不足最小样本数应被剔除"
        loose = dm.market_snapshot(top_sectors=20, min_sector_size=2)
        jd = [s for s in loose["sectors"] if s["sector"] == "家电"]
        assert jd and jd[0]["n"] == 2, "ST 标的必须排除在板块样本之外"

        # 指数走 try_api：mock 模式拿不到也必须返回 dict，不得抛异常
        assert isinstance(snap["indices"], dict)
    finally:
        dm.close()


def test_basic_snapshot_and_map():
    """基本面快照：mock 模式下也应可用、列齐全、确定性、缺失项为 None。"""
    from starriver.data.manager import BASIC_COLUMNS
    dm = _new_dm()
    try:
        b = dm.get_basic()
        assert list(b.columns) == BASIC_COLUMNS, list(b.columns)
        assert len(b) > 0, "mock 模式应生成合成基本面"
        b2 = dm.get_basic()
        pd.testing.assert_frame_equal(b, b2)          # 确定性
        m = dm.get_basic_map()
        assert len(m) == len(b)
        code = str(b.iloc[0]["ts_code"])
        assert {"pe_ttm", "pb", "dv_ttm", "total_mv",
                "turnover_rate"} <= set(m[code])
        for d in m.values():                          # 缺失项是 None 而不是 NaN
            for v in d.values():
                assert not (isinstance(v, float) and v != v), "不应出现 NaN"
    finally:
        dm.close()


def test_basic_written_during_update():
    """update_all 应顺带写入基本面快照，保证首次运行后策略即可用。"""
    dm = _new_dm()
    try:
        dm.update_all()
        assert len(dm.get_basic()) > 0
    finally:
        dm.close()


def _main():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {name}: {e}")
            traceback.print_exc()
    shutil.rmtree(_TMP, ignore_errors=True)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    _main()
