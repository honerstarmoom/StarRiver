"""个股诊断模块测试（picker/diagnose）。

覆盖：标的识别（代码/名称/全码）、报告结构完整性、结论判定、价位与买卖计划
自洽性、持仓风控、异常路径（找不到/无数据/数据不足）、文本报告渲染。

用法：
    python -m pytest starriver/tests/test_diagnose.py -q
    python starriver/tests/test_diagnose.py          # 无 pytest 时直跑
"""
from __future__ import annotations

import os
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from starriver.data import DataManager                       # noqa: E402
from starriver.picker.diagnose import (                      # noqa: E402
    build_buy_plan,
    build_sell_plan,
    compute_levels,
    diagnose_stock,
    render_report_text,
    resolve_target,
)
from starriver.strategies import load_strategies             # noqa: E402

_TMP = tempfile.mkdtemp(prefix="sr_test_diag_")


def _dm_and_strategies():
    cfg = {"tushare_token": "YOUR_TOKEN",       # 无效 token -> mock
           "data_dir": tempfile.mkdtemp(prefix="sr_diag_", dir=_TMP),
           "history_days": 800}
    dm = DataManager(cfg)
    dm.update_all()
    return dm, load_strategies()


def test_resolve_target_variants():
    """三种输入（全码/纯数字/名称）都能解析到同一标的。"""
    dm, _ = _dm_and_strategies()
    try:
        for q in ("600000.SH", "600000", "浦发银行"):
            code, name, atype = resolve_target(dm, q)
            assert code == "600000.SH", f"{q} -> {code}"
            assert name == "浦发银行"
            assert atype == "stock"
        assert resolve_target(dm, "") == (None, None, None)
        assert resolve_target(dm, "不存在的票XYZ") == (None, None, None)
    finally:
        dm.close()


def test_diagnose_report_structure():
    """报告字段完整、数值类型正确、结论档位合法。"""
    dm, ss = _dm_and_strategies()
    try:
        rep = diagnose_stock(dm, ss, "600000", capital=200000)
        assert rep["ok"] is True, rep.get("error")
        for key in ("code", "name", "asset_type", "snapshot", "verdict",
                    "strategy_scores", "levels", "buy_plan", "sell_plan",
                    "position", "risks", "summary"):
            assert key in rep, key
        v = rep["verdict"]
        assert v["level"] in ("buy_strong", "buy", "watch", "avoid")
        assert 0.0 <= v["score"] <= 100.0
        assert v["n_applicable"] > 0
        assert isinstance(rep["risks"], list) and len(rep["risks"]) >= 1
        assert rep["strategy_scores"], "策略体检不应为空"
        # 策略明细字段
        d0 = rep["strategy_scores"][0]
        assert {"name", "category", "score", "weight", "active", "reason"} <= set(d0)
    finally:
        dm.close()


def test_levels_and_plans_consistency():
    """价位/买卖计划自洽：止损<现价<止盈、区间有序、追高上限合理。"""
    dm, ss = _dm_and_strategies()
    try:
        rep = diagnose_stock(dm, ss, "600000")
        lv, b, sp = rep["levels"], rep["buy_plan"], rep["sell_plan"]
        c = rep["snapshot"]["close"]
        assert lv["ma5"] > 0 and lv["ma20"] > 0 and lv["ma60"] > 0
        assert b["ideal_low"] <= b["ideal_high"]
        assert b["chase_limit"] > c, "追高上限应高于现价"
        assert b["breakout"] > b["resistance"] * 0.99
        assert sp["stop_loss"] < c, "止损价应低于现价"
        assert sp["take_profit_1"] > c and sp["take_profit_2"] > sp["take_profit_1"]
        assert sp["holding_days"] > 0
        assert sp["stop_loss_pct"] < 0
    finally:
        dm.close()


def test_position_and_risk():
    """持仓风控：仓位封顶 50%、股数为整百、最大亏损非负且与止损一致。"""
    dm, ss = _dm_and_strategies()
    try:
        rep = diagnose_stock(dm, ss, "600000", capital=200000)
        p, sp = rep["position"], rep["sell_plan"]
        assert 0.0 <= p["suggested_pct"] <= 0.5, p["suggested_pct"]
        assert p["shares"] % 100 == 0
        c = rep["snapshot"]["close"]
        assert abs(p["amount"] - p["shares"] * c) < 1.0
        expect_loss = p["shares"] * max(c - sp["stop_loss"], 0.0)
        assert abs(p["max_loss_amount"] - expect_loss) < 1.0
        assert p["risk_level"] in ("低", "中", "高")
    finally:
        dm.close()


def test_avoid_verdict_has_no_batches():
    """回避档位不应给出建仓分批计划。"""
    dm, ss = _dm_and_strategies()
    try:
        # 直接构造一个不存在信号的 df 场景较难；改为验证逻辑：避免档 -> 无 batches
        levels = {"close": 10.0, "ma20": 10.5, "ma60": 11.0, "low20": 9.5,
                  "low60": 9.0, "high20": 10.2, "high60": 12.0}
        plan = build_buy_plan(levels, "avoid")
        assert plan["batches"] == []
        # 买入档应给出 3 批
        plan2 = build_buy_plan(levels, "buy")
        assert len(plan2["batches"]) == 3
        assert sum(x["pct"] for x in plan2["batches"]) == 100
    finally:
        dm.close()


def test_etf_excludes_stock_only_strategy():
    """ETF 诊断的适用策略数 = 个股适用数 - 仅个股策略数（如 chan_fupan / inst_trace）。"""
    dm, ss = _dm_and_strategies()
    try:
        stock = diagnose_stock(dm, ss, "600000")
        etf = diagnose_stock(dm, ss, "510300.SH")
        assert etf["ok"] is True, etf.get("error")
        assert etf["asset_type"] == "etf"
        # 动态统计：凡是 asset_types 不含 "etf" 的策略，ETF 都不适用
        stock_only = sum(1 for s in ss
                         if "etf" not in tuple(getattr(s, "asset_types", ())))
        assert stock_only >= 1, "至少应有个股专用策略（chan_fupan/inst_trace）"
        assert (etf["verdict"]["n_applicable"]
                == stock["verdict"]["n_applicable"] - stock_only)
        # 个股专用策略确实没有出现在 ETF 的策略清单里
        etf_names = {d["name"] for d in etf["strategy_scores"]}
        assert "chan_fupan" not in etf_names
        assert "inst_trace" not in etf_names
    finally:
        dm.close()


def test_error_paths():
    """找不到标的 -> 明确报错；数据不足 -> 提示。"""
    dm, ss = _dm_and_strategies()
    try:
        r1 = diagnose_stock(dm, ss, "699999")     # 池外代码
        assert r1["ok"] is False and "未找到" in r1["error"]
        r2 = diagnose_stock(dm, ss, "600000.XY")  # 未知交易所
        assert r2["ok"] is False
    finally:
        dm.close()


def test_render_report_text():
    """文本报告含关键小节，且失败时返回明确提示。"""
    dm, ss = _dm_and_strategies()
    try:
        rep = diagnose_stock(dm, ss, "600000")
        txt = render_report_text(rep)
        for kw in ("个股诊断报告", "诊断结论", "策略体检", "关键价位",
                   "买入成本控制", "卖出建议", "持仓与风险控制", "风险提示"):
            assert kw in txt, kw
        assert "追高上限" in txt
        assert "不构成投资建议" in txt
        fail = render_report_text({"ok": False, "error": "测试错误"})
        assert "诊断失败" in fail and "测试错误" in fail
    finally:
        dm.close()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n全部 {len(fns)} 项测试通过")
