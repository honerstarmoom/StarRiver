"""D大价值法（1 个）：把公开的「价值投资 + 高股息 + 资源」体系蒸馏为可计算的选股规则。

策略名：dang_value（价值法·高股息与资源）

方法来源：知乎投资人 MR Dang（主页注明为独立投资人、《价值投资功法》作者）的公开回答，
以及第三方对其公开观点的体系化梳理。需要说明：本策略是**对公开观点的规则化整理**，
不代表其本人观点，也未经其本人确认。

其方法可归纳为三块：
1. 市场观：A 股介于弱有效与半强有效之间 —— 技术分析（K 线）基本无效，
   有价值的是财务信息，所以「只看数字，不看文字」：产能、储量、股息率、PE
   才是决策依据，概念、故事、研报评级一律不看。
2. 组合观（其自述的「中国版永久组合」）：银行约 50%（替代现金/债券，吃股息）
   + 黄金约 25%（抗通胀）+ 生产资料（铜铝煤等）约 25%（进攻）。
   落到选股：偏好银行、贵金属、有色、煤炭等现金流稳定、有实物资产支撑的行业，
   回避高估值成长与概念炒作。
3. 纪律：股息率 >6% 分批建仓、涨幅 30% 卖 1/3、股息率 <3% 清仓、
   回调不加仓、高位不融资、不做空、不追涨、不预测。
   单标的 <15~20%、单行业 <30%、组合偏离目标 >5% 再平衡。

**本策略只承担其中的「选股」部分**（哪些标的当前符合价值法买点），
不承担「组合与仓位」部分（用大盘点位决定总仓位、约束行业比例、30% 止盈与
再平衡）—— 后者是组合层面的规则，无法表达为单只标的的分数。若要落地完整体系，
应在组合层另做一层仓位管理（GUI 的仓位建议与回测的 per_position_pct 是简化替代）。

可计算化映射：
- 股息率（dv_ttm）为核心：>=6% 满分，<3% 直接不合格（对应其清仓线）；
- 估值（pe_ttm / pb）：PE 越低越好、破净加分，PE<=20 是其明确的估值门槛；
- 行业属性：银行/黄金/有色/煤炭/石油/电力等核心配置加分，
  半导体/软件/互联网/传媒等高估值成长减分；
- 长期低位分位：股价处于近 2 年（约 500 交易日）区间低位，对应其
  「近 2 年 30% 分位以下」的买入条件；
- 不追高：近 20 日涨幅过大扣分，对应其「回调时买入而非创新高后追涨」；
- 防守性：低波动、回撤小加分（组合的防守属性）；
- 市值：微盘股直接淘汰，大盘蓝筹加分；
- 排雷：换手率异常放大（概念炒作特征）、近 20 日暴涨 → 直接淘汰。

数据依赖：ctx['basic']（股息率/PE/PB/市值/换手率，来自 tushare daily_basic）
与 ctx['industry']。缺失时降级为「行业 + 量价」近似并封顶 55 分，理由中明确标注。

局限：估值与股息率是快照数据，除权除息后需重新拉取；「只看数字」本身也意味着
该体系无法识别财务造假与基本面突变。仅供研究，不构成任何投资建议。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Signal, StrategyBase, register


def _no_data(reason: str) -> Signal:
    return Signal(0.0, reason)


# 行业关键词分档（对行业名做包含匹配，比精确枚举稳健）
# 注意顺序：先判 avoid，避免「电力设备」被「电力」误判为核心配置。
_AVOID_KW = ("半导体", "芯片", "软件", "计算机", "互联网", "传媒", "游戏",
             "军工", "航天", "生物", "疫苗", "人工智能", "通信设备", "电子",
             "光学", "光伏", "电池", "机器人", "电力设备", "电气设备",
             "电源设备", "风电")
_CORE_KW = ("银行", "煤炭", "石油", "有色", "铜", "铝", "黄金", "贵金属",
            "矿业", "采掘", "电力", "公用事业", "燃气", "水务", "钢铁",
            "港口", "高速公路", "铁路", "保险")
_SECOND_KW = ("建筑", "建材", "水泥", "房地产", "交通运输", "航空", "物流",
              "化工", "化纤", "纺织", "家电", "汽车", "食品", "饮料", "酿酒",
              "医药", "商业", "零售", "贸易")


def _industry_tier(industry: str) -> str:
    """行业分档：core / second / avoid / other。"""
    ind = str(industry or "")
    if any(k in ind for k in _AVOID_KW):
        return "avoid"
    if any(k in ind for k in _CORE_KW):
        return "core"
    if any(k in ind for k in _SECOND_KW):
        return "second"
    return "other"


def _num(basic, key):
    """从 basic 字典取数值；缺失/NaN/非法一律返回 None。"""
    if not isinstance(basic, dict):
        return None
    v = basic.get(key)
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return f


def _pos_in_range(d: pd.DataFrame, n: int = 500):
    """现价在近 n 日高低区间中的相对位置（0=区间最低，1=区间最高）。"""
    win = min(n, len(d))
    tail = d.tail(win)
    hi = float(tail["high"].max())
    lo = float(tail["low"].min())
    c = float(d["close"].iloc[-1])
    if hi <= lo:
        return 0.5, hi, lo, win
    return (c - lo) / (hi - lo), hi, lo, win


@register
class DangValue(StrategyBase):
    """价值法：高股息 + 低估值 + 资源/银行属性 + 长期低位，含追高与炒作排雷。"""

    name = "dang_value"
    desc = "价值法：高股息+低估值+资源银行属性+长期低位，含追高与概念炒作排雷"
    category = "价值"
    weight = 1.3
    asset_types = ("stock",)      # 依赖股息率/PE，ETF 无该口径

    MIN_BARS = 250

    def score(self, df: pd.DataFrame, ctx: dict) -> Signal:
        ctx = ctx or {}
        if df is None or len(df) < self.MIN_BARS:
            return _no_data(
                f"数据不足（需≥{self.MIN_BARS}行日线，实际"
                f"{0 if df is None else len(df)}行），无法评估长期分位"
            )
        d = df.copy()
        close = d["close"].astype(float)
        c = float(close.iloc[-1])
        basic = ctx.get("basic")
        industry = str(ctx.get("industry") or "")

        ret20 = c / float(close.iloc[-21]) - 1.0 if len(close) > 21 else 0.0
        ret250 = c / float(close.iloc[-251]) - 1.0 if len(close) > 251 else 0.0
        total_mv = _num(basic, "total_mv")          # 万元
        turnover = _num(basic, "turnover_rate")     # %
        pos, hi, lo, win = _pos_in_range(d, 500)

        # ---------------- 0. 排雷红线 ----------------
        if turnover is not None and turnover >= 15.0:
            return _no_data(
                f"排雷：换手率{turnover:.1f}%异常放大，属概念炒作特征，价值法不参与"
            )
        if ret20 >= 0.40:
            return _no_data(
                f"排雷：近20日已涨{ret20 * 100:.0f}%，属追高区间，回调后再看"
            )
        if total_mv is not None and total_mv < 5e5:
            return _no_data(
                f"排雷：总市值约{total_mv / 1e4:.0f}亿元，微盘股不在价值法标的范围内"
            )
        # 其买入清单明确要求「股价处于近 2 年 30% 分位以下」；
        # 落在区间顶部说明买点已过，不是建仓时机（宁可错过，不做错）。
        if pos >= 0.85:
            return _no_data(
                f"排雷：现价{c:.2f}处于近{win}日区间的{pos:.0%}分位（区间高点{hi:.2f}），"
                f"已不符合其「近2年30%分位以下」的买入条件，不在高位建仓"
            )

        # ---------------- 1. 股息率（核心）----------------
        dv = _num(basic, "dv_ttm")
        if dv is None:
            dv = _num(basic, "dv_ratio")
        if dv is None:
            dv_part, dv_note = 0.0, "股息率数据缺失"
        elif dv >= 6.0:
            dv_part, dv_note = 26.0, f"股息率{dv:.2f}%（达到其 >6% 的建仓标准）"
        elif dv >= 5.0:
            dv_part, dv_note = 22.0, f"股息率{dv:.2f}%"
        elif dv >= 4.0:
            dv_part, dv_note = 17.0, f"股息率{dv:.2f}%"
        elif dv >= 3.0:
            dv_part, dv_note = 7.0, f"股息率{dv:.2f}%（仅略高于其 3% 清仓线）"
        elif dv >= 1.5:
            dv_part, dv_note = 2.0, f"股息率{dv:.2f}%（偏低）"
        else:
            dv_part, dv_note = 0.0, f"股息率{dv:.2f}%（低于其 3% 清仓线）"

        # ---------------- 2. 估值 ----------------
        pe = _num(basic, "pe_ttm")
        if pe is None:
            pe = _num(basic, "pe")
        if pe is None or pe <= 0:
            pe_part, pe_note = -6.0, "PE 缺失或为负（亏损），不符合价值法"
        elif pe <= 8.0:
            pe_part, pe_note = 16.0, f"PE(TTM){pe:.1f}（极低估值）"
        elif pe <= 12.0:
            pe_part, pe_note = 13.0, f"PE(TTM){pe:.1f}"
        elif pe <= 20.0:
            pe_part, pe_note = 8.0, f"PE(TTM){pe:.1f}（≤20，符合其估值门槛）"
        elif pe <= 30.0:
            pe_part, pe_note = 2.0, f"PE(TTM){pe:.1f}（偏高）"
        else:
            pe_part, pe_note = -6.0, f"PE(TTM){pe:.1f}（超出其估值门槛）"

        # ---------------- 3. 破净 ----------------
        pb = _num(basic, "pb")
        if pb is None:
            pb_part, pb_note = 0.0, ""
        elif pb < 0.8:
            pb_part, pb_note = 6.0, f"PB{pb:.2f}（深度破净）"
        elif pb < 1.0:
            pb_part, pb_note = 4.5, f"PB{pb:.2f}（破净）"
        elif pb < 1.5:
            pb_part, pb_note = 2.0, f"PB{pb:.2f}"
        else:
            pb_part, pb_note = 0.0, f"PB{pb:.2f}"

        # ---------------- 4. 行业属性 ----------------
        tier = _industry_tier(industry)
        ind_part = {"core": 10.0, "second": 5.0,
                    "avoid": -6.0, "other": 0.0}[tier]
        tier_note = {
            "core": f"行业「{industry}」属其核心配置（银行/资源/公用事业）",
            "second": f"行业「{industry}」属次级配置",
            "avoid": f"行业「{industry}」属高估值成长，价值法回避",
            "other": f"行业「{industry or '未知'}」不在其配置偏好内",
        }[tier]

        # ---------------- 5. 长期低位分位 ----------------
        if pos <= 0.30:
            pos_part = 18.0
        elif pos <= 0.45:
            pos_part = 13.0
        elif pos <= 0.60:
            pos_part = 7.0
        elif pos <= 0.75:
            pos_part = 0.0
        else:
            pos_part = -8.0
        pos_note = f"现价{c:.2f}处于近{win}日区间[{lo:.2f},{hi:.2f}]的{pos:.0%}分位"

        # ---------------- 6. 不追高 ----------------
        if ret20 <= 0.05:
            chase_part = 7.0
        elif ret20 <= 0.15:
            chase_part = 4.0
        elif ret20 <= 0.30:
            chase_part = 1.0
        else:
            chase_part = -10.0
        chase_note = f"近20日{ret20 * 100:+.1f}%"
        profit_note = ""
        if ret250 >= 0.30:
            profit_note = f"；近一年已涨{ret250 * 100:.0f}%，若已持有按纪律减 1/3"

        # ---------------- 7. 防守性 ----------------
        pct = d["pct_chg"].astype(float).tail(120) if "pct_chg" in d.columns else None
        vol_ann = float(pct.std()) * np.sqrt(252) if pct is not None and len(pct) > 20 else 0.0
        wc = close.tail(120)
        drawdown = (float((wc / wc.cummax() - 1.0).min() * 100)
                    if len(wc) > 5 else 0.0)
        def_part = 0.0
        if vol_ann <= 20.0:
            def_part += 4.0
        elif vol_ann <= 30.0:
            def_part += 2.5
        if drawdown >= -20.0:
            def_part += 3.0
        elif drawdown >= -35.0:
            def_part += 1.5
        def_note = f"年化波动{vol_ann:.1f}%、近120日最大回撤{drawdown:.1f}%"

        # ---------------- 8. 市值 ----------------
        if total_mv is None:
            mv_part, mv_note = 0.0, "市值数据缺失"
        elif total_mv >= 2e6:
            mv_part, mv_note = 2.0, f"总市值约{total_mv / 1e4:.0f}亿元（大盘蓝筹）"
        elif total_mv >= 5e5:
            mv_part, mv_note = 1.0, f"总市值约{total_mv / 1e4:.0f}亿元"
        else:
            mv_part, mv_note = 0.0, f"总市值约{total_mv / 1e4:.0f}亿元"

        # ---------------- 合成 ----------------
        base = (dv_part + pe_part + pb_part + ind_part + pos_part
                + chase_part + def_part + mv_part)
        # 共振：高股息 + 低估值 + 长期低位 —— 其体系里最标准的买点
        resonance = (dv is not None and dv >= 4.0
                     and pe is not None and 0 < pe <= 20
                     and pos <= 0.45)
        if resonance:
            base += 8.0
        # 无基本面数据 → 降级为「行业 + 量价」近似，封顶 55 分（不主导出票）
        degraded = dv is None and pe is None
        if degraded:
            base = min(base, 55.0)

        score = float(max(0.0, min(100.0, base)))
        if score < 30.0:
            return _no_data(
                f"价值法不达标（股息{dv_part:.0f}/估值{pe_part:.0f}/破净{pb_part:.0f}"
                f"/行业{ind_part:.0f}/分位{pos_part:.0f}/追高{chase_part:.0f}"
                f"/防守{def_part:.0f}/市值{mv_part:.0f}={base:.0f}分<30）："
                f"{dv_note}；{pe_note}；{pos_note}"
            )

        reason = (
            f"【价值法】{dv_note}；{pe_note}"
            + (f"；{pb_note}" if pb_note else "")
            + f"；{tier_note}；{pos_note}（{chase_note}）"
            + f"；{def_note}；{mv_note}"
            + profit_note
            + ("；★高股息+低估值+低位共振" if resonance else "")
            + ("；⚠无基本面数据，已降级为量价近似（上限55分）" if degraded else "")
            + f"｜合计{score:.0f}分"
        )
        # 其体系的持有周期偏长（"慢即是快"），止盈线即其 30% 纪律
        return Signal(score, reason, holding_days=60, profit_target_pct=30.0)
