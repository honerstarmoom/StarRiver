"""StarRiver 回测引擎（SPEC 3.4）。

撮合规则（严格无未来函数）：
- T 日收盘后计算信号；T+1 开盘价 ±滑点 成交（买入 +slippage，卖出 -slippage）。
- 当日买入当日不可卖（A 股 T+1）：卖出委托最早在买入次日开盘执行。
- 买入过滤：执行日一字涨停（open==high==low==close 且 pct_chg>=9.8%）不可买。
- 费用：买入佣金 max(commission*金额, min_commission)；卖出佣金 + 印花税；100 股整手。
- equity 每日收盘盯市。

组合评分（与 picker 同一规则，见 picker.daily.combine_scores）：
- 仅"有信号"策略（score>=30）参与加权平均；买入还需通过共识门槛
  （有信号策略数 >= min(2, 适用策略数)）；
- 全部策略无信号时 combined score 记 0.0，触发"评分跌破 exit_threshold"卖出
  （共识瓦解离场）。

全程使用 logging，不 print；progress_cb 可选，签名 progress_cb(frac: float, msg: str)。

性能（用户反馈「回测要等好几个小时都不出结果」）：
- 瓶颈在「逐标的逐日重新算 23 个策略」：全主板 1 年 ≈ 3200 只 × 241 日 ≈ 77 万次
  组合打分，单次约 40ms，单进程要 8~17 小时。因此：
  1) **多进程**按标的切块并行（spawn，模块级 worker，Windows 安全），
     默认 CPU-1（上限 16）→ 实测加速 8~13 倍；
  2) **不再逐日保存 reasons 字符串**：77 万条 × 1KB+ 要占上 GB 内存，而撮合
     根本用不到它（成交记录里的 reason 是买卖原因，不是策略理由）；
  3) `cfg.eval_step` 可让信号**每 N 个交易日评估一次**（决策点抽稀），
     不动任何行情数据、成交仍是 T+1 开盘，只是少做几次决策；
  4) 进度带「已用 / 预计剩余」，并支持 `should_stop` 中途停止。
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ..picker.daily import combine_scores, consensus_ok  # 组合评分规则单一事实源

logger = logging.getLogger(__name__)

_TRADE_COLS = ["ts_code", "buy_date", "buy_price", "sell_date", "sell_price",
               "shares", "pnl", "pnl_pct", "reason"]
_EQUITY_COLS = ["date", "cash", "pos_value", "total"]

# 一字涨停判定阈值（百分比）
_LIMIT_UP_PCT = 9.8

# 少于这么多标的时不值得开多进程（进程启动 + 传数据的开销更大）。
# 测试里的回测标的数都远小于它，因此测试始终走单进程，行为完全确定。
_PARALLEL_MIN_STOCKS = 24
# 每个并行任务处理的标的数。小一点更好：本机是混合架构（Intel Ultra 5 125H，
# 4P+8E+2LPE），同样长的大块任务落在能效核上会把整体耗时拖成最慢那个核的速度；
# 切成小块 + imap_unordered 动态派发，快核自然会多领几块。太小则 IPC 开销上升。
_PARALLEL_CHUNK = 2
# 并行度上限：再多收益递减，且每个子进程都要占一份内存
_MAX_WORKERS = 16


class BacktestCancelled(Exception):
    """用户在回测过程中点了「停止」。"""


@dataclass
class BTConfig:
    start: str                       # 'YYYYMMDD'
    end: str                         # 'YYYYMMDD'
    init_cash: float = 200000
    max_positions: int = 2           # 同时持仓上限
    per_position_pct: float = 0.5    # 单票仓位占权益比例
    commission: float = 0.00025
    min_commission: float = 5.0
    stamp_tax: float = 0.0005
    slippage: float = 0.001
    score_threshold: float = 60      # 买入信号阈值
    exit_threshold: float = 30       # 评分跌破则卖出
    stop_loss: float = -0.08
    take_profit: float = 0.25
    # 信号评估间隔（交易日）：1 = 逐日精确（默认）；N>1 = 每 N 个交易日评估一次。
    # 只抽稀「决策点」，不改任何行情数据、不改 T+1 开盘成交，属可解释的近似。
    eval_step: int = 1
    # 并行进程数：0 = 自动（CPU-1，上限 16）；1 = 强制单进程
    workers: int = 0


@dataclass
class BTResult:
    equity: pd.DataFrame             # date, cash, pos_value, total
    trades: pd.DataFrame             # 见 _TRADE_COLS
    metrics: dict                    # total_return/annual_return/max_drawdown/sharpe/win_rate/trade_count
    yearly: pd.Series                # 年度收益率（index=年）


def _to_ts(d: str) -> pd.Timestamp:
    return pd.Timestamp(pd.to_datetime(str(d)))


def _is_one_word_limit_up(bar: pd.Series) -> bool:
    """一字涨停：open==high==low==close 且涨幅 >= 9.8%。"""
    o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
    if not (o == h == l == c):
        return False
    pct = bar["pct_chg"] if "pct_chg" in bar and pd.notna(bar["pct_chg"]) else np.nan
    if pd.isna(pct):
        pre = bar["pre_close"] if "pre_close" in bar else np.nan
        if pd.isna(pre) or pre == 0:
            return False
        pct = (c / pre - 1.0) * 100.0
    return pct >= _LIMIT_UP_PCT


def _buy_fee(amount: float, cfg: BTConfig) -> float:
    return max(cfg.commission * amount, cfg.min_commission)


def _sell_fee(amount: float, cfg: BTConfig) -> float:
    return max(cfg.commission * amount, cfg.min_commission) + cfg.stamp_tax * amount


def _strategy_weight(st) -> float:
    w = getattr(st, "weight", 1.0)
    try:
        w = float(w)
    except (TypeError, ValueError):
        w = 1.0
    return w if w > 0 else 1.0


def _combined_score(strategies, df: pd.DataFrame, ctx: dict, asset_type: str,
                    want_reasons: bool = False):
    """多策略组合打分（与 picker.daily.combine_scores 同一规则）。

    返回 (total_score|None, n_active, n_applicable, reasons)：
    - 无适用策略 -> (None, 0, 0, '')；
    - 有适用策略但均无信号 -> (0.0, 0, n_app, reasons)，用于触发"共识瓦解"卖出；
    - 有信号 -> 有信号策略加权平均分, n_active, n_app, reasons。

    want_reasons=False 时不拼理由串：回测逐日调用几十万次，每条理由串 1KB+，
    全量保存会吃掉上 GB 内存，而撮合逻辑并不使用它。
    """
    scored = []
    parts = []
    for st in strategies:
        ats = getattr(st, "asset_types", ("stock", "etf"))
        if asset_type not in ats:
            continue
        sig = st.score(df, ctx)
        w = _strategy_weight(st)
        scored.append((st, w, float(sig.score)))
        if want_reasons:
            parts.append(f"{getattr(st, 'name', type(st).__name__)}:"
                         f"{float(sig.score):.0f}({sig.reason})")
    total, n_active, n_app = combine_scores(scored)
    return total, n_active, n_app, "; ".join(parts)


# --------------------------------------------------------------------------
# 并行预计算信号：worker 必须是**模块级函数**（可 pickle）
# --------------------------------------------------------------------------
_WORKER: dict = {}


def _init_worker(strat_names):
    """子进程初始化：只加载需要的策略实例（策略对象本身不可 pickle）。"""
    try:
        from ..strategies import load_strategies
        _WORKER["strategies"] = load_strategies(enabled=list(strat_names))
    except Exception as exc:  # noqa: BLE001  —— 子进程里不能抛，否则整批失败
        logger.warning("子进程加载策略失败: %s", exc)
        _WORKER["strategies"] = []


def _score_chunk(payload):
    """子进程任务：给一小批标的预计算信号序列。

    payload = (codes, frames, cal_iso, asset_map, industry_map)
    返回 {ts_code: {iso_date: (score, n_active, n_app)}}（不含 reasons）。
    """
    codes, frames, cal_iso, asset_map, industry_map = payload
    strategies = _WORKER.get("strategies") or []
    out = {}
    for ts in codes:
        df = frames.get(ts)
        if df is None or df.empty:
            out[ts] = {}
            continue
        pos = {d: i for i, d in enumerate(df["date"])}
        at = asset_map.get(ts, "stock")
        ind = industry_map.get(ts, "") or ""
        s = {}
        for iso in cal_iso:
            d = pd.Timestamp(iso)
            i = pos.get(d)
            if i is None:
                continue
            # 刻意不注入 ctx['basic']：basic 只保存最新一期快照，注入会造成
            # 未来函数（见 run_backtest 里的说明）。
            ctx = {"date": d.strftime("%Y%m%d"), "asset_type": at,
                   "moneyflow": None, "top_list": None,
                   "basic": None, "industry": ind}
            score, n_active, n_app, _ = _combined_score(
                strategies, df.iloc[: i + 1], ctx, at)
            if score is not None:
                s[iso] = (score, n_active, n_app)
        out[ts] = s
    return out


def _resolve_workers(requested, n_stocks: int) -> int:
    """决定并行进程数：0/None = 自动（CPU-1，上限 16），1 = 单进程。"""
    try:
        req = int(requested or 0)
    except (TypeError, ValueError):
        req = 0
    if req == 1 or n_stocks < _PARALLEL_MIN_STOCKS:
        return 1
    if req > 1:
        return min(req, _MAX_WORKERS, max(n_stocks, 1))
    return max(1, min((os.cpu_count() or 2) - 1, _MAX_WORKERS, n_stocks))


def _fmt_dur(sec: float) -> str:
    sec = max(0, int(sec))
    if sec >= 3600:
        return f"{sec // 3600}小时{sec % 3600 // 60:02d}分"
    if sec >= 60:
        return f"{sec // 60}分{sec % 60:02d}秒"
    return f"{sec}秒"


class _Reporter:
    """把「已完成/总数」换算成进度 + 已用时长 + 预计剩余。

    用户反馈「等好几个小时都不出结果」，核心是**不知道还要等多久**。
    这里最多输出 ~40 次进度，避免刷爆日志区。
    """

    def __init__(self, progress_cb, lo: float, hi: float, total: int, label: str):
        self._cb = progress_cb
        self._lo, self._hi = lo, hi
        self._total = max(int(total), 1)
        self._label = label
        self._done = 0
        self._t0 = time.monotonic()
        self._next = 0.0

    def advance(self, n: int = 1, force: bool = False):
        self._done += n
        if self._cb is None:
            return
        frac = self._done / self._total
        if not force and frac < self._next:
            return
        self._next = frac + 0.04
        elapsed = time.monotonic() - self._t0
        eta = elapsed * (self._total - self._done) / max(self._done, 1)
        self._cb(self._lo + (self._hi - self._lo) * min(frac, 1.0),
                 f"{self._label} {self._done}/{self._total} "
                 f"({frac * 100:.0f}%)｜已用 {_fmt_dur(elapsed)}"
                 f"｜预计剩余 {_fmt_dur(eta)}")

    def finish(self):
        self.advance(0, force=True)


def _parallel_ok(strategies) -> bool:
    """并行路径是否可用。

    子进程是独立解释器，只能靠「策略名 + 注册表」重建策略实例（策略对象本身
    不可 pickle）。因此只有**全部策略都能按名字重建、且权重一致**时才允许并行；
    否则（测试里的假策略、用户临时改过权重的实例）必须退回单进程，保证结果一致。
    """
    names = [getattr(s, "name", "") for s in strategies]
    if not names or any(not n for n in names) or len(set(names)) != len(names):
        return False
    try:
        from ..strategies import load_strategies
        rebuilt = {getattr(s, "name", ""): s
                   for s in load_strategies(enabled=list(names))}
    except Exception:  # noqa: BLE001
        return False
    if set(rebuilt) != set(names):
        return False
    for s in strategies:
        if abs(_strategy_weight(rebuilt[s.name]) - _strategy_weight(s)) > 1e-9:
            return False
    return True


def _precompute_signals(data, pos_of, cal, asset_map, industry_map, strategies,
                        cfg, progress_cb=None, should_stop=None):
    """逐标的逐日预计算信号（仅用 <=T 的数据，无未来函数）。

    返回 sigs[ts_code][Timestamp] = (score, n_active, n_app)。
    """
    step = max(1, int(getattr(cfg, "eval_step", 1) or 1))
    eval_days = list(cal)[::step]
    if not eval_days:
        return {}
    cal_iso = [d.strftime("%Y-%m-%d") for d in eval_days]
    names = [getattr(s, "name", "") for s in strategies
             if getattr(s, "name", "")]
    n_sig = sum(1 for ts in data for d in eval_days if d in pos_of.get(ts, {}))
    rep = _Reporter(progress_cb, 0.0, 0.5, n_sig, "预计算信号")
    workers = _resolve_workers(getattr(cfg, "workers", 0), len(data))
    if workers > 1 and not _parallel_ok(strategies):
        workers = 1

    sigs: dict[str, dict] = {}
    if workers > 1:
        try:
            _precompute_parallel(data, cal_iso, asset_map, industry_map, names,
                                 workers, sigs, rep, should_stop)
            rep.finish()
            return sigs
        except BacktestCancelled:
            raise
        except Exception as exc:  # noqa: BLE001  —— 并行不可用时退回单进程
            logger.warning("多进程预计算失败（%s），改用单进程", exc)
            sigs.clear()
            rep = _Reporter(progress_cb, 0.0, 0.5, n_sig, "预计算信号")

    for ts_code, df in data.items():
        if should_stop is not None and should_stop():
            raise BacktestCancelled()
        asset_type = asset_map.get(ts_code, "stock")
        ind = industry_map.get(ts_code, "") or ""
        pos = pos_of.get(ts_code) or {}
        s: dict = {}
        for d in eval_days:
            i = pos.get(d)
            if i is None:
                continue
            ctx = {"date": d.strftime("%Y%m%d"), "asset_type": asset_type,
                   "moneyflow": None, "top_list": None,
                   "basic": None, "industry": ind}
            score, n_active, n_app, _ = _combined_score(
                strategies, df.iloc[: i + 1], ctx, asset_type)
            if score is not None:
                s[d] = (score, n_active, n_app)
            rep.advance()
        sigs[ts_code] = s
    rep.finish()
    return sigs


def _precompute_parallel(data, cal_iso, asset_map, industry_map, names,
                         workers, sigs, rep, should_stop):
    """多进程版本：按标的切块、worker 内复用策略实例、结果流式回传。

    注意 payload 只带**本块标的**的 asset/industry：全市场 asset_map 有 4700+
    条，若每块都整份传过去，800 块就是几十 MB 的纯 IPC 开销。
    """
    codes = list(data)
    # 块大小自适应：保证每个进程至少拿到 6 块，否则「24 只标的 × 16 进程」这种
    # 小样本会只切出几块、一半进程空转（实测加速比只有 4x，而分块充分时更高）。
    chunk = max(1, min(_PARALLEL_CHUNK,
                       -(-len(codes) // max(workers * 6, 1))))
    chunks = [codes[i:i + chunk] for i in range(0, len(codes), chunk)]
    payloads = [(ch, {c: data[c] for c in ch}, cal_iso,
                 {c: asset_map.get(c, "stock") for c in ch},
                 {c: industry_map.get(c, "") for c in ch})
                for ch in chunks]
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=workers, initializer=_init_worker,
                    initargs=(names,))
    try:
        for part in pool.imap_unordered(_score_chunk, payloads):
            if should_stop is not None and should_stop():
                raise BacktestCancelled()
            for ts, s in part.items():
                sigs[ts] = {pd.Timestamp(k): v for k, v in s.items()}
                rep.advance(len(s))
    finally:
        pool.terminate()
        pool.join()


def run_backtest(dm, strategies: list, universe: list, cfg: BTConfig,
                 progress_cb: Optional[Callable] = None,
                 should_stop: Optional[Callable] = None) -> BTResult:
    """按 SPEC 3.4 运行回测。strategies 为 StrategyBase 鸭子类型列表。

    should_stop: 可选的无参可调用对象，返回 True 时抛 BacktestCancelled
    （供界面上的「停止回测」按钮中断十几小时的预计算）。
    """
    strategies = list(strategies or [])
    start_ts, end_ts = _to_ts(cfg.start), _to_ts(cfg.end)

    # ---- 1. 逐标的取数（含 start 之前的历史，供指标预热；信号只用到 T 日为止的数据）----
    asset_map = {}
    industry_map = {}
    try:
        pool = dm.get_stock_pool()
        if pool is not None and not pool.empty:
            asset_map = dict(zip(pool["ts_code"], pool["asset_type"]))
            # 行业是静态分类（不随时间变化），注入 ctx 不构成未来函数；
            # 让依赖行业的策略在缺基本面时仍能走有意义的降级路径。
            if "industry" in pool.columns:
                industry_map = {k: (v or "") for k, v in
                                zip(pool["ts_code"], pool["industry"])}
    except Exception as exc:  # DataManager 鸭子类型可能没有股票池
        logger.debug("get_stock_pool 不可用，asset_type 默认 stock: %s", exc)

    data: dict[str, pd.DataFrame] = {}
    bars: dict[str, pd.DataFrame] = {}   # ts -> df indexed by date
    pos_of: dict[str, dict] = {}         # ts -> {date: iloc}
    for ts_code in universe:
        df = dm.get_daily(ts_code, None, cfg.end)
        if df is None or df.empty:
            logger.warning("%s 无行情数据，跳过", ts_code)
            continue
        df = df.sort_values("date").reset_index(drop=True)
        df["date"] = pd.to_datetime(df["date"])
        data[ts_code] = df
        bars[ts_code] = df.set_index("date")
        pos_of[ts_code] = {d: i for i, d in enumerate(df["date"])}

    if not data:
        logger.warning("universe 内无任何行情数据，返回空结果")
        return _empty_result()

    # ---- 2. 交易日历（universe 内交易日并集，限定 [start, end]）----
    all_dates = sorted({d for df in data.values() for d in df["date"]})
    cal = [d for d in all_dates if start_ts <= d <= end_ts]
    if not cal:
        logger.warning("回测区间内无交易日")
        return _empty_result()

    # ---- 3. 预计算每个标的在区间内各交易日的信号序列（仅用 <=T 的数据，无未来函数）----
    # sigs[ts][date] = (total_score, n_active, n_app)
    # 说明：默认逐日精确；cfg.eval_step>1 时只抽稀"决策点"，行情与成交口径不变。
    sigs = _precompute_signals(data, pos_of, cal, asset_map, industry_map,
                               strategies, cfg, progress_cb, should_stop)

    # ---- 4. 逐日模拟 ----
    cash = float(cfg.init_cash)
    holdings: dict[str, dict] = {}   # ts -> {shares, buy_price, buy_date, cost}
    pending_buys: list = []          # [(ts_code, score)]
    pending_sells: dict = {}         # ts_code -> reason
    equity_rows: list = []
    trade_rows: list = []
    last_close: dict[str, float] = {}
    rep_sim = _Reporter(progress_cb, 0.5, 1.0, len(cal), "回测模拟")

    def _bar(ts_code, d):
        b = bars[ts_code]
        return b.loc[d] if d in b.index else None

    for day_i, t in enumerate(cal):
        if should_stop is not None and should_stop():
            raise BacktestCancelled()
        t_str = t.strftime("%Y%m%d")

        # -- 4a. 开盘先卖（T 日收盘产生的卖出委托，T+1 开盘成交）--
        for ts_code, reason in list(pending_sells.items()):
            if ts_code not in holdings:
                pending_sells.pop(ts_code, None)
                continue
            bar = _bar(ts_code, t)
            if bar is None:
                logger.debug("%s %s 无行情（停牌?），卖出委托顺延", ts_code, t_str)
                continue  # 保留委托，下一交易日再试
            px = float(bar["open"]) * (1.0 - cfg.slippage)
            h = holdings.pop(ts_code)
            amount = px * h["shares"]
            fee = _sell_fee(amount, cfg)
            cash += amount - fee
            pnl = (amount - fee) - h["cost"]
            trade_rows.append({
                "ts_code": ts_code, "buy_date": h["buy_date"], "buy_price": h["buy_price"],
                "sell_date": t_str, "sell_price": px, "shares": h["shares"],
                "pnl": pnl, "pnl_pct": pnl / h["cost"] if h["cost"] else 0.0,
                "reason": reason,
            })
            pending_sells.pop(ts_code, None)

        # -- 4b. 开盘后买（按信号分从高到低，受 max_positions / 现金约束）--
        if pending_buys:
            prev_total = equity_rows[-1][3] if equity_rows else float(cfg.init_cash)
            for ts_code, score in sorted(pending_buys, key=lambda x: -x[1]):
                if len(holdings) >= cfg.max_positions:
                    break
                if ts_code in holdings or ts_code in pending_sells:
                    continue
                bar = _bar(ts_code, t)
                if bar is None:
                    continue
                if _is_one_word_limit_up(bar):
                    logger.info("%s %s 一字涨停，放弃买入", ts_code, t_str)
                    continue
                px = float(bar["open"]) * (1.0 + cfg.slippage)
                if px <= 0:
                    continue
                target = cfg.per_position_pct * prev_total
                shares = int(target // (px * 100.0)) * 100
                while shares > 0:
                    amount = shares * px
                    if amount + _buy_fee(amount, cfg) <= cash + 1e-9:
                        break
                    shares -= 100
                if shares <= 0:
                    logger.debug("%s %s 现金不足一手，放弃买入", ts_code, t_str)
                    continue
                amount = shares * px
                fee = _buy_fee(amount, cfg)
                cash -= amount + fee
                holdings[ts_code] = {"shares": shares, "buy_price": px,
                                     "buy_date": t_str, "cost": amount + fee}
            pending_buys = []

        # -- 4c. 收盘盯市 --
        pos_value = 0.0
        for ts_code, h in holdings.items():
            bar = _bar(ts_code, t)
            if bar is not None:
                last_close[ts_code] = float(bar["close"])
            px = last_close.get(ts_code, h["buy_price"])
            pos_value += h["shares"] * px
        equity_rows.append((t, cash, pos_value, cash + pos_value))
        rep_sim.advance()

        # -- 4d. 收盘后算信号，生成 T+1 委托（最后一日不再产生委托）--
        if day_i == len(cal) - 1:
            break
        for ts_code, s in sigs.items():
            sig = s.get(t)
            if sig is None:
                continue
            score, n_active, n_app = sig
            if ts_code in holdings:
                if ts_code in pending_sells:
                    continue
                bar = _bar(ts_code, t)          # 只有持仓才需要收盘价
                if bar is None:
                    continue
                h = holdings[ts_code]
                ret = float(bar["close"]) / h["buy_price"] - 1.0
                if ret <= cfg.stop_loss:
                    pending_sells[ts_code] = f"止损({ret:.2%})"
                elif ret >= cfg.take_profit:
                    pending_sells[ts_code] = f"止盈({ret:.2%})"
                elif score < cfg.exit_threshold:
                    # 评分跌破（含 n_active=0 共识瓦解时 score=0）
                    pending_sells[ts_code] = f"评分跌破{cfg.exit_threshold:.0f}({score:.0f})"
            else:
                if (score >= cfg.score_threshold and ts_code not in pending_sells
                        and consensus_ok(n_active, n_app)):
                    pending_buys.append((ts_code, score))
    rep_sim.finish()

    # ---- 5. 汇总 ----
    equity = pd.DataFrame(equity_rows, columns=_EQUITY_COLS)
    trades = pd.DataFrame(trade_rows, columns=_TRADE_COLS)
    metrics = _compute_metrics(equity, trades, cfg)
    yearly = _compute_yearly(equity, cfg)
    logger.info("回测完成: trades=%d total_return=%.2f%% max_dd=%.2f%%",
                metrics["trade_count"], metrics["total_return"] * 100,
                metrics["max_drawdown"] * 100)
    return BTResult(equity=equity, trades=trades, metrics=metrics, yearly=yearly)


def _empty_result() -> BTResult:
    return BTResult(
        equity=pd.DataFrame(columns=_EQUITY_COLS),
        trades=pd.DataFrame(columns=_TRADE_COLS),
        metrics={"total_return": 0.0, "annual_return": 0.0, "max_drawdown": 0.0,
                 "sharpe": 0.0, "win_rate": 0.0, "trade_count": 0},
        yearly=pd.Series(dtype=float),
    )


def _compute_metrics(equity: pd.DataFrame, trades: pd.DataFrame, cfg: BTConfig) -> dict:
    if equity.empty:
        return {"total_return": 0.0, "annual_return": 0.0, "max_drawdown": 0.0,
                "sharpe": 0.0, "win_rate": 0.0, "trade_count": int(len(trades))}
    total = equity["total"]
    total_return = float(total.iloc[-1] / cfg.init_cash - 1.0)
    n = len(equity)
    annual_return = float((1.0 + total_return) ** (252.0 / n) - 1.0) if n > 0 and total_return > -1 else -1.0
    dd = total / total.cummax() - 1.0
    max_drawdown = float(dd.min())
    rets = total.pct_change().dropna()
    if len(rets) > 1 and rets.std() > 0:
        sharpe = float(rets.mean() / rets.std() * np.sqrt(252.0))
    else:
        sharpe = 0.0
    trade_count = int(len(trades))
    win_rate = float((trades["pnl"] > 0).mean()) if trade_count else 0.0
    return {"total_return": total_return, "annual_return": annual_return,
            "max_drawdown": max_drawdown, "sharpe": sharpe,
            "win_rate": win_rate, "trade_count": trade_count}


def _compute_yearly(equity: pd.DataFrame, cfg: BTConfig) -> pd.Series:
    """按年收益率（每年末权益 / 上年末权益 - 1；首年相对初始资金）。"""
    if equity.empty:
        return pd.Series(dtype=float)
    s = equity.set_index("date")["total"]
    year_last = s.groupby(s.index.year).last()
    yearly = year_last / year_last.shift(1) - 1.0
    yearly.iloc[0] = year_last.iloc[0] / cfg.init_cash - 1.0
    yearly.index.name = "year"
    return yearly
