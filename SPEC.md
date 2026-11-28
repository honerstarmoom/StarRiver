# StarRiver（星河）低频量化选股系统 — SPEC（单一事实源）

> 所有子代理必须严格遵守本文件的接口契约、数据模式与文件归属。不得擅自更改其他模块的接口。

## 0. 总览
- 目标：A 股沪深主板 + ETF 的低频（日线）选股/回测桌面系统，T+1 手动交易辅助。
- 运行：Windows + VS Code，`pip install -r requirements.txt` 后 `python run.py`。
- GUI：Tkinter（标准库）+ matplotlib 嵌入。除 matplotlib/pandas/numpy/tushare/pyyaml 外尽量零依赖。
- 数据源：tushare pro。用户积分低/不确定：核心功能仅依赖 `stock_basic / fund_basic / fund_daily / daily / trade_cal / adj_factor(可选降级)`。
  高权限接口（moneyflow、top_list 龙虎榜、stk_limit 等）一律通过 `DataManager.try_api()` 优雅降级：调用失败返回 None，策略自动使用量价近似替代，绝不抛异常中断。
- 股票池过滤：剔除科创板(688/689)、创业板(300/301)、北交所(8/4/920 开头)、ST/*ST（选股时过滤，池信息保留标记）。
  主板股票：600/601/603/605.SH、000/001/002/003.SZ。ETF：510/511/512/513/515/516/517/518/560/561/562/563.SH、159.SZ（剔除 588 科创类）。
- 内存友好：日线级、SQLite 增量缓存、按需加载，不一次性加载全市场进内存做长时序计算。

## 1. 目录与文件归属
```
StarRiver/
├── run.py                     # [Agent A] 入口：from starriver.gui.app import main; main()
├── config.yaml                # [Agent A] 全部配置项（含注释）
├── requirements.txt           # [Agent A]
├── README.md                  # [Agent D] 傻瓜手册
├── plan.md / SPEC.md          # 已存在
└── starriver/
    ├── __init__.py            # [骨架已含] __version__ = "1.0.0"
    ├── data/                  # [Agent A]
    │   ├── __init__.py        # 导出 DataManager
    │   ├── manager.py         # DataManager（tushare + SQLite 缓存 + 降级）
    │   ├── universe.py        # 主板/ETF 过滤函数
    │   └── mock.py            # 无 token 离线 mock 数据生成器
    ├── factors/               # [Agent B]
    │   ├── __init__.py
    │   └── indicators.py      # 纯 pandas 指标库
    ├── strategies/            # [Agent B]
    │   ├── __init__.py        # 导出 load_strategies, StrategyBase, Signal
    │   ├── base.py            # 策略基类 + Signal + 注册装饰器
    │   ├── registry.py        # 自动发现 builtin + custom
    │   ├── builtin_classic.py # 经典策略（8 个）
    │   ├── builtin_chan.py    # 缠论策略（6 个）
    │   ├── builtin_money.py   # 资金/龙虎榜/涨停策略（5 个，含降级）
    │   ├── builtin_fupan.py   # 缠论复盘·多周期共振（1 个，用户经验固化）
    │   └── custom/
    │       ├── __init__.py
    │       └── my_strategy_template.py  # 用户自定义策略模板（详细注释）
    ├── backtest/              # [Agent C]
    │   ├── __init__.py        # 导出 run_backtest, BTConfig, BTResult
    │   └── engine.py
    ├── picker/                # [Agent C]
    │   ├── __init__.py        # 导出 daily_pick, position_advice, etf_pick, sector_pick,
    │   │                      #      diagnose_stock, render_report_text, resolve_target
    │   ├── daily.py           # 个股选股流水线
    │   ├── multi_asset.py     # ETF / 板块筛选
    │   └── diagnose.py        # 个股诊断报告（多策略体检 + 买卖/风控建议）
    ├── gui/                   # [Agent D]
    │   ├── __init__.py
    │   ├── app.py             # Tkinter 主程序，def main()
    │   ├── widgets.py         # 可复用组件（可排序表格 / 图表 / 主题）
    │   └── config.py          # 配置加载与格式化工具
    └── tests/                 # [各自 Agent 写自己的测试文件]
        ├── test_data.py       # [A]
        ├── test_strategies.py # [B]
        ├── test_backtest.py   # [C]
        ├── test_config.py     # 配置模块
        ├── test_diagnose.py   # 个股诊断模块
        └── test_integration.py# 端到端联调
```
冲突规则：每个 Agent 只写自己归属的文件；`run.py/config.yaml/requirements.txt` 归 A；`README.md` 归 D。

## 2. 核心数据契约

### 2.1 日线 DataFrame（模块间传递的唯一行情格式）
`pd.DataFrame`，按 date 升序，列：
| 列 | 类型 | 说明 |
|---|---|---|
| ts_code | str | 如 '600000.SH' |
| date | pandas.Timestamp | 交易日期 |
| open/high/low/close/pre_close | float | 前复权价（若 adj_factor 不可用则为原始价，策略不得依赖绝对价水平做跨股比较） |
| vol | float | 成交量（手） |
| amount | float | 成交额（千元） |
| pct_chg | float | 涨跌幅 % |

### 2.2 config.yaml 键（A 定义，全系统使用）
```yaml
tushare_token: "YOUR_TOKEN"      # 用户填写
capital: 200000                  # 现有资金（GUI 可改）
data_dir: "data_cache"           # SQLite 目录
history_days: 800                # 首次下载天数
top_n: 2                         # 每日推荐只数
min_amount_yi: 1.0               # 流动性过滤：日均成交额（亿元）
fees: {commission: 0.00025, min_commission: 5.0, stamp_tax: 0.0005, slippage: 0.001}
strategies_enabled: ["all"]      # 或策略 name 列表
weights: {}                      # 可选：策略名->权重
```

## 3. 模块接口契约

### 3.1 DataManager（Agent A）
```python
class DataManager:
    def __init__(self, config: dict): ...
    mock_mode: bool                      # token 无效/缺失时 True，使用 mock 数据
    def update_all(self, progress_cb=None) -> dict   # 增量更新全池日线；返回 {'updated': n, 'latest': 'YYYYMMDD'}
    def get_stock_pool(self) -> pd.DataFrame  # 列: ts_code, name, asset_type('stock'|'etf'), industry, is_st(bool)
    def get_daily(self, ts_code: str, start: str|None=None, end: str|None=None) -> pd.DataFrame  # 2.1 格式
    def get_latest_trade_date(self) -> str    # 'YYYYMMDD'
    def list_dates(self, start: str, end: str) -> list[str]
    def try_api(self, api_name: str, **kwargs) -> pd.DataFrame|None  # 高权限接口降级调用
    def close(self): ...
```
- `update_all` 增量逻辑：SQLite 中每标的记录最大日期，仅补缺；日线表 `daily_bar(ts_code, trade_date, open, high, low, close, pre_close, vol, amount, pct_chg, PRIMARY KEY(ts_code, trade_date))`。
- mock 模式：`starriver/data/mock.py` 用随机游走生成 ~30 只主板股 + 5 只 ETF 的 800 天合成日线（含涨跌停限制模拟、固定随机种子），DataManager 全程透明切换。GUI 与日志须明确提示"当前为演示(mock)数据"。
- tushare 限速：每次调用间隔按 token 等级自适应（默认 time.sleep(0.15)，异常时指数退避重试 3 次）。

### 3.2 指标库 factors/indicators.py（Agent B）
纯 pandas、无 TA-Lib 依赖。函数签名统一 `f(df_or_series, ...) -> pd.Series/pd.DataFrame`：
`ma, ema, macd(dif,dea,hist), kdj(k,d,j), rsi, boll(mid,up,low), atr, vol_ma, rolling_high, rolling_low, chan_fenxing(顶/底分型标记), chan_bi(简化笔)`。
缠论辅助：`chan_fenxing(df) -> DataFrame` 在 df 上增加列 `fx_top(bool), fx_bot(bool)`（经包含关系处理后的标准分型）；`chan_bi(df) -> DataFrame` 返回笔端点列表 `(idx, price, direction)`。

### 3.3 策略契约（Agent B）
```python
@dataclass
class Signal:
    score: float          # 0~100，越大越值得买；<30 视为无信号
    reason: str           # 中文一句话理由，含关键数值
    side: str = "buy"     # 预留

class StrategyBase:
    name: str = "base"           # 唯一标识（注册表 key）
    desc: str = ""               # GUI 展示的一句话说明
    category: str = "经典"        # 经典/缠论/资金/自定义
    weight: float = 1.0
    asset_types: tuple = ("stock", "etf")   # 适用资产
    def score(self, df: pd.DataFrame, ctx: dict) -> Signal: ...
```
- `df` 为 2.1 格式、最后一行为最新交易日；策略只读，不得修改 df（用 .copy()）。
- `ctx` 键：`{'date': 'YYYYMMDD', 'asset_type': str, 'moneyflow': DataFrame|None, 'top_list': DataFrame|None, 'basic': dict|None, 'industry': str}`。为 None 时资金类策略必须用量价近似并降级评分上限（reason 注明"近似"）。
  - `basic`：最新一期基本面快照，来自 `DataManager.get_basic_map()`，键为
    `pe / pe_ttm / pb / dv_ratio / dv_ttm / total_mv / circ_mv / turnover_rate`
    （`total_mv`/`circ_mv` 单位为万元；缺失项为 None 而非 NaN）。依赖基本面的策略
    （如 `dang_value`）在 `basic` 为 None 时必须降级为量价/行业近似并封顶打分、注明"降级"。
  - `industry`：标的所属行业（来自 pool 表），缺失为空串。
  - **回测不得注入 `basic`**：`basic` 表只保存最新一期快照，回测中注入会造成未来函数，
    故 `backtest/engine.py` 构造 ctx 时刻意不含 `basic`（`industry` 属静态分类，可安全注入）。
- 注册：`from .base import register`；`@register` 装饰类。registry.load_strategies(enabled=None, weights=None) -> list[StrategyBase]，自动 import builtin_*.py 与 custom/*.py（import 失败仅警告不中断）。
- 内置 22 策略 + 1 个自定义模板（name 固定）：
  - classic（8）: `ma_golden_cross`（5/20 金叉+量能）、`macd_second_cross`（零轴上二次金叉）、`kdj_boll_rebound`（超卖+布林下轨）、`box_breakout`（N 日箱体放量突破）、`pullback_ma`（缩量回踩均线）、`rsi_divergence`（RSI 底背离）、`multi_ma_alignment`（均线多头排列）、`vol_price_health`（量价健康）
  - chan（6）: `chan_buy1`（一买：背驰底）、`chan_buy2`（二买：底分型+回试不破）、`chan_buy3_diverge`（中枢突破三买+MACD 背驰辅助）、`chan_zs_buy`（中枢买点）、`chan_macd_area`（MACD 面积）、`chan_trend_confirm`（趋势确认）
  - fupan（1）: `chan_fupan`（缠论复盘·多周期共振；仅个股，weight 1.6）
  - inst（1）: `inst_trace`（机构操作法·低位吸筹痕迹 + 派发排雷；仅个股，weight 1.2）
  - value（1）: `dang_value`（价值法·高股息+低估值+资源/银行属性+长期低位；仅个股，weight 1.3，依赖 `ctx['basic']`，缺失时降级封顶 55 分）
  - money（5）: `limit_up_follow`（首板/连板情绪，量价近似）、`main_force_inflow`（大单净流入；无权限用"放量上涨+OBV"近似）、`hot_money_seat`（龙虎榜知名席位；无权限用量价异动降级并注明）、`steady_dividend`（低波稳健，ETF/蓝筹）、`momentum_rotation`（20 日动量，股/ETF 通用）
- custom/my_strategy_template.py：手把手注释的模板（继承 StrategyBase、实现 score、@register 即生效），并在文件头注释写明"加策略三步"。

### 3.4 回测（Agent C）
```python
@dataclass
class BTConfig:
    start: str; end: str                 # 'YYYYMMDD'
    init_cash: float = 200000
    max_positions: int = 2               # 同时持仓上限
    per_position_pct: float = 0.5        # 单票仓位占权益比例
    commission: float = 0.00025; min_commission: float = 5.0
    stamp_tax: float = 0.0005; slippage: float = 0.001
    score_threshold: float = 60          # 买入信号阈值
    exit_threshold: float = 30           # 评分跌破则卖出
    stop_loss: float = -0.08; take_profit: float = 0.25
    eval_step: int = 1                   # 信号评估间隔（交易日）；1=逐日精确
    workers: int = 0                     # 并行进程数；0=自动(CPU-1,上限16)，1=单进程

@dataclass
class BTResult:
    equity: pd.DataFrame   # date, cash, pos_value, total
    trades: pd.DataFrame   # ts_code, buy_date, buy_price, sell_date, sell_price, shares, pnl, pnl_pct, reason
    metrics: dict          # total_return, annual_return, max_drawdown, sharpe, win_rate, trade_count
    yearly: pd.Series      # 年度收益率（index=年）

def run_backtest(dm: DataManager, strategies: list, universe: list[str], cfg: BTConfig,
                 progress_cb=None, should_stop=None) -> BTResult
```
撮合规则（低频简化、向实现者强制）：
- T 日收盘后算信号；T+1 开盘价 ±滑点 买入；卖出同理 T+1 开盘成交（满足 A 股 T+1，当日买不可当日卖）。
- 买入过滤：当日一字涨停（open==high==low==close 且涨幅≥9.8%）不可买；ST 过滤由 universe 保证。
- 费用：买入佣金 max(commission*金额, min_commission)；卖出佣金+印花税；100 股整手。
- equity 每日按收盘价盯市。

性能与中断（v1.2 新增，用户反馈「回测要等好几个小时」）：
- 瓶颈是「逐标的逐日重算 23 个策略」：全主板 1 年 ≈ 3200 只 × 241 日 ≈ 77 万次组合打分。
- 允许的加速手段（**都不得改变行情数据与成交口径**）：
  1) 多进程按标的切块并行（spawn + 模块级 worker + `initializer` 复用策略实例）；
     并行不可用时必须自动退回单进程；
  2) 逐日信号**不保存 reasons 字符串**（几十万条 × 1KB 会占上 GB 内存，撮合用不到）；
  3) `eval_step=N` 抽稀决策日：只影响「哪几天做决策」，净值仍逐日盯市、成交仍是 T+1 开盘；
     默认 1（逐日精确），界面默认 5 并在日志中明示。
- `should_stop` 返回 True 时抛 `BacktestCancelled`，界面须提供「停止回测」按钮。
- `progress_cb(frac, msg)` 的 msg 必须带「已用 / 预计剩余」，用户需要知道还要等多久。
- 实测基线（本机 14 核，**全主板 3191 只 × 241 个交易日**，765,326 次评估）：
  `eval_step=5` + 16 进程 ≈ **29 分钟**；`eval_step=20` ≈ 8 分钟；按 11.16ms/次外推
  `eval_step=1` ≈ 2.4 小时。**绝对耗时只能引用全市场规模实测值**——小样本（128 只）
  的每次调用成本只有全市场的约 1/1.85，用它外推会低估近一倍。

### 3.5 每日选股（Agent C）
```python
def daily_pick(dm, strategies, date: str|None=None, top_n: int=2, min_amount_yi: float=1.0,
               weights: dict|None=None, progress_cb=None) -> pd.DataFrame
# 返回列: ts_code, name, asset_type, close, total_score(0-100), rank, reasons(各策略'名称:分(理由)'拼接), suggested_position_pct
def position_advice(close: float, capital: float, position_pct: float) -> dict
# {'alloc': 元, 'shares': 整百股, 'est_cost': 元}
# --- v1.2 新增：个股诊断报告 ---
def resolve_target(dm, query: str) -> tuple[str|None, str|None, str|None]
# 输入 "600000.SH" / "600000" / "浦发银行" → (ts_code, name, asset_type)，找不到返回 (None,None,None)
def diagnose_stock(dm, strategies, query, capital=200000.0, weights=None,
                   stop_loss_pct=0.08, progress_cb=None) -> dict
# 返回 {ok, code, name, asset_type, industry, date, snapshot, verdict, strategy_scores,
#       levels, buy_plan, sell_plan, position, risks, summary}；ok=False 时含 error
def render_report_text(rep: dict) -> str   # 渲染为纯文本报告
```
- 候选预过滤：非 ST、最新 amount 20 日均值 ≥ min_amount_yi、当日有行情。
- total_score = **有信号策略（score≥30）上的加权平均** Σ(策略分×weight)/Σweight（无信号策略不计入分母，避免稀疏事件策略稀释组合分；v1.1 修订）；共识门槛：有信号策略数 n_active ≥ min(2, 适用策略数)，否则不出票；全部无信号时组合分记 0。仅展示 total_score≥60 的标的，不足 top_n 只时如实少给并在 reasons 注明"今日无更多达标标的"。回测引擎与 picker 共用同一评分规则（picker.daily 为单一事实源）。
- **诊断模块（diagnose.py）**：输入名称/代码 → 用全部适用策略体检（复用同一 _SIGNAL_FLOOR=30 口径）→ 结论档位 buy_strong(≥75)/buy(≥60)/watch(≥45)/avoid；`buy_plan` 给回踩区间/突破点/追高上限/分批计划，`sell_plan` 给止损/两档止盈/持仓天数/退出条件，`position` 给建议仓位（随 ATR% 自适应、封顶 50%）/股数/最大亏损/风险等级。纯计算、无副作用，便于单测。

### 3.6 GUI（Agent D）
`starriver/gui/app.py: def main()`。Tkinter ttk.Notebook 八个页签 + 底部日志框（ScrolledText，线程安全 queue 写日志）：
1. **大盘总览**：涨跌家数、热门板块、指数表现、成交量概览图。
2. **今日选股**：按钮[更新数据][开始选股]、资金输入框、策略勾选框（动态从 load_strategies 生成）、结果可排序 Treeview（代码/名称/评分/建议股数/理由），双击弹 K 线图，支持导出 CSV。
3. **个股诊断**（v1.2 新增）：输入名称/代码 → 左栏结构化摘要 + 右栏完整文字报告，可导出 txt / 复制 / 查看 K 线。
4. **ETF 筛选** / **板块分析**：多资产选股与板块聚合。
5. **回测**：策略下拉（可多选）、股票池范围（自选股池/全主板/ETF）、起止日期、资金与费率输入、
   **信号评估间隔**与**并行进程数**、[开始回测]/[停止回测] → matplotlib 嵌入资金曲线 + 年度收益柱状图 + 指标表 + 交易记录 Treeview。
6. **行情/K线**：输入代码 → 蜡烛图+MA+成交量+MACD 三栏子图，可切根数、导出 PNG。
7. **数据管理**：显示最新数据日期、mock/实盘状态、[更新数据] 进度条。
- 各表格均为 SortableTreeview（点表头排序 + 右键复制/导出），长任务一律 threading + queue 回 UI，禁止卡死主循环；中文字体回退链：SimHei/Microsoft YaHei/Noto Sans CJK，并设 `axes.unicode_minus=False`。
- matplotlib 用 FigureCanvasTkAgg 嵌入，风格简洁浅色；可复用组件拆分在 `widgets.py`（表格/图表/主题）与 `config.py`（配置）。

## 4. 测试与验收（各自完成后必须自测）
- A: `python -m pytest starriver/tests/test_data.py`（mock 模式：建库、增量更新幂等、get_daily 格式断言）。
- B: test_strategies.py：对 mock 数据每策略 score 返回合法 Signal（0≤score≤100），注册表能加载 13+1 个。
- C: test_backtest.py：mock 数据跑通回测，BTResult 字段齐全、无未来函数（信号 T 日、成交 T+1 断言）。
- D: `python -m py_compile starriver/gui/app.py` 通过；无法起 GUI 时用 `python -c "from starriver.gui.app import main"` 检查导入。
- 集成（主代理）：mock 模式下 `python -c` 串联 daily_pick + run_backtest 全链路。
