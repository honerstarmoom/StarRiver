# -*- coding: utf-8 -*-
"""StarRiver 星河 · 低频量化选股系统 —— Tkinter 图形界面主程序。

接口契约来源：SPEC.md 3.6（本模块只依赖 3.1/3.3/3.4/3.5 定义的他人模块接口）。
主题/表格/图表等可复用组件已拆到同包下的 widgets.py / config.py，
本文件只保留窗口装配与业务流程。

设计要点
--------
1. 对 starriver.data / strategies / backtest / picker 的 import 全部放在
   try/except 中：其他模块尚未就位时 GUI 仍能启动，只在日志区友好提示，
   便于本模块独立自测与联调。
2. 全部耗时任务（更新数据 / 选股 / 回测 / 取K线）都在后台线程执行，
   通过 queue.Queue 把结果与日志回投到主线程，主循环绝不卡死。
3. 界面：ttk.Notebook 多页签（今日选股 / 回测 / 行情K线 / 数据管理）
   + 底部全局日志（ScrolledText）。浅色简洁风格。
4. matplotlib 以 FigureCanvasTkAgg 嵌入；字体由「字体」菜单统一配置：
   中文走仿宋（FangSong→STFangsong→SimSun→Noto Serif CJK），
   数字/英文与日志走雅黑/等宽链；axes.unicode_minus=False。
"""
import datetime as _dt
import logging
import queue
import threading
import traceback
import ctypes
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

# matplotlib 后端必须在 import pyplot 之前指定
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .config import (DEFAULT_CONFIG, find_config_path, fmt_float, fmt_int,
                     load_config, save_pref)
from .widgets import (CHART_THEMES, FONT_PRESET_DEFAULT, FONT_PRESET_ORDER,
                      FONT_SIZES, FONT_SIZE_DEFAULT, LOG_FONT_DEFAULT,
                      LOG_FONT_OPTIONS, UP_COLOR, DOWN_COLOR, UI_THEMES,
                      CheckFlow, ScrollableFrame, SortableTreeview, ToolTip,
                      attach_crosshair, attach_scrollbars, draw_equity_figure,
                      draw_kline_figure, draw_market_overview, empty_figure,
                      kline_summary_text, resolve_font_family, save_figure_png,
                      setup_chinese_font, style_axes)

# ---------------------------------------------------------------------------
# 兄弟模块安全导入：缺失时记录原因、置为 None，绝不崩溃（SPEC 开工步骤要求）
# ---------------------------------------------------------------------------
MODULE_ERRORS = {}  # 模块名 -> 导入失败原因，用于数据管理页与日志展示

try:
    from starriver.data import DataManager  # SPEC 3.1
except Exception as exc:  # noqa: BLE001
    DataManager = None
    MODULE_ERRORS["data(数据)"] = str(exc)

try:
    from starriver.strategies import load_strategies  # SPEC 3.3
except Exception as exc:  # noqa: BLE001
    load_strategies = None
    MODULE_ERRORS["strategies(策略)"] = str(exc)

try:
    from starriver.backtest import (BTConfig, BacktestCancelled,  # SPEC 3.4
                                    run_backtest)
except Exception as exc:  # noqa: BLE001
    run_backtest = None
    BTConfig = None

    class BacktestCancelled(Exception):
        """回测模块不可用时的占位（保证 except 子句始终可写）。"""

    MODULE_ERRORS["backtest(回测)"] = str(exc)

try:
    from starriver.picker import (daily_pick, position_advice,  # SPEC 3.5
                                  etf_pick, sector_pick,
                                  diagnose_stock, render_report_text)
except Exception as exc:  # noqa: BLE001
    daily_pick = position_advice = etf_pick = sector_pick = None
    diagnose_stock = render_report_text = None
    MODULE_ERRORS["picker(选股)"] = str(exc)


logger = logging.getLogger("starriver.gui.app")


def today_str():
    return _dt.date.today().strftime("%Y%m%d")


def default_start_str(days=365):
    return (_dt.date.today() - _dt.timedelta(days=days)).strftime("%Y%m%d")


def short_strategy_label(desc: str, fallback: str = "", limit: int = 12) -> str:
    """把策略描述压成一行短标签，供勾选框显示（完整说明走悬浮提示）。

    取描述的第一小节（遇 ：，；、（） 截断）并限制长度，
    避免 "box_breakout（放量突破近20日箱体上沿，平台突破信号）" 这类
    超长文本把策略区挤成一团。
    """
    text = (desc or "").strip()
    for sep in ("：", ":", "，", ",", "；", ";", "、", "（", "("):
        text = text.split(sep)[0]
    text = text.strip()
    if len(text) > limit:
        text = text[:limit] + "…"
    return text or fallback


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------
class StarRiverApp(tk.Tk):
    """StarRiver 主窗口：四页签 + 底部全局日志。"""

    APP_TITLE = "StarRiver 星河 · 低频量化选股系统"
    VERSION = "v1.2.0"
    # A 股配色习惯：红涨绿跌（切换主题时会被 _apply_chart_theme 覆盖）
    UP_COLOR = UP_COLOR
    DOWN_COLOR = DOWN_COLOR
    CHART_THEMES = CHART_THEMES
    UI_THEMES = UI_THEMES

    def __init__(self):
        super().__init__()
        setup_chinese_font()
        self.title(self.APP_TITLE)
        self.option_add("*Font", "TkDefaultFont")
        self.geometry("1340x860")
        self.minsize(980, 660)

        # ---- 全局状态 ----
        self.config = load_config(find_config_path())
        self._dm = None                 # DataManager 实例（首次用时在后台线程创建）
        self._dm_lock = threading.Lock()
        self._strategies = []           # load_strategies 的结果（StrategyBase 列表）
        self._strategy_vars = {}        # 今日选股页：name -> BooleanVar
        self._etf_strat_vars: dict[str, tk.BooleanVar] = {}
        self._sector_strat_vars: dict[str, tk.BooleanVar] = {}
        self._strategy_flows = []       # 自动换行的策略勾选容器（字号切换后需重排）
        # 策略区（选股/ETF/板块三页各一份）：紧凑选择条 + 可展开明细网格
        # key -> {frame, bar, scroll, menubutton, summary, toggle, vars,
        #         asset_type, collapsed, pane}
        self._strat_areas = {}
        self._busy = {"update": False, "pick": False, "backtest": False,
                      "diagnose": False, "market": False}
        self._last_pick_rows = []       # 供导出/二次查看复用
        self._last_diag = None          # 最近一次个股诊断报告（供导出/复制）

        # UI 队列：后台线程把 (callable, args, kwargs) 放进来，主线程统一执行，
        # 以此保证所有控件操作都发生在主线程（Tkinter 非线程安全）。
        self._ui_queue = queue.Queue()

        self._build_menu()
        self._build_widgets()
        self.after(100, self._poll_ui_queue)

        # 应用配置中的字体与配色（K线 + 界面各自独立）
        self._apply_system_font()
        self._apply_chart_theme(self.config.get("chart_theme", "经典红涨绿跌"))
        self._apply_ui_theme(self.config.get("ui_theme", "浅色默认"))

        # 启动日志：报告环境与缺失模块
        self.log(f"欢迎使用 {self.APP_TITLE}（{self.VERSION}）。")
        self.log("操作顺序：先【更新数据】→ 再【开始选股】；"
                 "个股复核请用【个股诊断】；"
                 "表格支持点击表头排序、右键复制/导出。")
        # 配置来源状态必须在初始化 DataManager 之前明示（排查 token/mock 问题）
        self.log("配置状态：" + str(self.config.get("_config_status", "未知")))
        if MODULE_ERRORS:
            for mod, err in MODULE_ERRORS.items():
                self.log(f"【提示】模块 {mod} 暂未就绪：{err}；相关功能暂不可用，"
                         "待对应模块完成后自动生效。")
        # 后台预加载策略列表（import 可能较慢，不阻塞启动）
        self._load_strategies_async()

    # ------------------------------------------------------------------
    # 线程安全基础设施
    # ------------------------------------------------------------------
    def _post(self, func, *args, **kwargs):
        """把一个函数调用投递到主线程执行（后台线程唯一允许的 UI 操作方式）。"""
        self._ui_queue.put((func, args, kwargs))

    def _poll_ui_queue(self):
        """主线程定时器：取出队列中的调用并执行。"""
        try:
            while True:
                func, args, kwargs = self._ui_queue.get_nowait()
                try:
                    func(*args, **kwargs)
                except Exception:  # noqa: BLE001
                    self._append_log("【内部错误】UI 更新失败：\n" + traceback.format_exc())
        except queue.Empty:
            pass
        self.after(100, self._poll_ui_queue)

    # ------------------------------------------------------------------
    # 菜单栏：配色主题切换
    # ------------------------------------------------------------------
    def _build_menu(self):
        """构建顶部菜单栏：K线配色 + 系统外观 + 帮助。"""
        menubar = tk.Menu(self)
        self.configure(menu=menubar)

        # ---- K线配色菜单 ----
        chart_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="K线配色", menu=chart_menu)
        self._chart_var = tk.StringVar(value=self.config.get("chart_theme", "经典红涨绿跌"))
        for name in self.CHART_THEMES:
            chart_menu.add_radiobutton(
                label=name, variable=self._chart_var, value=name,
                command=lambda n=name: self._apply_chart_theme(n),
            )

        # ---- 系统外观菜单（与K线独立）----
        ui_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="系统外观", menu=ui_menu)
        self._ui_var = tk.StringVar(value=self.config.get("ui_theme", "浅色默认"))
        for name in self.UI_THEMES:
            ui_menu.add_radiobutton(
                label=name, variable=self._ui_var, value=name,
                command=lambda n=name: self._apply_ui_theme(n),
            )

        # ---- 字体菜单（中文仿宋 / 雅黑，作用于图表 + 全部控件 + 日志）----
        font_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="字体", menu=font_menu)
        self._font_var = tk.StringVar(
            value=self.config.get("chart_font", FONT_PRESET_DEFAULT))
        for name in FONT_PRESET_ORDER:
            font_menu.add_radiobutton(
                label=f"{name}（中文）", variable=self._font_var, value=name,
                command=lambda n=name: self._change_font(n, self._font_size_var.get()),
            )
        font_menu.add_separator()
        self._font_size_var = tk.StringVar(
            value=self.config.get("font_size", FONT_SIZE_DEFAULT))
        for size in FONT_SIZES:
            font_menu.add_radiobutton(
                label=f"字号：{size}", variable=self._font_size_var, value=size,
                command=lambda s=size: self._change_font(self._font_var.get(), s),
            )
        font_menu.add_separator()
        # 日志区独立字体（默认 微软雅黑）：刚切换字体后无需重启，
        # 所有日志/诊断文本同步刷新。
        self._log_font_var = tk.StringVar(
            value=self.config.get("log_font", LOG_FONT_DEFAULT))
        for name in LOG_FONT_OPTIONS:
            font_menu.add_radiobutton(
                label=f"日志字体：{name}", variable=self._log_font_var, value=name,
                command=lambda n=name: self._change_font(
                    self._font_var.get(), self._font_size_var.get(), log=n),
            )

        # ---- 帮助菜单 ----
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="使用流程（3 步）", command=self._show_guide)
        help_menu.add_command(label="保存日志到文件…", command=self._save_log)
        help_menu.add_separator()
        help_menu.add_command(label="关于 StarRiver", command=self._show_about)

    # --------------------------------------------------------- K线配色
    def _apply_chart_theme(self, theme_name: str):
        """切换 K 线图配色（蜡烛/MA/MACD/资金曲线），不影响系统界面。"""
        theme = self.CHART_THEMES.get(theme_name)
        if not theme:
            return
        self.UP_COLOR = theme["up"]
        self.DOWN_COLOR = theme["down"]
        self._chart_var.set(theme_name)
        save_pref("chart_theme", theme_name)
        self._redraw_charts_with_new_colors()
        self.log(f"K线配色切换：{theme_name}")

    # --------------------------------------------------------- 全局字体
    def _apply_system_font(self):
        """启动时套用配置字体（图表 + 控件 + 日志），不重复写配置。"""
        self._change_font(self.config.get("chart_font", FONT_PRESET_DEFAULT),
                          self.config.get("font_size", FONT_SIZE_DEFAULT),
                          log=self.config.get("log_font", LOG_FONT_DEFAULT),
                          quiet=True)

    def _change_font(self, font_name: str, size_name: str,
                     log: str | None = None, quiet: bool = False):
        """切换全局字体：单字族避免 matplotlib 逐字回退；日志字体独立可调。"""
        if font_name not in self.CHART_THEMES and font_name not in (
                "仿宋", "宋体", "楷体", "微软雅黑", "苹方", "黑体"):
            font_name = FONT_PRESET_DEFAULT
        if size_name not in FONT_SIZES:
            size_name = FONT_SIZE_DEFAULT
        if log is None:
            log = self._log_font_var.get() if hasattr(
                self, "_log_font_var") else LOG_FONT_DEFAULT
        if log not in LOG_FONT_OPTIONS:
            log = LOG_FONT_DEFAULT
        cjk = setup_chinese_font(font_name, size_name, log)
        if not quiet:
            save_pref("chart_font", font_name)
            save_pref("font_size", size_name)
            save_pref("log_font", log)
        self._font_var.set(font_name)
        self._font_size_var.set(size_name)
        self._log_font_var.set(log)

        # 日志/诊断文本走 TkFixedFont（由 setup_chinese_font 已设为日志字体）
        # 表格行高随字号联动，避免换字号后行挤在一起。
        try:
            from tkinter import font as tkfont
            fixed = tkfont.nametofont("TkFixedFont")
            for widget in (getattr(self, "log_text", None),
                           getattr(self, "diag_text", None)):
                if widget is not None:
                    widget.configure(font=fixed)
            size = FONT_SIZES[size_name]
            ttk.Style(self).configure("Treeview", rowheight=size + 16)
        except Exception:  # noqa: BLE001
            pass

        self._redraw_charts_with_new_colors()
        if self._last_market_snapshot is not None:
            self._redraw_market_on_resize()
        # 策略勾选区按新字号重新计算换行（否则换字号后会挤在一行）
        self._relayout_strategy_flows()
        # 弹窗 K 线（如已开）也要跟着切
        self._refresh_kline_windows()
        if not quiet:
            self.log(f"字体切换：中文 {font_name}（{cjk}）· 字号 {size_name}"
                     f"· 日志 {log}")

    def _relayout_strategy_flows(self):
        """字号/字体变化后重排自动换行的策略勾选区。"""
        for flow in getattr(self, "_strategy_flows", []) or []:
            try:
                flow.refresh()
            except Exception:  # noqa: BLE001
                pass
        # 字号一变，收起态的按钮条高度也会变，必须重新压一遍分隔条，
        # 否则「大」字号下按钮条会被裁掉一截。
        try:
            self.after_idle(lambda: self._reposition_strategy_sashes(force=True))
        except tk.TclError:
            pass

    def _auto_place_sash(self, pane, index, target_fn):
        """让分隔条自动停在"上半区刚好放得下内容"的位置。

        ttk.PanedWindow 默认按 weight 均分，遇到"策略区内容高度随字号/策略数变化"
        时，打开瞬间常被压成一条或撑得过满，用户必须先手动拖一下。

        做法：面板尺寸稳定 300ms 后按 target_fn 设一次位置；页签首次被切到、
        窗口缩放导致内容换行变化时都会自动重算。**用户一旦手动拖过分隔条，
        就永久不再干预**（靠面板上的 ButtonPress 判断）。
        """
        if getattr(pane, "_sr_sash_bound", False):
            return
        pane._sr_sash_bound = True
        pane._sr_sash_manual = False
        pane._sr_sash_target = target_fn
        job = {"id": None}

        def settle():
            job["id"] = None
            if pane._sr_sash_manual:
                return
            vertical = str(pane.cget("orient")) == "vertical"
            try:
                size = pane.winfo_height() if vertical else pane.winfo_width()
            except tk.TclError:
                return
            if size <= 1:            # 页签还没被切到（未映射时尺寸恒为 1）
                return
            pos = max(1, int(target_fn(size)))
            try:
                if int(pane.sashpos(index)) == pos:   # 幂等，避免自激循环
                    return
            except tk.TclError:
                return
            try:
                pane.sashpos(index, pos)
            except tk.TclError:
                pass

        def on_configure(_event=None):
            if pane._sr_sash_manual:
                return
            if job["id"] is not None:
                try:
                    self.after_cancel(job["id"])
                except Exception:  # noqa: BLE001
                    pass
            job["id"] = self.after(300, settle)

        def on_press(_event=None):
            # 拖分隔条必然先在面板上按下鼠标：之后彻底交给用户
            pane._sr_sash_manual = True

        pane.bind("<Configure>", on_configure, add="+")
        pane.bind("<ButtonPress-1>", on_press, add="+")
        self.after(300, settle)

    # ------------------------------------------------------------------
    # 策略区：紧凑选择条 + 可展开明细
    # ------------------------------------------------------------------
    def _build_strategy_area(self, pane, key, asset_type, frame_text,
                             padding=6):
        """在 pane 里搭好「紧凑策略选择条 + 可展开的明细勾选网格」。

        背景（用户反馈「策略区很拥挤；折叠后又显示不全」）：
        23 个策略分 7 类铺成一大片复选框，策略区常年吃掉半屏；字号一调大
        标签还被截断成「DIF/DEA 在零轴上…」。而一键收起后分隔条位置写死
        70px，字号「大」时按钮条会被裁掉一截，看起来就是「折叠后显示不全」。

        新做法：
        - 「选策略」交给一个**复选式下拉菜单**（按分类分组）。菜单里的勾选项
          与明细网格里的复选框**共用同一个 BooleanVar**，两边永远同步；
          想只跑一个策略，在菜单里点一下就行，不必先把其余 22 个逐个取消。
        - 明细网格默认**收起**，策略区常态只有一条按钮那么高，不再拥挤。
        - 标题条右侧留「展开明细」按钮给想看全貌的人；收起位置按框架真实
          请求高度计算，不再硬编码。
        """
        frame = ttk.LabelFrame(pane, text=frame_text, padding=padding)
        pane.add(frame, weight=1)
        # 按钮条先占位（side=BOTTOM）：否则展开的滚动区会把它的高度吃光
        bar = ttk.Frame(frame)
        bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        scroll = ScrollableFrame(frame)
        # 刻意**不**立刻 pack scroll：默认收起，点「展开明细」才出现
        menubutton = ttk.Menubutton(bar, text="选择策略 ▾")
        menubutton.pack(side=tk.LEFT)
        ttk.Button(bar, text="全选", width=6,
                   command=lambda k=key: self._set_area_strategies(k, True)
                   ).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(bar, text="全不选", width=7,
                   command=lambda k=key: self._set_area_strategies(k, False)
                   ).pack(side=tk.LEFT, padx=4)
        summary = ttk.Label(bar, text="策略加载中……", foreground="#0f172a")
        summary.pack(side=tk.LEFT, padx=(10, 6))
        toggle = ttk.Button(bar, text="展开明细", width=10,
                            command=lambda k=key: self._toggle_strategy_area(k))
        toggle.pack(side=tk.RIGHT)
        area = {
            "key": key, "frame": frame, "bar": bar, "scroll": scroll,
            "menubutton": menubutton, "summary": summary, "toggle": toggle,
            "asset_type": asset_type, "vars": {}, "collapsed": True,
            "pane": pane, "tip": ToolTip(summary, ""),
        }
        self._strat_areas[key] = area
        return area

    @staticmethod
    def _strat_collapsed_height(area):
        """收起态策略区应有的高度 = 框架（标题 + 按钮条）的真实请求高度。

        不再写死 70px：字号调「大」或按钮文案变长时，写死的值会把按钮条裁掉
        一截，正是用户反馈的「折叠后显示不全」。
        """
        try:
            return max(int(area["frame"].winfo_reqheight()), 34)
        except Exception:  # noqa: BLE001
            return 70

    def _toggle_strategy_area(self, key):
        """一键展开 / 收起策略明细网格（收起后只剩一条按钮条）。"""
        area = self._strat_areas.get(key)
        if area is None:
            return
        collapsed = not area["collapsed"]
        area["collapsed"] = collapsed
        scroll, bar = area["scroll"], area["bar"]
        try:
            if collapsed:
                scroll.pack_forget()
            else:
                # before=bar：保证按钮条仍在最下面（滚动区占上方剩余空间）
                scroll.pack(side=tk.TOP, fill=tk.BOTH, expand=True, before=bar)
        except tk.TclError:
            return
        try:
            area["toggle"].configure(text="展开明细" if collapsed else "收起明细")
        except tk.TclError:
            pass
        pane = area.get("pane")
        if pane is not None:
            # 点按钮就是明确要求「按当前状态自动排好」，所以解除手动标记，
            # 让 _strategy_pane_target（收起=按钮条高 / 展开=内容高）接管。
            pane._sr_sash_manual = False
        # 收起/展开会改变策略区应有的高度，排到空闲时重算一次分隔条
        try:
            self.after_idle(lambda: self._reposition_strategy_sashes(force=True))
        except tk.TclError:
            pass

    def _settle_sash(self, pane, index=0):
        """立即按当前尺寸与内容重算分隔条位置（用户手动拖过则跳过）。

        幂等：位置没变就不调 sashpos。否则「设位置→触发 Configure→再设位置」
        会以 300ms 为周期无限循环，白白占着事件循环。
        """
        target_fn = getattr(pane, "_sr_sash_target", None)
        if target_fn is None or getattr(pane, "_sr_sash_manual", False):
            return
        vertical = str(pane.cget("orient")) == "vertical"
        try:
            size = pane.winfo_height() if vertical else pane.winfo_width()
        except tk.TclError:
            return
        if size <= 1:
            return
        pos = max(1, int(target_fn(size)))
        try:
            if int(pane.sashpos(index)) == pos:
                return
        except tk.TclError:
            return
        try:
            pane.sashpos(index, pos)
        except tk.TclError:
            pass

    def _refresh_kline_windows(self):
        """所有已打开的弹窗 K 线同步重绘（颜色/主题切换时统一调一遍）。"""
        for child in self.winfo_children():
            if isinstance(child, tk.Toplevel) and getattr(child, "_sr_kline", False):
                win = child
                last = getattr(win, "_sr_kline_data", None)
                if last:
                    self._render_kline_into(win, canvas=win._sr_canvas, **last)

    # --------------------------------------------------------- 系统外观
    def _apply_ui_theme(self, theme_name: str):
        """切换系统界面外观（背景/按钮/标签/表格），不影响 K 线图。"""
        theme = self.UI_THEMES.get(theme_name)
        if not theme:
            return
        self._ui_var.set(theme_name)
        style = ttk.Style(self)
        ui_bg = theme.get("ui_bg", "#f5f5f5")
        ui_fg = theme.get("ui_fg", "#333333")
        ui_frame = theme.get("ui_frame", "#ffffff")
        ui_entry = theme.get("ui_entry", "#ffffff")
        style.configure("TFrame", background=ui_bg)
        style.configure("TLabelframe", background=ui_bg)
        style.configure("TLabelframe.Label", background=ui_bg, foreground=ui_fg)
        style.configure("TLabel", background=ui_bg, foreground=ui_fg)
        style.configure("TButton", background=ui_frame)
        style.configure("TCheckbutton", background=ui_bg, foreground=ui_fg)
        style.configure("TEntry", fieldbackground=ui_entry)
        style.configure("Treeview", background=ui_frame, foreground=ui_fg,
                        fieldbackground=ui_frame)
        style.configure("Treeview.Heading", background=ui_bg, foreground=ui_fg,
                        font="TkHeadingFont")
        style.configure("TNotebook", background=ui_bg)
        style.configure("TNotebook.Tab", background=ui_frame, foreground=ui_fg,
                        padding=(12, 5), font="TkHeadingFont")
        style.map("TNotebook.Tab", background=[("selected", ui_bg)])
        style.map("Treeview", background=[("selected", "#cfe4f7")],
                  foreground=[("selected", "#000000")])
        try:
            style.configure("TPanedwindow", background=ui_bg)
        except Exception:
            pass
        try:
            self.configure(bg=ui_bg)
            self.log_text.configure(bg=ui_entry, fg=ui_fg, insertbackground=ui_fg)
        except Exception:
            pass
        save_pref("ui_theme", theme_name)
        self.log(f"系统外观切换：{theme_name}")

    # --------------------------------------------------------- 公共
    def _redraw_charts_with_new_colors(self):
        """K线配色变化时重新绘制已有图表。"""
        chart = self.CHART_THEMES.get(self._chart_var.get(), {})
        bg = chart.get("bg", "#ffffff")
        ma5_c = chart.get("ma5", "#e8a33d")
        ma20_c = chart.get("ma20", "#7b61c9")
        if getattr(self, "_last_kline_result", None) is not None:
            r = self._last_kline_result
            draw_kline_figure(self.kline_fig, r["df"], f"{r['code']} {r['name']}",
                              up_color=self.UP_COLOR, down_color=self.DOWN_COLOR,
                              ma5_color=ma5_c, ma20_color=ma20_c, bg=bg,
                              show_count=int(self.kline_bars_var.get() or 120))
            self.kline_canvas.draw_idle()
        if getattr(self, "_last_bt_result", None) is not None:
            self._render_backtest(self._last_bt_result, redraw=True)

    def _show_about(self):
        """关于对话框。"""
        messagebox.showinfo(
            "关于 StarRiver",
            f"{self.APP_TITLE}\n版本 {self.VERSION}\n\n"
            "基于缠论的多策略 A 股量化选股辅助工具\n"
            "已内置「缠论复盘」策略（多周期共振 + 辅助K线 + 排雷）\n\n"
            "仅供学习研究参考，不构成投资建议。",
        )

    def _show_guide(self):
        """三步使用引导（新手最常问的操作顺序）。"""
        messagebox.showinfo(
            "使用流程（3 步）",
            "第 1 步：切到「数据管理」页，点【增量更新（只补缺）】。\n"
            "        首次全量下载需要较长时间，之后每次只要几秒。\n\n"
            "第 2 步：回到「今日选股」页，确认「现有资金」是你的真实资金，\n"
            "        勾选想用的策略（新手保持默认全选），点【开始选股】。\n\n"
            "第 3 步：看结果表格，Top 1~2 为推荐；双击任意行可弹出 K 线图复核。\n\n"
            "★ 已有持仓/想研究某只股票？切到「个股诊断」页，\n"
            "        输入名称或代码（如「浦发银行」「600000」），点【开始诊断】，\n"
            "        即可得到：是否该买、买入成本区间、止损止盈、持仓与风控建议。\n\n"
            "提示：表格点表头可排序，右键可复制/导出 CSV。\n"
            "今天没有达标标的是正常的，宁缺毋滥。",
        )

    def _save_log(self):
        """把当前日志区内容保存为 txt，便于反馈问题。"""
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(
            defaultextension=".txt", filetypes=[("文本文件", "*.txt")],
            initialfile="starriver_log.txt")
        if not path:
            return
        try:
            text = self.log_text.get("1.0", tk.END)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            self.log(f"日志已保存：{path}")
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))

    def run_bg(self, task, on_done=None, busy_key=None):
        """在后台线程执行 task()；完成后把 on_done(result) 投回主线程。

        busy_key 用于防止同一类任务重复点击。
        """
        if busy_key and self._busy.get(busy_key):
            self.log("【提示】同类任务正在执行中，请稍候……")
            return
        if busy_key:
            self._busy[busy_key] = True

        def _wrap():
            try:
                result = task()
            except Exception:  # noqa: BLE001
                err = traceback.format_exc()
                self._post(self._append_log, "【错误】任务执行失败：\n" + err)
                result = None
                ok = False
            else:
                ok = True

            def _finish():
                if busy_key:
                    self._busy[busy_key] = False
                if ok and on_done is not None and result is not None:
                    try:
                        on_done(result)
                    except Exception:  # noqa: BLE001
                        self._append_log("【内部错误】结果渲染失败：\n" + traceback.format_exc())
            self._post(_finish)

        threading.Thread(target=_wrap, daemon=True).start()

    def log(self, msg):
        """线程安全写日志（可从任意线程调用）。"""
        self._post(self._append_log, msg)

    def _setup_log_tags(self):
        """日志分级配色：时间戳弱化、错误/警告/完成分色，减少"一片灰"的杂乱感。"""
        tags = {
            "ts": {"foreground": "#98a0ad"},
            "error": {"foreground": "#c0392b"},
            "warn": {"foreground": "#b7791f"},
            "ok": {"foreground": "#2b7a5e"},
            "hint": {"foreground": "#5b6b7f"},
        }
        for name, opt in tags.items():
            try:
                self.log_text.tag_configure(name, **opt)
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _log_tag(line: str) -> str:
        """按日志前缀判断分级（前缀优先，避免正文里的"错误"被误判）。"""
        for key in ("错误", "失败", "异常", "警告", "提示", "完成"):
            if f"【{key}】" in line:
                return {"错误": "error", "失败": "error", "异常": "error",
                        "警告": "warn", "提示": "hint", "完成": "ok"}[key]
        if any(k in line for k in ("错误", "失败", "异常", "Traceback")):
            return "error"
        if any(k in line for k in ("警告", "失败风险", "降级")):
            return "warn"
        if any(k in line for k in ("完成", "成功", "已更新")):
            return "ok"
        return ""

    def _append_log(self, msg):
        ts = _dt.datetime.now().strftime("%H:%M:%S")
        for line in str(msg).splitlines() or [""]:
            self.log_text.insert(tk.END, f"[{ts}] ", ("ts",))
            self.log_text.insert(tk.END, line + "\n", (self._log_tag(line),))
            self.log_text.see(tk.END)

    def progress_cb(self, *args, **kwargs):
        """传给 DataManager/回测/选股的通用进度回调。

        实际兼容本项目的三种签名（逐一实测，见 tests/test_integration.py）：
        - DataManager.update_all: progress_cb(current, total, ts_code)
          （current/total 为整数计数，第三参为标的代码）
        - backtest/picker:        progress_cb(frac, msg)（frac 为 0~1 浮点）
        - 额外兼容: progress_cb(frac)、progress_cb(msg)、
          progress_cb(0~100 百分数)、progress_cb(done=..., total=...)。
        """
        frac, text = None, None
        if (len(args) >= 3
                and isinstance(args[0], (int, float)) and not isinstance(args[0], bool)
                and isinstance(args[1], (int, float)) and not isinstance(args[1], bool)
                and float(args[1]) > 0):
            # (current, total, ts_code) —— DataManager.update_all 签名
            cur, total = int(args[0]), int(args[1])
            frac = float(cur) / float(total)
            # 不逐只打印 ts_code（总量 4736 只会刷爆日志区），
            # 只在起止和每 500 只打印一次进度摘要
            if cur == 0 or cur >= total or cur % 500 == 0:
                text = f"数据更新进度: {cur}/{total} ({frac*100:.0f}%)"
        elif args:
            if isinstance(args[0], (int, float)) and not isinstance(args[0], bool):
                frac = float(args[0])
                if frac > 1.0:  # 兼容 0~100 百分数
                    frac = frac / 100.0
                if len(args) > 1:
                    text = str(args[1])
            else:
                text = str(args[0])
        if "done" in kwargs and "total" in kwargs and kwargs["total"]:
            frac = float(kwargs["done"]) / float(kwargs["total"])
        if frac is not None:
            self._post(self._set_progress, min(max(frac, 0.0), 1.0))
        if text:
            self.log(text)

    def _set_progress(self, frac):
        self.data_progress["value"] = frac * 100.0
        self.data_progress_var.set(f"{frac * 100:.1f}%")

    # ------------------------------------------------------------------
    # DataManager 懒加载（可能耗时，必须在后台线程调用）
    # ------------------------------------------------------------------
    def _ensure_dm(self):
        """后台线程专用：创建/返回 DataManager；不可用时返回 None 并写日志。"""
        if DataManager is None:
            self.log("【提示】数据模块 starriver.data 未就绪，无法获取行情数据；"
                     "请先完成 Agent A 的数据模块。")
            return None
        with self._dm_lock:
            if self._dm is None:
                self.log("正在初始化数据管理器（首次可能较慢）……")
                try:
                    self._dm = DataManager(self.config)
                except Exception:  # noqa: BLE001
                    self.log("【错误】DataManager 初始化失败：\n" + traceback.format_exc())
                    return None
                mock = bool(getattr(self._dm, "mock_mode", False))
                if mock:
                    self.log("⚠ 当前为演示(mock)数据：token 无效或未配置，"
                             "所有结果仅供功能演示，请勿作为投资依据！")
                else:
                    self.log("数据管理器就绪：实盘数据源（tushare）。")
                self._post(self._refresh_data_status)
            return self._dm

    # ------------------------------------------------------------------
    # 界面搭建
    # ------------------------------------------------------------------
    def _build_widgets(self):
        style = ttk.Style(self)
        for theme in ("vista", "default", "clam"):  # vista/default 显示✓，clam 显示✗
            if theme in style.theme_names():
                style.theme_use(theme)
                break

        main = ttk.Frame(self, padding=6)
        main.pack(fill=tk.BOTH, expand=True)

        # 功能区优先展示图表，日志仍可通过分隔条手动调整高度。
        pane = ttk.PanedWindow(main, orient=tk.VERTICAL)
        pane.pack(fill=tk.BOTH, expand=True)

        # 上部：Notebook
        top_pane = ttk.Frame(pane)
        pane.add(top_pane, weight=4)
        self.notebook = ttk.Notebook(top_pane)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        # 页签首次被切到时策略勾选区才拿得到真实宽度，此时补一次重排
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        self.tab_market = ttk.Frame(self.notebook, padding=8)
        self.tab_pick = ttk.Frame(self.notebook, padding=8)
        self.tab_etf = ttk.Frame(self.notebook, padding=8)
        self.tab_sector = ttk.Frame(self.notebook, padding=8)
        self.tab_diag = ttk.Frame(self.notebook, padding=8)
        self.tab_bt = ttk.Frame(self.notebook, padding=8)
        self.tab_kline = ttk.Frame(self.notebook, padding=8)
        self.tab_data = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_market, text=" 大盘总览 ")
        self.notebook.add(self.tab_pick, text=" 今日选股 ")
        self.notebook.add(self.tab_diag, text=" 个股诊断 ")
        self.notebook.add(self.tab_etf, text=" ETF筛选 ")
        self.notebook.add(self.tab_sector, text=" 板块分析 ")
        self.notebook.add(self.tab_bt, text=" 回测 ")
        self.notebook.add(self.tab_kline, text=" 行情K线 ")
        self.notebook.add(self.tab_data, text=" 数据管理 ")

        self._build_market_tab()
        self._build_pick_tab()
        self._build_diag_tab()
        self._build_etf_tab()
        self._build_sector_tab()
        self._build_backtest_tab()
        self._build_kline_tab()
        self._build_data_tab()

        # 下部：全局日志
        log_pane = ttk.Frame(pane)
        pane.add(log_pane, weight=1)
        log_frame = ttk.LabelFrame(log_pane, text="运行日志", padding=4)
        log_frame.pack(fill=tk.BOTH, expand=True)
        # 字体由「字体」菜单统一配置（等宽 named font，时间戳对齐）
        self.log_text = ScrolledText(log_frame, height=8, state=tk.NORMAL,
                                     bg="#fafafa", wrap=tk.WORD,
                                     padx=6, pady=4, spacing1=1, spacing3=2)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self._setup_log_tags()

    # ---------------- 页签：大盘总览 ----------------
    def _build_market_tab(self):
        # 顶栏用 grid 分行：按钮一行、说明一行。
        # （原来全部挤在一行，字号调大或窗口变窄后按钮与状态文字会互相压叠）
        top = ttk.Frame(self.tab_market)
        top.pack(fill=tk.X, pady=(0, 4))
        top.columnconfigure(3, weight=1)     # 弹性列：把状态推到最右
        self.btn_market = ttk.Button(top, text="刷新大盘数据",
                                     command=self.on_market_overview)
        self.btn_market.grid(row=0, column=0, sticky="w")
        self.btn_market_export_img = ttk.Button(
            top, text="导出图片", command=self._export_market_png)
        self.btn_market_export_img.grid(row=0, column=1, sticky="w", padx=(10, 0))
        self.btn_market_export_csv = ttk.Button(
            top, text="导出快照 CSV", command=self._export_market_csv)
        self.btn_market_export_csv.grid(row=0, column=2, sticky="w", padx=(6, 0))
        # 初始禁用：尚未生成快照，导出无意义
        self.btn_market_export_img.configure(state=tk.DISABLED)
        self.btn_market_export_csv.configure(state=tk.DISABLED)
        self.market_status = tk.StringVar(value="点击按钮加载大盘数据……")
        ttk.Label(top, textvariable=self.market_status,
                  foreground="#334155").grid(row=0, column=4, sticky="e")
        ttk.Label(top, text="样本池市场快照 · 可拖动下方分隔条调整图表高度",
                  foreground="#475569").grid(row=1, column=0, columnspan=5,
                                             sticky="w", pady=(4, 0))
        self.market_fig = Figure(figsize=(11, 6), dpi=100, facecolor="#f5f7fb")
        empty_figure(self.market_fig, "点击上方【刷新大盘数据】加载市场概览")
        self.market_canvas = FigureCanvasTkAgg(self.market_fig, master=self.tab_market)
        self.market_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._last_market_snapshot = None
        self._market_resize_job = None
        self.market_canvas.get_tk_widget().bind("<Configure>", self._on_market_resize, add="+")

    def _on_market_resize(self, event):
        """画布缩放后延迟重排字体，避免拖动窗口时重复绘制。"""
        if self._market_resize_job is not None:
            self.after_cancel(self._market_resize_job)
        self._market_resize_job = self.after(150, self._redraw_market_on_resize)

    def _redraw_market_on_resize(self):
        self._market_resize_job = None
        if self._last_market_snapshot is not None:
            d = self._last_market_snapshot
            draw_market_overview(self.market_fig, d, demo_mode=d.get("_demo_mode", False))
            self.market_canvas.draw_idle()

    def on_market_overview(self):
        # 防重复点击：必须在禁用按钮之前判断，否则 run_bg 提前返回会让按钮卡死
        if self._busy.get("market"):
            self.log("【提示】大盘数据正在加载中，请稍候……")
            return
        # 立即给出反馈：禁用按钮 + 状态提示（否则用户以为点击无响应）
        self.btn_market.configure(state=tk.DISABLED)
        self.market_status.set("正在加载大盘数据……")
        self.log("正在加载大盘数据（本地聚合 + 指数）……")

        def task():
            try:
                dm = self._ensure_dm()
                if dm is None:
                    return {"error": "DataManager 初始化失败"}
                # 一次性拿到全部快照，并携带演示标记供图表标注来源。
                snapshot = dm.market_snapshot(top_sectors=5)
                return {**snapshot, "_demo_mode": dm.mock_mode}
            except Exception as e:
                import traceback
                return {"error": f"{e}\n{traceback.format_exc()}"}

        def on_done(result):
            # 先恢复按钮，保证渲染即使出错也不会把按钮卡死
            self.btn_market.configure(state=tk.NORMAL)
            if result is None or "error" in result:
                err = result.get("error", "无数据") if result else "无数据"
                self.market_status.set(f"加载失败: {err[:40]}")
                self.log(f"大盘总览错误: {err}")
                return
            d = result
            self._last_market_snapshot = d
            draw_market_overview(self.market_fig, d, demo_mode=d.get("_demo_mode", False))
            self.market_canvas.draw_idle()
            amt_yi = d["amount"] / 1e5  # 千元→亿元
            self.market_status.set(
                f"大盘总览已更新 | {d['date']} | 涨{d['up']}跌{d['down']}平{d['flat']}")
            self.log(f"大盘总览：{d['date']} 涨{d['up']}跌{d['down']}平{d['flat']}，"
                     f"成交{amt_yi:,.0f}亿")
            self._set_export_enabled(self.btn_market_export_img,
                                     self.btn_market_export_csv)

        self.run_bg(task, on_done=on_done, busy_key="market")

    @staticmethod
    def _set_export_enabled(*buttons):
        for btn in buttons:
            try:
                btn.configure(state=tk.NORMAL)
            except Exception:  # noqa: BLE001
                pass

    def _export_market_png(self):
        """把大盘总览仪表盘导出为 PNG。"""
        if self._last_market_snapshot is None:
            messagebox.showinfo("暂无图", "请先点「刷新大盘数据」加载一次快照。")
            return
        default = f"market_{self._last_market_snapshot.get('date', 'snapshot')}.png"
        if save_figure_png(self.market_fig, default_name=default,
                           parent=self, dpi=150):
            self.log(f"大盘总览图已导出：{default}")

    def _export_market_csv(self):
        """把大盘快照导出为 CSV（含日期、涨/跌/平/总成交额、行业榜、指数）。"""
        from tkinter import filedialog
        import csv
        snap = self._last_market_snapshot
        if snap is None:
            messagebox.showinfo("暂无数据", "请先点「刷新大盘数据」加载一次快照。")
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv")],
            initialfile=f"market_{snap.get('date', 'snapshot')}.csv",
            title="导出大盘快照 CSV",
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["# 大盘总览快照",
                            str(snap.get("date", "")),
                            f"上涨={snap.get('up', 0)}",
                            f"下跌={snap.get('down', 0)}",
                            f"平盘={snap.get('flat', 0)}",
                            f"总成交额千元={snap.get('amount', 0)}"])
                w.writerow([])
                w.writerow(["# 行业表现 (按行业内均涨幅降序)"])
                w.writerow(["行业", "样本数", "平均涨跌幅%", "上涨家数", "成交额千元"])
                for s in snap.get("sectors") or []:
                    w.writerow([s.get("sector", ""), s.get("n", 0),
                                f"{s.get('avg_pct', 0):.4f}",
                                s.get("up", 0),
                                f"{s.get('amount', 0):.2f}"])
                w.writerow([])
                w.writerow(["# 主要指数"])
                w.writerow(["指数", "交易日", "收盘点位", "涨跌幅%"])
                for name, info in (snap.get("indices") or {}).items():
                    w.writerow([name, str(info.get("trade_date", "")),
                                f"{info.get('close', 0):.4f}",
                                f"{info.get('pct_chg', 0):.4f}"])
            self.log(f"大盘快照已导出：{path}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("导出失败", str(exc))

    def _build_pick_tab(self):
        # 顶部工具栏：操作一行、提示一行（挤在一行时大字号会互相压叠）
        top = ttk.Frame(self.tab_pick)
        top.pack(fill=tk.X, pady=(0, 6))
        top.columnconfigure(6, weight=1)      # 弹性列：把右侧提示顶到边上
        self.btn_update1 = ttk.Button(top, text="更新数据", command=self.on_update_data)
        self.btn_update1.grid(row=0, column=0, sticky="w")
        self.btn_pick = ttk.Button(top, text="开始选股", command=self.on_pick)
        self.btn_pick.grid(row=0, column=1, sticky="w", padx=(6, 0))
        ttk.Label(top, text="现有资金(元):").grid(row=0, column=2, sticky="w", padx=(16, 0))
        self.capital_var = tk.StringVar(value=str(self.config.get("capital", 200000)))
        ttk.Entry(top, textvariable=self.capital_var, width=12).grid(
            row=0, column=3, sticky="w", padx=(4, 0))
        ttk.Button(top, text="导出结果 CSV", command=self._export_pick).grid(
            row=0, column=4, sticky="w", padx=(16, 0))
        ttk.Label(top, text="双击行看K线｜点表头排序｜右键复制/导出",
                  foreground="#475569").grid(row=1, column=0, columnspan=6,
                                             sticky="w", pady=(4, 0))
        ttk.Label(top, text="本页只选个股，ETF 请到「ETF筛选」页",
                  foreground="#b45309").grid(row=1, column=6, sticky="e",
                                            pady=(4, 0))

        # 垂直分隔面板：策略区（上）⇔ 结果区（下），可拖动
        pick_pane = ttk.PanedWindow(self.tab_pick, orient=tk.VERTICAL)
        pick_pane.pack(fill=tk.BOTH, expand=True)
        self._pick_pane = pick_pane
        # 首帧把策略区放在"刚好放得下内容"的高度，避免打开就被压扁
        self._auto_place_sash(pick_pane, 0,
                              lambda w: self._strategy_pane_target(w, "pick"))

        # ---- 上部：策略选择（紧凑条 + 可展开明细，默认收起）----
        area = self._build_strategy_area(pick_pane, "pick", "stock",
                                         "策略选择（可多选）")
        self.pick_strat_scroll = area["scroll"]
        self.pick_strat_inner = area["scroll"].inner
        self.pick_strat_hint = ttk.Label(self.pick_strat_inner,
                                         text="策略加载中……", foreground="#475569")
        self.pick_strat_hint.pack(anchor="w")
        self.pick_quick_btn = area["menubutton"]
        self.btn_pick_strat_toggle = area["toggle"]
        area["vars"] = self._strategy_vars

        # ---- 下部：结果区（左侧表格 + 右侧推荐理由详情）----
        # 之前把"理由"放在表格里（width=760），表格总宽超过结果区，
        # 打开后表格列被横向压缩、表头相互挤在一起，需要手动拖宽才能看清。
        # 改为：表格只保留结构化字段（总宽 ~600px 不再溢出），
        # 选中行的「推荐理由」放到右侧独立文本面板里（更易读、也方便复制）。
        res_frame = ttk.Frame(pick_pane)
        pick_pane.add(res_frame, weight=4)
        res_pane = ttk.PanedWindow(res_frame, orient=tk.HORIZONTAL)
        res_pane.pack(fill=tk.BOTH, expand=True)

        # 左侧：表格（去掉"理由"列）
        tree_box = ttk.Frame(res_pane)
        res_pane.add(tree_box, weight=3)
        cols = ("code", "name", "type", "close", "score", "shares",
                "pct_chg", "vol_ratio")
        heads = ("代码", "名称", "类型", "现价", "总分", "建议股数",
                 "涨跌幅%", "量比")
        widths = (78, 100, 58, 70, 60, 86, 80, 70)
        self.pick_tree = SortableTreeview(tree_box, cols, heads, widths, height=8)
        attach_scrollbars(tree_box, self.pick_tree)
        self.pick_tree.bind("<Double-1>", self._on_pick_double_click)
        self.pick_tree.bind("<<TreeviewSelect>>", self._on_pick_select)

        # 右侧：选中行的推荐理由
        detail_box = ttk.LabelFrame(res_pane, text="推荐理由（点中行查看详情）",
                                    padding=4)
        res_pane.add(detail_box, weight=2)
        detail_wrap = ttk.Frame(detail_box)
        detail_wrap.pack(fill=tk.BOTH, expand=True)
        self.pick_reason_text = tk.Text(detail_wrap, wrap=tk.WORD, height=10,
                                        bg="#fafafa", font="TkFixedFont",
                                        highlightthickness=0, padx=6, pady=4)
        rsb = ttk.Scrollbar(detail_wrap, orient=tk.VERTICAL,
                            command=self.pick_reason_text.yview)
        self.pick_reason_text.configure(yscrollcommand=rsb.set,
                                        state=tk.DISABLED)
        self.pick_reason_text.grid(row=0, column=0, sticky="nsew")
        rsb.grid(row=0, column=1, sticky="ns")
        detail_wrap.rowconfigure(0, weight=1)
        detail_wrap.columnconfigure(0, weight=1)
        detail_bar = ttk.Frame(detail_box)
        detail_bar.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(detail_bar, text="复制理由",
                   command=self._copy_pick_reason).pack(side=tk.LEFT)
        ttk.Label(detail_bar, text="双击行看K线｜点表头排序｜右键菜单",
                  foreground="#475569").pack(side=tk.LEFT, padx=10)
        self._clear_pick_reason()

    def _on_pick_select(self, _event=None):
        """点中表格行：把对应理由写到右侧详情面板里（行宽不再被理由撑爆）。"""
        sel = self.pick_tree.selection()
        if not sel:
            return
        try:
            values = self.pick_tree.item(sel[0], "values")
            code = values[0]
        except (IndexError, tk.TclError):
            return
        for r in self._last_pick_rows:
            if r.get("code") == code:
                self._set_pick_reason(r)
                return

    def _set_pick_reason(self, row):
        text = (f"{row.get('name', '')}（{row.get('code', '')}）"
                f"\n类型：{row.get('type', '')}"
                f"\n现价：{row.get('close', '')}"
                f"  涨跌：{row.get('pct_chg', '')}"
                f"  量比：{row.get('vol_ratio', '')}"
                f"\n建议股数：{row.get('shares', '—')} 股"
                + (f"（约 {float(row.get('alloc', 0)):,.0f} 元）"
                   if row.get("alloc") not in (None, "", 0) else "")
                + f"\n总分：{row.get('score', '')}"
                f"\n\n【推荐理由】\n{row.get('reason', '')}")
        self.pick_reason_text.configure(state=tk.NORMAL)
        self.pick_reason_text.delete("1.0", tk.END)
        self.pick_reason_text.insert("1.0", text)
        self.pick_reason_text.configure(state=tk.DISABLED)

    def _clear_pick_reason(self):
        self.pick_reason_text.configure(state=tk.NORMAL)
        self.pick_reason_text.delete("1.0", tk.END)
        self.pick_reason_text.insert(
            "1.0", "点中左侧表格任意一行，这里显示该标的的推荐理由与建议仓位。")
        self.pick_reason_text.configure(state=tk.DISABLED)

    def _copy_pick_reason(self):
        text = self.pick_reason_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showinfo("无内容", "请先在左侧表格中点中一行。")
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(text)
        except Exception:  # noqa: BLE001
            pass

    def _export_pick(self):
        """把最近一次选股结果导出 CSV（含建议股数与理由）。"""
        from tkinter import filedialog
        import csv
        if not self._last_pick_rows:
            messagebox.showinfo("暂无结果", "请先执行一次选股。")
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".csv", filetypes=[("CSV 文件", "*.csv")],
            initialfile="starriver_picks.csv",
            title="导出今日选股结果")
        if not path:
            return
        try:
            heads = ["代码", "名称", "类型", "现价", "总分", "建议股数",
                     "金额(元)", "涨跌幅%", "量比", "理由"]
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(heads)
                for r in self._last_pick_rows:
                    w.writerow([r["code"], r["name"], r["type"], r["close"],
                                r["score"], r["shares"], r.get("alloc", ""),
                                r["pct_chg"], r["vol_ratio"], r["reason"]])
            self.log(f"选股结果已导出：{path}")
            messagebox.showinfo("导出成功",
                                f"已导出 {len(self._last_pick_rows)} 条到\n{path}")
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))

    def _set_all_strategies(self, value):
        self._set_area_strategies("pick", value)

    def _set_etf_strategies(self, value):
        self._set_area_strategies("etf", value)

    def _set_sector_strategies(self, value):
        self._set_area_strategies("sector", value)

    def _set_area_strategies(self, key, value):
        """按策略区 key 全选/全不选（只作用于该资产类型适用的策略）。"""
        area = self._strat_areas.get(key)
        if area is None:
            return
        self._set_page_strategies(area.get("vars") or {}, area["asset_type"], value)
        self._update_strat_summary(key)

    def _apply_area_selection(self, key, names):
        """按策略区 key 落地「只选 names 里的这几个」。"""
        area = self._strat_areas.get(key)
        if area is None:
            return
        self._apply_page_strategy_selection(area.get("vars") or {},
                                            area["asset_type"], names)
        self._update_strat_summary(key)

    def _update_strat_summary(self, key):
        """刷新策略区按钮条上的一行摘要：不展开明细也知道选了什么。

        摘要刻意做短（超长截断），完整分类统计放进悬浮提示 —— 按钮条太满
        又会回到「拥挤」的老问题。
        """
        area = self._strat_areas.get(key)
        if area is None:
            return
        vars_ = area.get("vars") or {}
        labels = getattr(self, "_strategy_labels", {}) or {}
        at = area["asset_type"]
        if not self._strategies:
            text, tip = "策略加载中……", ""
        else:
            total, picked = 0, []
            for s in self._strategies:
                if not self._applicable(s, at):
                    continue
                total += 1
                name = getattr(s, "name", "")
                var = vars_.get(name)
                if var is not None and var.get():
                    picked.append(labels.get(name, name))
            on = len(picked)
            if not on:
                text = f"未选任何策略（共 {total} 个可选，结果将为空）"
            elif on == total:
                text = f"已选全部 {total} 个策略"
            else:
                shown = "、".join(picked[:2])
                more = f" 等 {on} 个" if on > 2 else ""
                text = f"已选 {on}/{total}：{shown}{more}"
            if len(text) > 48:
                text = text[:47] + "…"
            parts = []
            for cat, items in self._strategy_groups():
                avail = [n for n, _ in items
                         if self._applicable(self._strategy_by_name.get(n), at)]
                if not avail:
                    continue
                sel = [n for n in avail
                       if vars_.get(n) is not None and vars_[n].get()]
                parts.append(f"{cat} {len(sel)}/{len(avail)}")
            tip = "按分类统计（已选/可用）：" + " ｜ ".join(parts)
        try:
            area["summary"].configure(text=text)
            area["tip"].set_text(tip)
        except tk.TclError:
            pass

    @staticmethod
    def _applicable(strategy, asset_type):
        return asset_type in getattr(strategy, "asset_types", ("stock", "etf"))

    def _set_page_strategies(self, var_dict, asset_type, value):
        """全选/全不选：只作用于当前资产类型适用的策略，置灰项保持不变。"""
        for s in self._strategies:
            name = getattr(s, "name", "")
            if name in var_dict and self._applicable(s, asset_type):
                var_dict[name].set(value)

    # ------------------------------------------------------ 策略「快捷选择」
    # 背景：23 个策略分 7 类铺开，想「只跑某一个策略」得先把其他全部取消，
    # 很麻烦。于是：
    # - 选股 / ETF / 板块三页的「选择策略 ▾」是**复选式菜单**，勾选项与明细
    #   网格共用同一批 BooleanVar（两边永远同步），菜单本身就是完整的选策略入口；
    # - 回测页的「快捷选择 ▾」是**命令式菜单**（列表本身已支持 Ctrl 多选 + 双击单选）。
    FEATURED_WEIGHT = 1.2   # 「仅精选」阈值：权重 ≥1.2 的少数重点策略

    def _populate_select_menu(self, key):
        """重建某个策略区的「选择策略 ▾」复选下拉菜单。

        结构：全部选中 / 仅精选 / 清空 + 分隔线 + 按分类 cascade 的逐条勾选项。
        勾选项直接绑定该策略的 BooleanVar，所以菜单与明细网格天然同步；
        不适用的策略置灰（不静默消失，避免用户以为策略丢了）。
        """
        area = self._strat_areas.get(key)
        if area is None:
            return
        menubutton = area["menubutton"]
        asset_type = area["asset_type"]
        menu = tk.Menu(menubutton, tearoff=0)
        all_names = [getattr(s, "name", "")
                     for s in self._strategies
                     if self._applicable(s, asset_type)]
        featured = [n for n in self._featured_names()
                    if self._applicable(self._strategy_by_name.get(n), asset_type)]
        menu.add_command(label=f"全部选中（{len(all_names)}）",
                         command=lambda k=key: self._set_area_strategies(k, True))
        menu.add_command(label=f"仅精选（{len(featured)} 个重点）",
                         command=lambda k=key: self._apply_area_selection(
                             k, list(featured)))
        menu.add_command(label="清空选择",
                         command=lambda k=key: self._set_area_strategies(k, False))
        menu.add_separator()
        vars_ = area.get("vars") or {}
        if not self._strategies:
            menu.add_command(label="（策略未加载）", state=tk.DISABLED)
        for cat, items in self._strategy_groups():
            sub = tk.Menu(menu, tearoff=0)
            for name, label in items:
                var = vars_.get(name)
                if var is None:
                    sub.add_command(label=label, state=tk.DISABLED)
                    continue
                enabled = self._applicable(self._strategy_by_name.get(name),
                                           asset_type)
                # 默认参数绑定 key，避免闭包捕获到循环最后一个值
                sub.add_checkbutton(
                    label=label, variable=var, onvalue=True, offvalue=False,
                    state=(tk.NORMAL if enabled else tk.DISABLED),
                    command=lambda k=key: self._update_strat_summary(k))
            menu.add_cascade(label=f"{cat}（{len(items)}）", menu=sub)
        menubutton.configure(menu=menu)

    def _strategy_groups(self):
        """[(分类, [(name, 短标签), ...]), ...]，保持策略注册顺序。"""
        groups, idx = [], {}
        labels = getattr(self, "_strategy_labels", {}) or {}
        for s in self._strategies:
            cat = getattr(s, "category", "其他") or "其他"
            if cat not in idx:
                idx[cat] = len(groups)
                groups.append((cat, []))
            name = getattr(s, "name", str(s))
            groups[idx[cat]][1].append((name, labels.get(name, name)))
        return groups

    def _featured_names(self):
        """权重 ≥ FEATURED_WEIGHT 的重点策略名（与 README 的「重点策略」一致）。"""
        out = []
        for s in self._strategies:
            try:
                w = float(getattr(s, "weight", 1.0) or 1.0)
            except (TypeError, ValueError):
                w = 1.0
            if w >= self.FEATURED_WEIGHT:
                out.append(getattr(s, "name", ""))
        return [n for n in out if n]

    def _populate_quick_menu(self, menubutton, apply_fn):
        """重建「快捷选择」菜单。apply_fn(names) 收到**应当被选中的策略名列表**。

        统一成「给一份名单」的接口，调用方各自决定怎么落地：
        勾选页设 BooleanVar，回测页设 Listbox 选中项。
        """
        if menubutton is None:
            return
        menu = tk.Menu(menubutton, tearoff=0)
        all_names = [getattr(s, "name", "") for s in self._strategies]
        featured = self._featured_names()
        menu.add_command(label=f"全部策略（{len(all_names)}）",
                         command=lambda: apply_fn(list(all_names)))
        menu.add_command(label=f"仅精选（{len(featured)} 个重点）",
                         command=lambda: apply_fn(list(featured)))
        menu.add_command(label="清空选择", command=lambda: apply_fn([]))
        menu.add_separator()
        if not all_names:
            menu.add_command(label="（策略未加载）", state=tk.DISABLED)
        for cat, items in self._strategy_groups():
            sub = tk.Menu(menu, tearoff=0)
            for name, label in items:
                # 默认参数绑定 name，避免闭包捕获到循环最后一个值
                sub.add_command(label=label,
                                command=lambda n=name: apply_fn([n]))
            menu.add_cascade(label=f"{cat}（{len(items)}）", menu=sub)
        menubutton.configure(menu=menu)

    def _apply_page_strategy_selection(self, var_dict, asset_type, names):
        """勾选页落地：只勾选 names 中且适用于当前资产类型的策略。"""
        want = set(names or ())
        by_name = getattr(self, "_strategy_by_name", {}) or {}
        for name, var in (var_dict or {}).items():
            st = by_name.get(name)
            ok = st is None or self._applicable(st, asset_type)
            try:
                var.set(bool(ok and name in want))
            except tk.TclError:
                pass

    def _on_bt_strat_dblclick(self, event):
        """回测策略列表双击 = 只选这一个（省掉逐个取消的麻烦）。"""
        try:
            i = self.bt_strat_list.nearest(event.y)
        except tk.TclError:
            return
        if i < 0 or i >= len(self._strategies):
            return
        self._apply_bt_strategy_selection([getattr(self._strategies[i], "name", "")])
        self.bt_strat_list.activate(i)

    def _apply_bt_strategy_selection(self, names):
        """回测页落地：把 Listbox 的选中项设为 names。"""
        want = set(names or ())
        try:
            self.bt_strat_list.selection_clear(0, tk.END)
            for i, s in enumerate(self._strategies):
                if getattr(s, "name", "") in want:
                    self.bt_strat_list.selection_set(i)
        except tk.TclError:
            return
        self._update_bt_strat_summary()

    def _update_bt_strat_summary(self):
        """回测页「已选」摘要：不滚动列表也能一眼看到选了什么。"""
        label = getattr(self, "bt_strat_summary", None)
        if label is None:
            return
        try:
            idxs = self.bt_strat_list.curselection()
        except tk.TclError:
            return
        names = [getattr(self._strategies[i], "name", "")
                 for i in idxs if i < len(self._strategies)]
        if not names:
            text = "已选 0 个（未选将无法回测）"
        elif len(names) == len(self._strategies):
            text = f"已选全部 {len(names)} 个"
        else:
            labels = getattr(self, "_strategy_labels", {}) or {}
            shown = "、".join(labels.get(n, n) for n in names[:3])
            more = f" 等 {len(names)} 个" if len(names) > 3 else ""
            text = f"已选 {len(names)} 个：{shown}{more}"
        try:
            label.configure(text=text)
        except tk.TclError:
            pass

    def _load_strategies_sync(self):
        """同步加载策略（兜底，避免异步未完成时空策略导致无结果）。"""
        try:
            from starriver.strategies import load_strategies as _ld
            if _ld:
                # 注意：填充方法是 _fill_strategies(list)，早期这里误写成
                # _fill_strategy_checkboxes()（不存在），异常被 except 吞掉，
                # 导致兜底路径静默失效——异步加载一旦失败界面就永远是空的。
                self._fill_strategies(_ld())
        except Exception:
            pass

    # ---------------- 页签：个股诊断 ----------------
    def _build_diag_tab(self):
        # 顶栏两行：输入+操作一行，格式说明与状态一行（避免大字号下挤成一团）
        top = ttk.Frame(self.tab_diag)
        top.pack(fill=tk.X, pady=(0, 6))
        top.columnconfigure(5, weight=1)
        ttk.Label(top, text="股票名称/代码:").grid(row=0, column=0, sticky="w")
        self.diag_query_var = tk.StringVar(value="")
        ent = ttk.Entry(top, textvariable=self.diag_query_var, width=22)
        ent.grid(row=0, column=1, sticky="w", padx=(4, 6))
        ent.bind("<Return>", lambda e: self.on_diagnose())
        ttk.Button(top, text="开始诊断", command=self.on_diagnose).grid(row=0, column=2, sticky="w")
        ttk.Button(top, text="查看K线", command=self._diag_show_kline).grid(row=0, column=3, sticky="w", padx=(6, 0))
        ttk.Button(top, text="导出报告", command=self._export_diag).grid(row=0, column=4, sticky="w", padx=(6, 0))
        ttk.Button(top, text="复制报告", command=self._copy_diag).grid(row=0, column=5, sticky="w", padx=(6, 0))
        ttk.Label(top, text="支持：浦发银行 / 600000 / 600000.SH",
                  foreground="#475569").grid(row=1, column=0, columnspan=5,
                                             sticky="w", pady=(4, 0))
        self.diag_status_var = tk.StringVar(value="输入名称或代码后点【开始诊断】")
        ttk.Label(top, textvariable=self.diag_status_var,
                  foreground="#334155").grid(row=1, column=5, sticky="e",
                                             pady=(4, 0))

        pane = ttk.PanedWindow(self.tab_diag, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True)
        # 左栏给够宽度（右侧完整报告仍占大头）
        self._auto_place_sash(pane, 0, lambda w: min(max(w * 0.40, 320), 560))

        # 左：结论 / 买卖计划 / 风控
        # 用两栏对齐的只读文本（而不是 Treeview）：Treeview 不能换行，
        # 长数值只能被截断（"（共识成…"），列宽不够时还会互相挤压；
        # 文本控件会自动折行，窗口再窄也能读全。
        left = ttk.Frame(pane)
        pane.add(left, weight=2)
        lframe = ttk.LabelFrame(left, text="结构化摘要", padding=4)
        lframe.pack(fill=tk.BOTH, expand=True)
        lwrap = ttk.Frame(lframe)
        lwrap.pack(fill=tk.BOTH, expand=True)
        self.diag_summary = tk.Text(
            lwrap, wrap=tk.WORD, font="TkFixedFont", bg="#ffffff",
            highlightthickness=0, padx=8, pady=6, spacing1=1, spacing3=2,
            tabs=("150",), cursor="arrow")
        lvsb = ttk.Scrollbar(lwrap, orient=tk.VERTICAL,
                             command=self.diag_summary.yview)
        self.diag_summary.configure(yscrollcommand=lvsb.set, state=tk.DISABLED)
        self.diag_summary.grid(row=0, column=0, sticky="nsew")
        lvsb.grid(row=0, column=1, sticky="ns")
        lwrap.rowconfigure(0, weight=1)
        lwrap.columnconfigure(0, weight=1)
        self._setup_diag_tags()

        # 右：完整文字报告（可复制/导出全文）
        right = ttk.Frame(pane)
        pane.add(right, weight=3)
        rframe = ttk.LabelFrame(right, text="完整诊断报告", padding=4)
        rframe.pack(fill=tk.BOTH, expand=True)
        # 报告自动折行（原来 wrap=NONE + 横向滚动条，栏位一变窄文字就被裁掉，
        # 拖动分隔条后更明显），底色与左侧摘要保持一致，避免出现色差。
        wrapf = ttk.Frame(rframe)
        wrapf.pack(fill=tk.BOTH, expand=True)
        # 字体由「字体」菜单统一配置（等宽 named font，报告对齐）
        self.diag_text = tk.Text(wrapf, wrap=tk.WORD, font="TkFixedFont",
                                 bg="#ffffff", highlightthickness=0,
                                 padx=8, pady=6)
        vsb = ttk.Scrollbar(wrapf, orient=tk.VERTICAL, command=self.diag_text.yview)
        self.diag_text.configure(yscrollcommand=vsb.set)
        self.diag_text.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        wrapf.rowconfigure(0, weight=1)
        wrapf.columnconfigure(0, weight=1)

    def _setup_diag_tags(self):
        """结构化摘要的配色标签（字体由「字体」菜单统一控制）。"""
        t = self.diag_summary
        t.tag_configure("head", foreground="#1d4ed8", spacing1=8, spacing3=3)
        t.tag_configure("label", foreground="#475569")
        t.tag_configure("value", foreground="#0f172a")
        t.tag_configure("warn", foreground="#b45309")
        t.tag_configure("row", lmargin2=150)     # 折行后与数值列对齐

    def _diag_write_summary(self, rows):
        """把 (标签, 数值, 是否分组标题) 渲染到左侧摘要区。"""
        t = self.diag_summary
        t.configure(state=tk.NORMAL)
        t.delete("1.0", tk.END)
        first = True
        for item, val, kind in rows:
            if kind == "head":
                t.insert(tk.END, ("" if first else "\n") + f"【{item}】\n", ("head",))
                first = False
                continue
            tag = "warn" if kind == "warn" else "label"
            t.insert(tk.END, f"{item}\t", (tag, "row"))
            t.insert(tk.END, f"{val}\n", ("value", "row"))
            first = False
        t.configure(state=tk.DISABLED)

    def _diag_set_report(self, rep):
        """把诊断结果渲染到左右两栏。"""
        if rep is None or not rep.get("ok"):
            self._last_diag = None
            err = rep.get("error") if isinstance(rep, dict) else "未知错误"
            self._diag_write_summary([])
            self.diag_text.delete("1.0", tk.END)
            self.diag_text.insert(tk.END, f"诊断失败：{err}")
            self.diag_status_var.set("诊断失败")
            return
        self._last_diag = rep
        v, s, b, sp, p = (rep["verdict"], rep["snapshot"], rep["buy_plan"],
                          rep["sell_plan"], rep["position"])

        rows = [
            ("标的", f"{rep['name']}（{rep['code']}）", "row"),
            ("日期 / 类型", f"{rep['date']} / "
                            f"{'ETF' if rep['asset_type']=='etf' else '股票'}"
                            + (f" / {rep['industry']}" if rep.get('industry') else ""),
             "row"),
            ("诊断结论", "", "head"),
            ("结论", f"▶ {v['label']}", "row"),
            ("综合评分", f"{v['score']:.1f} / 100", "row"),
            ("信号数", f"{v['n_active']} / {v['n_applicable']} 个策略有信号"
                       f"（共识{'成立' if v['consensus'] else '不足'}）", "row"),
            ("行情快照", "", "head"),
            ("现价 / 涨跌", f"{s['close']:.2f}  {s['pct_chg']:+.2f}%", "row"),
            ("量比 / 成交额", f"{s['vol_ratio']:.2f}  /  {s['amount_yi']:.2f} 亿", "row"),
            ("20日 / 60日涨幅", f"{s['ret20']:+.1f}%  /  {s['ret60']:+.1f}%", "row"),
            ("买入成本控制", "", "head"),
            ("回踩买点区间", f"{b['ideal_low']:.2f} ~ {b['ideal_high']:.2f}"
                             f"（支撑 {b['support']:.2f}）", "row"),
            ("突破买点", f"{b['breakout']:.2f}（阻力 {b['resistance']:.2f} 上方）", "row"),
            ("⚠ 追高上限", f"{b['chase_limit']:.2f}（超过不建议买入）", "warn"),
            ("分批计划", "；".join(f"{x['pct']}%@{x['price']:.2f}" for x in b["batches"])
                         or "（当前不建议建仓）", "row"),
            ("卖出建议", "", "head"),
            ("止损价", f"{sp['stop_loss']:.2f}（{sp['stop_loss_pct']:+.1f}%）", "row"),
            ("止盈目标", f"第一 {sp['take_profit_1']:.2f} / 第二 {sp['take_profit_2']:.2f}",
             "row"),
            ("建议持仓", f"约 {sp['holding_days']} 个交易日", "row"),
            ("持仓与风控", "", "head"),
            ("建议仓位", f"{p['suggested_pct_text']}（{p['shares']} 股 / "
                         f"{p['amount']:,.0f} 元）", "row"),
            ("单笔风险", p["max_loss_text"], "row"),
            ("风险等级", p["risk_level"], "row"),
        ]
        self._diag_write_summary(rows)

        self.diag_text.delete("1.0", tk.END)
        self.diag_text.insert(tk.END, render_report_text(rep))
        self.diag_status_var.set(
            f"{rep['name']} {rep['code']}：{v['label']}（{v['score']:.1f} 分）")

    def on_diagnose(self):
        if diagnose_stock is None:
            self.log("【提示】诊断模块 starriver.picker.diagnose 未就绪。")
            return
        query = self.diag_query_var.get().strip()
        if not query:
            self.log("【提示】请输入股票名称或代码，如「浦发银行」「600000」。")
            return
        if not self._strategies:
            self._load_strategies_sync()
        strategies = list(self._strategies)
        if not strategies:
            self.log("【提示】策略模块未就绪，无法诊断。")
            return
        capital = fmt_float(self.capital_var.get(), self.config.get("capital", 200000))
        weights = self.config.get("weights") or None

        def task():
            dm = self._ensure_dm()
            if dm is None:
                return None
            self.log(f"开始诊断：{query}（{len(strategies)} 个策略，资金 {capital:,.0f} 元）……")
            return diagnose_stock(dm, strategies, query, capital=capital,
                                  weights=weights, progress_cb=self.progress_cb)

        def on_done(rep):
            self._diag_set_report(rep)
            if rep and rep.get("ok"):
                self.log(f"诊断完成：{rep['name']}({rep['code']}) "
                         f"{rep['verdict']['label']}｜{rep['summary']}")
            else:
                self.log(f"【提示】诊断未完成：{rep.get('error') if rep else '未知错误'}")
        self.run_bg(task, on_done=on_done, busy_key="diagnose")

    def _export_diag(self):
        from tkinter import filedialog
        if not self._last_diag:
            messagebox.showinfo("暂无报告", "请先执行一次诊断。")
            return
        code = self._last_diag.get("code", "report")
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".txt", filetypes=[("文本文件", "*.txt")],
            initialfile=f"{code}_诊断报告.txt",
            title="导出诊断报告")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(render_report_text(self._last_diag))
            self.log(f"诊断报告已导出：{path}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("导出失败", str(exc))

    def _copy_diag(self):
        if not self._last_diag:
            messagebox.showinfo("暂无报告", "请先执行一次诊断。")
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(render_report_text(self._last_diag))
            self.log("诊断报告已复制到剪贴板。")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("复制失败", str(exc))

    def _diag_show_kline(self):
        if not self._last_diag:
            messagebox.showinfo("暂无报告", "请先执行一次诊断。")
            return
        self.open_kline_window(self._last_diag["code"], self._last_diag.get("name", ""))

    # ---------------- 页签：ETF 筛选 ----------------
    def _build_etf_tab(self):
        top = ttk.Frame(self.tab_etf)
        top.pack(fill=tk.X, pady=(0, 4))
        top.columnconfigure(1, weight=1)
        self.btn_etf = ttk.Button(top, text="开始ETF筛选", command=self.on_etf_pick)
        self.btn_etf.grid(row=0, column=0, sticky="w")
        ttk.Label(top, text="全部ETF按总分排序取Top5（无阈值）",
                  foreground="#475569").grid(row=1, column=0, columnspan=2,
                                             sticky="w", pady=(4, 0))
        self.etf_status = tk.StringVar(value="点击按钮开始筛选……")
        ttk.Label(top, textvariable=self.etf_status,
                  foreground="#334155").grid(row=0, column=2, sticky="e")

        self._etf_strat_vars: dict[str, tk.BooleanVar] = {}

        # ---- 垂直分隔面板：策略区（上）⇔ 结果区（下）----
        etf_pane = ttk.PanedWindow(self.tab_etf, orient=tk.VERTICAL)
        etf_pane.pack(fill=tk.BOTH, expand=True)
        self._etf_pane = etf_pane
        self._auto_place_sash(etf_pane, 0,
                              lambda w: self._strategy_pane_target(w, "etf"))

        # 策略区（与个股页同一套策略清单，不适用的置灰并说明原因）
        etf_area = self._build_strategy_area(
            etf_pane, "etf", "etf",
            "策略选择（与个股页一致，不适用于ETF的已置灰）", padding=4)
        self.etf_strat_scroll = etf_area["scroll"]
        self.etf_strat_inner = etf_area["scroll"].inner
        self.etf_strat_hint = ttk.Label(self.etf_strat_inner,
                                        text="策略加载中……", foreground="#475569")
        self.etf_strat_hint.pack(anchor="w")
        self.etf_quick_btn = etf_area["menubutton"]
        self.btn_etf_strat_toggle = etf_area["toggle"]
        etf_area["vars"] = self._etf_strat_vars

        # 结果区（放入 PanedWindow）
        ef = ttk.Frame(etf_pane)
        etf_pane.add(ef, weight=2)
        # 表格与滚动条共用 grid；导出按钮需独立 frame 才能走 pack
        ef.grid_rowconfigure(0, weight=1)
        ef.grid_columnconfigure(0, weight=1)
        tree_box = ttk.Frame(ef)
        tree_box.grid(row=0, column=0, sticky="nsew")
        ecols = ("rank", "code", "name", "close", "score", "pct_chg", "vol_ratio")
        eheads = ("排名", "代码", "名称", "现价", "总分", "涨跌幅%", "量比(20日)")
        ewidths = (55, 110, 130, 85, 80, 90, 100)
        self.etf_tree = SortableTreeview(tree_box, ecols, eheads, ewidths, height=10)
        attach_scrollbars(tree_box, self.etf_tree)
        ttk.Button(ef, text="导出 CSV",
                   command=lambda: self._export_sortable(self.etf_tree,
                                                         "etf_picks.csv")).grid(
            row=1, column=0, sticky="e", padx=8, pady=2)
        self.etf_tree.bind("<Double-1>", self._on_etf_double_click)

    def _selected_etf_strategies(self):
        return [s for s in self._strategies
                if self._etf_strat_vars.get(s.name, tk.BooleanVar(value=True)).get()
                and self._applicable(s, "etf")]

    def on_etf_pick(self):
        """ETF 筛选：复用 picker.etf_pick，按总分排序取 Top5。"""
        if etf_pick is None:
            self.log("【提示】选股模块未就绪，无法筛选 ETF。")
            return
        if not self._strategies:
            self._load_strategies_sync()
        if not self._strategies:
            self.log("【错误】无法加载策略，ETF筛选终止。")
            self.etf_status.set("策略加载失败")
            return
        strats = self._selected_etf_strategies()
        if not strats:
            self.etf_status.set("请至少勾选一个策略")
            return

        def task():
            dm = self._ensure_dm()
            if dm is None:
                return None
            self._ensure_etf_data(dm)
            return etf_pick(dm, strats, top_n=5, min_amount_yi=0.05,
                            progress_cb=self.progress_cb)

        def on_done(result):
            for iid in self.etf_tree.get_children():
                self.etf_tree.delete(iid)
            if result is None or len(result) == 0:
                self.etf_status.set("今日无 ETF 数据")
                self.log("ETF筛选：无可用数据。请先更新数据。")
                return
            for _, r in result.iterrows():
                self.etf_tree.insert("", tk.END, values=(
                    int(r.get("rank", 0)), r["ts_code"], r["name"],
                    f"{float(r['close']):.2f}", f"{float(r['total_score']):.1f}",
                    f"{float(r.get('pct_chg', 0) or 0):+.2f}%",
                    f"{float(r.get('vol_ratio', 0) or 0):.2f}"))
            self.etf_status.set(f"共 {len(result)} 只 ETF（按总分排序）")
            self.log(f"ETF筛选完成：{len(result)} 只。")
        self.run_bg(task, on_done=on_done, busy_key="pick")

    def _ensure_etf_data(self, dm):
        """ETF 池缺日线数据时用合成数据补齐，避免上千次 tushare 调用。

        仅在 mock 模式或无数据的 ETF 上生成，已存在的标的不重复写入。
        """
        try:
            import pandas as pd
            pool = dm.get_stock_pool()
            if pool is None or pool.empty:
                return
            etfs = pool[pool["asset_type"] == "etf"].reset_index(drop=True)
            if etfs.empty:
                return
            codes = etfs["ts_code"].tolist()
            have = set()
            try:
                rows = dm._conn.execute(
                    "SELECT DISTINCT ts_code FROM daily_bar").fetchall()
                have = {r[0] for r in rows}
            except Exception:
                pass
            missing = [c for c in codes if c not in have]
            if not missing:
                return
            from starriver.data import mock as _mock
            dates = dm._ensure_calendar()
            window = set(dates[-dm.history_days:])
            for i, code in enumerate(missing):
                df = _mock.gen_daily(code)
                df = df[df["trade_date"].isin(window)]
                if df is not None and not df.empty:
                    dm._insert_daily(code, df)
                if i % max(1, len(missing) // 10) == 0:
                    self.progress_cb((i + 1) / max(len(missing), 1),
                                     f"补齐ETF数据 {i+1}/{len(missing)}")
            self.log(f"ETF 数据补齐：新增 {len(missing)} 只（合成数据）。")
        except Exception:
            self.log("【提示】ETF 数据补齐失败（不影响个股功能）：\n"
                     + traceback.format_exc())

    def _on_etf_double_click(self, _event):
        sel = self.etf_tree.selection()
        if not sel:
            return
        vals = self.etf_tree.item(sel[0], "values")
        self.open_kline_window(vals[0], vals[1])

    # ---------------- 页签：板块分析 ----------------
    def _build_sector_tab(self):
        top = ttk.Frame(self.tab_sector)
        top.pack(fill=tk.X, pady=(0, 4))
        top.columnconfigure(1, weight=1)
        self.btn_sector = ttk.Button(top, text="开始板块分析", command=self.on_sector_pick)
        self.btn_sector.grid(row=0, column=0, sticky="w")
        ttk.Label(top, text="可选策略，默认全选（按行业聚合评分）",
                  foreground="#475569").grid(row=1, column=0, columnspan=2,
                                             sticky="w", pady=(4, 0))
        self.sector_status = tk.StringVar(value="点击按钮开始分析……")
        ttk.Label(top, textvariable=self.sector_status,
                  foreground="#334155").grid(row=0, column=2, sticky="e")

        self._sector_strat_vars: dict[str, tk.BooleanVar] = {}

        # ---- 垂直分隔面板：策略区（上）⇔ 结果区（下）----
        sec_pane = ttk.PanedWindow(self.tab_sector, orient=tk.VERTICAL)
        sec_pane.pack(fill=tk.BOTH, expand=True)
        self._sec_pane = sec_pane
        self._auto_place_sash(sec_pane, 0,
                              lambda w: self._strategy_pane_target(w, "sector"))

        # 策略区（与个股页同一套策略清单，不适用的置灰并说明原因）
        sec_area = self._build_strategy_area(
            sec_pane, "sector", "stock",
            "策略选择（与个股页一致，不适用的已置灰）", padding=4)
        self.sector_strat_scroll = sec_area["scroll"]
        self.sector_strat_inner = sec_area["scroll"].inner
        self.sector_strat_hint = ttk.Label(self.sector_strat_inner,
                                           text="策略加载中……", foreground="#475569")
        self.sector_strat_hint.pack(anchor="w")
        self.sec_quick_btn = sec_area["menubutton"]
        self.btn_sec_strat_toggle = sec_area["toggle"]
        sec_area["vars"] = self._sector_strat_vars

        # 结果区（放入 PanedWindow）
        sf = ttk.Frame(sec_pane)
        sec_pane.add(sf, weight=3)
        sf.grid_rowconfigure(0, weight=1)
        sf.grid_columnconfigure(0, weight=1)
        tree_box = ttk.Frame(sf)
        tree_box.grid(row=0, column=0, sticky="nsew")
        scols = ("rank", "code", "sector", "score", "n", "stocks")
        sheads = ("排名", "代码", "板块/行业", "均分", "标的数", "代表股(得分)")
        swidths = (55, 80, 140, 70, 65, 380)
        self.sector_tree = SortableTreeview(
            tree_box, scols, sheads, swidths, height=10,
            anchors={"stocks": tk.W})
        attach_scrollbars(tree_box, self.sector_tree)
        ttk.Button(sf, text="导出 CSV",
                   command=lambda: self._export_sortable(self.sector_tree,
                                                         "sector_picks.csv")).grid(
            row=1, column=0, sticky="e", padx=8, pady=2)

    def _selected_sector_strategies(self):
        return [s for s in self._strategies
                if self._sector_strat_vars.get(s.name, tk.BooleanVar(value=True)).get()
                and self._applicable(s, "stock")]

    def on_sector_pick(self):
        try:
            from starriver.picker.multi_asset import sector_pick as _sector_pick
        except Exception:
            self.log("【提示】板块分析模块未就绪。")
            return
        if not self._strategies:
            self._load_strategies_sync()
        if not self._strategies:
            self.log("【错误】无法加载策略，板块分析终止。")
            return
        strats = self._selected_sector_strategies()
        if not strats:
            self.sector_status.set("请至少勾选一个策略")
            return
        def task():
            dm = self._ensure_dm()
            if dm is None:
                return None
            return _sector_pick(dm, strats, top_n=5, min_amount_yi=0.3,
                                progress_cb=self.progress_cb)
        def on_done(result):
            for iid in self.sector_tree.get_children():
                self.sector_tree.delete(iid)
            if result is None or len(result) == 0:
                self.sector_status.set("今日无足够数据")
                self.log("板块分析：今日无足够数据。")
                return
            for _, r in result.iterrows():
                self.sector_tree.insert("", tk.END, values=(
                    int(r["rank"]), r.get("sector_code", ""),
                    r["sector"], f"{float(r['avg_score']):.1f}",
                    int(r["n_stocks"]), r["top_stocks"]))
            self.sector_status.set(f"分析 {len(result)} 个行业板块完成")
            self.log(f"板块分析完成：{len(result)} 个板块。")
        self.run_bg(task, on_done=on_done, busy_key="pick")

    # ---------------- 页签 2：回测 ----------------
    def _build_backtest_tab(self):
        param = ttk.LabelFrame(self.tab_bt, text="回测参数", padding=6)
        param.pack(fill=tk.X, pady=(0, 6))

        # 第一行：左侧策略多选（含快捷选择与已选摘要），右侧池范围/自选代码。
        # 早期把「策略列表 + 池范围 + 自选代码」全塞在一行里：想只跑一个策略
        # 得先按住 Ctrl 把其余 20 多个逐个点掉，很麻烦；列表又只有 5 行高，
        # 滚动着找策略容易点错。现在：
        #   1) 双击某一行 = 只选这一个；下拉菜单也能一步选中；
        #   2) 列表右侧常驻「已选 N 个：…」摘要，不滚动也看得见选了什么。
        row1 = ttk.Frame(param)
        row1.pack(fill=tk.X, pady=2)

        strat_box = ttk.Frame(row1)
        strat_box.pack(side=tk.LEFT, fill=tk.Y)
        head = ttk.Frame(strat_box)
        head.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(head, text="策略(按住Ctrl多选，双击=只选这一个):").pack(side=tk.LEFT)
        self.bt_quick_btn = ttk.Menubutton(head, text="快捷选择 ▾")
        self.bt_quick_btn.pack(side=tk.LEFT, padx=(6, 0))

        self.bt_strat_list = tk.Listbox(strat_box, selectmode=tk.MULTIPLE, height=7,
                                        width=32, exportselection=False)
        self.bt_strat_list.pack(side=tk.TOP, fill=tk.X, pady=(2, 0))
        self.bt_strat_list.bind("<Double-1>", self._on_bt_strat_dblclick)
        self.bt_strat_list.bind("<<ListboxSelect>>",
                                lambda _e: self._update_bt_strat_summary())

        self.bt_strat_summary = ttk.Label(strat_box,
                                          text="已选 0 个（未选将无法回测）",
                                          foreground="#475569")
        self.bt_strat_summary.pack(side=tk.TOP, anchor="w", pady=(2, 0))

        side = ttk.Frame(row1)
        side.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(16, 0), anchor="n")
        pool_row = ttk.Frame(side)
        pool_row.pack(side=tk.TOP, fill=tk.X, pady=2)
        ttk.Label(pool_row, text="池范围:").pack(side=tk.LEFT)
        self.bt_pool_var = tk.StringVar(value="全主板")
        self.bt_pool = ttk.Combobox(pool_row, textvariable=self.bt_pool_var, state="readonly",
                                    values=["全主板", "仅ETF", "ETF池", "自选"], width=8)
        self.bt_pool.pack(side=tk.LEFT, padx=(2, 4))
        custom_row = ttk.Frame(side)
        custom_row.pack(side=tk.TOP, fill=tk.X, pady=2)
        ttk.Label(custom_row, text="自选代码(逗号分隔):").pack(side=tk.LEFT)
        self.bt_custom_var = tk.StringVar(value="600000.SH,510300.SH")
        ttk.Entry(custom_row, textvariable=self.bt_custom_var,
                  width=28).pack(side=tk.LEFT, padx=(2, 0))

        # 第二行：日期与资金
        row2 = ttk.Frame(param)
        row2.pack(fill=tk.X, pady=2)
        ttk.Label(row2, text="开始日期:").pack(side=tk.LEFT)
        self.bt_start_var = tk.StringVar(value=default_start_str(365))
        ttk.Entry(row2, textvariable=self.bt_start_var, width=10).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(row2, text="结束日期:").pack(side=tk.LEFT)
        self.bt_end_var = tk.StringVar(value=today_str())
        ttk.Entry(row2, textvariable=self.bt_end_var, width=10).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(row2, text="初始资金(元):").pack(side=tk.LEFT)
        self.bt_cash_var = tk.StringVar(value=str(self.config.get("capital", 200000)))
        ttk.Entry(row2, textvariable=self.bt_cash_var, width=12).pack(side=tk.LEFT, padx=(2, 0))

        # 第三行：费率
        fees = self.config.get("fees", {})
        row3 = ttk.Frame(param)
        row3.pack(fill=tk.X, pady=2)
        ttk.Label(row3, text="佣金率:").pack(side=tk.LEFT)
        self.bt_comm_var = tk.StringVar(value=str(fees.get("commission", 0.00025)))
        ttk.Entry(row3, textvariable=self.bt_comm_var, width=9).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(row3, text="最低佣金:").pack(side=tk.LEFT)
        self.bt_mincomm_var = tk.StringVar(value=str(fees.get("min_commission", 5.0)))
        ttk.Entry(row3, textvariable=self.bt_mincomm_var, width=6).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(row3, text="印花税:").pack(side=tk.LEFT)
        self.bt_stamp_var = tk.StringVar(value=str(fees.get("stamp_tax", 0.0005)))
        ttk.Entry(row3, textvariable=self.bt_stamp_var, width=9).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(row3, text="滑点:").pack(side=tk.LEFT)
        self.bt_slip_var = tk.StringVar(value=str(fees.get("slippage", 0.001)))
        ttk.Entry(row3, textvariable=self.bt_slip_var, width=9).pack(side=tk.LEFT, padx=(2, 8))

        # 第四行：性能选项。全市场 1 年 ≈ 3200 只 × 241 日 ≈ 77 万次组合打分，
        # 单进程要跑十几个小时；这里给出两个可调的加速旋钮。
        row4 = ttk.Frame(param)
        row4.pack(fill=tk.X, pady=2)
        ttk.Label(row4, text="信号评估间隔(交易日):").pack(side=tk.LEFT)
        self.bt_step_var = tk.StringVar(value="5")
        ttk.Combobox(row4, textvariable=self.bt_step_var, state="readonly",
                     width=4, values=["1", "2", "3", "5", "10"]
                     ).pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(row4, text="并行进程:").pack(side=tk.LEFT)
        self.bt_workers_var = tk.StringVar(value="自动")
        ttk.Combobox(row4, textvariable=self.bt_workers_var, state="readonly",
                     width=6, values=["自动", "1", "2", "4", "8", "16"]
                     ).pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(row4, text="间隔 1 = 逐日最精确但最慢；间隔 5 ≈ 快 5 倍"
                             "（只抽稀决策日，行情与 T+1 开盘成交口径不变）",
                  foreground="#94a3b8").pack(side=tk.LEFT, padx=(6, 0))

        bt_bar = ttk.Frame(param)
        bt_bar.pack(fill=tk.X, pady=(6, 0))
        self.btn_backtest = ttk.Button(bt_bar, text="开始回测",
                                       command=self.on_backtest)
        self.btn_backtest.pack(side=tk.LEFT)
        self.btn_bt_stop = ttk.Button(bt_bar, text="停止回测",
                                      command=self.on_stop_backtest,
                                      state=tk.DISABLED)
        self.btn_bt_stop.pack(side=tk.LEFT, padx=(6, 0))
        self.bt_eta_label = ttk.Label(bt_bar, text="", foreground="#334155")
        self.bt_eta_label.pack(side=tk.LEFT, padx=(12, 0))

        # 结果区：上图（资金曲线+年度收益），下左指标表，下右交易记录
        result_pane = ttk.PanedWindow(self.tab_bt, orient=tk.HORIZONTAL)
        result_pane.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(result_pane)
        right = ttk.Frame(result_pane)
        result_pane.add(left, weight=3)
        result_pane.add(right, weight=2)

        self.bt_fig = Figure(figsize=(6.6, 4.6), dpi=90)
        self.bt_canvas = FigureCanvasTkAgg(self.bt_fig, master=left)
        self.bt_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        # 资金曲线下方工具条：导出图片 + 导出交易记录 CSV
        toolbar = ttk.Frame(left)
        toolbar.pack(fill=tk.X, pady=(2, 0))
        self.btn_bt_export_img = ttk.Button(toolbar, text="导出资金曲线图",
                                            command=self._export_bt_png)
        self.btn_bt_export_img.pack(side=tk.RIGHT)
        self.btn_bt_export_csv = ttk.Button(toolbar, text="导出交易记录 CSV",
                                            command=self._export_bt_csv)
        self.btn_bt_export_csv.pack(side=tk.RIGHT, padx=(0, 6))
        self.btn_bt_export_img.configure(state=tk.DISABLED)
        self.btn_bt_export_csv.configure(state=tk.DISABLED)

        metric_frame = ttk.LabelFrame(right, text="绩效指标", padding=4)
        metric_frame.pack(fill=tk.X, pady=(0, 6))
        self.metric_tree = ttk.Treeview(metric_frame, columns=("k", "v"),
                                        show="headings", height=6)
        self.metric_tree.heading("k", text="指标")
        self.metric_tree.heading("v", text="数值")
        self.metric_tree.column("k", width=110, anchor=tk.W)
        self.metric_tree.column("v", width=130, anchor=tk.E)
        self.metric_tree.tag_configure("up", foreground=UP_COLOR)
        self.metric_tree.tag_configure("down", foreground=DOWN_COLOR)
        self.metric_tree.pack(fill=tk.X)

        trade_frame = ttk.LabelFrame(right, text="交易记录（点表头排序 / 右键导出）", padding=4)
        trade_frame.pack(fill=tk.BOTH, expand=True)
        tcols = ("code", "buy", "bp", "sell", "sp", "shares", "pnl", "pct")
        theads = ("代码", "买入日", "买价", "卖出日", "卖价", "股数", "盈亏", "盈亏%")
        tw = (92, 84, 70, 84, 70, 70, 80, 70)
        self.trade_tree = SortableTreeview(trade_frame, tcols, theads, tw, height=10)
        self.trade_tree.tag_configure("up", foreground=UP_COLOR)
        self.trade_tree.tag_configure("down", foreground=DOWN_COLOR)
        attach_scrollbars(trade_frame, self.trade_tree)

    # ---------------- 页签 3：行情K线 ----------------
    def _build_kline_tab(self):
        # 顶栏两行：输入/操作一行，关键数据状态一行（图上也已标注）
        top = ttk.Frame(self.tab_kline)
        top.pack(fill=tk.X, pady=(0, 6))
        top.columnconfigure(6, weight=1)
        ttk.Label(top, text="代码:").grid(row=0, column=0, sticky="w")
        self.kline_code_var = tk.StringVar(value="600000.SH")
        entry = ttk.Entry(top, textvariable=self.kline_code_var, width=16)
        entry.grid(row=0, column=1, sticky="w", padx=(4, 6))
        entry.bind("<Return>", lambda e: self.on_show_kline())
        ttk.Button(top, text="查看K线", command=self.on_show_kline).grid(row=0, column=2, sticky="w")
        ttk.Label(top, text="显示根数:").grid(row=0, column=3, sticky="w", padx=(16, 0))
        self.kline_bars_var = tk.StringVar(value="120")
        ttk.Combobox(top, textvariable=self.kline_bars_var, width=5, state="readonly",
                     values=["60", "120", "250", "500"]).grid(row=0, column=4, sticky="w", padx=(2, 0))
        ttk.Button(top, text="保存图片", command=self._save_kline_png).grid(row=0, column=5, sticky="w", padx=(16, 0))
        ttk.Button(top, text="导出 CSV",
                   command=self._export_kline_csv).grid(row=0, column=6, sticky="w", padx=(6, 0))
        self.kline_hover_var = tk.StringVar(
            value="输入代码后点【查看K线】；鼠标移到图上可查看当日开/高/低/收与成交量")
        self._kline_idle_text = self.kline_hover_var.get()
        ttk.Label(top, textvariable=self.kline_hover_var,
                  foreground="#475569").grid(row=1, column=0, columnspan=6,
                                             sticky="w", pady=(4, 0))
        # 状态放右侧一行：现价/涨跌/量比等已画在图上，这里只留范围与日期
        self.kline_status_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.kline_status_var,
                  foreground="#334155").grid(row=1, column=6, sticky="e",
                                             pady=(4, 0))

        # 高度收一点：三栏（价格/成交量/MACD）在常见窗口高度下能完整显示，
        # 不会因为画布高于可视区而被裁掉 MACD 那栏。
        self.kline_fig = Figure(figsize=(9.2, 5.4), dpi=90)
        self.kline_canvas = FigureCanvasTkAgg(self.kline_fig, master=self.tab_kline)
        self.kline_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._kline_hover_df = None
        attach_crosshair(self.kline_canvas, self.kline_fig,
                         on_move=self._on_kline_hover_main)

    def _save_kline_png(self):
        """把当前 K 线图导出为 PNG。"""
        if not getattr(self, "_last_kline_result", None):
            messagebox.showinfo("暂无图", "请先查看一只标的的 K 线。")
            return
        code = self._last_kline_result.get("code", "kline")
        if save_figure_png(self.kline_fig,
                           default_name=f"{code}_kline.png",
                           parent=self, dpi=150):
            self.log(f"K线图已保存：{code}_kline.png")

    def _export_sortable(self, tree, default_name: str):
        """通用 SortableTreeview 顶栏导出：弹文件对话框写 CSV。"""
        from tkinter import filedialog
        import csv
        if tree is None or not tree.get_children():
            messagebox.showinfo("暂无结果", "请先执行一次筛选。")
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv")],
            initialfile=default_name,
            title="导出表格",
        )
        if not path:
            return
        try:
            heads = [tree.heading(c, "text").rstrip(" ▲▼") for c in tree._columns]
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(heads)
                for iid in tree.get_children():
                    vals = tree.item(iid, "values")
                    w.writerow([("" if v is None else v) for v in vals])
            self.log(f"表格已导出：{path}（{len(tree.get_children())} 行）")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("导出失败", str(exc))

    def _export_kline_csv(self):
        """导出最近一次查看的 K 线原始数据为 CSV（OHLCV + 涨跌幅）。"""
        from tkinter import filedialog
        last = getattr(self, "_last_kline_result", None)
        if not last:
            messagebox.showinfo("暂无数据", "请先查看一只标的的 K 线。")
            return
        df = last.get("df")
        if df is None or len(df) == 0:
            messagebox.showinfo("无数据", "当前结果没有可导出的 K 线数据。")
            return
        code = last.get("code", "kline")
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv")],
            initialfile=f"{code}_daily.csv",
            title="导出 K 线数据 CSV",
        )
        if not path:
            return
        try:
            cols = [c for c in
                    ("date", "open", "high", "low", "close", "pre_close",
                     "vol", "amount", "pct_chg") if c in df.columns]
            out = df[cols].copy()
            if "date" in out.columns:
                out["date"] = out["date"].dt.strftime("%Y-%m-%d")
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["# " + code + " 日线（" + str(len(out)) + " 根）"])
                w.writerow(list(out.columns))
                for row in out.itertuples(index=False):
                    w.writerow([("" if v is None else v) for v in row])
            self.log(f"K线数据已导出：{path}（{len(out)} 行）")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("导出失败", str(exc))

    # ---------------- 页签 4：数据管理 ----------------
    def _build_data_tab(self):
        info = ttk.LabelFrame(self.tab_data, text="数据状态", padding=8)
        info.pack(fill=tk.X, pady=(0, 8))

        row = ttk.Frame(info)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text="最新数据日期：").pack(side=tk.LEFT)
        self.latest_date_var = tk.StringVar(value="未知（尚未初始化数据）")
        ttk.Label(row, textvariable=self.latest_date_var,
                  font="TkHeadingFont").pack(side=tk.LEFT)

        row2 = ttk.Frame(info)
        row2.pack(fill=tk.X, pady=2)
        ttk.Label(row2, text="数据源状态：").pack(side=tk.LEFT)
        self.mode_badge = tk.Label(row2, text="未初始化", bg="#888888", fg="white",
                                   padx=10, pady=2, font="TkHeadingFont")
        self.mode_badge.pack(side=tk.LEFT)

        row3 = ttk.Frame(info)
        row3.pack(fill=tk.X, pady=2)
        ttk.Label(row3, text="模块状态：").pack(side=tk.LEFT)
        if MODULE_ERRORS:
            mod_text = "；".join(f"{m} 未就绪" for m in MODULE_ERRORS)
            color = "#a33"
        else:
            mod_text = "全部模块已就绪"
            color = "#2a7"
        ttk.Label(row3, text=mod_text, foreground=color,
                  wraplength=900, justify=tk.LEFT).pack(side=tk.LEFT)

        upd = ttk.LabelFrame(self.tab_data, text="数据更新", padding=8)
        upd.pack(fill=tk.X)
        self.btn_update2 = ttk.Button(upd, text="增量更新（只补缺）", command=self.on_update_data)
        self.btn_update2.pack(side=tk.LEFT)
        self.btn_force_update = ttk.Button(upd, text="强制更新（盘后全量）",
                                           command=self.on_force_update_data)
        self.btn_force_update.pack(side=tk.LEFT, padx=8)
        ttk.Label(upd, text="盘中更新用「增量」，盘后数据发布后用「强制」",
                  foreground="#666").pack(side=tk.LEFT, padx=4)
        prow = ttk.Frame(upd)
        prow.pack(fill=tk.X, pady=(8, 0))
        self.data_progress = ttk.Progressbar(prow, orient=tk.HORIZONTAL,
                                             mode="determinate", maximum=100)
        self.data_progress.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.data_progress_var = tk.StringVar(value="0%")
        ttk.Label(prow, textvariable=self.data_progress_var, width=6).pack(side=tk.LEFT, padx=6)

        # 数据状态摘要
        info = ttk.LabelFrame(self.tab_data, text="数据状态", padding=4)
        info.pack(fill=tk.X, pady=(8, 0))
        self.data_status_text = tk.StringVar(value="尚未更新……")
        ttk.Label(info, textvariable=self.data_status_text, foreground="#333").pack(anchor=tk.W)

        ttk.Label(self.tab_data,
                  text="说明：token 无效/缺失时系统自动切换为演示(mock)数据，"
                       "徽标会显示“演示(mock)”。",
                  foreground="#666").pack(anchor=tk.W, pady=(10, 0))

    # ------------------------------------------------------------------
    # 策略列表加载（SPEC 3.3：load_strategies(enabled, weights)）
    # ------------------------------------------------------------------
    def _load_strategies_async(self):
        def task():
            if load_strategies is None:
                return []
            try:
                enabled = self.config.get("strategies_enabled", ["all"])
                if isinstance(enabled, (list, tuple)) and "all" in enabled:
                    enabled = None  # ["all"] 表示加载全部
                return load_strategies(enabled=enabled,
                                       weights=self.config.get("weights") or None)
            except Exception:  # noqa: BLE001
                self.log("【错误】策略加载失败：\n" + traceback.format_exc())
                return []
        self.run_bg(task, on_done=self._fill_strategies)

    def _fill_strategies(self, strategies):
        self._strategies = list(strategies or [])
        # ---- 清空所有标签页的策略区 ----
        for w in self.pick_strat_inner.winfo_children():
            w.destroy()
        self._strategy_vars.clear()
        self.bt_strat_list.delete(0, tk.END)
        # ETF tab
        self._etf_strat_vars.clear()
        if hasattr(self, "etf_strat_inner"):
            for w in self.etf_strat_inner.winfo_children():
                w.destroy()
        # Sector tab
        self._sector_strat_vars.clear()
        if hasattr(self, "sector_strat_inner"):
            for w in self.sector_strat_inner.winfo_children():
                w.destroy()

        if not self._strategies:
            hint = "策略模块 starriver.strategies 未就绪。"
            ttk.Label(self.pick_strat_inner, text=hint, foreground="#a33").pack(anchor="w")
            for key in ("pick", "etf", "sector"):
                self._update_strat_summary(key)
            self.log("【提示】" + hint)
            return

        # 分类
        cats = {}
        for s in self._strategies:
            cats.setdefault(getattr(s, "category", "其他"), []).append(s)

        # 中文短标签：把策略描述压成一行（勾选框显示用），完整说明进悬浮提示
        labels = {}
        for s in self._strategies:
            labels[getattr(s, "name", str(s))] = short_strategy_label(
                getattr(s, "desc", "") or "", getattr(s, "name", str(s)))
        seen = {}
        for k, v in labels.items():
            seen[v] = seen.get(v, 0) + 1
        for k, v in list(labels.items()):
            if seen[v] > 1:                      # 短标签撞名时补上策略 ID 便于区分
                labels[k] = f"{v}（{k}）"

        # 供「快捷选择」下拉菜单与快捷勾选复用（文本与勾选框保持一致）
        self._strategy_labels = labels
        self._strategy_by_name = {getattr(s, "name", ""): s
                                  for s in self._strategies}

        def _build_checkboxes(key):
            """在某个策略区的明细网格里按类别创建勾选框。

            三个页面共用同一份策略清单（口径一致）：
            - 复选框显示中文短标签（不再是 box_breakout 这种 ID），
              完整说明 + 策略 ID 放到悬浮提示里，既好认又不挤爆界面；
            - 当前资产类型不适用的策略仍然显示，但置灰 + 说明原因，
              而不是悄悄消失（否则用户会以为策略丢了）。
            注意：明细网格默认收起（见 _build_strategy_area），但控件照常建好，
            「展开明细」时立刻可见；BooleanVar 与下拉菜单共用，两边同步。
            """
            area = self._strat_areas.get(key)
            if area is None:
                return
            parent, var_dict = area["scroll"].inner, area["vars"]
            asset_type = area["asset_type"]
            # 7 个分类合并成**一条**流式网格：分类标题作为内联格（key=None）
            # 与勾选框混排。此前每类各建一个 CheckFlow，而 7 类里有 4 类只有
            # 1 个策略，等于白白吃掉 4 行高度；合并后这些小类能与前一类挤在
            # 同一行，策略区高度近乎减半，不再被迫出现滚动条。
            entries = []
            for cat, items in cats.items():
                entries.append((None, f"【{cat}】", True, ""))
                for s in items:
                    name = getattr(s, "name", str(s))
                    desc = getattr(s, "desc", "") or ""
                    applicable = (asset_type is None
                                  or asset_type in getattr(s, "asset_types",
                                                           ("stock", "etf")))
                    tip = f"策略ID：{name}\n{desc}".strip()
                    if not applicable:
                        tip = (f"{tip}\n（该策略不适用于当前资产类型，已自动置灰）")
                    entries.append((name, labels.get(name, name), applicable, tip))
            flow = CheckFlow(parent, entries, var_dict=var_dict)
            # 行结构变化 → 策略区需要的高度也变了：重算分隔条位置。
            # 页签首次被切到时才会真正排布，所以这一步不能只在加载完成时做一次。
            flow.on_relayout = self._on_strategy_flow_relayout
            flow.pack(fill=tk.X)
            self._strategy_flows.append(flow)

        self._strategy_flows = []
        # 选股页：只跑个股（ETF 走 ETF 筛选页），策略清单仍与 ETF 页一致
        _build_checkboxes("pick")
        _build_checkboxes("etf")
        _build_checkboxes("sector")
        # 挂上滚轮与一次强制排布
        for key in ("pick", "etf", "sector"):
            sf = (self._strat_areas.get(key) or {}).get("scroll")
            if sf is not None:
                sf.enable_mousewheel()
        for flow in self._strategy_flows:
            flow.refresh()

        # 回测页策略列表：与勾选页共用同一份策略清单
        self.bt_strat_list.delete(0, tk.END)
        for s in self._strategies:
            self.bt_strat_list.insert(tk.END, getattr(s, "name", str(s)))
        self.bt_strat_list.select_set(0, tk.END)

        # 刷新下拉菜单与摘要（分类与短标签此时才确定）
        for key in ("pick", "etf", "sector"):
            self._populate_select_menu(key)
            self._update_strat_summary(key)
        self._populate_quick_menu(
            getattr(self, "bt_quick_btn", None), self._apply_bt_strategy_selection)
        self._update_bt_strat_summary()

        # 策略内容已就位：按真实内容高度重算一次分隔条位置，
        # 让策略区刚好放得下（不滚动也不挤压），结果区拿到剩余空间。
        self._reposition_strategy_sashes()

        self.log(f"已加载 {len(self._strategies)} 个策略："
                 + "、".join(getattr(s, "name", "?") for s in self._strategies))

    def _strategy_pane_target(self, size, key=None):
        """策略区（上）目标高度：以内容高度为准，只为结果区保留最小高度。

        - 明细**收起**时只留按钮条：直接取框架的真实请求高度（不再写死 70px，
          写死会把「大」字号下的按钮条裁掉一截 → 用户反馈的「折叠后显示不全」）；
        - 明细**展开**时按内容优先：早期版本用「不超过面板 45%」封顶，策略分类
          增至 7 个后内容超限，策略区被迫出现滚动条（鼠标停在复选框上滚轮还会
          失效），用户反馈「上下滑动很容易出问题」。改为内容优先，只要窗口不是
          特别矮，策略区就按内容撑开、不出现滚动。
        """
        area = self._strat_areas.get(key) if key else None
        if area is not None:
            if area.get("collapsed", True):
                return self._strat_collapsed_height(area)
            try:
                content = int(area["scroll"].inner.winfo_reqheight())
            except Exception:  # noqa: BLE001
                content = 0
        else:
            contents = []
            for scroll_attr in ("pick_strat_scroll", "etf_strat_scroll",
                                "sector_strat_scroll"):
                sf = getattr(self, scroll_attr, None)
                if sf is None:
                    continue
                try:
                    contents.append(sf.inner.winfo_reqheight())
                except Exception:  # noqa: BLE001
                    pass
            content = max(contents) if contents else 0
        # 展开态除勾选区外还要放下：分类框标题+内边距、底部「选择策略/全选/
        # 全不选/摘要/展开明细」按钮条。实测这段固定开销约 86px，留 96px 让
        # 勾选区完整露出、不出现滚动条；结果区至少留 200px（再矮就只能滚动）。
        want = max(content + 96, 190)
        limit = max(int(size) - 200, 190)
        return min(want, limit)

    @staticmethod
    def _force_sash(pane, pos):
        """直接设定分隔条位置（幂等），用于收起态这种「没有可调余地」的情形。"""
        pos = max(1, int(pos))
        try:
            if int(pane.sashpos(0)) == pos:
                return
            pane.sashpos(0, pos)
        except tk.TclError:
            pass

    def _reposition_strategy_sashes(self, force=False):
        """策略内容变化后立即重算分隔条（用户手动拖过则不再干预）。

        force=True 时**忽略**手动标记，只对「收起态」生效：收起态的分隔条位置
        就等于按钮条高度，本没有可调的余地；而 ttk.PanedWindow 在页签被切走、
        再切回来时会按比例重算 sashpos，把收起高度顶回一个大得多的值（看起来
        就是「收起后下面留一大块空白」）。所以切页签后必须重新压回去。
        """
        areas = list(getattr(self, "_strat_areas", {}).values())
        if force and not getattr(self, "_strat_sash_busy", False):
            # update_idletasks 里可能又跑到本函数（after_idle 链），用标志位挡住重入
            self._strat_sash_busy = True
            try:
                self.update_idletasks()     # 让 winfo_reqheight 反映最新字体/布局
            except tk.TclError:
                pass
            finally:
                self._strat_sash_busy = False
        for area in areas:
            pane = area.get("pane")
            if pane is None:
                continue
            if force and area.get("collapsed"):
                self._force_sash(pane, self._strat_collapsed_height(area))
            else:
                self._settle_sash(pane, 0)

    def _on_strategy_flow_relayout(self):
        """策略勾选框换行结构变化后的回调（由 CheckFlow 触发）。

        不能在回调里直接调 sashpos：那时 Tk 还在处理 Configure 事件，立刻改
        布局可能被后面的重算覆盖。排到空闲时再算，且 _settle_sash 是幂等的。
        """
        try:
            self.after_idle(self._reposition_strategy_sashes)
        except tk.TclError:
            pass

    def _on_tab_changed(self, _event=None):
        """切到含策略区的页签后，确保勾选区按真实宽度重排并重算分隔条。

        为什么要点三次：页签刚切过去时面板尺寸、勾选区宽度、内容高度是分几拍
        到位的（映射 → 画布拿到宽度 → 换行结构定型）。只在第一拍算，会拿到
        「内容还没排好」的高度，分隔条就停在最小值上、策略区看起来被压扁。
        _settle_sash / relayout 都是幂等的，多算几次没有副作用。

        force=True 的用意：ttk.PanedWindow 在页签被切走/切回时会按比例重算
        sashpos，收起态那 50 多像素会被顶回一个大得多的值（收起后凭空多出
        一大块空白）。收起态没有可调余地，所以这里直接压回去。
        """
        def work():
            for flow in getattr(self, "_strategy_flows", ()):
                flow.refresh()
            self._reposition_strategy_sashes(force=True)
        for delay in (60, 300, 700):
            try:
                self.after(delay, work)
            except tk.TclError:
                pass

    def _selected_strategies_for_pick(self):
        """今日选股只用个股策略（ETF 不进本页结果，见 daily_pick asset_types）。"""
        return [s for s in self._strategies
                if self._strategy_vars.get(getattr(s, "name", ""),
                                           tk.BooleanVar(value=False)).get()
                and self._applicable(s, "stock")]

    # ------------------------------------------------------------------
    # 动作：更新数据（页签1 与页签4 共用）
    # ------------------------------------------------------------------
    def on_update_data(self):
        def task():
            dm = self._ensure_dm()
            if dm is None:
                return None
            self.log("数据管理器就绪，开始增量更新数据……")
            self.log("首次全量下载约需 30 分钟（4736 只标的），后续增量更新仅需几秒。"
                     "进度条每 500 只更新一次。")
            try:
                result = dm.update_all(progress_cb=self.progress_cb)  # SPEC 3.1
            finally:
                self._post(self._refresh_data_status)
            if isinstance(result, dict):
                self.log(f"数据更新完成：更新 {result.get('updated', '?')} 只，"
                         f"最新日期 {result.get('latest', '?')}。")
            else:
                self.log("数据更新完成。")
            return result
        self._set_progress(0.0)
        self.run_bg(task, busy_key="update")

    def on_force_update_data(self):
        """强制更新：忽略已有数据，重新拉取最新交易日（盘后使用）。"""
        def task():
            dm = self._ensure_dm()
            if dm is None:
                return None
            self.log("强制更新：重新拉取全池最新数据（盘后刷新模式）……")
            self.log("仅拉取最新日期，完成较快。进度条每 500 只更新一次。")
            try:
                result = dm.update_all(progress_cb=self.progress_cb, force=True)
            finally:
                self._post(self._refresh_data_status)
            if isinstance(result, dict):
                self.log(f"强制更新完成：更新 {result.get('updated', '?')} 只，"
                         f"最新日期 {result.get('latest', '?')}。")
            else:
                self.log("强制更新完成。")
            return result
        self._set_progress(0.0)
        self.run_bg(task, busy_key="update")

    def _refresh_data_status(self):
        """刷新数据管理页徽标与最新日期（主线程调用）。"""
        if self._dm is None:
            return
        mock = bool(getattr(self._dm, "mock_mode", False))
        if mock:
            self.mode_badge.configure(text="演示(mock)数据", bg="#d9822b")
        else:
            self.mode_badge.configure(text="实盘数据(tushare)", bg="#2e9e5b")
        try:
            latest = self._dm.get_latest_trade_date()  # SPEC 3.1
        except Exception:  # noqa: BLE001
            latest = "获取失败"
        self.latest_date_var.set(str(latest))
        # 数据状态摘要
        try:
            row = self._dm._conn.execute(
                "SELECT MIN(trade_date), MAX(trade_date), COUNT(DISTINCT ts_code)"
                " FROM daily_bar"
            ).fetchone()
            if row and row[1]:
                self.data_status_text.set(
                    f"日线数据：{row[2]} 只标的，{row[0]} ~ {row[1]}"
                    f"（最新：{latest}）")
        except Exception:
            self.data_status_text.set(f"数据最新日期：{latest}")

    # ------------------------------------------------------------------
    # 动作：开始选股（SPEC 3.5）
    # ------------------------------------------------------------------
    def on_pick(self):
        if daily_pick is None:
            self.log("【提示】选股模块 starriver.picker 未就绪，暂无法执行选股。")
            return
        strategies = self._selected_strategies_for_pick()
        if not strategies:
            self.log("【提示】请至少勾选一个策略（若列表为空，说明策略模块未就绪）。")
            return
        capital = fmt_float(self.capital_var.get(), self.config.get("capital", 200000))
        top_n = fmt_int(self.config.get("top_n", 5), 5)
        min_amount = fmt_float(self.config.get("min_amount_yi", 1.0), 1.0)
        weights = self.config.get("weights") or None

        def task():
            dm = self._ensure_dm()
            if dm is None:
                return None
            self.log(f"开始选股：{len(strategies)} 个策略，资金 {capital:,.0f} 元……")
            # 只选个股：ETF 有专门的筛选池，不混进今日选股结果
            df = daily_pick(dm, strategies, date=None, top_n=top_n,
                            min_amount_yi=min_amount, weights=weights,
                            progress_cb=self.progress_cb,
                            asset_types=("stock",))
            # 按 SPEC 3.5 用 position_advice 计算建议股数
            rows = []
            if df is not None and len(df) > 0:
                for _, r in df.iterrows():
                    close = float(r.get("close", 0) or 0)
                    pct = float(r.get("suggested_position_pct", 0) or 0)
                    shares, alloc = "", ""
                    if position_advice is not None and close > 0 and pct > 0:
                        try:
                            adv = position_advice(close, capital, pct)
                            shares = adv.get("shares", "")
                            alloc = adv.get("alloc", "")
                        except Exception:  # noqa: BLE001
                            pass
                    rows.append({
                        "code": r.get("ts_code", ""),
                        "name": r.get("name", ""),
                        "type": "ETF" if r.get("asset_type") == "etf" else "股票",
                        "close": f"{close:.2f}",
                        "score": f"{float(r.get('total_score', 0)):.1f}",
                        "shares": shares,
                        "pct_chg": f"{float(r.get('pct_chg', 0) or 0):+.2f}%",
                        "vol_ratio": f"{float(r.get('vol_ratio', 0) or 0):.2f}",
                        "reason": r.get("reasons", ""),
                        "alloc": alloc,
                    })
            return rows

        def on_done(rows):
            for iid in self.pick_tree.get_children():
                self.pick_tree.delete(iid)
            self._last_pick_rows = list(rows or [])
            self._clear_pick_reason()
            if not rows:
                self.log("今日无达标标的（总分≥60），结果为空属正常情况。")
                return
            first = None
            for row in rows:
                iid = self.pick_tree.insert("", tk.END, values=(
                    row["code"], row["name"], row["type"], row["close"],
                    row["score"], row["shares"], row["pct_chg"],
                    row["vol_ratio"]))
                first = first or iid
                self.log(f"推荐：{row['code']} {row['name']} 总分{row['score']} "
                         f"涨跌{row['pct_chg']} 量比{row['vol_ratio']} "
                         f"建议{row['shares'] or '—'}股｜{row['reason']}")
            # 自动选中第一行并把理由显示到右侧详情面板（不用再手动点一下）
            if first is not None:
                self.pick_tree.selection_set(first)
                self.pick_tree.focus(first)
                self._set_pick_reason(rows[0])
            self.log("选股完成。双击结果行可查看K线；请自行复核后再决策。")

        self.run_bg(task, on_done=on_done, busy_key="pick")

    def _on_pick_double_click(self, _event):
        sel = self.pick_tree.selection()
        if not sel:
            return
        code = self.pick_tree.item(sel[0], "values")[0]
        name = self.pick_tree.item(sel[0], "values")[1]
        self.open_kline_window(code, name)

    # ------------------------------------------------------------------
    # 动作：开始回测（SPEC 3.4）
    # ------------------------------------------------------------------
    def on_stop_backtest(self):
        """停止回测：预计算是几十万次打分，必须让用户能中途放弃。"""
        ev = getattr(self, "_bt_cancel", None)
        if ev is None or ev.is_set():
            return
        ev.set()
        self.log("【提示】已请求停止回测，正在等当前批次结束……")
        self.btn_bt_stop.configure(state=tk.DISABLED)

    def _set_bt_running(self, running):
        """切换回测运行态：停止按钮可用性 + 结果区状态提示。"""
        try:
            self.btn_bt_stop.configure(state=(tk.NORMAL if running else tk.DISABLED))
            self.btn_backtest.configure(state=(tk.DISABLED if running else tk.NORMAL))
        except tk.TclError:
            pass
        if not running:
            self._set_bt_eta("")

    def _set_bt_eta(self, text):
        """回测进度行：显示「已用 / 预计剩余」，让用户知道还要等多久。"""
        label = getattr(self, "bt_eta_label", None)
        if label is None:
            return
        try:
            label.configure(text=str(text))
        except tk.TclError:
            pass

    def _on_backtest_done(self, result):
        self._set_bt_running(False)
        self._render_backtest(result)

    def on_backtest(self):
        if run_backtest is None or BTConfig is None:
            self.log("【提示】回测模块 starriver.backtest 未就绪，暂无法执行回测。")
            return
        if self._busy.get("backtest"):
            self.log("【提示】回测正在执行中，可点「停止回测」中断。")
            return
        idxs = self.bt_strat_list.curselection()
        strategies = [self._strategies[i] for i in idxs if i < len(self._strategies)]
        if not strategies:
            self.log("【提示】请在回测参数区至少选择一个策略。")
            return

        start, end = self.bt_start_var.get().strip(), self.bt_end_var.get().strip()
        cash = fmt_float(self.bt_cash_var.get(), self.config.get("capital", 200000))
        comm = fmt_float(self.bt_comm_var.get(), 0.00025)
        mincomm = fmt_float(self.bt_mincomm_var.get(), 5.0)
        stamp = fmt_float(self.bt_stamp_var.get(), 0.0005)
        slip = fmt_float(self.bt_slip_var.get(), 0.001)
        step = max(1, int(fmt_float(self.bt_step_var.get(), 1.0) or 1))
        workers = 0 if self.bt_workers_var.get() == "自动" else \
            max(1, int(fmt_float(self.bt_workers_var.get(), 1.0) or 1))

        self._bt_cancel = threading.Event()
        cancel = self._bt_cancel

        def bt_progress(frac, msg=""):
            """回测专用进度：进度条 + 进度行 ETA + 日志（最多 ~40 条）。"""
            self.progress_cb(frac, msg)
            if msg:
                self._post(self._set_bt_eta, str(msg))

        def task():
            # 无论成功 / 取消 / 提前 return，都要把「开始/停止」按钮复位：
            # run_bg 只在 result 非 None 时才回调 on_done，光靠 on_done 复位会漏。
            try:
                dm = self._ensure_dm()
                if dm is None:
                    return None
                universe = self._resolve_universe(dm)
                if not universe:
                    self.log("【提示】回测股票池为空，请检查池范围/自选代码。")
                    return None
                cfg = BTConfig(start=start, end=end, init_cash=cash,
                               commission=comm, min_commission=mincomm,
                               stamp_tax=stamp, slippage=slip,
                               eval_step=step, workers=workers)
                self.log(f"开始回测：{len(strategies)} 策略 × {len(universe)} 只标的，"
                         f"{start}~{end}，初始资金 {cash:,.0f} 元"
                         f"｜信号评估间隔 {step} 个交易日"
                         f"｜并行进程 {'自动' if not workers else workers}……")
                if step > 1:
                    self.log(f"【提示】信号评估间隔 {step}：每 {step} 个交易日做一次决策"
                             "（只抽稀决策日；行情、费用与 T+1 开盘成交口径不变）。"
                             "想要逐日精确请把间隔设为 1。")
                return run_backtest(dm, strategies, universe, cfg,
                                    progress_cb=bt_progress,
                                    should_stop=cancel.is_set)
            except BacktestCancelled:
                self.log("【提示】回测已停止，未产生结果。")
                return None
            finally:
                self._post(self._set_bt_running, False)
        self._set_bt_running(True)
        self._set_progress(0.0)
        self.run_bg(task, on_done=self._on_backtest_done, busy_key="backtest")

    def _resolve_universe(self, dm):
        """按池范围生成 ts_code 列表（后台线程调用）。
        支持: 全主板 / 仅ETF / ETF池(含主板ETF) / 自选。"""
        pool = self.bt_pool_var.get()
        if pool == "自选":
            codes = [c.strip() for c in self.bt_custom_var.get()
                     .replace("，", ",").split(",") if c.strip()]
            return codes
        try:
            df = dm.get_stock_pool()
        except Exception:
            self.log("【错误】获取股票池失败：\n" + traceback.format_exc())
            return []
        try:
            if pool == "仅ETF":
                df = df[df["asset_type"] == "etf"]
            elif pool == "ETF池":
                # ETF + 主板股票一起回测
                pass  # df unchanged
            else:
                df = df[df["asset_type"] == "stock"]
            if "is_st" in df.columns:
                df = df[~df["is_st"].astype(bool)]
            return df["ts_code"].tolist()
        except Exception:
            self.log("【错误】股票池过滤失败：\n" + traceback.format_exc())
            return []

    def _render_backtest(self, result, redraw=False):
        """把 BTResult 渲染为：资金曲线+年度收益柱状图、指标表、交易记录。
        redraw=True 表示主题切换触发的重绘，仅更新图表不重建表格。"""
        # 缓存结果供主题切换重绘
        if not redraw:
            self._last_bt_result = result
        # --- 指标表 ---
        for iid in self.metric_tree.get_children():
            self.metric_tree.delete(iid)
        names = [("total_return", "总收益率"), ("annual_return", "年化收益"),
                 ("max_drawdown", "最大回撤"), ("sharpe", "夏普比率"),
                 ("win_rate", "胜率"), ("trade_count", "交易次数")]
        metrics = getattr(result, "metrics", {}) or {}
        for key, label in names:
            val = metrics.get(key, "—")
            if isinstance(val, float):
                if key in ("total_return", "annual_return", "max_drawdown", "win_rate"):
                    val = f"{val * 100:.2f}%"
                else:
                    val = f"{val:.2f}"
            tag = ""
            if isinstance(metrics.get(key), (int, float)):
                good = (key in ("total_return", "annual_return", "sharpe", "win_rate")
                        and float(metrics[key]) >= 0)
                bad = (key == "max_drawdown" and float(metrics[key]) < 0) or \
                      (key in ("total_return", "annual_return") and float(metrics[key]) < 0)
                if good:
                    tag = "up"
                elif bad:
                    tag = "down"
            self.metric_tree.insert("", tk.END, values=(label, val), tags=(tag,))

        # --- 交易记录（盈亏按红涨绿跌着色）---
        for iid in self.trade_tree.get_children():
            self.trade_tree.delete(iid)
        trades = getattr(result, "trades", None)
        n_trades = 0
        if trades is not None and len(trades) > 0:
            n_trades = len(trades)
            for _, t in trades.tail(500).iterrows():  # 最多展示最近500条
                pnl = float(t.get("pnl", 0))
                self.trade_tree.insert("", tk.END, values=(
                    t.get("ts_code", ""),
                    str(t.get("buy_date", ""))[:10],
                    f"{float(t.get('buy_price', 0)):.2f}",
                    str(t.get("sell_date", ""))[:10],
                    f"{float(t.get('sell_price', 0)):.2f}",
                    int(t.get("shares", 0)),
                    f"{pnl:.0f}",
                    f"{float(t.get('pnl_pct', 0)) * 100:.1f}",
                ), tags=("up" if pnl >= 0 else "down",))

        # --- 图：资金曲线 + 年度收益柱状图（统一由 widgets 绘制）---
        theme = self.CHART_THEMES.get(self._chart_var.get(), {})
        draw_equity_figure(
            self.bt_fig,
            getattr(result, "equity", None),
            getattr(result, "yearly", None),
            up_color=self.UP_COLOR, down_color=self.DOWN_COLOR,
            equity_color=theme.get("equity", "#2b6cb0"),
            bg=theme.get("bg", "#ffffff"),
        )
        self.bt_canvas.draw_idle()
        # 导出按钮启用：资金曲线已重绘，交易记录可保存
        self._set_export_enabled(self.btn_bt_export_img, self.btn_bt_export_csv)

        tr = metrics.get("total_return")
        tr_txt = f"{tr * 100:.2f}%" if isinstance(tr, float) else "—"
        self.log(f"回测完成：总收益 {tr_txt}，交易 {n_trades} 笔，"
                 f"最大回撤 {metrics.get('max_drawdown', '—')}。")

    def _export_bt_png(self):
        """导出资金曲线 + 年度收益图为 PNG。"""
        if self._last_bt_result is None:
            messagebox.showinfo("暂无结果", "请先执行一次回测。")
            return
        cfg = self._last_bt_result.get("config") if isinstance(
            self._last_bt_result, dict) else None
        name = (cfg.start_date + "_" + cfg.end_date
                if cfg is not None and hasattr(cfg, "start_date") else "backtest")
        if save_figure_png(self.bt_fig, default_name=f"backtest_{name}.png",
                           parent=self, dpi=150):
            self.log(f"资金曲线已导出：backtest_{name}.png")

    def _export_bt_csv(self):
        """导出最近一次回测的交易记录为 CSV。"""
        from tkinter import filedialog
        if self._last_bt_result is None:
            messagebox.showinfo("暂无结果", "请先执行一次回测。")
            return
        trades = (self._last_bt_result.get("trades")
                  if isinstance(self._last_bt_result, dict) else None)
        if not trades:
            messagebox.showinfo("无交易", "本次回测无任何交易记录。")
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv")],
            initialfile="backtest_trades.csv",
            title="导出回测交易记录",
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["# 回测交易记录（参数见日志；价格/股数与回测口径一致）"])
                w.writerow(["代码", "买入日", "买价", "卖出日", "卖价",
                            "股数", "盈亏", "盈亏%"])
                for t in trades:
                    pnl = float(t.get("pnl", 0) or 0)
                    w.writerow([
                        t.get("code", ""),
                        str(t.get("buy_date", ""))[:10],
                        f"{float(t.get('buy_price', 0)):.4f}",
                        str(t.get("sell_date", ""))[:10],
                        f"{float(t.get('sell_price', 0)):.4f}",
                        int(t.get("shares", 0) or 0),
                        f"{pnl:.2f}",
                        f"{float(t.get('pnl_pct', 0) or 0) * 100:.2f}",
                    ])
            self.log(f"交易记录已导出：{path}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("导出失败", str(exc))

    # ------------------------------------------------------------------
    # 动作：行情K线（页签3 + 双击弹窗共用）
    # ------------------------------------------------------------------
    def on_show_kline(self):
        code = self.kline_code_var.get().strip()
        if not code:
            self.log("【提示】请输入代码，如 600000.SH 或 510300.SH。")
            return

        def task():
            dm = self._ensure_dm()
            if dm is None:
                return None
            try:
                df = dm.get_daily(code)
                # 同时获取股票名称
                name = code
                try:
                    pool = dm.get_stock_pool()
                    matched = pool[pool["ts_code"] == code]
                    if not matched.empty:
                        name = str(matched.iloc[0]["name"])
                except Exception:
                    pass
                return {"df": df, "name": name}
            except Exception:  # noqa: BLE001
                self.log("【错误】获取行情失败：\n" + traceback.format_exc())
                return None

        def on_done(result):
            if result is None or result.get("df") is None or len(result["df"]) == 0:
                self.kline_status_var.set(f"{code} 无行情数据")
                self.log(f"【提示】{code} 无行情数据（可能未更新或代码有误）。")
                return
            df = result["df"]
            name = result.get("name", code)
            # 缓存数据，供切换主题时重绘
            self._last_kline_result = {"df": df, "code": code, "name": name}
            # 现价/涨跌/量比/成交额/区间最高最低都直接标注在图上，
            # 状态栏只保留"范围 + 最新日期"，避免同一信息重复占版面。
            info = f"{code} {name}"
            theme = self.CHART_THEMES.get(self._chart_var.get(), {})
            ma5_c = theme.get("ma5", "#e8a33d")
            ma20_c = theme.get("ma20", "#7b61c9")
            bars = int(self.kline_bars_var.get() or 120)
            draw_kline_figure(self.kline_fig, df, f"{code} {name}",
                              up_color=self.UP_COLOR, down_color=self.DOWN_COLOR,
                              ma5_color=ma5_c, ma20_color=ma20_c,
                              bg=theme.get("bg", "#ffffff"), show_count=bars)
            self.kline_canvas.draw_idle()
            last_date = str(df["date"].iloc[-1])[:10] if "date" in df.columns else "?"
            # 图上标题只放短摘要；完整的"最高/最低（含日期）+量+额"放在悬停行
            # （那一行横跨整栏，长度够），鼠标移上去时才临时切换成当日 OHLCV。
            _, info_d = kline_summary_text(df, show_count=bars)
            self._kline_idle_text = f"{info} ｜ {info_d.get('full', '')}"
            self.kline_hover_var.set(self._kline_idle_text)
            self.kline_status_var.set(
                f"{info} ｜ 共{len(df)}根 最新{last_date}"
                f"（显示最近{min(bars, len(df))}根）")
            # 十字光标回显用的就是这个"图上实际显示的窗口"
            self._kline_hover_df = df.tail(bars).reset_index(drop=True)
            self.log(f"K线已刷新：{code} {name}（{len(df)} 根，最新 {last_date}）。")
        self.run_bg(task, on_done=on_done)

    # ------------------------------------------------------------------
    # K线十字光标：鼠标悬停回显当日 OHLCV
    # ------------------------------------------------------------------
    @staticmethod
    def _ohlc_text(row):
        """把一行行情格式化成「日期 开/高/低/收 涨跌 量 额」的单行文本。"""
        date = str(row.get("date", ""))[:10] if "date" in row.index else ""
        try:
            o = float(row.get("open", 0))
            h = float(row.get("high", 0))
            lo = float(row.get("low", 0))
            c = float(row.get("close", 0))
        except (TypeError, ValueError):
            return ""
        txt = f"{date}  开 {o:.2f}  高 {h:.2f}  低 {lo:.2f}  收 {c:.2f}"
        try:
            pct = float(row.get("pct_chg", 0) or 0)
            txt += f"  ({pct:+.2f}%)"
        except (TypeError, ValueError):
            pass
        if "vol" in row.index:
            try:
                txt += f"  量 {float(row['vol']):,.0f}手"
            except (TypeError, ValueError):
                pass
        if "amount" in row.index:
            try:
                txt += f"  额 {float(row['amount']) / 1e5:.2f}亿"
            except (TypeError, ValueError):
                pass
        return txt

    def _on_kline_hover_main(self, idx):
        df = getattr(self, "_kline_hover_df", None)
        if idx is None or df is None or len(df) == 0:
            self.kline_hover_var.set(getattr(
                self, "_kline_idle_text",
                "鼠标移到图上可查看当日开/高/低/收与成交量"))
            return
        i = max(0, min(int(idx), len(df) - 1))
        txt = self._ohlc_text(df.iloc[i])
        if txt:
            self.kline_hover_var.set(txt)

    def open_kline_window(self, code, name=""):
        """双击选股结果 / 诊断「查看K线」弹出的独立K线窗口。"""
        win = tk.Toplevel(self)
        title = f"{code}"
        if name:
            title += f" {name}"
        win.title(f"{self.APP_TITLE} —— {title}")
        win.geometry("960x700")
        # 顶栏两行：导出按钮一行，关键数据 + 悬停回显一行（避免长状态挤爆按钮）
        bar = ttk.Frame(win)
        bar.pack(fill=tk.X, padx=6, pady=(4, 0))
        bar.columnconfigure(0, weight=1)
        btn_bar = ttk.Frame(bar)
        btn_bar.grid(row=0, column=0, columnspan=2, sticky="w")
        btn_export_img = ttk.Button(btn_bar, text="保存图片", state=tk.DISABLED)
        btn_export_img.pack(side=tk.LEFT)
        btn_export_csv = ttk.Button(btn_bar, text="导出 CSV", state=tk.DISABLED)
        btn_export_csv.pack(side=tk.LEFT, padx=(6, 0))
        status = tk.StringVar(value="加载中……")
        ttk.Label(bar, textvariable=status, foreground="#334155").grid(
            row=1, column=0, sticky="w", pady=(4, 0))
        # 悬停回显：鼠标移到哪根K线就显示那天的开/高/低/收与成交量
        hover = tk.StringVar(value="鼠标移到图上可查看当日开/高/低/收与成交量")
        ttk.Label(bar, textvariable=hover, foreground="#475569").grid(
            row=1, column=1, sticky="e", pady=(4, 0))
        # 弹窗自带 data/fig/canvas 占位，便于导出按钮直接复用
        setattr(win, "_sr_kline", True)
        setattr(win, "_sr_fig", Figure(figsize=(8.8, 5.2), dpi=90))
        fig = win._sr_fig
        canvas = FigureCanvasTkAgg(fig, master=win)
        setattr(win, "_sr_canvas", canvas)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        setattr(win, "_sr_hover_var", hover)
        setattr(win, "_sr_hover_df", None)

        def _on_hover(idx):
            df = getattr(win, "_sr_hover_df", None)
            if idx is None or df is None or len(df) == 0:
                hover.set("鼠标移到图上可查看当日开/高/低/收与成交量")
                return
            i = max(0, min(int(idx), len(df) - 1))
            txt = self._ohlc_text(df.iloc[i])
            if txt:
                hover.set(txt)

        attach_crosshair(canvas, fig, on_move=_on_hover)

        setattr(win, "_sr_btn_img", btn_export_img)
        setattr(win, "_sr_btn_csv", btn_export_csv)
        setattr(win, "_sr_code", code)
        setattr(win, "_sr_name", name)
        setattr(win, "_sr_kline_data", None)

        def task():
            dm = self._ensure_dm()
            if dm is None:
                return None
            try:
                df = dm.get_daily(code)
                actual_name = name
                if not actual_name:
                    try:
                        pool = dm.get_stock_pool()
                        matched = pool[pool["ts_code"] == code]
                        if not matched.empty:
                            actual_name = str(matched.iloc[0]["name"])
                    except Exception:
                        pass
                return {"df": df, "name": actual_name}
            except Exception:  # noqa: BLE001
                self.log("【错误】获取行情失败：\n" + traceback.format_exc())
                return None

        def on_done(result):
            if result is None or result.get("df") is None or len(result["df"]) == 0:
                status.set(f"{code} 无行情数据")
                return
            df = result["df"]
            actual_name = result.get("name", name)
            self._render_kline_into(win, df=df, code=code, name=actual_name,
                                    bars=180, canvas=None)
            last = df.iloc[-1]
            close_p = float(last["close"])
            pct = float(last.get("pct_chg", 0) or 0)
            vol = float(last["vol"])
            vol_20 = df["vol"].tail(20).mean()
            vol_ratio_20 = vol / vol_20 if vol_20 > 0 else 1.0
            amount_val = float(last["amount"]) / 1e5
            info = (f"{code} {actual_name} | 现价:{close_p:.2f} | 涨跌:{pct:+.2f}% | "
                    f"量比(20日):{vol_ratio_20:.2f} | 成交额:{amount_val:.2f}亿 | "
                    f"共 {len(df)} 根K线（显示最近 180 根）")
            status.set(info)
            btn_export_img.configure(state=tk.NORMAL,
                                     command=lambda: self._save_kline_popup(win))
            btn_export_csv.configure(state=tk.NORMAL,
                                     command=lambda: self._export_kline_popup(win))
        self.run_bg(task, on_done=on_done)

    def _render_kline_into(self, win, df, code, name, bars=180, canvas=None):
        """把 K 线图重绘到任意顶层窗口（弹窗或主面板）。"""
        fig = getattr(win, "_sr_fig", None)
        if fig is None:
            return
        chart_title = f"{code}"
        if name:
            chart_title += f" {name}"
        theme = self.CHART_THEMES.get(self._chart_var.get(), {})
        ma5_c = theme.get("ma5", "#e8a33d")
        ma20_c = theme.get("ma20", "#7b61c9")
        draw_kline_figure(fig, df, chart_title,
                          up_color=self.UP_COLOR, down_color=self.DOWN_COLOR,
                          ma5_color=ma5_c, ma20_color=ma20_c,
                          bg=theme.get("bg", "#ffffff"), show_count=bars)
        if canvas is not None:
            canvas.draw_idle()
        setattr(win, "_sr_kline_data", {"df": df, "code": code,
                                         "name": name, "bars": bars})
        # 十字光标回显用的窗口必须与图上显示的一致（已 tail + 重排索引）
        setattr(win, "_sr_hover_df", df.tail(bars).reset_index(drop=True))

    def _save_kline_popup(self, win):
        last = getattr(win, "_sr_kline_data", None) or {}
        code = last.get("code") or getattr(win, "_sr_code", "kline")
        fig = getattr(win, "_sr_fig", None)
        if fig is None:
            return
        if save_figure_png(fig, default_name=f"{code}_kline.png",
                           parent=win, dpi=150):
            self.log(f"K线图已保存：{code}_kline.png")

    def _export_kline_popup(self, win):
        """导出弹窗 K 线原始数据 CSV。"""
        last = getattr(win, "_sr_kline_data", None)
        if not last:
            messagebox.showinfo("暂无数据", "K 线数据尚未加载。", parent=win)
            return
        df = last["df"]
        code = last["code"]
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(
            parent=win,
            defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv")],
            initialfile=f"{code}_daily.csv",
            title="导出 K 线数据 CSV",
        )
        if not path:
            return
        try:
            cols = [c for c in
                    ("date", "open", "high", "low", "close", "pre_close",
                     "vol", "amount", "pct_chg") if c in df.columns]
            out = df[cols].copy()
            if "date" in out.columns:
                out["date"] = out["date"].dt.strftime("%Y-%m-%d")
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                import csv as _csv
                w = _csv.writer(f)
                w.writerow(["# " + code + " 日线（" + str(len(out)) + " 根）"])
                w.writerow(list(out.columns))
                for row in out.itertuples(index=False):
                    w.writerow([("" if v is None else v) for v in row])
            self.log(f"K线数据已导出：{path}（{len(out)} 行）")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("导出失败", str(exc), parent=win)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main():
    """GUI 入口（run.py 调用）。"""
    # Windows DPI 感知开启后 Tk 文字渲染更清晰（避免高 DPI 屏上的"模糊"）
    try:
        if hasattr(ctypes, "windll"):
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass
    app = StarRiverApp()
    app.mainloop()


if __name__ == "__main__":
    main()
