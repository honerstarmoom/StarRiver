# -*- coding: utf-8 -*-
"""GUI 通用组件与图表工具（从 app.py 拆出，降低主文件体积）。

内容：
- 主题常量 CHART_THEMES / UI_THEMES 与配色工具
- 可排序表格 SortableTreeview（点击表头排序）
- 表格右键菜单（复制单元格 / 复制行 / 导出 CSV）
- K 线与资金曲线等图表绘制函数
"""
from __future__ import annotations

import re
import tkinter as tk
from tkinter import ttk

import matplotlib
from matplotlib import font_manager
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle


# --------------------------------------------------------------------------
# 主题
# --------------------------------------------------------------------------
UP_COLOR = "#d64545"      # A 股习惯：涨=红
DOWN_COLOR = "#2e9e5b"    #          跌=绿

# K 线配色预设（仅影响图表）
CHART_THEMES = {
    "经典红涨绿跌": {
        "up": "#d64545", "down": "#2e9e5b",
        "ma5": "#e8a33d", "ma20": "#7b61c9",
        "bg": "#ffffff", "grid": "#e0e0e0", "equity": "#2b6cb0",
    },
    "现代蓝涨橙跌": {
        "up": "#2979c1", "down": "#e67e22",
        "ma5": "#ff9800", "ma20": "#9c27b0",
        "bg": "#f8f9fa", "grid": "#dee2e6", "equity": "#1976d2",
    },
    "清新青涨紫跌": {
        "up": "#00a896", "down": "#9b59b6",
        "ma5": "#f39c12", "ma20": "#e74c3c",
        "bg": "#f0faf8", "grid": "#d4ede6", "equity": "#0288d1",
    },
    "暗夜荧光": {
        "up": "#00ff88", "down": "#ff4466",
        "ma5": "#ffaa00", "ma20": "#aa88ff",
        "bg": "#1a1a2e", "grid": "#333355", "equity": "#00ddff",
    },
    "暖色柔和": {
        "up": "#e07b5a", "down": "#5a9e6f",
        "ma5": "#d4a853", "ma20": "#8b6f9e",
        "bg": "#fffaf5", "grid": "#f0e0cc", "equity": "#4a90c4",
    },
}

# 系统界面配色（仅影响控件）
UI_THEMES = {
    "浅色默认": {"ui_bg": "#f5f5f5", "ui_fg": "#333333",
                 "ui_frame": "#ffffff", "ui_entry": "#ffffff"},
    "护眼绿": {"ui_bg": "#e8f0e8", "ui_fg": "#3a4a3a",
               "ui_frame": "#f0f7f0", "ui_entry": "#fafffa"},
    "商务蓝": {"ui_bg": "#eaf0f6", "ui_fg": "#1a2a3a",
               "ui_frame": "#f0f4f8", "ui_entry": "#ffffff"},
    "暗夜黑": {"ui_bg": "#1a1a28", "ui_fg": "#cccccc",
               "ui_frame": "#252540", "ui_entry": "#2a2a45"},
    "暖米色": {"ui_bg": "#fdf6ee", "ui_fg": "#4a3728",
               "ui_frame": "#fff8f0", "ui_entry": "#ffffff"},
}

CHART_THEME_DEFAULT = "经典红涨绿跌"
UI_THEME_DEFAULT = "浅色默认"


# --------------------------------------------------------------------------
# 表格：可排序 + 右键菜单
# --------------------------------------------------------------------------
def _to_sort_key(text):
    """把表格单元格文本转成可排序的值：数字优先，其次原文。"""
    s = str(text).strip()
    if s in ("", "—", "-", "None"):
        return (2, 0.0, s)
    cleaned = s.replace("%", "").replace(",", "").replace("+", "")
    try:
        return (0, float(cleaned), s)
    except ValueError:
        return (1, 0.0, s)


class SortableTreeview(ttk.Treeview):
    """支持点击表头排序、右键复制/导出的 Treeview。"""

    def __init__(self, master, columns, headings, widths,
                 anchors=None, height=8, numeric_cols=(), stretch=True, **kw):
        super().__init__(master, columns=columns, show="headings",
                         height=height, **kw)
        self._columns = tuple(columns)
        self._sort_state = {c: False for c in columns}   # False=降序优先

        anchors = anchors or {}
        for c, h, w in zip(columns, headings, widths):
            self.heading(c, text=h,
                         command=lambda col=c: self.sort_by(col))
            # stretch=True + minwidth=width 的组合是刻意的：
            # - 容器比设计宽度宽时，各列均分剩余空间 → 文字均匀铺开，
            #   不会像 stretch=False 那样全挤在左边、右边留一大片空白；
            # - 容器比设计宽度窄时，列保持在设计宽度、出现横向滚动条，
            #   而不是被压到 minwidth(40px) 导致表头挤成一团。
            self.column(c, width=w, minwidth=w, stretch=stretch,
                        anchor=anchors.get(c, tk.CENTER))
        self._build_context_menu()

    # ---------- 排序 ----------
    def sort_by(self, col, reverse=None):
        items = list(self.get_children(""))
        if not items:
            return
        idx = self._columns.index(col)
        if reverse is None:
            reverse = not self._sort_state.get(col, False)
        self._sort_state[col] = reverse
        rows = [(self.item(i, "values"), i) for i in items]
        try:
            rows.sort(key=lambda r: _to_sort_key(r[0][idx]), reverse=reverse)
        except Exception:
            rows.sort(key=lambda r: str(r[0][idx]), reverse=reverse)
        for pos, (_, iid) in enumerate(rows):
            self.move(iid, "", pos)
        # 显示排序箭头
        for c in self._columns:
            base = self.heading(c, "text").rstrip(" ▲▼")
            if c == col:
                base += " ▼" if reverse else " ▲"
            self.heading(c, text=base)

    # ---------- 右键菜单 ----------
    def _build_context_menu(self):
        self._menu = tk.Menu(self, tearoff=0)
        self._menu.add_command(label="复制本行", command=self._copy_row)
        self._menu.add_command(label="复制单元格", command=self._copy_cell)
        self._menu.add_separator()
        self._menu.add_command(label="复制全部（TSV）", command=self._copy_all)
        self._menu.add_command(label="导出为 CSV…", command=self._export_csv)
        self.bind("<Button-3>", self._popup_menu)      # Windows/Linux
        self.bind("<Button-2>", self._popup_menu)      # macOS
        self._sel_cell = None

    def _popup_menu(self, event):
        iid = self.identify_row(event.y)
        if iid:
            self.selection_set(iid)
            self._sel_cell = self.identify_column(event.x)
        try:
            self._menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._menu.grab_release()

    def _row_text(self, iid):
        vals = self.item(iid, "values")
        return "\t".join(str(v) for v in vals)

    def _copy_row(self):
        sel = self.selection()
        if not sel:
            return
        self._clip("\n".join(self._row_text(i) for i in sel))

    def _copy_cell(self):
        sel = self.selection()
        if not sel or not self._sel_cell:
            return
        idx = int(str(self._sel_cell).replace("#", "")) - 1
        vals = self.item(sel[0], "values")
        if 0 <= idx < len(vals):
            self._clip(str(vals[idx]))

    def _copy_all(self):
        heads = [self.heading(c, "text").rstrip(" ▲▼") for c in self._columns]
        lines = ["\t".join(heads)]
        lines += [self._row_text(i) for i in self.get_children("")]
        self._clip("\n".join(lines))

    def _export_csv(self):
        from tkinter import filedialog, messagebox
        import csv
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV 文件", "*.csv")],
            initialfile="starriver_export.csv")
        if not path:
            return
        try:
            heads = [self.heading(c, "text").rstrip(" ▲▼") for c in self._columns]
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(heads)
                for iid in self.get_children(""):
                    w.writerow(self.item(iid, "values"))
            messagebox.showinfo("导出成功", f"已导出 {path}")
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))

    def _clip(self, text):
        try:
            self.clipboard_clear()
            self.clipboard_append(text)
        except Exception:
            pass


def attach_scrollbars(parent, tree, row=0, col=0):
    """给 Treeview 挂垂直+水平滚动条并做 grid 布局。返回 (vsb, hsb)。"""
    parent.grid_rowconfigure(row, weight=1)
    parent.grid_columnconfigure(col, weight=1)
    vsb = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=tree.yview)
    hsb = ttk.Scrollbar(parent, orient=tk.HORIZONTAL, command=tree.xview)
    tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
    tree.grid(row=row, column=col, sticky="nsew")
    vsb.grid(row=row, column=col + 1, sticky="ns")
    hsb.grid(row=row + 1, column=col, sticky="ew")
    return vsb, hsb


class ScrollableFrame(ttk.Frame):
    """带纵向滚动条的容器：内部 frame 宽度跟随画布，内容可自动换行。

    相比"横向一字排开 + 横向滚动条"的做法，纵向滚动 + 自动换行在
    字号变大/窗口变窄时不会挤压重叠，阅读更自然。
    """

    def __init__(self, master, padding=0, **kw):
        super().__init__(master, **kw)
        # 显式给一个小高度：Canvas 默认请求 ~265px，会把同容器里的按钮条挤出去
        self.canvas = tk.Canvas(self, highlightthickness=0, bd=0, height=120)
        self.vsb = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.inner = ttk.Frame(self.canvas, padding=padding)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor=tk.NW)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vsb.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self._vsb_shown = True
        self._bind_wheel(self.canvas)

    # ---------- 滚动 ----------
    def _on_inner_configure(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self._sync_scrollbar()

    def _on_canvas_configure(self, event):
        # 内部 frame 宽度跟随画布：子控件据此决定换行，避免横向溢出
        self.canvas.itemconfigure(self._win, width=event.width)
        self._sync_scrollbar()

    def _sync_scrollbar(self):
        """内容放得下时隐藏滚动条，放不下才显示。

        常驻滚动条会让「内容其实已经全部可见」看起来像还有东西没显示。
        判据用「内容需求高度 > 画布高度」，并在状态不变时直接返回 ——
        隐藏/显示会改变画布宽度→触发重新换行→再次回调，这个短路是防抖关键。
        """
        try:
            need_h = self.inner.winfo_reqheight()
            avail = self.canvas.winfo_height()
        except tk.TclError:
            return
        if avail <= 1:
            return
        need = need_h > avail + 2
        if need == self._vsb_shown:
            return
        self._vsb_shown = need
        if need:
            self.vsb.grid(row=0, column=1, sticky="ns")
        else:
            self.vsb.grid_remove()

    def _on_wheel(self, event):
        if event.delta:                       # Windows / macOS
            self.canvas.yview_scroll(int(-event.delta / 120), "units")
        elif event.num == 4:                  # Linux
            self.canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self.canvas.yview_scroll(1, "units")
        return "break"

    def _bind_wheel(self, widget):
        widget.bind("<MouseWheel>", self._on_wheel)
        widget.bind("<Button-4>", self._on_wheel)
        widget.bind("<Button-5>", self._on_wheel)

    def enable_mousewheel(self):
        """把滚轮绑定递归挂到内部**所有**后代控件上（子控件创建完成后调用一次）。

        注意：策略勾选区的层级是 inner → 分类框 → CheckFlow → 复选框，
        只绑两层的话鼠标停在复选框上时滚轮会失效（而复选框正好占满整片区域），
        表现为「滚不动 / 时灵时不灵」，所以必须递归到底。
        """
        stack = [self.inner]
        while stack:
            w = stack.pop()
            self._bind_wheel(w)
            stack.extend(w.winfo_children())


class ToolTip:
    """轻量悬浮提示：鼠标停留 delay 毫秒后显示说明文字。

    用于把冗长的策略描述从复选框文本里挪出来，避免界面被文字挤爆。
    """

    def __init__(self, widget, text="", delay=450):
        self.widget = widget
        self.text = text
        self.delay = delay
        self._tip = None
        self._job = None
        widget.bind("<Enter>", self._on_enter)
        widget.bind("<Leave>", self._on_leave)
        widget.bind("<ButtonPress>", self._on_leave)

    def set_text(self, text):
        self.text = text

    def _on_enter(self, _event=None):
        self._schedule()

    def _on_leave(self, _event=None):
        self._cancel()
        self._hide()

    def _schedule(self):
        self._cancel()
        if not self.text:
            return
        self._job = self.widget.after(self.delay, self._show)

    def _cancel(self):
        if self._job is not None:
            try:
                self.widget.after_cancel(self._job)
            except Exception:  # noqa: BLE001
                pass
            self._job = None

    def _show(self):
        self._job = None
        if self._tip is not None or not self.text:
            return
        try:
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        except Exception:  # noqa: BLE001
            return
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        tip.wm_geometry(f"+{x}+{y}")
        label = tk.Label(tip, text=self.text, justify=tk.LEFT,
                         background="#ffffe0", relief=tk.SOLID, borderwidth=1,
                         font="TkTooltipFont", wraplength=420)
        label.pack(ipadx=6, ipady=4)
        self._tip = tip

    def _hide(self):
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:  # noqa: BLE001
                pass
            self._tip = None


class CheckFlow(ttk.Frame):
    """按可用宽度自动换行的复选框流式网格。

    items: [(key, text, enabled, tip), ...]
    - key 为 None 表示「分类标题」格：只有文字、不带勾选框。有了它，7 个分类
      就能和其他勾选框混排在同一行，不必每类独占一行；
    - 换行按每个格子的**自然宽度**贪心累加（放不下才换行），而不是用「最宽格」
      当统一列宽。旧做法下一个 334px 的长标签会把整类都撑成 334px 宽，
      横向空间白白浪费一半，7 个分类因此要多占一倍高度；
    - 字号切换 / 窗口缩放后会自动重排（也可手动调 refresh()）；
    - 不适用的项（enabled=False）置灰并给出悬浮说明，不静默消失。
    """

    def __init__(self, master, items, var_dict=None, padx=10, pady=1,
                 lead=None, **kw):
        """lead: 可选的分类标题，作为流中首格与勾选框同排显示（省一行高度）。

        padx/pady 默认值偏小：策略分类增至 7 个后，勾选区必须尽量紧凑，
        否则会超出策略区高度、被迫出现滚动条。
        """
        super().__init__(master, **kw)
        self._padx, self._pady = padx, pady
        self._vars = var_dict if var_dict is not None else {}
        self._btns = []            # 勾选框，顺序与 items 中带 key 的项一致
        self._cells = []           # 参与换行的全部格子（标题 Label + 勾选框）
        self._tips = []
        self._cell_row = []        # 每个格子当前所在的行号
        self._layout_sig = None
        self.on_relayout = None    # 行结构变化后的回调（app 用来重算分隔条）
        if lead:
            self._cells.append(ttk.Label(self, text=lead, foreground="#334155"))
        for key, text, enabled, tip in items:
            if key is None:                       # 分类标题格：无勾选框
                self._cells.append(
                    ttk.Label(self, text=text, foreground="#334155"))
                continue
            var = tk.BooleanVar(value=bool(enabled))
            self._vars[key] = var
            btn = ttk.Checkbutton(self, text=text, variable=var)
            if not enabled:
                btn.configure(state=tk.DISABLED)
            if tip:
                self._tips.append(ToolTip(btn, tip))
            self._cells.append(btn)
            self._btns.append(btn)
        self.bind("<Configure>", self._on_configure)

    # ---------- 布局 ----------
    def _on_configure(self, event):
        self.relayout(event.width)

    def refresh(self):
        """强制重排（字号切换等外部变化后调用）。"""
        try:
            self.relayout(self.winfo_width())
        except Exception:  # noqa: BLE001
            pass

    def nrows(self):
        """当前实际占用的行数（供布局核对与测试断言使用）。"""
        return (max(self._cell_row) + 1) if self._cell_row else 0

    def row_of(self, btn):
        """某个勾选框当前所在的行号（供测试断言使用）。"""
        try:
            return self._cell_row[self._cells.index(btn)]
        except ValueError:
            return -1

    def row_of_cell(self, cell):
        """任意格子（含分类标题）当前所在的行号（供布局核对使用）。"""
        try:
            return self._cell_row[self._cells.index(cell)]
        except ValueError:
            return -1

    def _effective_width(self, width):
        """返回用于换行的宽度；页签**未映射**时改用一个稳定的估算值。

        坑：页签没被切到时容器宽度会在 1 与某个中间值之间来回跳。照它排版会得到
        忽多忽少的行数，而行数一变请求高度就变，又反过来影响容器的分配尺寸——
        互相反馈，实测能形成死循环（200+ 次重排把界面卡死）。旧实现用「最宽格」
        算列数时恰好两边列数相同、提前返回，才把这个坑掩盖了。
        所以：只有页签已映射、拿到真实宽度时才按真实宽度排；否则按顶层窗口宽度
        估算（只与顶层尺寸有关，稳定）。页签真正切过去后由 <Configure> 纠正。
        """
        try:
            mapped = bool(self.winfo_ismapped())
        except tk.TclError:
            return None
        if mapped and width > 1:
            return width
        try:
            top = self.winfo_toplevel().winfo_width()
        except tk.TclError:
            return None
        if top <= 1:                    # 顶层都还没尺寸，等下一次
            return None
        # 保守扣掉左右留白/滚动条，宁可估窄一点（估窄只会多分一行，不会溢出）
        return max(int(top) - 90, 400)

    def relayout(self, width):
        cells = self._cells
        if not cells:
            return
        width = self._effective_width(width)
        if width is None:
            return
        try:
            avail = max(int(width) - 4, 120)
            cell_w = [max(c.winfo_reqwidth(), 24) + self._padx for c in cells]
            cell_h = [max(c.winfo_reqheight(), 16) for c in cells]
        except (tk.TclError, ValueError):
            return
        # 贪心换行：按自然宽度累加，放不下才开新行
        rows, cur, cur_w = [], [], 0
        for idx, w in enumerate(cell_w):
            if cur and cur_w + w > avail:
                rows.append(cur)
                cur, cur_w = [], 0
            cur.append(idx)
            cur_w += w
        if cur:
            rows.append(cur)
        sig = tuple(tuple(r) for r in rows)
        if sig == self._layout_sig:          # 行结构没变就不重排，避免闪烁
            return
        self._layout_sig = sig
        # 用 place 显式定位并自己设定高度：
        # 早期版本给每行建一个子 Frame、再用 pack(in_=frame) 把勾选框摆进去，
        # 但那样「行容器的请求高度」会偶发塌成 0（实测 inner 请求高度在 10 与
        # 170 之间来回跳），于是策略区高度跟着乱变。place 不参与几何协商，
        # 高度由我们算出来显式设置，结果完全确定。
        y = 0
        self._cell_row = [0] * len(cells)
        for rno, idxs in enumerate(rows):
            h = max(cell_h[i] for i in idxs)
            x = 0
            for i in idxs:
                cells[i].place(x=x, y=y)
                x += cell_w[i]
                self._cell_row[i] = rno
            y += h + self._pady
        try:
            self.configure(height=max(y, 1))
        except tk.TclError:
            pass
        cb = self.on_relayout
        if cb is not None:
            try:
                cb()                         # 高度变了：通知外部重算分隔条
            except Exception:  # noqa: BLE001
                pass


# --------------------------------------------------------------------------
# 字体
# --------------------------------------------------------------------------
# 全局字体方案：每套预设选一个"主字体"（同时含中文+拉丁），图表与控件都走它，
# 避免 matplotlib 按字符回退造成笔画发虚。
# 字体方案覆盖 Windows / macOS / Linux 的常用中文字体，缺失时逐级降级。
FONT_PRESETS = {
    "仿宋":   ["FangSong", "STFangsong", "仿宋", "Fangsong",
               "SimSun", "STSong", "Noto Serif CJK SC", "Source Han Serif SC",
               "DejaVu Serif"],
    "宋体":   ["SimSun", "STSong", "NSimSun", "宋体",
               "Noto Serif CJK SC", "Source Han Serif SC", "DejaVu Serif"],
    "楷体":   ["KaiTi", "STKaiti", "楷体", "Kaiti SC",
               "Noto Serif CJK SC", "Source Han Serif SC", "DejaVu Serif"],
    "微软雅黑":["Microsoft YaHei", "微软雅黑", "PingFang SC", "Hiragino Sans GB",
               "Noto Sans CJK SC", "DejaVu Sans"],
    "苹方":   ["PingFang SC", "苹方", "Hiragino Sans GB", "Microsoft YaHei",
               "Noto Sans CJK SC", "DejaVu Sans"],
    "黑体":   ["SimHei", "Heiti SC", "黑体", "Noto Sans CJK SC",
               "Microsoft YaHei", "DejaVu Sans"],
}
FONT_PRESET_ORDER = ["仿宋", "宋体", "楷体", "微软雅黑", "苹方", "黑体"]
FONT_PRESET_DEFAULT = "微软雅黑"  # 默认走雅黑：系统级别优化抗锯齿，清晰度最佳

# 等宽字体链：仅用于日志/报告这些需要对齐的文本区。
MONO_FONTS = ["Consolas", "Microsoft YaHei", "Cascadia Mono", "PingFang SC",
              "Noto Sans Mono CJK SC", "DejaVu Sans Mono"]
# Tk named fonts 由 setup_chinese_font 统一写入，控件不各自硬编码。
TK_FONT_NAMES = ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkFixedFont",
                 "TkHeadingFont", "TkCaptionFont", "TkSmallCaptionFont",
                 "TkIconFont", "TkTooltipFont")
FONT_SIZES = {"小": 9, "标准": 10, "大": 11}
FONT_SIZE_DEFAULT = "标准"
# 日志区字体：默认用微软雅黑（无衬线，screen hinting 出色），可独立切换。
LOG_FONT_OPTIONS = ["微软雅黑", "苹方", "仿宋", "宋体", "楷体", "黑体"]
LOG_FONT_DEFAULT = "微软雅黑"
_ACTIVE_FONT = {"preset": FONT_PRESET_DEFAULT, "size": FONT_SIZE_DEFAULT,
                "log": LOG_FONT_DEFAULT}


# 兼容旧接口（之前 chart_font_specs 返回 (cjk, latin_chain)）
def chart_font_specs(preset: str = FONT_PRESET_DEFAULT):
    """图表用字：返回单字族（避免逐字回退模糊）。"""
    return resolve_font_family(preset), resolve_font_family(preset)


def _installed_fonts() -> set:
    try:
        return {f.name for f in font_manager.fontManager.ttflist}
    except Exception:
        return set()


def _pick(chain, fallback=None) -> str:
    """取回退链中第一个系统已安装的字体；都不在则退回首个候选。"""
    installed = _installed_fonts()
    for candidate in chain:
        if candidate in installed:
            return candidate
    return fallback or chain[0]


def resolve_font_family(name: str = FONT_PRESET_DEFAULT) -> str:
    """按预设名解析图表主字体（系统已安装的第一个候选）。"""
    chain = FONT_PRESETS.get(name) or FONT_PRESETS[FONT_PRESET_DEFAULT]
    return _pick(chain, FONT_PRESETS[FONT_PRESET_DEFAULT][0])


def resolve_log_font(name: str = LOG_FONT_DEFAULT) -> str:
    """日志/报告区字体。"""
    return resolve_font_family(name)


def resolve_mono_font() -> str:
    """等宽字体：先尝试显式等宽链，再尝试系统已有的中文字体（其拉丁字形等宽不佳时）。"""
    installed = _installed_fonts()
    for candidate in MONO_FONTS:
        if candidate in installed:
            return candidate
    # 退化：取第一个被安装的中文字体
    return resolve_font_family()


def setup_chinese_font(font_preset: str = FONT_PRESET_DEFAULT,
                       size_name: str = FONT_SIZE_DEFAULT,
                       log_font: str = LOG_FONT_DEFAULT):
    """全局字体：单字族（避免逐字回退模糊），同时配 Tk named fonts 与日志字体。"""
    if font_preset in FONT_PRESETS:
        _ACTIVE_FONT["preset"] = font_preset
    if size_name in FONT_SIZES:
        _ACTIVE_FONT["size"] = size_name
    if log_font in LOG_FONT_OPTIONS:
        _ACTIVE_FONT["log"] = log_font
    preset = _ACTIVE_FONT["preset"]
    size = FONT_SIZES[_ACTIVE_FONT["size"]]
    log_name = _ACTIVE_FONT["log"]

    primary = resolve_font_family(preset)
    log_family = resolve_log_font(log_name)

    # 单字族策略：避免 matplotlib 按字符回退造成笔画发虚 / 颜色深浅不一
    matplotlib.rcParams["font.sans-serif"] = [primary]
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.size"] = size
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.facecolor"] = "white"
    matplotlib.rcParams["axes.facecolor"] = "white"
    matplotlib.rcParams["axes.grid"] = True
    matplotlib.rcParams["grid.alpha"] = 0.3
    matplotlib.rcParams["grid.linestyle"] = "--"

    try:
        from tkinter import font as tkfont
        for name in TK_FONT_NAMES:
            f = tkfont.nametofont(name)
            f.configure(family=primary, size=size)
        tkfont.nametofont("TkHeadingFont").configure(weight="bold")
        tkfont.nametofont("TkCaptionFont").configure(weight="bold")
        # 日志/报告区走日志字体（默认 微软雅黑，与主字体解耦）
        tkfont.nametofont("TkFixedFont").configure(
            family=log_family, size=size)
    except Exception:  # noqa: BLE001  # 无 Tk 环境（离线渲染/测试）时跳过
        pass
    return primary


# --------------------------------------------------------------------------
# 图表
# --------------------------------------------------------------------------
def style_axes(ax, bg="#ffffff", grid="#dbe1ea"):
    """统一子图样式：浅色网格、隐藏右边与上边框，颜色加深便于阅读。"""
    ax.set_facecolor(bg)
    ax.grid(True, color=grid, alpha=0.6, linestyle="--", linewidth=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9, colors="#475569")
    ax.title.set_color("#0f172a")
    ax.xaxis.label.set_color("#0f172a")
    ax.yaxis.label.set_color("#0f172a")
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color("#334155")


def _mark_extreme(ax, x, y, text, color, above=True, n=1):
    """在 K 线图上标注一个极值点（最高/最低），带数值与日期。"""
    ha = "center"
    if x > n * 0.78:
        ha = "right"
    elif x < n * 0.22:
        ha = "left"
    ax.scatter([x], [y], s=26, marker="v" if above else "^", color=color,
               zorder=5, clip_on=True)
    ax.annotate(
        text, xy=(x, y), xytext=(0, 16 if above else -16),
        textcoords="offset points", ha=ha, va="bottom" if above else "top",
        fontsize=8, color=color, zorder=6,
        bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec=color,
                  alpha=0.85, lw=0.6),
    )


def kline_summary_text(df, show_count=120):
    """K 线图顶部的一行关键数据摘要（全部取自真实行情，不做推断）。

    返回 (完整摘要, 标注用的字典)；数据不完整时缺失项自动省略。
    info["brief"] 是给图表标题用的短摘要——图表宽度有限，标题太长会被裁掉。
    """
    if df is None or len(df) == 0:
        return "", {}
    d = df.tail(show_count).reset_index(drop=True)
    n = len(d)
    highs = d["high"].astype(float).values
    lows = d["low"].astype(float).values
    closes = d["close"].astype(float).values
    i_max = int(max(range(n), key=lambda i: highs[i]))
    i_min = int(min(range(n), key=lambda i: lows[i]))
    dates = ([str(x)[:10] for x in d["date"]] if "date" in d.columns
             else [str(i) for i in range(n)])
    last = d.iloc[-1]
    pct = None
    if "pct_chg" in d.columns:
        try:
            pct = float(last["pct_chg"])
        except (TypeError, ValueError):
            pct = None
    vol = float(last["vol"]) if "vol" in d.columns else None
    amount_yi = (float(last["amount"]) / 1e5) if "amount" in d.columns else None
    v5 = (float(d["vol"].astype(float).tail(5).mean())
          if "vol" in d.columns else None)
    ratio = (vol / v5) if (vol is not None and v5) else None

    parts = [f"现价 {closes[-1]:.2f}"]
    if pct is not None:
        parts.append(f"{pct:+.2f}%")
    parts.append(f"最高 {highs[i_max]:.2f}@{dates[i_max]}")
    parts.append(f"最低 {lows[i_min]:.2f}@{dates[i_min]}")
    if vol is not None:
        parts.append(f"量 {vol:,.0f}手")
    if ratio is not None:
        parts.append(f"量比(5日) {ratio:.2f}")
    if amount_yi is not None:
        parts.append(f"额 {amount_yi:.2f}亿")
    # 短摘要：只留"现价/涨跌/量比/额"，最高最低已画在图内，日期交给状态栏
    brief = [f"现价 {closes[-1]:.2f}"]
    if pct is not None:
        brief.append(f"{pct:+.2f}%")
    if ratio is not None:
        brief.append(f"量比 {ratio:.2f}")
    if amount_yi is not None:
        brief.append(f"额 {amount_yi:.2f}亿")
    return " ｜ ".join(parts), {
        "i_max": i_max, "i_min": i_min, "high": float(highs[i_max]),
        "low": float(lows[i_min]), "date_max": dates[i_max],
        "date_min": dates[i_min], "close": float(closes[-1]),
        "pct": pct, "vol": vol, "vol_ma5": v5, "vol_ratio": ratio,
        "amount_yi": amount_yi, "n": n,
        "full": " ｜ ".join(parts),
        "brief": " ｜ ".join(brief),
    }


def draw_kline_figure(fig, df, title, up_color=UP_COLOR, down_color=DOWN_COLOR,
                      show_count=120, ma5_color="#e8a33d", ma20_color="#7b61c9",
                      bg="#ffffff", annotate=True):
    """蜡烛图 + MA5/MA20 + 成交量 + MACD 三栏（自绘，不依赖 mplfinance）。

    annotate=True 时额外标注区间最高/最低价（含日期）、现价水平线、
    最新成交量与量比，并在标题下补一行关键数据摘要，便于直接查阅。
    """
    from matplotlib.patches import Rectangle

    df = df.tail(show_count).reset_index(drop=True)
    fig.clear()

    ax_price = fig.add_subplot(311)
    ax_vol = fig.add_subplot(312, sharex=ax_price)
    ax_macd = fig.add_subplot(313, sharex=ax_price)

    n = len(df)
    xs = list(range(n))
    opens = df["open"].astype(float).values
    highs = df["high"].astype(float).values
    lows = df["low"].astype(float).values
    closes = df["close"].astype(float).values
    vols = df["vol"].astype(float).values if "vol" in df.columns else None

    # ---- 蜡烛 ----
    for i in range(n):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        color = up_color if c >= o else down_color
        ax_price.plot([i, i], [l, h], color=color, lw=0.8, zorder=2)
        ax_price.add_patch(Rectangle(
            (i - 0.3, min(o, c)), 0.6, max(abs(c - o), 1e-9),
            facecolor=color, edgecolor=color, zorder=3))

    # ---- 均线（图例直接带上最新数值，省去用户自己读坐标）----
    close_s = df["close"].astype(float)
    ma5 = close_s.rolling(5).mean()
    ma20 = close_s.rolling(20).mean()
    ma60 = close_s.rolling(60).mean()

    def _last_val(series):
        v = series.dropna()
        return float(v.iloc[-1]) if len(v) else None

    l5, l20, l60 = _last_val(ma5), _last_val(ma20), _last_val(ma60)
    ax_price.plot(xs, ma5.values, color=ma5_color, lw=1.1,
                  label="MA5 " + (f"{l5:.2f}" if l5 is not None else "—"))
    ax_price.plot(xs, ma20.values, color=ma20_color, lw=1.1,
                  label="MA20 " + (f"{l20:.2f}" if l20 is not None else "—"))
    if n >= 60:
        ax_price.plot(xs, ma60.values, color="#5b8c85", lw=1.1, ls="--",
                      label="MA60 " + (f"{l60:.2f}" if l60 is not None else "—"))
    ax_price.legend(loc="upper left", fontsize=8, ncol=3, frameon=False)
    ax_price.set_ylabel("价格", fontsize=8)

    # ---- 成交量 ----
    v5 = None
    if vols is not None:
        v5 = df["vol"].astype(float).rolling(5).mean().values
        ax_vol.bar(xs, vols, width=0.6,
                   color=[up_color if closes[i] >= opens[i] else down_color
                          for i in range(n)], alpha=0.75)
        ax_vol.plot(xs, v5, color=ma5_color, lw=1.0,
                    label="VOL MA5 " + (f"{v5[-1]:,.0f}" if len(v5) else "—"))
        ax_vol.legend(loc="upper left", fontsize=7, frameon=False)
        ax_vol.set_ylabel("成交量(手)", fontsize=8)

    # ---- MACD ----
    ema12 = close_s.ewm(span=12, adjust=False).mean()
    ema26 = close_s.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = (dif - dea) * 2
    ax_macd.bar(xs, hist.values, width=0.6,
                color=[up_color if v >= 0 else down_color for v in hist.values])
    ax_macd.plot(xs, dif.values, color=ma5_color, lw=1.0,
                 label="DIF " + (f"{dif.iloc[-1]:.3f}" if n else "—"))
    ax_macd.plot(xs, dea.values, color=ma20_color, lw=1.0,
                 label="DEA " + (f"{dea.iloc[-1]:.3f}" if n else "—"))
    ax_macd.axhline(0, color="#475569", lw=0.6)
    ax_macd.legend(loc="upper left", fontsize=7, ncol=2, frameon=False)
    ax_macd.set_ylabel("MACD", fontsize=8)

    for ax in (ax_price, ax_vol, ax_macd):
        style_axes(ax, bg=bg)

    # ---- X 轴日期刻度 ----
    if "date" in df.columns and n > 0:
        step = max(1, n // 8)
        tick_pos = list(range(0, n, step))
        tick_labels = [str(df["date"].iloc[i])[:10] for i in tick_pos]
        ax_macd.set_xticks(tick_pos)
        ax_macd.set_xticklabels(tick_labels, rotation=0, fontsize=8, ha="center")
        for ax in (ax_price, ax_vol):
            ax.tick_params(labelbottom=False)

    # ---- 关键数据标注 ----
    if annotate and n > 0:
        summary, info = kline_summary_text(df, show_count=show_count)
        _mark_extreme(ax_price, info["i_max"], info["high"],
                      f"最高 {info['high']:.2f}\n{info['date_max']}",
                      up_color, above=True, n=n)
        _mark_extreme(ax_price, info["i_min"], info["low"],
                      f"最低 {info['low']:.2f}\n{info['date_min']}",
                      down_color, above=False, n=n)
        # 现价水平参考线（右端标注，不遮挡左侧图例）
        ax_price.axhline(info["close"], color="#64748b", lw=0.8, ls="--",
                         alpha=0.85, zorder=1)
        ax_price.annotate(
            f"现价 {info['close']:.2f}"
            + (f" ({info['pct']:+.2f}%)" if info["pct"] is not None else ""),
            xy=(n - 1, info["close"]), xytext=(-6, 6),
            textcoords="offset points", ha="right", va="bottom",
            fontsize=8, color="#334155", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff",
                      ec="#94a3b8", alpha=0.9, lw=0.6))
        if vols is not None:
            ax_vol.annotate(
                f"量 {info['vol']:,.0f}手"
                + (f"｜量比 {info['vol_ratio']:.2f}"
                   if info["vol_ratio"] is not None else ""),
                xy=(n - 1, vols[-1]), xytext=(-8, 8),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=8, color="#334155", zorder=6,
                bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff",
                          ec="#94a3b8", alpha=0.9, lw=0.6))
        # 标题第二行用短摘要：图表宽度有限，长摘要会被裁掉两头
        ax_price.set_title(f"{title}\n{info.get('brief', summary)}",
                           fontsize=9.5, pad=6)
    else:
        ax_price.set_title(title, fontsize=11, pad=6)

    ax_price.set_xlim(-1, n)
    fig.tight_layout()


def attach_crosshair(canvas, fig, on_move=None):
    """在 K 线图上启用十字光标：移动鼠标时高亮所在K线并回调 on_move(idx|None)。

    用于把「鼠标悬停即显示当日开高低收/成交量」接回界面状态栏，
    省去用户拿坐标反推数值。图表重绘（fig.clear）后会自动重建光标线。
    """
    from matplotlib.lines import Line2D

    state = {"axes": (), "lines": []}

    def _ensure_lines():
        axes = tuple(fig.axes)
        if axes != state["axes"]:
            state["lines"] = []
            for ax in axes:
                vl = Line2D([0, 0], [0, 1], transform=ax.get_xaxis_transform(),
                            color="#64748b", lw=0.6, ls=":", visible=False)
                hl = Line2D([0, 1], [0, 0], transform=ax.get_yaxis_transform(),
                            color="#64748b", lw=0.6, ls=":", visible=False)
                ax.add_line(vl)
                ax.add_line(hl)
                state["lines"].extend([vl, hl])
            state["axes"] = axes
        return state["lines"]

    def _hide():
        for line in state["lines"]:
            line.set_visible(False)

    def _on_move(event):
        lines = _ensure_lines()
        if event.inaxes is None or event.xdata is None:
            _hide()
            canvas.draw_idle()
            if on_move:
                on_move(None)
            return
        idx = int(round(event.xdata))
        pairs = [(lines[i], lines[i + 1]) for i in range(0, len(lines), 2)]
        for (vl, hl), ax in zip(pairs, state["axes"]):
            vl.set_xdata([idx, idx])
            vl.set_visible(True)
            if ax is event.inaxes and event.ydata is not None:
                hl.set_ydata([event.ydata, event.ydata])
                hl.set_visible(True)
            else:
                hl.set_visible(False)
        canvas.draw_idle()
        if on_move:
            on_move(idx)

    def _on_leave(_event=None):
        _hide()
        canvas.draw_idle()
        if on_move:
            on_move(None)

    return {
        "move": canvas.mpl_connect("motion_notify_event", _on_move),
        "leave": canvas.mpl_connect("axes_leave_event", _on_leave),
        "hide": _hide,
    }


def draw_equity_figure(fig, equity, yearly, up_color=UP_COLOR,
                       down_color=DOWN_COLOR, equity_color="#2b6cb0",
                       bg="#ffffff"):
    """资金曲线（含回撤填充）+ 年度收益柱状图。"""
    fig.clear()
    ax1 = fig.add_subplot(211)
    ax2 = fig.add_subplot(212)

    if equity is not None and len(equity) > 0:
        dates = list(equity["date"])
        vals = [float(v) for v in equity["total"]]
        ax1.plot(range(len(vals)), vals, color=equity_color, lw=1.5, label="总权益")
        # 回撤填充：与历史最高之间的区域
        peak = -1e18
        peaks = []
        for v in vals:
            peak = max(peak, v)
            peaks.append(peak)
        ax1.fill_between(range(len(vals)), vals, peaks, color=down_color,
                         alpha=0.15, label="回撤区间")
        ax1.plot(range(len(vals)), peaks, color="#94a3b8", lw=0.8,
                 ls=":", label="历史峰值")
        if "cash" in equity.columns:
            ax1.plot(range(len(vals)), [float(v) for v in equity["cash"]],
                     color="#aaaaaa", lw=0.9, alpha=0.8, label="现金")
        step = max(1, len(dates) // 8)
        ax1.set_xticks(list(range(0, len(dates), step)))
        ax1.set_xticklabels([str(dates[i])[:10] for i in range(0, len(dates), step)],
                            fontsize=8)
        ax1.legend(loc="upper left", fontsize=8, frameon=False)
        ax1.set_title("资金曲线（总权益 / 回撤 / 现金）", fontsize=10)
    else:
        ax1.set_title("资金曲线（无数据）", fontsize=10)

    if yearly is not None and len(yearly) > 0:
        years = [str(y) for y in yearly.index]
        vals = [float(v) * 100 for v in yearly.values]
        ax2.bar(years, vals, color=[up_color if v >= 0 else down_color for v in vals],
                width=0.55)
        for i, v in enumerate(vals):
            ax2.text(i, v, f"{v:.1f}", ha="center",
                     va="bottom" if v >= 0 else "top", fontsize=8)
        ax2.axhline(0, color="#475569", lw=0.8)
        ax2.set_title("年度收益率(%)", fontsize=10)
    else:
        ax2.set_title("年度收益率（无数据）", fontsize=10)

    style_axes(ax1, bg=bg)
    style_axes(ax2, bg=bg)
    fig.tight_layout()


def draw_market_overview(fig, snapshot, demo_mode=False):
    """将市场快照绘制为轻量仪表盘；只使用快照，不修改数据口径。"""
    fig.clear()
    fig.set_facecolor("#eef2f8")
    ink, muted, line = "#0f172a", "#475569", "#d4dbe4"
    red, green, neutral = UP_COLOR, DOWN_COLOR, "#a0aabb"
    total = sum(int(snapshot.get(k, 0) or 0) for k in ("up", "down", "flat"))
    up, down, flat = (int(snapshot.get(k, 0) or 0)
                      for k in ("up", "down", "flat"))
    amount_yi = float(snapshot.get("amount", 0) or 0) / 1e5  # 千元 → 亿元
    date = str(snapshot.get("date", "—"))
    if len(date) == 8 and date.isdigit():
        date = f"{date[:4]}-{date[4:6]}-{date[6:]}"

    # Tk 画布随窗体缩放；字体跟随高度收缩，避免小窗口卡片文字叠加。
    font_scale = max(.68, min(1.0, fig.get_figheight() / 6.0))
    # 单字族：避免 matplotlib 逐字回退导致笔画发虚 / 颜色深浅不一
    primary_font = resolve_font_family(_ACTIVE_FONT["preset"])
    cjk_font = primary_font
    num_font = primary_font

    def text(x, y, value, size=10, color=ink, weight="normal", ha="left"):
        # 单字族：所有字符都用同一字体，避免逐字回退造成的"模糊/深浅不一"
        fig.text(x, y, value, ha=ha, va="center", fontsize=size * font_scale,
                 color=color, weight=weight, fontfamily=primary_font)

    def box(x, y, w, h, face="#ffffff"):
        fig.patches.append(FancyBboxPatch(
            (x, y), w, h, transform=fig.transFigure,
            boxstyle="round,pad=0.002,rounding_size=0.014",
            linewidth=0.8, edgecolor=line, facecolor=face))

    def strip(x, y, w, h, color):
        fig.patches.append(Rectangle((x, y), w, h, transform=fig.transFigure,
                                     linewidth=0, facecolor=color))

    text(.04, .953, "大盘总览", 17, ink, "bold")
    text(.04, .906, "市场宽度  /  行业热度  /  指数表现", 9.5, muted)
    text(.96, .951, f"交易日  {date}", 10, muted, ha="right")

    # 样本池口径：这里不是全市场个股总数，成交额也仅聚合池内股票。
    cards = [
        ("上涨", f"{up:,}", "只", red, "池内股票"),
        ("下跌", f"{down:,}", "只", green, "池内股票"),
        ("平盘", f"{flat:,}", "只", neutral, "池内股票"),
        ("池内成交额", f"{amount_yi:,.1f}", "亿元", "#315e9e", "非全市场"),
    ]
    card_gap = .014
    card_w = (.92 - card_gap * 3) / 4
    for i, (label, value, unit, accent, note) in enumerate(cards):
        x = .04 + i * (card_w + card_gap)
        box(x, .741, card_w, .126)
        strip(x + .016, .829, .018, .006, accent)
        text(x + .016, .804, label, 9.5, muted)
        text(x + .016, .767, value, 17, accent, "bold")
        text(x + card_w - .015, .772, unit, 9.5, muted, ha="right")
        text(x + card_w - .015, .826, note, 8.5, muted, ha="right")

    # 左上：涨跌比例，不使用重复的三列柱图。
    box(.04, .417, .442, .301)
    text(.063, .669, "市场宽度", 12, ink, "bold")
    text(.063, .623, f"样本池主板股票  ·  {total:,} 只", 9.5, muted)
    if total:
        ratio = up / total * 100
        text(.063, .555, f"{ratio:.1f}%", 20, red, "bold")
        text(.19, .555, "股票上涨", 9.5, muted)
        cursor = .063
        for count, color in ((up, red), (flat, neutral), (down, green)):
            width = .395 * count / total
            if width:
                strip(cursor, .500, width, .020, color)
                cursor += width
        text(.063, .458, f"涨 {up:,}  ({up/total:.1%})", 9.5, red)
        text(.262, .458, f"跌 {down:,}  ({down/total:.1%})", 9.5, green)
        text(.458, .458, f"平 {flat:,}", 8.5, muted, ha="right")
    else:
        text(.063, .538, "暂无样本池行情，请先更新数据", 10, muted)

    # 左下：行业均涨幅排行；保留负值与成员数，不把跌幅误当上涨。
    box(.04, .084, .442, .314)
    text(.063, .358, "行业表现", 12, ink, "bold")
    text(.458, .358, "行业均涨幅 · TOP 5", 8.5, muted, ha="right")
    sectors = (snapshot.get("sectors") or [])[:5]
    if sectors:
        max_abs = max((abs(float(s["avg_pct"])) for s in sectors), default=0) or 1
        for i, sec in enumerate(sectors):
            y = .308 - i * .048
            value = float(sec["avg_pct"])
            color = red if value > 0 else green if value < 0 else neutral
            text(.063, y, f"{i + 1:02d}", 9.5, neutral)
            text(.100, y, str(sec["sector"])[:9], 9.5, ink)
            text(.238, y, f"{sec['n']}只", 8.5, muted, ha="right")
            strip(.255, y - .005, .108, .010, "#e1e7ef")
            if value:
                strip(.255, y - .005, .108 * abs(value) / max_abs, .010, color)
            text(.459, y, f"{value:+.2f}%", 9.5, color, "bold", "right")
    else:
        text(.063, .235, "暂无满足样本量要求的行业数据", 9.5, muted)

    # 右侧：指数用清晰的名称、点位与涨跌幅卡行，免去拥挤的坐标轴。
    box(.502, .084, .458, .634)
    text(.526, .669, "主要指数", 12, ink, "bold")
    text(.934, .669, "点位 / 涨跌幅", 8.5, muted, ha="right")
    indices = list((snapshot.get("indices") or {}).items())[:4]
    if indices:
        for i, (name, info) in enumerate(indices):
            y = .574 - i * .126
            pct = float(info["pct_chg"])
            color = red if pct > 0 else green if pct < 0 else neutral
            text(.526, y + .012, name, 11, ink, "bold")
            idx_date = str(info.get("trade_date", ""))
            if len(idx_date) == 8 and idx_date.isdigit():
                idx_date = f"{idx_date[:4]}-{idx_date[4:6]}-{idx_date[6:]}"
            detail = f"{float(info['close']):,.2f} 点"
            if idx_date:
                detail += f"  ·  {idx_date}"
            text(.526, y - .028, detail, 9.5, muted)
            text(.935, y - .005, f"{pct:+.2f}%", 16, color, "bold", "right")
            if i < len(indices) - 1:
                strip(.526, y - .071, .408, .0015, line)
        text(.526, .123, "各指数交易日见点位下方 · 日期可能不同步", 8.5, muted)
    else:
        text(.526, .408, "暂无指数数据", 11, muted)
        text(.526, .360, "不影响样本池与行业统计", 9.5, muted)

    source = ("演示模式 · 本地合成数据，非真实行情" if demo_mode else
              "股票：本地缓存聚合  ·  指数：TuShare Pro（可用时）")
    text(.04, .044, source + "  ·  仅供研究参考", 8, muted)


def empty_figure(fig, message="暂无数据"):
    """在图布上显示占位提示，避免空白面板看起来像卡死。"""
    fig.clear()
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center",
            fontsize=12, color="#475569")
    fig.tight_layout()


def save_figure_png(fig, default_name: str = "chart.png",
                    parent=None, dpi: int = 130) -> bool:
    """通用 matplotlib Figure 导出 PNG：弹文件对话框，失败给错误框。"""
    try:
        from tkinter import filedialog, messagebox
    except Exception:  # noqa: BLE001  # 离线环境（无 Tk）下走纯路径
        try:
            fig.savefig(default_name, dpi=dpi, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            return True
        except Exception:  # noqa: BLE001
            return False
    path = filedialog.asksaveasfilename(
        parent=parent,
        defaultextension=".png",
        filetypes=[("PNG 图片", "*.png"), ("所有文件", "*.*")],
        initialfile=default_name,
        title="导出图片",
    )
    if not path:
        return False
    try:
        fig.savefig(path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        return True
    except Exception as exc:  # noqa: BLE001
        messagebox.showerror("导出失败", str(exc))
        return False
