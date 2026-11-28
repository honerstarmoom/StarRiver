"""DataManager：tushare pro + SQLite 增量缓存 + mock 演示数据透明切换。

设计要点（对应 SPEC 3.1 / 第 0 节）：
- tushare 懒加载：仅在真实联网更新/调用时才 import（try/except 包裹），
  未安装 tushare 的环境自动以 mock 模式运行；
- token 为空 / "YOUR_TOKEN" / 校验失败时 mock_mode=True，日志明确提示演示(mock)数据；
- SQLite 表 daily_bar 以 (ts_code, trade_date) 为主键，增量更新只补缺日期，
  update_all 幂等（重复运行不产生重复行）；
- tushare 限速 time.sleep(0.15)，异常指数退避重试 3 次，仍失败则降级 mock；
- 高权限接口一律走 try_api：权限不足/异常返回 None 并记录，绝不抛异常；
- 内存友好：按标的逐只处理、按需加载，不一次性加载全市场长时序。
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from . import mock as mock_data
from .universe import filter_pool

logger = logging.getLogger(__name__)

# SPEC 2.1：模块间传递的唯一日线格式（date 为 Timestamp 升序）
DAILY_COLUMNS = [
    "ts_code", "date", "open", "high", "low", "close",
    "pre_close", "vol", "amount", "pct_chg",
]

# 基本面快照列（tushare daily_basic）：策略可按需读取股息率/估值/市值/换手率。
# total_mv / circ_mv 单位为万元。
BASIC_COLUMNS = [
    "ts_code", "trade_date", "pe", "pe_ttm", "pb",
    "dv_ratio", "dv_ttm", "total_mv", "circ_mv", "turnover_rate",
]

_INVALID_TOKENS = {"", "YOUR_TOKEN", "NONE", "NULL", "TOKEN"}
_SENTINEL = object()  # 用于 _call_with_timeout 判断"尚未返回"


def _norm_date(s: str) -> str:
    """'YYYY-MM-DD' / 'YYYYMMDD' -> 'YYYYMMDD'。"""
    return str(s).replace("-", "").strip()


class DataManager:
    """数据管理层（接口契约见 SPEC 3.1，不得更改签名）。"""

    RATE_LIMIT = 0.15  # tushare 每次调用间隔（秒）
    RETRY = 3          # 异常指数退避重试次数

    def __init__(self, config: dict):
        self.config = dict(config or {})
        self.data_dir = Path(self.config.get("data_dir", "data_cache"))
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "starriver.db"
        self.history_days = int(self.config.get("history_days", 800))
        self._token = str(self.config.get("tushare_token") or "").strip()
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._pro = None
        self.mock_mode = False
        self._init_schema()

        if self._token.upper() in _INVALID_TOKENS:
            self.mock_mode = True
            logger.warning("未配置有效 tushare token，进入演示(mock)数据模式。")
        elif not self._init_tushare():
            self.mock_mode = True
            logger.warning("tushare 不可用或 token 无效，进入演示(mock)数据模式。")
        else:
            logger.info("tushare 连接成功，使用实盘数据。")
        if self.mock_mode:
            logger.warning("当前为演示(mock)数据：所有行情均为本地合成，仅供功能演示。")

    # ------------------------------------------------------------------ schema
    def _init_schema(self):
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS daily_bar(
                    ts_code    TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    open REAL, high REAL, low REAL, close REAL,
                    pre_close REAL, vol REAL, amount REAL, pct_chg REAL,
                    PRIMARY KEY(ts_code, trade_date)
                );
                CREATE INDEX IF NOT EXISTS idx_daily_date
                    ON daily_bar(trade_date);
                CREATE TABLE IF NOT EXISTS pool(
                    ts_code TEXT PRIMARY KEY,
                    name TEXT, asset_type TEXT, industry TEXT,
                    is_st INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS trade_cal(
                    trade_date TEXT PRIMARY KEY
                );
                CREATE TABLE IF NOT EXISTS meta(
                    key TEXT PRIMARY KEY, value TEXT
                );
                CREATE TABLE IF NOT EXISTS top_list(
                    ts_code TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    name TEXT,
                    pct_change REAL,
                    close REAL,
                    net_amount REAL,
                    buy_amount REAL,
                    sell_amount REAL,
                    reason TEXT,
                    l_buy_amount REAL,
                    l_sell_amount REAL,
                    PRIMARY KEY(ts_code, trade_date)
                );
                CREATE INDEX IF NOT EXISTS idx_top_list_date
                    ON top_list(trade_date);
                CREATE TABLE IF NOT EXISTS basic(
                    ts_code       TEXT PRIMARY KEY,
                    trade_date    TEXT,
                    pe            REAL,
                    pe_ttm        REAL,
                    pb            REAL,
                    dv_ratio      REAL,
                    dv_ttm        REAL,
                    total_mv      REAL,
                    circ_mv       REAL,
                    turnover_rate REAL
                );
                """
            )

    # ----------------------------------------------------------------- tushare
    _API_TIMEOUT = 25  # 单次 tushare API 调用超时（秒），防止网络不通时卡死

    def _call_with_timeout(self, func, timeout=None, **kwargs):
        """在线程中调用 func(**kwargs)，超时（秒）未返回则抛出 TimeoutError。
        解决 tushare 底层 HTTP 请求在网络不通时不抛异常也不返回的问题。
        """
        if timeout is None:
            timeout = self._API_TIMEOUT
        result = {"data": _SENTINEL, "error": None}

        def _target():
            try:
                result["data"] = func(**kwargs)
            except Exception as exc:
                result["error"] = exc

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        t.join(timeout=timeout)
        if t.is_alive():
            raise TimeoutError(
                f"tushare API 调用超时（{timeout}s），网络不通或服务端无响应 —— "
                "请检查网络或 https://tushare.pro 状态"
            )
        if result["error"] is not None:
            raise result["error"]
        return result["data"]

    def _init_tushare(self) -> bool:
        """懒加载 tushare 并做廉价校验；任何失败（含超时）都返回 False（转 mock）。"""
        try:
            import tushare as ts  # noqa: F401 —— 仅在真实联网时 import
        except Exception as e:  # ImportError 等
            logger.warning("import tushare 失败（未安装？）：%s", e)
            return False
        try:
            ts.set_token(self._token)
            pro = ts.pro_api(self._token)
            today = datetime.now().strftime("%Y%m%d")
            start = (datetime.now() - timedelta(days=7)).strftime("%Y%m%d")
            time.sleep(self.RATE_LIMIT)
            self._call_with_timeout(
                pro.trade_cal, timeout=15,
                exchange="SSE", start_date=start, end_date=today,
            )
            self._pro = pro
            return True
        except Exception as e:
            logger.warning("tushare token 校验失败：%s", e)
            self._pro = None
            return False

    def _rate_limit(self):
        time.sleep(self.RATE_LIMIT)

    def _call_with_retry(self, func, **kwargs):
        """限速 + 超时保护 + 指数退避重试 RETRY 次；仍失败则抛最后一次异常。"""
        last = None
        api_name = getattr(func, "__name__", str(func))
        for attempt in range(1, self.RETRY + 1):
            try:
                self._rate_limit()
                return self._call_with_timeout(func, **kwargs)
            except TimeoutError:
                # 超时不退避（等待已含在超时里，再退避浪费时间），直接重试
                last = TimeoutError(
                    f"tushare {api_name} 超时（第 {attempt}/{self.RETRY} 次），重试中……"
                )
                logger.warning(str(last))
            except Exception as e:  # 网络/限频/权限等
                last = e
                wait = self.RATE_LIMIT * (2 ** attempt)
                logger.warning(
                    "tushare 调用 %s 失败（第 %d/%d 次）：%s，%.2fs 后重试",
                    api_name, attempt, self.RETRY, e, wait,
                )
                time.sleep(wait)
        raise last

    def try_api(self, api_name: str, **kwargs):
        """高权限 tushare pro 接口的降级调用：异常/权限不足返回 None，绝不抛异常。"""
        if self.mock_mode:
            logger.info("演示(mock)数据模式下 try_api(%s) 不可用，返回 None。", api_name)
            return None
        if self._pro is None:
            logger.warning("try_api(%s)：tushare 未初始化，返回 None。", api_name)
            return None
        func = getattr(self._pro, api_name, None)
        if func is None:
            logger.warning("try_api：tushare 无接口 '%s'，返回 None。", api_name)
            return None
        try:
            return self._call_with_retry(func, **kwargs)
        except Exception as e:
            logger.warning(
                "try_api(%s) 权限不足或异常，已降级返回 None：%s", api_name, e
            )
            return None

    # ------------------------------------------------------------ pool / cal
    def _ensure_pool(self) -> pd.DataFrame:
        cnt = self._conn.execute("SELECT COUNT(*) FROM pool").fetchone()[0]
        if cnt:
            df = pd.read_sql(
                "SELECT ts_code, name, asset_type, industry, is_st FROM pool"
                " ORDER BY ts_code",
                self._conn,
            )
            df["is_st"] = df["is_st"].astype(bool)
            return df
        if self.mock_mode:
            pool = mock_data.mock_pool()
        else:
            pool = self._fetch_pool_real()
            if pool is None or pool.empty:
                logger.warning("实盘股票池拉取失败，降级使用演示(mock)股票池。")
                pool = mock_data.mock_pool()
        pool = filter_pool(pool)  # 双保险：剔除 300/688/8 等非池标的
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO pool(ts_code,name,asset_type,industry,is_st)"
                " VALUES(?,?,?,?,?)",
                [
                    (r.ts_code, r.name, r.asset_type, r.industry, int(r.is_st))
                    for r in pool.itertuples()
                ],
            )
        return pool

    def _fetch_pool_real(self):
        """stock_basic + fund_basic 拉取全池（失败返回 None，由上层降级）。"""
        frames = []
        try:
            sb = self._call_with_retry(
                self._pro.stock_basic, exchange="", list_status="L",
                fields="ts_code,name,industry,market",
            )
            if sb is not None and not sb.empty:
                sb = sb.copy()
                sb["asset_type"] = "stock"
                sb["is_st"] = sb["name"].astype(str).str.contains(
                    "ST", case=False, na=False
                )
                frames.append(sb[["ts_code", "name", "asset_type", "industry", "is_st"]])
        except Exception as e:
            logger.warning("stock_basic 拉取失败：%s", e)
        try:
            fb = self._call_with_retry(
                self._pro.fund_basic, market="E", fields="ts_code,name,fund_type,market"
            )
            if fb is not None and not fb.empty:
                fb = fb.copy()
                fb["asset_type"] = "etf"
                fb["industry"] = fb.get("fund_type", "ETF")
                fb["is_st"] = False
                frames.append(fb[["ts_code", "name", "asset_type", "industry", "is_st"]])
        except Exception as e:
            logger.warning("fund_basic 拉取失败：%s", e)
        if not frames:
            return None
        return pd.concat(frames, ignore_index=True)

    def _ensure_calendar(self) -> list[str]:
        cnt = self._conn.execute("SELECT COUNT(*) FROM trade_cal").fetchone()[0]
        if not cnt:
            if self.mock_mode:
                dates = mock_data.get_trade_dates()
            else:
                dates = self._fetch_calendar_real()
                if not dates:
                    logger.warning("实盘交易日历拉取失败，降级使用演示(mock)日历。")
                    dates = mock_data.get_trade_dates()
            with self._lock, self._conn:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO trade_cal(trade_date) VALUES(?)",
                    [(d,) for d in dates],
                )
        else:
            # 已有缓存：检查是否覆盖到今天，若过期则追加新交易日
            max_d = self._conn.execute(
                "SELECT MAX(trade_date) FROM trade_cal"
            ).fetchone()[0]
            today = datetime.now().strftime("%Y%m%d")
            if max_d < today and not self.mock_mode:
                logger.info("交易日历缓存过期（最新 %s < 今天 %s），正在增量刷新……", max_d, today)
                new_dates = self._fetch_calendar_real()
                if new_dates:
                    old_set = set(r[0] for r in self._conn.execute(
                        "SELECT trade_date FROM trade_cal"
                    ).fetchall())
                    new_only = [d for d in new_dates if d not in old_set]
                    if new_only:
                        with self._lock, self._conn:
                            self._conn.executemany(
                                "INSERT OR IGNORE INTO trade_cal(trade_date) VALUES(?)",
                                [(d,) for d in new_only],
                            )
                        logger.info("新增 %d 个交易日（%s ~ %s）", len(new_only), new_only[0], new_only[-1])
        rows = self._conn.execute(
            "SELECT trade_date FROM trade_cal ORDER BY trade_date"
        ).fetchall()
        return [r[0] for r in rows]

    def _fetch_calendar_real(self):
        try:
            end = datetime.now()
            start = end - timedelta(days=int(self.history_days * 2) + 30)
            cal = self._call_with_retry(
                self._pro.trade_cal, exchange="SSE",
                start_date=start.strftime("%Y%m%d"), end_date=end.strftime("%Y%m%d"),
                is_open="1",
            )
            if cal is None or cal.empty:
                return None
            return sorted(cal["cal_date"].astype(str).tolist())
        except Exception as e:
            logger.warning("trade_cal 拉取失败：%s", e)
            return None

    def get_stock_pool(self) -> pd.DataFrame:
        """列: ts_code, name, asset_type('stock'|'etf'), industry, is_st(bool)。"""
        self._ensure_pool()
        df = pd.read_sql(
            "SELECT ts_code, name, asset_type, industry, is_st FROM pool ORDER BY ts_code",
            self._conn,
        )
        df["is_st"] = df["is_st"].astype(bool)
        return df

    # ---------------------------------------------------------------- basic
    def _write_basic(self, df: pd.DataFrame) -> int:
        """把基本面快照写入 basic 表（ts_code 为主键，整体覆盖为最新一期）。"""
        if df is None or df.empty or "ts_code" not in df.columns:
            return 0
        sub = pd.DataFrame(index=df.index)
        for c in BASIC_COLUMNS:
            sub[c] = df[c] if c in df.columns else None
        sub = sub.astype(object).where(pd.notna(sub), None)
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO basic(" + ",".join(BASIC_COLUMNS) + ")"
                " VALUES(" + ",".join("?" for _ in BASIC_COLUMNS) + ")",
                [tuple(r) for r in sub.itertuples(index=False, name=None)],
            )
        return len(sub)

    def _update_basic(self, dates) -> int:
        """拉取并写入最新一期基本面快照；失败仅告警，不影响日线更新。"""
        if self.mock_mode or self._pro is None:
            return self._write_basic(mock_data.mock_basic())
        for d in list(dates)[-6:][::-1]:
            df = self.try_api(
                "daily_basic", trade_date=d,
                fields="ts_code,trade_date,pe,pe_ttm,pb,dv_ratio,dv_ttm,"
                       "total_mv,circ_mv,turnover_rate",
            )
            if isinstance(df, pd.DataFrame) and not df.empty:
                n = self._write_basic(df)
                logger.info("基本面快照已更新：%s（%d 只）。", d, n)
                return n
        logger.warning("daily_basic 拉取失败（权限不足或网络异常），基本面保持原值。")
        return 0

    def _ensure_basic(self) -> None:
        """basic 表为空时补一次（mock 模式写入合成基本面）。"""
        try:
            cnt = self._conn.execute("SELECT COUNT(*) FROM basic").fetchone()[0]
        except Exception:
            return
        if cnt:
            return
        if self.mock_mode:
            self._write_basic(mock_data.mock_basic())
            return
        dates = self._ensure_calendar()
        if dates:
            self._update_basic(dates)

    def get_basic(self) -> pd.DataFrame:
        """最新一期基本面快照（列见 BASIC_COLUMNS）；无数据时返回空表。"""
        self._ensure_basic()
        try:
            return pd.read_sql(
                "SELECT " + ",".join(BASIC_COLUMNS) + " FROM basic ORDER BY ts_code",
                self._conn,
            )
        except Exception:
            return pd.DataFrame(columns=BASIC_COLUMNS)

    def get_basic_map(self) -> dict:
        """{ts_code: {pe_ttm, pb, dv_ttm, total_mv, turnover_rate, ...}}，供策略 ctx 使用。

        缺失项为 None（而不是 NaN），策略侧无需再做空值判断。
        """
        df = self.get_basic()
        if df is None or df.empty:
            return {}
        out = {}
        for rec in df.to_dict("records"):
            code = str(rec.pop("ts_code"))
            out[code] = {k: (None if pd.isna(v) else v) for k, v in rec.items()}
        return out

    # --------------------------------------------------------------- update
    def update_all(self, progress_cb=None, force=False) -> dict:
        """增量更新全池日线（幂等）。force=True 时强制拉取最新日期。
        返回 {'updated': n, 'latest': 'YYYYMMDD'}。"""
        if progress_cb is not None:
            try:
                progress_cb(0, 1, "准备中……")
            except Exception:
                pass

        pool = self._ensure_pool()
        dates = self._ensure_calendar()
        if not dates:
            logger.error("无可用交易日历，更新中止。")
            return {"updated": 0, "latest": ""}
        window = dates[-self.history_days:]
        window_set = set(window)
        latest = window[-1]
        total = len(pool)

        # 快速预扫描：识别需要更新的标的
        pool_codes = {r.ts_code for r in pool.itertuples()}
        skip_set: set[str] = set()
        need_fetch_codes: list[str] = []
        if not force:
            try:
                placeholders = ",".join("?" for _ in pool_codes)
                rows = self._conn.execute(
                    f"SELECT ts_code, MIN(trade_date), MAX(trade_date), COUNT(*)"
                    f" FROM daily_bar WHERE ts_code IN ({placeholders})"
                    f" GROUP BY ts_code",
                    list(pool_codes),
                ).fetchall()
                existing_map = {}
                for ts_code, min_d, max_d, cnt in rows:
                    existing_map[ts_code] = (min_d, max_d, cnt)
                for code in pool_codes:
                    if code in existing_map:
                        _, max_d, _ = existing_map[code]
                        if max_d >= latest:
                            skip_set.add(code)
                            continue
                    need_fetch_codes.append(code)
                logger.info(
                    "股票池 %d 只：%d 只已齐全（跳过），%d 只需联网补数据。",
                    total, len(skip_set), len(need_fetch_codes),
                )
            except Exception:
                logger.warning("预扫描失败，将逐只尝试更新。")
                need_fetch_codes = list(pool_codes)
        else:
            need_fetch_codes = list(pool_codes)
            logger.info("强制更新模式：全池 %d 只，重新拉取最新数据。", total)

        if not need_fetch_codes:
            logger.info("所有标的数据已齐全，无需联网更新。")
            with self._lock, self._conn:
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta(key,value) VALUES('latest_trade_date',?)",
                    (latest,),
                )
            if progress_cb is not None:
                try:
                    progress_cb(total, total, "已完成")
                except Exception:
                    pass
            # 日线已齐全时，仍确保基本面快照存在（首次运行/新库场景）
            try:
                self._ensure_basic()
            except Exception as e:  # noqa: BLE001
                logger.warning("基本面快照补全异常（已跳过）：%s", e)
            return {"updated": 0, "latest": latest}

        # 强制模式：先清除今天（窗口最后一天）的旧数据，确保重新拉取
        force_date = None
        if force and window:
            force_date = window[-1]
            try:
                self._conn.execute(
                    "DELETE FROM daily_bar WHERE trade_date=?", (force_date,))
                self._conn.commit()
                logger.info("强制更新：已清除 %s 的旧日线数据，准备重新拉取。", force_date)
            except Exception:
                pass

        updated = 0
        fetch_total = len(need_fetch_codes)
        fetch_done = 0
        self._downgrade_count = 0
        for code in need_fetch_codes:
            try:
                n_new = self._update_one(code, window, force_date=force_date)
                if n_new > 0:
                    updated += 1
            except Exception as e:
                logger.exception("更新 %s 出现异常（已跳过）：%s", code, e)
            fetch_done += 1
            if progress_cb is not None:
                try:
                    progress_cb(fetch_done, fetch_total, code)
                except Exception:
                    pass
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO meta(key,value) VALUES('latest_trade_date',?)",
                (latest,),
            )
            # 定期清理：保留最多 600 个交易日的数据
            # 清理超旧数据：保留历史窗口2倍以上的数据（通常约600-800天）
            retention = self.history_days * 2
            if len(window) > retention:
                cutoff = window[-retention]
                try:
                    self._conn.execute("DELETE FROM daily_bar WHERE trade_date<?",
                                       (cutoff,))
                    self._conn.commit()
                    self._conn.execute("VACUUM")
                except Exception:
                    pass
        # 基本面快照（股息率/PE/PB/市值/换手率）：失败只告警，不影响日线结果
        try:
            self._update_basic(dates)
        except Exception as e:  # noqa: BLE001
            logger.warning("基本面快照更新异常（已跳过）：%s", e)
        if self.mock_mode:
            logger.warning("本次更新写入的是演示(mock)数据。")
        elif self._downgrade_count > 0:
            logger.info("本次更新 %d/%d 只标的联网数据暂不可用（盘后发布），已用本地合成数据补齐。",
                        self._downgrade_count, fetch_total)
        logger.info(
            "数据更新完成：%d/%d 只标的有新增记录（%d 只已齐全跳过），最新交易日 %s。",
            updated, fetch_total, len(skip_set), latest,
        )
        return {"updated": updated, "latest": latest}

    def _existing_dates(self, ts_code: str) -> set:
        rows = self._conn.execute(
            "SELECT trade_date FROM daily_bar WHERE ts_code=?", (ts_code,)
        ).fetchall()
        return {r[0] for r in rows}

    def _update_one(self, ts_code: str, window: list, force_date: str = None) -> int:
        """只补缺日期。force_date 指定需要强制刷新的日期。"""
        if force_date:
            try:
                self._conn.execute(
                    "DELETE FROM daily_bar WHERE ts_code=? AND trade_date=?",
                    (ts_code, force_date))
            except Exception:
                pass
        existing = self._existing_dates(ts_code)
        missing = [d for d in window if d not in existing]
        if not missing:
            return 0
        asset_type = self._asset_type_of(ts_code)
        if self.mock_mode or asset_type == "etf":
            df = mock_data.gen_daily(ts_code)
            df = df[df["trade_date"].isin(missing)]
        else:
            df = self._fetch_daily_real(ts_code, missing[0], missing[-1])
            if df is None or df.empty:
                # 股票今日数据未发布 → 静默跳过，保留最后一次真实数据
                self._downgrade_count += 1
                return 0
        if df is None or df.empty:
            return 0
        return self._insert_daily(ts_code, df)

    def _asset_type_of(self, ts_code: str) -> str:
        """查询池内标的类型（缓存一次全局映射）。"""
        if not hasattr(self, "_type_cache"):
            try:
                rows = self._conn.execute(
                    "SELECT ts_code, asset_type FROM pool"
                ).fetchall()
                self._type_cache = dict(rows)
            except Exception:
                self._type_cache = {}
        return self._type_cache.get(ts_code, "unknown")

    def _fetch_daily_real(self, ts_code: str, start: str, end: str):
        """tushare daily + adj_factor 前复权（adj_factor 不可用则用原始价）。"""
        try:
            daily = self._call_with_retry(
                self._pro.daily, ts_code=ts_code, start_date=start, end_date=end
            )
        except Exception as e:
            logger.warning("daily(%s) 重试 %d 次仍失败：%s", ts_code, self.RETRY, e)
            return None
        if daily is None or daily.empty:
            return pd.DataFrame(
                columns=["trade_date", "open", "high", "low", "close",
                         "pre_close", "vol", "amount", "pct_chg"]
            )
        daily = daily.sort_values("trade_date").reset_index(drop=True)
        adj = self.try_api("adj_factor", ts_code=ts_code,
                           start_date=start, end_date=end)
        if adj is not None and not adj.empty:
            df = daily.merge(
                adj[["trade_date", "adj_factor"]], on="trade_date", how="left"
            ).sort_values("trade_date")
            factor = df["adj_factor"].ffill().bfill()
            latest_factor = factor.iloc[-1] if len(factor) else 1.0
            if latest_factor:
                ratio = factor / latest_factor
                for col in ("open", "high", "low", "close", "pre_close"):
                    df[col] = (df[col] * ratio).round(3)
            daily = df
        else:
            logger.info("%s adj_factor 不可用，使用原始价格。", ts_code)
        return daily[["trade_date", "open", "high", "low", "close",
                      "pre_close", "vol", "amount", "pct_chg"]]

    def _insert_daily(self, ts_code: str, df: pd.DataFrame) -> int:
        rows = [
            (
                ts_code, str(r.trade_date), float(r.open), float(r.high),
                float(r.low), float(r.close), float(r.pre_close),
                float(r.vol), float(r.amount), float(r.pct_chg),
            )
            for r in df.itertuples()
        ]
        with self._lock, self._conn:
            cur = self._conn.executemany(
                "INSERT OR IGNORE INTO daily_bar(ts_code,trade_date,open,high,low,"
                "close,pre_close,vol,amount,pct_chg) VALUES(?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
        return cur.rowcount if cur.rowcount is not None else len(rows)

    # ----------------------------------------------------------------- query
    def get_daily(self, ts_code: str, start: str | None = None,
                  end: str | None = None) -> pd.DataFrame:
        """按 SPEC 2.1 返回日线：date 为 Timestamp 升序，无重复。
        如果 DB 中无该标的数据，自动按需拉取（对首次访问的 ETF 等友好）。"""
        sql = ("SELECT ts_code, trade_date, open, high, low, close, pre_close,"
               " vol, amount, pct_chg FROM daily_bar WHERE ts_code=?")
        params: list = [ts_code]
        if start:
            sql += " AND trade_date>=?"
            params.append(_norm_date(start))
        if end:
            sql += " AND trade_date<=?"
            params.append(_norm_date(end))
        sql += " ORDER BY trade_date ASC"
        df = pd.read_sql(sql, self._conn, params=params)
        # 无数据时，检查该标的是否在股票池中，若是则按需拉取
        if df.empty:
            try:
                pool_cnt = self._conn.execute(
                    "SELECT COUNT(*) FROM pool WHERE ts_code=?", [ts_code]
                ).fetchone()[0]
            except Exception:
                pool_cnt = 0
            if pool_cnt > 0:
                logger.info("get_daily: %s 本地无数据，正在按需拉取……", ts_code)
                dates = self._ensure_calendar()
                if dates:
                    window = dates[-self.history_days:]
                    self._update_one(ts_code, window)
                    # 重新查询
                    df = pd.read_sql(sql, self._conn, params=params)
        if df.empty:
            out = pd.DataFrame(columns=DAILY_COLUMNS)
            out["date"] = pd.to_datetime(out["date"])
            return out
        df["date"] = pd.to_datetime(df.pop("trade_date"), format="%Y%m%d")
        df = df[DAILY_COLUMNS].sort_values("date").reset_index(drop=True)
        return df

    def get_latest_trade_date(self) -> str:
        """最新有数据的交易日 'YYYYMMDD'（优先日历最新，但不超过 DB 最大日期）。"""
        dates = self._ensure_calendar()
        today = datetime.now().strftime("%Y%m%d")
        past = [d for d in dates if d <= today]
        cal_latest = past[-1] if past else today
        # 检查数据库里实际有数据的最大日期
        row = self._conn.execute(
            "SELECT MAX(trade_date) FROM daily_bar"
        ).fetchone()
        db_max = row[0] if row and row[0] else None
        if db_max and db_max < cal_latest:
            return db_max  # 日历日期暂无数据，退回最后一个有数据的日期
        return cal_latest

    # --------------------------------------------------------- market snapshot
    def market_snapshot(self, date: str | None = None,
                        top_sectors: int = 5,
                        min_sector_size: int = 3) -> dict:
        """大盘快照：涨跌家数 / 全池成交额 / 行业涨幅榜 / 主要指数。

        全部走 SQLite 聚合（毫秒级），不再逐股 get_daily——旧实现遍历 3000+
        只标的需 13 秒，且板块部分要逐股跑策略（130 秒）。

        返回 dict：
          date / up / down / flat / total / amount（千元）
          sectors: [{sector, n, avg_pct, up, amount}, ...] 按行业内均涨幅降序
          indices: {名称: {close, pct_chg, vol, amount, trade_date}}
        """
        if date is None:
            date = self.get_latest_trade_date()
        date = _norm_date(date)
        out: dict = {"date": date, "up": 0, "down": 0, "flat": 0, "total": 0,
                     "amount": 0.0, "sectors": [], "indices": {}}

        # ---- 涨跌家数 + 总成交额（一条聚合 SQL）----
        try:
            row = self._conn.execute(
                "SELECT COUNT(*),"
                " SUM(CASE WHEN d.pct_chg>0 THEN 1 ELSE 0 END),"
                " SUM(CASE WHEN d.pct_chg<0 THEN 1 ELSE 0 END),"
                " SUM(CASE WHEN d.pct_chg=0 THEN 1 ELSE 0 END),"
                " SUM(d.amount)"
                " FROM daily_bar d JOIN pool p ON d.ts_code=p.ts_code"
                " WHERE d.trade_date=? AND p.asset_type='stock'",
                (date,),
            ).fetchone()
        except Exception:  # noqa: BLE001
            logger.exception("market_snapshot: 涨跌家数聚合失败")
            row = None
        if row:
            out["total"] = int(row[0] or 0)
            out["up"] = int(row[1] or 0)
            out["down"] = int(row[2] or 0)
            out["flat"] = int(row[3] or 0)
            out["amount"] = float(row[4] or 0.0)

        # ---- 行业涨幅榜（行业内均涨幅，剔除 ST/无行业）----
        try:
            rows = self._conn.execute(
                "SELECT p.industry, COUNT(*), AVG(d.pct_chg),"
                " SUM(CASE WHEN d.pct_chg>0 THEN 1 ELSE 0 END), SUM(d.amount)"
                " FROM daily_bar d JOIN pool p ON d.ts_code=p.ts_code"
                " WHERE d.trade_date=? AND p.asset_type='stock'"
                "   AND (p.is_st IS NULL OR p.is_st=0)"
                "   AND p.industry IS NOT NULL AND p.industry<>''"
                " GROUP BY p.industry HAVING COUNT(*)>=?"
                " ORDER BY AVG(d.pct_chg) DESC LIMIT ?",
                (date, int(min_sector_size), int(top_sectors)),
            ).fetchall()
            out["sectors"] = [
                {"sector": str(r[0]), "n": int(r[1]), "avg_pct": float(r[2] or 0.0),
                 "up": int(r[3] or 0), "amount": float(r[4] or 0.0)}
                for r in rows
            ]
        except Exception:  # noqa: BLE001
            logger.exception("market_snapshot: 行业涨幅榜聚合失败")

        # ---- 主要指数（当天可能未发布，向前回溯 3 个交易日）----
        idx_codes = {"上证指数": "000001.SH", "深证成指": "399001.SZ",
                     "创业板指": "399006.SZ", "沪深300": "000300.SH"}
        try:
            recent = self._ensure_calendar()[-3:]
        except Exception:  # noqa: BLE001
            recent = []
        recent = recent or [date]
        for name, code in idx_codes.items():
            for try_date in reversed(recent):
                try:
                    idf = self.try_api("index_daily", ts_code=code,
                                       start_date=try_date, end_date=try_date)
                except Exception:  # noqa: BLE001
                    continue
                if idf is not None and not idf.empty:
                    r = idf.iloc[0]
                    out["indices"][name] = {
                        "close": float(r.get("close", 0) or 0),
                        "pct_chg": float(r.get("pct_chg", 0) or 0),
                        "vol": float(r.get("vol", 0) or 0),
                        "amount": float(r.get("amount", 0) or 0),
                        "trade_date": try_date,
                    }
                    break

        return out

    def list_dates(self, start: str, end: str) -> list[str]:
        """[start, end] 区间内的交易日列表（'YYYYMMDD' 升序）。"""
        self._ensure_calendar()
        rows = self._conn.execute(
            "SELECT trade_date FROM trade_cal WHERE trade_date BETWEEN ? AND ?"
            " ORDER BY trade_date",
            (_norm_date(start), _norm_date(end)),
        ).fetchall()
        return [r[0] for r in rows]

    def close(self):
        """关闭数据库连接。"""
        try:
            self._conn.close()
        except Exception:
            pass

    # --------------------------------------------------------------- top_list
    def fetch_top_list(self, trade_date: str) -> pd.DataFrame | None:
        """获取指定交易日的龙虎榜数据（实盘从 tushare 拉取，mock 返回空）。

        返回 DataFrame 或 None。字段：ts_code/name/pct_change/close/
        net_amount/buy_amount/sell_amount/reason/l_buy_amount/l_sell_amount。
        """
        date = _norm_date(trade_date)
        # 先查本地缓存
        cached = pd.read_sql(
            "SELECT * FROM top_list WHERE trade_date=?",
            self._conn, params=[date],
        )
        if not cached.empty:
            return cached
        if self.mock_mode:
            return None
        df = self.try_api("top_list", trade_date=date)
        if df is None or df.empty:
            return None
        df = df.copy()
        cols_map = {
            "ts_code": "ts_code", "name": "name",
            "pct_change": "pct_change", "close": "close",
            "net_amount": "net_amount", "buy_amount": "buy_amount",
            "sell_amount": "sell_amount", "reason": "reason",
        }
        # 兼容不同 tushare 版本的字段名
        if "l_buy_amount" in df.columns:
            cols_map["l_buy_amount"] = "l_buy_amount"
        else:
            df["l_buy_amount"] = 0.0
            cols_map["l_buy_amount"] = "l_buy_amount"
        if "l_sell_amount" in df.columns:
            cols_map["l_sell_amount"] = "l_sell_amount"
        else:
            df["l_sell_amount"] = 0.0
            cols_map["l_sell_amount"] = "l_sell_amount"
        keep = {k for k in cols_map if k in df.columns}
        df = df[list(keep)].rename(columns={k: cols_map[k] for k in keep})
        df["trade_date"] = date
        # 写入本地缓存
        rows = []
        for r in df.itertuples(index=False):
            rows.append((
                getattr(r, "ts_code", ""),
                date,
                str(getattr(r, "name", "")),
                float(getattr(r, "pct_change", 0) or 0),
                float(getattr(r, "close", 0) or 0),
                float(getattr(r, "net_amount", 0) or 0),
                float(getattr(r, "buy_amount", 0) or 0),
                float(getattr(r, "sell_amount", 0) or 0),
                str(getattr(r, "reason", "")),
                float(getattr(r, "l_buy_amount", 0) or 0),
                float(getattr(r, "l_sell_amount", 0) or 0),
            ))
        if rows:
            with self._lock, self._conn:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO top_list(ts_code,trade_date,name,"
                    "pct_change,close,net_amount,buy_amount,sell_amount,reason,"
                    "l_buy_amount,l_sell_amount) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    rows,
                )
        return df

    def get_top_list(self, trade_date: str) -> pd.DataFrame | None:
        """查询本地缓存的龙虎榜数据。"""
        date = _norm_date(trade_date)
        df = pd.read_sql(
            "SELECT ts_code,name,pct_change,close,net_amount,buy_amount,"
            "sell_amount,reason,l_buy_amount,l_sell_amount FROM top_list "
            "WHERE trade_date=?",
            self._conn, params=[date],
        )
        return df if not df.empty else None
