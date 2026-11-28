"""每日选股模块（SPEC 3.5）。"""
from .daily import daily_pick, position_advice
from .multi_asset import etf_pick, sector_pick
from .diagnose import diagnose_stock, render_report_text, resolve_target

__all__ = ["daily_pick", "position_advice", "etf_pick", "sector_pick",
           "diagnose_stock", "render_report_text", "resolve_target"]
