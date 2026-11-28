# -*- coding: utf-8 -*-
"""配置读取与保存（从 app.py 拆出）。

load_config 失败时回退内置默认值，并在返回值里用 "_config_status" 说明原因，
方便 GUI 在日志区一眼定位 token / 编码 / 解析问题。
"""
from __future__ import annotations

import copy
import logging
import os

# logger 名沿用 "starriver.gui.app"：配置加载是 GUI 启动的第一步，
# 历史测试与用户排查习惯都按这个名字检索日志，改名会破坏可观测性。
logger = logging.getLogger("starriver.gui.app")

DEFAULT_CONFIG = {
    "tushare_token": "YOUR_TOKEN",
    "capital": 200000,
    "data_dir": "data_cache",
    "history_days": 800,
    "top_n": 5,
    "min_amount_yi": 1.0,
    "chart_theme": "经典红涨绿跌",
    "chart_font": "微软雅黑",
    "font_size": "标准",
    "log_font": "微软雅黑",
    "ui_theme": "浅色默认",
    "fees": {"commission": 0.00025, "min_commission": 5.0,
             "stamp_tax": 0.0005, "slippage": 0.001},
    "strategies_enabled": ["all"],
    "weights": {},
}


def _warn(msg):
    """配置问题双通道提示：logging + print，绝不静默吞掉。"""
    logger.warning(msg)
    print(f"[StarRiver 配置提示] {msg}")


def parse_simple_yaml(content: str) -> dict:
    """手工解析简单 YAML 键值对（pyyaml 不可用时的降级方案）。"""
    result: dict = {}
    for line in content.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" in stripped and not stripped.startswith("- "):
            key, _, val = stripped.partition(":")
            key, val = key.strip(), val.strip()
            low = val.lower()
            if low in ("true", "yes"):
                result[key] = True
            elif low in ("false", "no", "none", "null", "~"):
                result[key] = False
            elif val in ("", "[]", "{}"):
                result[key] = [] if val == "[]" else {}
            elif val[:1] in ('"', "'"):
                result[key] = val[1:-1]
            else:
                try:
                    result[key] = int(val)
                except ValueError:
                    try:
                        result[key] = float(val)
                    except ValueError:
                        result[key] = val
        elif stripped.startswith("- "):
            item = stripped[2:].strip().strip('"').strip("'")
            keys = list(result.keys())
            if keys and isinstance(result[keys[-1]], list):
                result[keys[-1]].append(item)
    return result


def find_config_path() -> str:
    """优先当前工作目录，其次项目根目录（本文件上两级）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", "..", "config.yaml"))
    for p in ("config.yaml", root):
        try:
            if os.path.isfile(p):
                return os.path.normpath(p)
        except Exception:
            pass
    return root


def load_config(path: str | None = None) -> dict:
    """读取 config.yaml；任何失败都回退默认并通过 logging 明确报告原因。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is None:
        path = find_config_path()
    abs_path = os.path.abspath(path)

    if not os.path.exists(path):
        _warn(f"未找到配置文件 {abs_path}；使用内置默认配置。")
        cfg["_config_status"] = f"回退默认: 配置文件不存在（{abs_path}）"
        return cfg

    text, used_enc, last_err = None, None, None
    for enc in ("utf-8-sig", "gbk"):
        try:
            with open(path, "r", encoding=enc) as f:
                text = f.read()
            used_enc = enc
            break
        except UnicodeDecodeError as exc:
            last_err = exc
    if text is None:
        _warn(f"配置文件 {abs_path} 解码失败（{last_err}）；使用内置默认配置。")
        cfg["_config_status"] = f"回退默认: 编码错误（{abs_path}）"
        return cfg

    try:
        import yaml
        user_cfg = yaml.safe_load(text) or {}
    except ImportError:
        user_cfg = parse_simple_yaml(text)
    except Exception as exc:
        _warn(f"配置文件 {abs_path} 解析错误：{exc}；使用内置默认配置。")
        cfg["_config_status"] = f"回退默认: 解析失败（{abs_path}）"
        return cfg

    if not isinstance(user_cfg, dict):
        _warn(f"配置文件 {abs_path} 内容不是键值对格式（解析结果为 "
              f"{type(user_cfg).__name__}）；本次使用内置默认配置。")
        cfg["_config_status"] = f"回退默认: 配置文件格式错误（{abs_path}）"
        return cfg

    for key, val in user_cfg.items():
        if key == "fees" and isinstance(val, dict):
            cfg["fees"].update(val)          # 费率二级合并，避免丢键
        else:
            cfg[key] = val

    status = f"已加载: {abs_path}"
    if used_enc == "gbk":
        _warn(f"配置文件 {abs_path} 是 GBK 编码，已自动兼容读取；"
              "建议改用 VS Code 另存为 UTF-8。")
        status += "（GBK 编码，建议另存为 UTF-8）"
    token = str(cfg.get("tushare_token") or "").strip()
    if token.upper() in ("", "YOUR_TOKEN"):
        _warn(f"config.yaml 中 tushare_token 未填写，启动后进入演示(mock)数据模式；"
              f"请注册 https://tushare.pro 获取 token 填入 {abs_path}。")
        status += "；tushare_token 未填写，将进入演示(mock)模式"
    cfg["_config_status"] = status
    return cfg


def save_pref(key: str, value) -> bool:
    """把单个键值偏好写回 config.yaml（保留其它键）。失败静默返回 False。"""
    try:
        import yaml
        path = find_config_path()
        data = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8-sig") as f:
                data = yaml.safe_load(f) or {}
        data[key] = value
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, default_flow_style=False)
        return True
    except Exception:
        return False


def fmt_float(text, default):
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return default


def fmt_int(text, default):
    try:
        return int(float(str(text).strip()))
    except (TypeError, ValueError):
        return default
