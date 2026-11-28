# -*- coding: utf-8 -*-
"""StarRiver token 自检排障脚本（傻瓜式，只依赖标准库 + 可选的 pyyaml/tushare）。

用法：在 StarRiver 项目目录中运行

    python check_token.py

逐项检查：
① pyyaml 是否安装；② tushare 是否安装及版本；③ config.yaml 位置与解析出的
  token（脱敏显示）；④ token 联网验证（调用 tushare trade_cal）；
每项都给出"下一步该怎么做"的中文指引，最后打印总结论。
任何情况下都不会崩溃退出，全程以提示信息为主。
"""
from __future__ import annotations

import datetime
import os
import sys

INVALID_TOKENS = {"", "YOUR_TOKEN", "NONE", "NULL", "TOKEN"}


def mask_token(tok):
    """token 脱敏：前 4 后 4，中间用 * 代替；过短则全部打码。"""
    tok = str(tok or "").strip()
    if not tok:
        return "（空）"
    if len(tok) <= 8:
        return "*" * len(tok)
    return tok[:4] + "*" * (len(tok) - 8) + tok[-4:]


def find_config():
    """依次查找：当前工作目录/config.yaml -> 本脚本所在目录/config.yaml。"""
    seen = []
    for p in (os.path.join(os.getcwd(), "config.yaml"),
              os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")):
        p = os.path.normpath(p)
        if p not in seen:
            seen.append(p)
            if os.path.exists(p):
                return p
    return None


def read_config_text(path):
    """按 utf-8-sig -> gbk 顺序解码；返回 (text, 编码) 或 (None, None)。"""
    for enc in ("utf-8-sig", "gbk"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read(), enc
        except UnicodeDecodeError:
            continue
    return None, None


def main():
    problems = []  # 汇总发现的问题，用于末尾总结论
    line = "=" * 64
    print(line)
    print("StarRiver 星河 · token / 环境自检排障工具")
    print(line)

    # ---- ① pyyaml ----
    yaml = None
    try:
        import yaml as _yaml
        yaml = _yaml
        print("① pyyaml：已安装 ✓")
    except ImportError:
        print("① pyyaml：未安装 ✗")
        print("   下一步：运行  pip install -r requirements.txt  安装全部依赖。")
        problems.append("未安装 pyyaml（config.yaml 无法被程序读取）")

    # ---- ② tushare ----
    ts = None
    try:
        import tushare as _ts
        ts = _ts
        print(f"② tushare：已安装，版本 {getattr(ts, '__version__', '未知')} ✓")
    except ImportError:
        print("② tushare：未安装 ✗")
        print("   下一步：运行  pip install -r requirements.txt（或 pip install tushare）。")
        problems.append("未安装 tushare（无法获取实盘数据，只能 mock 演示）")

    # ---- ③ config.yaml 与 token ----
    token = None
    cfg_path = find_config()
    if cfg_path is None:
        print("③ config.yaml：未找到 ✗（已查找当前目录与本脚本所在目录）")
        print("   下一步：进入 StarRiver 项目目录再运行本脚本；"
              "若文件被误删，从原压缩包/git 仓库恢复 config.yaml。")
        problems.append("未找到 config.yaml")
    elif yaml is None:
        print(f"③ config.yaml：已找到 {cfg_path}，但缺少 pyyaml，无法解析 ✗")
        print("   下一步：先按第①步安装 pyyaml，再重跑本脚本。")
        # 不重复记问题（根因是缺 pyyaml，第①步已记录）
    else:
        text, enc = read_config_text(cfg_path)
        if text is None:
            print(f"③ config.yaml：已找到 {cfg_path}，但既不是 UTF-8 也不是 GBK 编码，无法读取 ✗")
            print("   下一步：用 VS Code 打开 config.yaml，右下角点击编码，"
                  "选择“通过编码重新打开”试 GBK/UTF-8，再“通过编码保存”为 UTF-8。")
            problems.append("config.yaml 编码无法识别")
        else:
            try:
                data = yaml.safe_load(text) or {}
                if isinstance(data, dict):
                    token = str(data.get("tushare_token") or "").strip()
                print(f"③ config.yaml：已读取 {cfg_path}（编码 {enc}）✓")
                if token and token.upper() not in INVALID_TOKENS:
                    print(f"   解析出的 token（脱敏）：{mask_token(token)}")
                else:
                    print(f"   tushare_token 未填写或仍是占位符：{mask_token(token)}")
                    print("   下一步：到 https://tushare.pro 注册，在“个人主页 → 接口TOKEN”"
                          "复制 token，粘贴到 config.yaml 的 tushare_token 一行（保留引号）。")
                    problems.append("config.yaml 中 tushare_token 未填写")
                if enc == "gbk":
                    print("   提示：文件是 GBK 编码（记事本默认保存方式）。程序已兼容，"
                          "但建议改用 VS Code 编辑并保存为 UTF-8，避免其他工具读取出错。")
            except Exception as exc:  # noqa: BLE001  # yaml 报错类型多，统一展示
                print(f"③ config.yaml：已找到 {cfg_path}，但 YAML 语法错误 ✗")
                print(f"   错误详情：{exc}")
                print("   下一步：检查冒号后面有没有空格、引号是否成对；"
                      "最简单是重新复制原始 config.yaml，只改 tushare_token 一行。")
                problems.append("config.yaml 存在 YAML 语法错误")

    # ---- ④ 联网验证 token ----
    if ts is not None and token and token.upper() not in INVALID_TOKENS:
        print("④ 联网验证 token：正在调用 tushare trade_cal（最多等待 15 秒）...")
        try:
            import threading
            result = {"data": None, "error": None}

            def _verify():
                try:
                    pro = ts.pro_api(token)
                    end = datetime.date.today()
                    start = end - datetime.timedelta(days=10)
                    r = pro.trade_cal(exchange="SSE",
                                      start_date=start.strftime("%Y%m%d"),
                                      end_date=end.strftime("%Y%m%d"))
                    result["data"] = r
                except Exception as e:
                    result["error"] = str(e)

            t = threading.Thread(target=_verify, daemon=True)
            t.start()
            t.join(timeout=15)
            if t.is_alive():
                print("   验证超时 ✗（15 秒无响应，网络不通或 tushare 服务端故障）")
                print("   下一步：①检查电脑能否访问 https://tushare.pro；"
                      "②确认防火墙/代理未拦截；③稍后重试。")
                problems.append("token 联网验证超时（15 秒无响应）")
            elif result["error"]:
                print(f"   验证失败 ✗：{result['error']}")
                print("   下一步：①确认 token 复制完整、前后没有多余空格；"
                      "②检查电脑能否上网；③登录 tushare.pro 确认 token 未失效、积分正常。")
                problems.append(f"token 联网验证失败（{result['error']}）")
            else:
                n = 0 if result["data"] is None else len(result["data"])
                print(f"   验证成功 ✓（trade_cal 返回 {n} 行交易日历，token 有效且网络正常）")
        except Exception as exc:  # noqa: BLE001
            print(f"   验证异常 ✗：{exc}")
            problems.append(f"token 联网验证异常（{exc}）")
    else:
        print("④ 联网验证 token：跳过（tushare 未安装或 token 未填写，先解决上面的问题）")

    # ---- 总结论 ----
    print(line)
    if not problems:
        print("【总结论】配置正常 ✓ 直接运行  python run.py  即可使用实盘数据。")
    else:
        print(f"【总结论】发现 {len(problems)} 个问题，启动后会进入演示(mock)模式。"
              "请按上面的“下一步”指引逐项解决，然后重跑本脚本确认：")
        for i, p in enumerate(problems, 1):
            print(f"  {i}. {p}")
    print(line)
    return 0  # 自检工具永远正常退出，结论看打印内容


if __name__ == "__main__":
    sys.exit(main())
