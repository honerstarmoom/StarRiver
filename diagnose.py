# -*- coding: utf-8 -*-
"""StarRiver 一键诊断脚本。运行：python diagnose.py"""
import sys, os

print("=" * 60)
print("StarRiver 环境诊断")
print("=" * 60)

# 1. Python
print(f"\n1. Python: {sys.version}")
print(f"   路径: {sys.executable}")
print(f"   工作目录: {os.getcwd()}")

# 2. 依赖
print("\n2. 依赖检查:")
for pkg in ["pandas", "numpy", "pyyaml", "matplotlib", "tushare"]:
    try:
        __import__(pkg)
        print(f"   {pkg}: OK")
    except ImportError:
        print(f"   {pkg}: 未安装！")

# 3. config.yaml
print("\n3. 配置文件:")
cfg_path = "config.yaml"
if os.path.exists(cfg_path):
    print(f"   config.yaml 存在: {os.path.abspath(cfg_path)}")
    with open(cfg_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            if "tushare_token" in line and ":" in line:
                tok = line.split(":", 1)[1].strip().strip('"').strip("'")
                if len(tok) > 8:
                    print(f"   token: {tok[:4]}****{tok[-4:]}")
                else:
                    print(f"   token: (未填写或无效)")
                break
else:
    print(f"   config.yaml 不存在！")
    print(f"   当前目录: {os.getcwd()}")

# 4. 数据库
print("\n4. 数据库状态:")
db_path = os.path.join("data_cache", "starriver.db")
if os.path.exists(db_path):
    import sqlite3
    conn = sqlite3.connect(db_path)
    for t, label in [("daily_bar", "日线记录"), ("pool", "股票池"), ("trade_cal", "交易日历")]:
        cnt = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"   {label}({t}): {cnt} 行")
    conn.close()
else:
    print("   数据库文件不存在")

# 5. tushare 连接测试
print("\n5. tushare 连接测试（15秒超时）:")
import threading, time
holder = {"status": "等待中..."}

def test():
    try:
        import tushare as ts
        import yaml
        with open("config.yaml", "r", encoding="utf-8-sig") as f:
            cfg = yaml.safe_load(f)
        token = str(cfg.get("tushare_token", "")).strip()
        ts.set_token(token)
        pro = ts.pro_api(token)
        time.sleep(0.2)
        r = pro.trade_cal(exchange="SSE", start_date="20260720", end_date="20260727")
        n = len(r) if r is not None else 0
        holder["status"] = f"连接成功！返回 {n} 行"
    except Exception as e:
        holder["status"] = f"失败: {e}"

t = threading.Thread(target=test, daemon=True)
t.start()
t.join(timeout=15)
print(f"   {holder['status']}")

# 6. 代码加载测试
print("\n6. 代码加载测试:")
sys.path.insert(0, ".")
try:
    from starriver.data import DataManager
    dm = DataManager({
        "tushare_token": "test",
        "data_dir": "data_cache",
        "history_days": 800,
    })
    has_timeout = hasattr(dm, "_call_with_timeout")
    print(f"   DataManager 加载成功")
    print(f"   超时保护: {'已生效' if has_timeout else '未生效！.pyc 缓存未更新！'}")
except Exception as e:
    print(f"   加载失败: {e}")

print("\n" + "=" * 60)
print("诊断完成。如果以上全部 OK，执行以下命令启动：")
print(f"   {sys.executable} run.py")
print("=" * 60)
