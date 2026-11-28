"""StarRiver（星河）一键启动入口：python run.py"""
import sys, os

# 诊断：确保能找到 yaml
try:
    import yaml
except ImportError:
    # 尝试加系统 site-packages 路径
    for p in sys.path:
        if "site-packages" in p:
            continue
    # 如果当前 Python 不在 venv 中，尝试 .venv
    venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               ".venv", "Scripts", "python.exe")
    if os.path.exists(venv_python):
        print(f"切换到 .venv Python: {venv_python}")
        os.execv(venv_python, [venv_python, __file__] + sys.argv)
        sys.exit(0)
    print(f"Python: {sys.executable}")
    print(f"sys.path: {sys.path[:3]}")
    raise SystemExit("未安装 pyyaml，请运行: pip install pyyaml")

from starriver.gui.app import main

if __name__ == "__main__":
    main()
