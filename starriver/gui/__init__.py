# -*- coding: utf-8 -*-
"""StarRiver 星河 · GUI 包。

对外只暴露 :func:`main` 入口（run.py 由 Agent A 编写，
其内容为 ``from starriver.gui.app import main; main()``）。

注意：此处不做任何重量级 import（tkinter/matplotlib 均在 app.py 内导入），
保证 ``import starriver.gui`` 永远轻量、无副作用。
"""

__all__ = ["main"]


def main():
    """延迟导入真正入口，避免包级 import 触发 tkinter/matplotlib 加载。"""
    from .app import main as _main

    _main()
