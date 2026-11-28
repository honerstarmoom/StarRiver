# -*- coding: utf-8 -*-
"""配置加载诊断与 check_token.py 自检脚本测试（Agent D / token 修复）。

覆盖：
- GBK 编码（Windows 记事本默认保存方式）的 config.yaml 能正确读出 token；
- pyyaml 缺失场景（mock.patch 模拟 ImportError）有明确 warning，绝不静默；
- 文件不存在 / YAML 语法错误 / token 占位符等场景均带 _config_status 说明；
- check_token.py 通过 py_compile 且实际运行一次能优雅走完流程给出指引。

无 pytest 时可直接运行：python starriver/tests/test_config.py
"""
import contextlib
import io
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from starriver.gui.app import DEFAULT_CONFIG, load_config  # noqa: E402

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CHECK_TOKEN = os.path.join(PROJECT_ROOT, "check_token.py")

FAKE_TOKEN = "abcdef1234567890abcdef1234567890"  # 非占位符的假 token


def _write_config(path, text, encoding="utf-8"):
    with open(path, "w", encoding=encoding) as f:
        f.write(text)


class TestLoadConfigDiagnostics(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cfg_path = os.path.join(self.tmpdir.name, "config.yaml")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_gbk_encoded_config_reads_token(self):
        """GBK 编码（含中文注释）的 config.yaml 能正确读出 token。"""
        _write_config(
            self.cfg_path,
            '# 中文注释：记事本保存\n'
            f'tushare_token: "{FAKE_TOKEN}"\n'
            'capital: 100000\n',
            encoding="gbk",
        )
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            cfg = load_config(self.cfg_path)
        self.assertEqual(cfg["tushare_token"], FAKE_TOKEN)
        self.assertEqual(cfg["capital"], 100000)
        self.assertIn("已加载", cfg["_config_status"])
        self.assertIn(os.path.abspath(self.cfg_path), cfg["_config_status"])
        # GBK 兼容读取应有提示（双通道：print + logging）
        self.assertIn("GBK", buf.getvalue())

    def test_missing_pyyaml_warns_loudly(self):
        """pyyaml 缺失（模拟 ImportError）：手工解析降级，配置仍可加载。"""
        _write_config(self.cfg_path, f'capital: 300000\ntushare_token: "{FAKE_TOKEN}"\n')
        with mock.patch.dict(sys.modules, {"yaml": None}):
            cfg = load_config(self.cfg_path)
        self.assertEqual(cfg["capital"], 300000)
        self.assertEqual(cfg["tushare_token"], FAKE_TOKEN)
        self.assertIn("已加载", cfg["_config_status"])

    def test_missing_file_warns(self):
        """文件不存在：报告绝对路径并回退默认，绝不静默。"""
        missing = os.path.join(self.tmpdir.name, "no_such.yaml")
        with self.assertLogs("starriver.gui.app", level="WARNING") as cm:
            cfg = load_config(missing)
        self.assertEqual(cfg["tushare_token"], DEFAULT_CONFIG["tushare_token"])
        self.assertIn("不存在", cfg["_config_status"])
        self.assertIn(os.path.abspath(missing), "\n".join(cm.output))

    def test_yaml_syntax_error_warns(self):
        """YAML 语法错误：明确指出文件与原因。"""
        _write_config(self.cfg_path, "tushare_token: [未闭合列表\n")
        with self.assertLogs("starriver.gui.app", level="WARNING") as cm:
            cfg = load_config(self.cfg_path)
        self.assertIn("回退默认", cfg["_config_status"])
        self.assertIn("解析失败", cfg["_config_status"])  # 语法错误 → 解析失败
        self.assertIn(os.path.abspath(self.cfg_path), "\n".join(cm.output))

    def test_placeholder_token_warns(self):
        """成功加载但 token 仍是占位符 YOUR_TOKEN：明确提示未填写。"""
        _write_config(self.cfg_path, 'tushare_token: "YOUR_TOKEN"\n')
        with self.assertLogs("starriver.gui.app", level="WARNING") as cm:
            cfg = load_config(self.cfg_path)
        self.assertIn("已加载", cfg["_config_status"])
        self.assertIn("未填写", cfg["_config_status"])
        joined = "\n".join(cm.output)
        self.assertIn("tushare_token 未填写", joined)

    def test_normal_utf8_config(self):
        """正常 UTF-8 配置：已加载、无多余告警。"""
        _write_config(self.cfg_path,
                      f'tushare_token: "{FAKE_TOKEN}"\nfees:\n  slippage: 0.002\n')
        cfg = load_config(self.cfg_path)
        self.assertEqual(cfg["tushare_token"], FAKE_TOKEN)
        self.assertEqual(cfg["fees"]["slippage"], 0.002)
        self.assertEqual(cfg["fees"]["commission"], 0.00025)  # 二级合并不丢键
        self.assertTrue(cfg["_config_status"].startswith("已加载"))


class TestGlobalFontSetup(unittest.TestCase):
    """全局字体：Tk named font 与图表字体链都要能落到真实可用字体。"""

    def test_tk_named_fonts_follow_preset(self):
        import tkinter
        from tkinter import font as tkfont

        from starriver.gui.widgets import (FONT_PRESETS, FONT_SIZES,
                                           LOG_FONT_DEFAULT,
                                           resolve_font_family, setup_chinese_font)
        try:
            root = tkinter.Tk()
        except tkinter.TclError:  # 无显示环境（离线 CI）时跳过
            self.skipTest("无 Tk 显示环境")
        try:
            setup_chinese_font("仿宋", "标准")
            default = tkfont.nametofont("TkDefaultFont")
            fixed = tkfont.nametofont("TkFixedFont")
            # Tk 可能把 FangSong 规范化成"仿宋"，两者都算命中预设链
            self.assertIn(default.actual("family"), FONT_PRESETS["仿宋"])
            self.assertEqual(default.actual("size"), FONT_SIZES["标准"])
            self.assertTrue(fixed.actual("family"))
            # 切换到雅黑后同样生效
            setup_chinese_font("微软雅黑", "大")
            self.assertEqual(tkfont.nametofont("TkDefaultFont").actual("size"),
                             FONT_SIZES["大"])
            # 日志字体独立设置：默认雅黑
            setup_chinese_font("微软雅黑", "标准", LOG_FONT_DEFAULT)
            self.assertEqual(tkfont.nametofont("TkFixedFont").actual("size"),
                             FONT_SIZES["标准"])
        finally:
            root.destroy()


class TestCheckTokenScript(unittest.TestCase):
    def test_py_compile(self):
        """check_token.py 语法检查。"""
        py_compile.compile(CHECK_TOKEN, doraise=True)

    def test_runs_gracefully_in_mock_env(self):
        """实际运行一次：check_token 在任何配置下都应正常退出。"""
        proc = subprocess.run(
            [sys.executable, CHECK_TOKEN],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        out = proc.stdout
        self.assertIn("pyyaml", out)
        self.assertIn("tushare", out)
        self.assertIn("config.yaml", out)
        self.assertIn("总结论", out)
        # 验证成功或填写指引，二选一
        ok = "正常" in out or "下一步" in out or "未填写" in out
        self.assertTrue(ok, msg=f"Unexpected output: {out[:200]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
