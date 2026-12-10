# -*- coding: utf-8 -*-
"""布林带 watch 模块单元测试：板块归类、boll_watch 读写合并、报告文本生成。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.prediction.bollinger import (
    board_of,
    build_lines,
    load_boll_watch,
)


class TestBoardOf(unittest.TestCase):
    def test_main_boards(self):
        for code in ("600000", "601988", "603288", "605117"):
            self.assertEqual(board_of(code), "沪深主板", code)
        for code in ("000001", "001979", "002415", "003816"):
            self.assertEqual(board_of(code), "沪深主板", code)

    def test_other_boards(self):
        for code in ("300750", "301236", "302132"):
            self.assertEqual(board_of(code), "创业板", code)
        for code in ("688981", "689009"):
            self.assertEqual(board_of(code), "科创板", code)
        for code in ("920001", "830799", "430047"):
            self.assertEqual(board_of(code), "北交所", code)


class TestBollWatch(unittest.TestCase):
    def test_load_manual_list(self):
        """boll_watch 由人工维护，模块只读取（去空白、去重、保序）。"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "watch.json"
            p.write_text(json.dumps({"watch": ["600000"],
                                     "boll_watch": ["600519", " 300001 ", "600519", ""]}),
                         encoding="utf-8")
            self.assertEqual(load_boll_watch(p), ["600519", "300001"])

    def test_load_missing_file(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(load_boll_watch(Path(td) / "nope.json"), [])

    def test_load_without_key(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "watch.json"
            p.write_text(json.dumps({"watch": ["600000"]}), encoding="utf-8")
            self.assertEqual(load_boll_watch(p), [])


class TestBuildLines(unittest.TestCase):
    def test_empty(self):
        lines = build_lines({"trade_date": "2026-12-08", "buys": [], "sells": []})
        text = "\n".join(lines)
        self.assertIn("布林带交易", text)
        self.assertIn("今日无符合条件的买入信号", text)
        self.assertIn("今日无上穿 2 倍/3 倍上轨信号", text)

    def test_with_signals(self):
        result = {
            "trade_date": "2026-12-08",
            "buys": [
                {"code": "600519", "name": "贵州茅台", "board": "沪深主板",
                 "close": 1500.0, "mv_yi": 18800.0, "vol_ratio": 1.5, "dist_up2": 0.12},
                {"code": "300750", "name": "宁德时代", "board": "创业板",
                 "close": 260.0, "mv_yi": 11000.0, "vol_ratio": 1.2, "dist_up2": 0.2},
            ],
            "sells": [
                {"code": "000001", "name": "平安银行", "close": 12.0,
                 "sell": ["上穿2倍上轨"], "upper2": 11.9, "upper3": 12.6},
                {"code": "600000", "name": "浦发银行", "close": 9.0,
                 "sell": ["上穿2倍上轨", "上穿3倍上轨"], "upper2": 8.8, "upper3": 9.0},
            ],
        }
        text = "\n".join(build_lines(result, top_n=10))
        self.assertIn("买入信号: 2 只", text)
        self.assertIn("600519", text)
        self.assertIn("300750", text)
        self.assertIn("boll_watch 卖出提示: 2 只", text)
        self.assertIn("上穿2倍上轨、上穿3倍上轨", text)

    def test_top_n_limits_rows(self):
        buys = [{"code": f"60000{i}", "name": f"票{i}", "board": "沪深主板",
                 "close": 10.0, "mv_yi": 100.0 - i, "vol_ratio": 1.1, "dist_up2": 0.1}
                for i in range(5)]
        text = "\n".join(build_lines({"trade_date": "2026-12-08", "buys": buys,
                                      "sells": []}, top_n=3))
        self.assertIn("600000", text)
        self.assertIn("600002", text)
        self.assertNotIn("600003", text)

if __name__ == "__main__":
    unittest.main()
