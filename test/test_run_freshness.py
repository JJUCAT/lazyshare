# -*- coding: utf-8 -*-
"""数据新鲜度校验单元测试。

覆盖两处：
- src/run.py：preprocess 之后的守门（share 最新交易日 vs preprocessed 最新日期）
- src/prediction/predict.py：报告顶部"数据状态"行的滞后交易日数计算
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.prediction.predict import data_status, load_share_calendar_from_config
from src.run import (
    _tail_date,
    check_preprocess_freshness,
    latest_preprocessed_date,
    latest_share_date,
)


def _write(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\ufeff" + "\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestTailDate(unittest.TestCase):
    def test_reads_last_data_row(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write(Path(td) / "000001-平安银行.csv",
                       ["日期,股票代码", "2026-12-08,000001", "2026-12-09,000001"])
            self.assertEqual(_tail_date(p), "2026-12-09")

    def test_ignores_trailing_blank_lines_and_missing_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.csv"
            p.write_text("日期,股票代码\n2026-12-09,000001\n\n", encoding="utf-8")
            self.assertEqual(_tail_date(p), "2026-12-09")
            self.assertIsNone(_tail_date(Path(td) / "nope.csv"))


class TestShareCalendar(unittest.TestCase):
    def test_calendar_from_raw_config(self):
        """weather 路径必须从原始 JSON 读取（train.data.load_config 会丢弃该键）。"""
        with tempfile.TemporaryDirectory() as td:
            w = _write(Path(td) / "weather.csv",
                       ["日期,大盘", "2026-12-09,1.0", "2026-12-10,2.0"])
            cfg = Path(td) / "classify_train.json"
            cfg.write_text(json.dumps({"weather": str(w)}), encoding="utf-8")
            self.assertEqual(load_share_calendar_from_config(cfg),
                             ["2026-12-09", "2026-12-10"])

    def test_calendar_missing_config(self):
        self.assertEqual(
            load_share_calendar_from_config(Path("/nonexistent/c.json")), [])


class TestLatestDates(unittest.TestCase):
    def test_share_date_from_weather_tail(self):
        with tempfile.TemporaryDirectory() as td:
            w = _write(Path(td) / "weather.csv",
                       ["日期,大盘", "2026-12-09,9796305.18", "2026-12-10,10588349.07"])
            self.assertEqual(latest_share_date(w), "2026-12-10")
            self.assertIsNone(latest_share_date(None))

    def test_preprocessed_takes_max_of_sample(self):
        """停牌 / 新股的末端日期更早，取抽样最大值，不因个别文件误判整体滞后。"""
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "preprocessed"
            _write(out / "000001-平安银行.csv",
                   ["日期,股票代码", "2026-12-09,000001"])
            _write(out / "000002-万科A.csv",
                   ["日期,股票代码", "2026-12-10,000002"])
            _write(out / "000003-退市股.csv",
                   ["日期,股票代码", "2022-06-30,000003"])
            self.assertEqual(latest_preprocessed_date(out), "2026-12-10")
            self.assertIsNone(latest_preprocessed_date(Path(td) / "missing"))


class TestCheckPreprocessFreshness(unittest.TestCase):
    def _setup(self, td: str, pre_date: str, share_date: str) -> Path:
        root = Path(td)
        out = root / "preprocessed"
        _write(out / "000001-平安银行.csv", ["日期,股票代码", f"{pre_date},000001"])
        weather = _write(root / "weather.csv", ["日期,大盘", f"{share_date},1000"])
        cfg = root / "preprocess.json"
        cfg.write_text(json.dumps({"preprocessed_data": str(out),
                                   "weather": str(weather)}), encoding="utf-8")
        return cfg

    def test_in_sync(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = self._setup(td, "2026-12-10", "2026-12-10")
            ok, detail = check_preprocess_freshness(cfg)
            self.assertTrue(ok)
            self.assertIn("已同步", detail)

    def test_lagging(self):
        """share 已有 12-10、preprocessed 停在 12-09 → 判定滞后（今晚的真实场景）。"""
        with tempfile.TemporaryDirectory() as td:
            cfg = self._setup(td, "2026-12-09", "2026-12-10")
            ok, detail = check_preprocess_freshness(cfg)
            self.assertFalse(ok)
            self.assertIn("滞后", detail)
            self.assertIn("2026-12-10", detail)
            self.assertIn("2026-12-09", detail)

    def test_missing_config_is_not_blocking(self):
        with tempfile.TemporaryDirectory() as td:
            ok, detail = check_preprocess_freshness(Path(td) / "nope.json")
            self.assertTrue(ok)
            self.assertIn("跳过", detail)


class TestDataStatus(unittest.TestCase):
    def test_synced(self):
        text, stale = data_status(
            "2026-12-10", ["2026-12-08", "2026-12-09", "2026-12-10"])
        self.assertEqual(stale, 0)
        self.assertIn("已同步", text)

    def test_lagging_counts_trading_days(self):
        text, stale = data_status(
            "2026-12-08", ["2026-12-08", "2026-12-09", "2026-12-10"])
        self.assertEqual(stale, 2)
        self.assertIn("滞后 2 个交易日", text)
        self.assertIn("scripts/preprocess.py --update", text)

    def test_unknown_when_calendar_missing(self):
        text, stale = data_status("2026-12-09", [])
        self.assertIsNone(text)
        self.assertEqual(stale, 0)


if __name__ == "__main__":
    unittest.main()
