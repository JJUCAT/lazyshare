# -*- coding: utf-8 -*-
"""通用技术指标（src.indicators：MA / MACD / BOLL）单元测试。"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indicators import (  # noqa: E402
    compute_boll,
    compute_ma,
    compute_macd,
    compute_technical_indicators,
    moving_average,
)


class IndicatorsTest(unittest.TestCase):
    def test_moving_average(self) -> None:
        close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        ma3 = moving_average(close, 3)
        self.assertTrue(math.isnan(ma3.iloc[0]))
        self.assertTrue(math.isnan(ma3.iloc[1]))
        self.assertAlmostEqual(ma3.iloc[2], 2.0)
        self.assertAlmostEqual(ma3.iloc[3], 3.0)
        self.assertAlmostEqual(ma3.iloc[4], 4.0)

    def test_moving_average_invalid_window(self) -> None:
        with self.assertRaises(ValueError):
            moving_average(pd.Series([1.0, 2.0]), 0)

    def test_compute_ma(self) -> None:
        close = pd.Series(range(1, 11), dtype=float)
        out = compute_ma(close, windows=(3, 5))
        self.assertEqual(set(out.keys()), {"MA3", "MA5"})
        self.assertAlmostEqual(out["MA3"].iloc[-1], 9.0)
        self.assertAlmostEqual(out["MA5"].iloc[-1], 8.0)
        self.assertTrue(math.isnan(out["MA5"].iloc[3]))

    def test_compute_macd(self) -> None:
        close = pd.Series(range(1, 41), dtype=float)
        out = compute_macd(close, fast=12, slow=26, signal=9)
        self.assertEqual(set(out.keys()), {"DIF", "DEA", "MACD"})
        ema_fast = close.ewm(span=12, adjust=False).mean()
        ema_slow = close.ewm(span=26, adjust=False).mean()
        expected_dif = ema_fast - ema_slow
        expected_dea = expected_dif.ewm(span=9, adjust=False).mean()
        pd.testing.assert_series_equal(out["DIF"], expected_dif)
        pd.testing.assert_series_equal(out["DEA"], expected_dea)
        pd.testing.assert_series_equal(out["MACD"], 2.0 * (expected_dif - expected_dea))
        # 单边上涨阶段 DIF 应为正
        self.assertGreater(out["DIF"].iloc[-1], 0.0)

    def test_compute_macd_invalid_params(self) -> None:
        close = pd.Series([1.0, 2.0])
        with self.assertRaises(ValueError):
            compute_macd(close, fast=26, slow=12)

    def test_compute_boll(self) -> None:
        close = pd.Series(range(1, 21), dtype=float)
        out = compute_boll(close, window=5, num_std=2.0)
        self.assertEqual(
            set(out.keys()),
            {"BOLL_MID", "BOLL_UPPER", "BOLL_LOWER", "BOLL_WIDTH", "BOLL_PCTB"},
        )
        # 前 4 天窗口不足
        for i in range(4):
            self.assertTrue(math.isnan(out["BOLL_MID"].iloc[i]))
        # 最后 5 天 16..20：均值 18，总体标准差 sqrt(2)
        mid = 18.0
        std = math.sqrt(2.0)
        self.assertAlmostEqual(out["BOLL_MID"].iloc[-1], mid)
        self.assertAlmostEqual(out["BOLL_UPPER"].iloc[-1], mid + 2.0 * std)
        self.assertAlmostEqual(out["BOLL_LOWER"].iloc[-1], mid - 2.0 * std)
        self.assertAlmostEqual(out["BOLL_WIDTH"].iloc[-1],
                               (4.0 * std) / mid)
        self.assertAlmostEqual(out["BOLL_PCTB"].iloc[-1],
                               (20.0 - (mid - 2.0 * std)) / (4.0 * std))

    def test_compute_boll_constant_series(self) -> None:
        close = pd.Series([10.0] * 10)
        out = compute_boll(close, window=5, num_std=2.0)
        # 带宽为 0 时 %B 为 NaN，避免除零
        self.assertTrue(math.isnan(out["BOLL_PCTB"].iloc[-1]))
        self.assertAlmostEqual(out["BOLL_UPPER"].iloc[-1], 10.0)
        self.assertAlmostEqual(out["BOLL_LOWER"].iloc[-1], 10.0)

    def test_compute_technical_indicators_dataframe(self) -> None:
        close = pd.Series(range(1, 61), dtype=float)
        df = pd.DataFrame({"日期": range(60), "收盘价": close})
        out = compute_technical_indicators(
            df, ma_windows=(5, 21), boll_window=20)
        expected_keys = {
            "MA5", "MA21",
            "DIF", "DEA", "MACD",
            "BOLL_MID", "BOLL_UPPER", "BOLL_LOWER",
            "BOLL_WIDTH", "BOLL_PCTB",
        }
        self.assertEqual(set(out.keys()), expected_keys)
        pd.testing.assert_series_equal(out["MA5"], moving_average(close, 5),
                                       check_names=False)

    def test_compute_technical_indicators_missing_close_col(self) -> None:
        with self.assertRaises(KeyError):
            compute_technical_indicators(pd.DataFrame({"开盘价": [1.0, 2.0]}))


class PreprocessIndicatorsRegressionTest(unittest.TestCase):
    def test_preprocess_ma_matches_shared_indicator(self) -> None:
        """预处理里的 M5C/M21C/M60C/M21V 与公共均线实现保持一致。"""
        from src.preprocess.handle.indicators import compute_indicators

        n = 70
        close = pd.Series([10.0 + i * 0.1 for i in range(n)])
        df = pd.DataFrame({
            "日期": pd.date_range("2026-01-01", periods=n, freq="D"),
            "开盘价": close,
            "收盘价": close,
            "最高价": close + 0.2,
            "最低价": close - 0.2,
            "成交量（股）": pd.Series([1000.0 + i for i in range(n)]),
            "换手率": 1.0,
            "是否ST": "否",
        })
        ind = compute_indicators(df, "600001")
        pd.testing.assert_series_equal(
            ind["m5c"], moving_average(close, 5), check_names=False)
        pd.testing.assert_series_equal(
            ind["m21c"], moving_average(close, 21), check_names=False)
        pd.testing.assert_series_equal(
            ind["m60c"], moving_average(close, 60), check_names=False)
        pd.testing.assert_series_equal(
            ind["m21v"], moving_average(df["成交量（股）"], 21),
            check_names=False)


if __name__ == "__main__":
    unittest.main()
