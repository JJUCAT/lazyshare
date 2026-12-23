# -*- coding: utf-8 -*-
"""实盘每笔交易记录 CSV 单元测试。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paper_trading.config import load_paper_config
from src.paper_trading.data import StockData
from src.paper_trading.engine import (
    REASON_AI,
    REASON_MAX_DD,
    BacktestResult,
    Engine,
    Fill,
    Trade,
    buy_shares,
    run_engine,
)
from src.paper_trading.paper_record import (
    INHERIT,
    PAPER_COLUMNS,
    PaperLedger,
    assign_trade_ids,
    export_result_records,
    format_sell_reason,
    list_record_files,
    load_records,
    normalize_code,
    result_to_records,
    save_records,
    validate_records,
)


def mk_dates(n: int, start: str = "2025-01-02") -> list[str]:
    return [d.strftime("%Y-%m-%d")
            for d in pd.bdate_range(start, periods=n)]


def mk_stock(src: str = "688001-科创", code: str = "688001",
             name: str = "科创", dates=None, close=None,
             high=None) -> StockData:
    dates = list(dates or mk_dates(4))
    n = len(dates)
    close = list(close if close is not None else [10.0] * n)
    open_ = list(close)
    high = list(high if high is not None else [c + 0.5 for c in close])
    low = [c - 0.5 for c in close]
    return StockData(src, code, name, dates,
                     list(range(100, 100 + n)), open_, high, low,
                     close, [0.0] * n, [False] * n, dates[0])


def mk_cfg(**sell_over) -> dict:
    sell = {"timeout": 40, "max_take_profit": 999.0, "max_stop_loss": -999.0,
            "max_drawdown": [], "label": "T", "less_confidence": 0.9,
            "mount": 0.5}
    sell.update(sell_over)
    return {
        "buy": {"short_selling": False, "label": "B", "less_confidence": 0.9,
                "top": 3, "max_price": 100.0, "avoid_st": True,
                "avoid_new": True, "new_days": 60},
        "sell": sell,
        "record": {},
        "output": Path(tempfile.gettempdir()),
    }


class TestCodeAndReason(unittest.TestCase):
    def test_normalize_code(self):
        self.assertEqual(normalize_code("688001"), "688001.SH")
        self.assertEqual(normalize_code("689001"), "689001.SH")
        self.assertEqual(normalize_code("000001"), "000001.SZ")
        self.assertEqual(normalize_code("300001"), "300001.SZ")
        self.assertEqual(normalize_code("430001"), "430001.BJ")
        self.assertEqual(normalize_code("688001.sh"), "688001.SH")
        self.assertEqual(normalize_code(INHERIT), INHERIT)

    def test_format_sell_reason(self):
        self.assertEqual(format_sell_reason("max_drawdown", -10),
                         "max_drawdown:-10")
        self.assertEqual(format_sell_reason("max_drawdown", -15.0),
                         "max_drawdown:-15")
        self.assertEqual(format_sell_reason("ai"), "ai")
        self.assertEqual(format_sell_reason("MANUAL"), "MANUAL")


class TestResultToRecords(unittest.TestCase):
    def _result(self):
        dates = mk_dates(4)
        src = "688001-科创"
        st = mk_stock(src=src, code="688001", name="科创", dates=dates,
                      close=[10.0, 11.0, 12.0, 9.0],
                      high=[10.5, 11.5, 12.5, 13.0])
        result = BacktestResult(trade_dates=list(dates))
        trade = Trade(1, src, "688001", "科创", dates[0], 10.0, 500, 0)
        result.trades.append(trade)
        result.fills.extend([
            Fill(dates[0], src, "688001", "科创", "B", 10.0, 500, 1,
                 "ai_buy", conf=0.95),
            Fill(dates[1], src, "688001", "科创", "S", 11.0, 200, 1,
                 REASON_AI, conf=0.90),
            Fill(dates[2], src, "688001", "科创", "S", 12.0, 100, 1,
                 REASON_MAX_DD, reason_value=-10.0),
            Fill(dates[3], src, "688001", "科创", "S", 9.0, 200, 1,
                 REASON_MAX_DD, reason_value=-20.0),
        ])
        return result, {src: st}, dates

    def test_one_row_per_sell_and_buy_inherit(self):
        result, market, dates = self._result()
        rows = result_to_records(result, market)
        self.assertEqual(len(rows), 3)

        first, second, third = rows
        self.assertEqual(first["trade_id"], "T000001")
        self.assertEqual(first["code"], "688001.SH")
        self.assertEqual(first["share_name"], "科创")
        self.assertEqual(first["buy_date"], dates[0])
        self.assertEqual(first["buy_price"], "10")
        self.assertEqual(first["buy_shares"], "500")
        self.assertEqual(first["buy_reason"], "ai")
        self.assertEqual(first["buy_conf"], "0.95")
        self.assertEqual(first["sell_seq"], "1")
        self.assertEqual(first["sell_date"], dates[1])
        self.assertEqual(first["sell_price"], "11")
        self.assertEqual(first["sell_shares"], "200")
        self.assertEqual(first["sell_reason"], "ai")
        self.assertEqual(first["sell_conf"], "0.9")
        self.assertEqual(first["remain_shares"], "300")
        self.assertEqual(first["high_price"], "11.5")
        self.assertEqual(first["current_price"], "11")
        self.assertEqual(first["hold_days"], "2")
        self.assertEqual(first["profit"], "200")

        self.assertEqual(second["trade_id"], "T000001")
        self.assertEqual(second["code"], "688001.SH")
        self.assertEqual(second["share_name"], "科创")
        for col in ("buy_date", "buy_price", "buy_shares",
                    "buy_reason", "buy_conf"):
            self.assertEqual(second[col], INHERIT)
        self.assertEqual(second["sell_seq"], "2")
        self.assertEqual(second["sell_reason"], "max_drawdown:-10")
        self.assertEqual(second["sell_conf"], "")
        self.assertEqual(second["remain_shares"], "200")
        self.assertEqual(second["high_price"], "12.5")
        self.assertEqual(second["hold_days"], "3")
        self.assertEqual(second["profit"], "200")

        self.assertEqual(third["buy_date"], INHERIT)
        self.assertEqual(third["sell_seq"], "3")
        self.assertEqual(third["remain_shares"], "0")
        self.assertEqual(third["high_price"], "13")
        self.assertEqual(third["hold_days"], "4")
        self.assertEqual(third["sell_reason"], "max_drawdown:-20")
        self.assertEqual(third["profit"], "-200")

        self.assertEqual(validate_records(pd.DataFrame(rows)), [])

    def test_unsold_buy_single_row(self):
        dates = mk_dates(2)
        src = "000001-测试"
        st = mk_stock(src=src, code="000001", name="测试", dates=dates,
                      close=[10.0, 10.8], high=[10.5, 10.5])
        result = BacktestResult(trade_dates=list(dates))
        result.trades.append(
            Trade(1, src, "000001", "测试", dates[0], 10.0, 100, 100))
        result.fills.append(
            Fill(dates[0], src, "000001", "测试", "B", 10.0, 100, 1,
                 "ai_buy", conf=0.95))
        rows = result_to_records(result, {src: st})
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["code"], "000001.SZ")
        self.assertEqual(row["sell_date"], "")
        self.assertEqual(row["remain_shares"], "100")
        self.assertEqual(row["high_price"], "10.5")
        self.assertEqual(row["hold_days"], "1")
        # 未卖出：current_price 取区间末收盘价，profit 记浮盈 (10.8-10)*100
        self.assertEqual(row["current_price"], "10.8")
        self.assertEqual(row["profit"], "80")

    def test_save_records_one_file_named_by_model(self):
        result, market, _ = self._result()
        with tempfile.TemporaryDirectory() as td:
            paths = save_records(result_to_records(result, market),
                                 td, "模型A")
            self.assertEqual(len(paths), 1)
            self.assertIn("模型A", paths[0].name)
            self.assertTrue(paths[0].name.endswith("-paper-trading-trades.csv"))
            df = pd.read_csv(paths[0], dtype=str,
                             keep_default_na=False, encoding="utf-8-sig")
            self.assertEqual(list(df.columns), list(PAPER_COLUMNS))
            self.assertEqual(len(df), 3)
            self.assertEqual(df["sell_seq"].tolist(), ["1", "2", "3"])

    def test_export_result_records_overwrites_model_files(self):
        result, market, _ = self._result()
        with tempfile.TemporaryDirectory() as td:
            stale = Path(td) / "模型A-paper-trading-trades-9.csv"
            stale.write_text("stale", encoding="utf-8")
            paths = export_result_records(result, market, td, "模型A")
            self.assertEqual(len(paths), 1)
            self.assertFalse(stale.exists())


class TestTradeIdAutofill(unittest.TestCase):
    def test_manual_buy_and_continuation_rows(self):
        df = pd.DataFrame([
            {"trade_id": "1", "code": "688001", "share_name": "科创",
             "buy_date": "2025-01-02", "buy_price": "10", "buy_shares": "500",
             "buy_reason": "MANUAL"},
            {"trade_id": "", "code": "688001", "share_name": "科创",
             "buy_date": "-", "buy_price": "-", "buy_shares": "-",
             "buy_reason": "-", "buy_conf": "-", "sell_seq": "1",
             "sell_date": "2025-01-03", "sell_price": "11",
             "sell_shares": "200", "sell_reason": "MANUAL",
             "remain_shares": "300", "profit": "200"},
            {"trade_id": "", "code": "000001", "share_name": "平安",
             "buy_date": "2025-01-06", "buy_price": "20", "buy_shares": "100",
             "buy_reason": "MANUAL"},
        ])
        fitted, assigned = assign_trade_ids(df)
        self.assertEqual(assigned, 1)
        self.assertEqual(fitted["trade_id"].tolist(), ["1", "1", "2"])
        self.assertEqual(fitted.loc[2, "trade_id"], "2")

    def test_ledger_load_autofills_and_saves(self):
        dates = mk_dates(1)
        with tempfile.TemporaryDirectory() as td:
            frame = pd.DataFrame([{
                "trade_id": "", "code": "688001", "share_name": "科创",
                "buy_date": dates[0], "buy_price": "10", "buy_shares": "500",
                "buy_reason": "MANUAL", "buy_conf": "",
                "sell_seq": "", "sell_date": "", "sell_price": "",
                "sell_shares": "", "sell_reason": "", "sell_conf": "",
                "remain_shares": "500", "high_price": "", "hold_days": "1",
                "profit": "",
            }])
            path = Path(td) / "模型B-paper-trading-trades.csv"
            frame.to_csv(path, index=False, encoding="utf-8-sig")
            ledger = PaperLedger(td, "模型B")
            self.assertEqual(ledger.assigned_ids, 1)
            self.assertEqual(ledger.to_frame().loc[0, "trade_id"], "T000001")
            ledger.save()
            loaded = load_records(td, "模型B")
            self.assertEqual(loaded.loc[0, "trade_id"], "T000001")
            self.assertEqual(loaded.loc[0, "code"], "688001.SH")

    def test_load_backfills_current_price_for_sold_rows(self):
        dates = mk_dates(2)
        with tempfile.TemporaryDirectory() as td:
            frame = pd.DataFrame([{
                "trade_id": "T000001", "code": "688001", "share_name": "科创",
                "buy_date": dates[0], "buy_price": "10", "buy_shares": "500",
                "buy_reason": "ai", "buy_conf": "0.9",
                "sell_seq": "1", "sell_date": dates[1], "sell_price": "11",
                "sell_shares": "200", "sell_reason": "ai", "sell_conf": "0.8",
                "remain_shares": "300", "high_price": "11.5", "hold_days": "2",
                "profit": "200",
            }])
            path = Path(td) / "模型C-paper-trading-trades.csv"
            frame.to_csv(path, index=False, encoding="utf-8-sig")
            ledger = PaperLedger(td, "模型C")
            row = ledger.to_frame().to_dict("records")[0]
            # 旧记录无 current_price：卖出行回填为卖出成交价
            self.assertEqual(row["current_price"], "11")
            self.assertEqual(row["profit"], "200")


class TestPaperLedger(unittest.TestCase):
    def test_three_sells_three_rows_same_file(self):
        dates = mk_dates(4)
        with tempfile.TemporaryDirectory() as td:
            ledger = PaperLedger(td, "模型M")
            tid = ledger.add_buy("688001", "科创", dates[0], 10, 500)
            ledger.add_sell(tid, dates[1], 11, 200, "ai", sell_conf=0.8,
                            high_price=11.5, hold_days=2)
            ledger.add_sell(tid, dates[2], 12, 100, "max_drawdown",
                            dd_level=-10, high_price=12.5, hold_days=3)
            ledger.add_sell(tid, dates[3], 9, 200, "max_drawdown",
                            dd_level=-20, high_price=12.5, hold_days=4)
            rows = ledger.to_frame().to_dict("records")
            self.assertEqual(len(rows), 3)

            self.assertEqual(rows[0]["buy_date"], dates[0])
            self.assertEqual(rows[0]["buy_shares"], "500")
            self.assertEqual(rows[0]["sell_seq"], "1")
            self.assertEqual(rows[0]["remain_shares"], "300")
            self.assertEqual(rows[0]["profit"], "200")
            self.assertEqual(rows[0]["sell_reason"], "ai")
            self.assertEqual(rows[0]["sell_conf"], "0.8")

            for idx in (1, 2):
                for col in ("buy_date", "buy_price", "buy_shares",
                            "buy_reason", "buy_conf"):
                    self.assertEqual(rows[idx][col], INHERIT)
                self.assertEqual(rows[idx]["code"], "688001.SH")
                self.assertEqual(rows[idx]["share_name"], "科创")
            self.assertEqual(rows[1]["sell_seq"], "2")
            self.assertEqual(rows[1]["remain_shares"], "200")
            self.assertEqual(rows[1]["profit"], "200")
            self.assertEqual(rows[1]["sell_reason"], "max_drawdown:-10")
            self.assertEqual(rows[2]["sell_seq"], "3")
            self.assertEqual(rows[2]["remain_shares"], "0")
            self.assertEqual(rows[2]["profit"], "-200")
            self.assertEqual(rows[2]["sell_reason"], "max_drawdown:-20")
            self.assertEqual(ledger.validate(), [])

            files = ledger.save()
            self.assertEqual(len(files), 1)
            self.assertIn("模型M", files[0].name)
            df = pd.read_csv(files[0], dtype=str,
                             keep_default_na=False, encoding="utf-8-sig")
            self.assertEqual(len(df), 3)
            self.assertEqual(list(df.columns), list(PAPER_COLUMNS))

    def test_rotation_keeps_sells_with_buy_file(self):
        dates = mk_dates(3)
        with tempfile.TemporaryDirectory() as td:
            ledger = PaperLedger(td, "模型R", max_buys=2)
            t1 = ledger.add_buy("000001", "平安", dates[0], 10, 200)
            t2 = ledger.add_buy("000002", "万科", dates[0], 20, 100)
            t3 = ledger.add_buy("000003", "国农", dates[0], 30, 100)
            # t1 的第一次卖出在 t3（第二文件）创建之后，仍应写入第一文件
            ledger.add_sell(t1, dates[1], 11, 100, "ai",
                            sell_conf=0.9, high_price=11.5, hold_days=2)
            ledger.add_sell(t1, dates[2], 12, 100, "timeout",
                            high_price=12.5, hold_days=3)
            files = ledger.save()
            self.assertEqual(len(files), 2)
            self.assertEqual(list_record_files(td, "模型R")[0][0], 1)
            self.assertEqual(list_record_files(td, "模型R")[1][0], 2)

            df1 = pd.read_csv(files[0], dtype=str,
                              keep_default_na=False, encoding="utf-8-sig")
            df2 = pd.read_csv(files[1], dtype=str,
                              keep_default_na=False, encoding="utf-8-sig")
            self.assertEqual(len(df1), 3)  # t1 两行 + t2 一行
            self.assertEqual(df1["trade_id"].tolist(), [t1, t1, t2])
            self.assertEqual(df2["trade_id"].tolist(), [t3])
            self.assertNotIn(t1, df2["trade_id"].tolist())

    def test_add_buy_float_profit_and_sell_current_price(self):
        dates = mk_dates(3)
        with tempfile.TemporaryDirectory() as td:
            ledger = PaperLedger(td, "模型F")
            tid = ledger.add_buy("000001", "平安", dates[0], 10, 200,
                                current_price=10.5)
            row = ledger.to_frame().to_dict("records")[0]
            self.assertEqual(row["current_price"], "10.5")
            self.assertEqual(row["profit"], "100")
            ledger.add_sell(tid, dates[1], 11, 100, "ai",
                            sell_conf=0.9, high_price=11.5, hold_days=2)
            row = ledger.to_frame().to_dict("records")[0]
            # 卖出行的 current_price 填卖出成交价，profit 为已实现盈亏
            self.assertEqual(row["current_price"], "11")
            self.assertEqual(row["profit"], "100")
            self.assertEqual(row["remain_shares"], "100")
            self.assertEqual(ledger.validate(), [])

    def test_update_snapshots_per_row_and_open_only(self):
        dates = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]
        with tempfile.TemporaryDirectory() as td:
            ledger = PaperLedger(td, "模型U")
            t1 = ledger.add_buy("000001", "平安", dates[0], 10, 200,
                                high_price=10.5)
            t2 = ledger.add_buy("000002", "万科", dates[0], 20, 200,
                                high_price=20.5)
            ledger.add_sell(t2, dates[1], 22, 50, "ai", sell_conf=0.9,
                            high_price=22.5, hold_days=2)
            ledger.add_sell(t2, dates[2], 21, 30, "timeout",
                            high_price=23.0, hold_days=3)
            updated = ledger.update_snapshots(
                dates[3],
                {"000001": {"high": 11.5, "close": 12.0},
                 "000002.SZ": {"high": 24.0, "close": 19.0}},
                calendar=dates)
            self.assertEqual(updated, 2)

            rows = ledger.to_frame().to_dict("records")
            by_tid: dict[str, list[dict]] = {}
            for row in rows:
                by_tid.setdefault(row["trade_id"], []).append(row)
            self.assertEqual(len(by_tid[t1]), 1)
            self.assertEqual(by_tid[t1][0]["high_price"], "11.5")
            self.assertEqual(by_tid[t1][0]["hold_days"], "4")
            self.assertEqual(by_tid[t1][0]["remain_shares"], "200")
            # 未卖出行：current_price 取收盘价，profit 记浮盈 (12-10)*200
            self.assertEqual(by_tid[t1][0]["current_price"], "12")
            self.assertEqual(by_tid[t1][0]["profit"], "400")

            self.assertEqual(len(by_tid[t2]), 2)
            first, second = by_tid[t2]
            # 第一笔卖出的快照保持不变
            self.assertEqual(first["high_price"], "22.5")
            self.assertEqual(first["hold_days"], "2")
            self.assertEqual(first["remain_shares"], "150")
            self.assertEqual(first["profit"], "100")
            # 最新一行（第二笔卖出后仍持仓）更新high / hold_days，remain 不变；
            # 卖出行只刷新 current_price，profit 仍是已实现盈亏
            self.assertEqual(second["high_price"], "24")
            self.assertEqual(second["hold_days"], "4")
            self.assertEqual(second["remain_shares"], "120")
            self.assertEqual(second["current_price"], "19")
            self.assertEqual(second["profit"], "30")


class TestEngineFillExtras(unittest.TestCase):
    def test_buy_fill_carries_confidence(self):
        dates = mk_dates(3)
        st = mk_stock(src="000001-测试", code="000001", name="测试",
                      dates=dates)
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, mk_cfg())
        buy = next(f for f in res.fills if f.side == "B")
        self.assertAlmostEqual(buy.conf, 0.95)

    def test_drawdown_fill_carries_stage_level(self):
        dates = mk_dates(5)
        st = mk_stock(src="688001-科创", code="688001", name="科创",
                      dates=dates,
                      close=[10.0, 12.0, 10.5, 9.0, 9.0],
                      high=[10.0, 12.0, 11.0, 10.0, 9.0])
        cfg = mk_cfg(max_drawdown=[-10.0, -20.0])
        engine = Engine({st.src_name: st}, dates, dates, {}, cfg)
        trade = Trade(1, st.src_name, st.code, st.name,
                      dates[0], 10.0, 400, 400)
        engine._trades.append(trade)

        engine._decide_sells(dates[2], dates[3])
        first = engine.result.fills[-1]
        self.assertEqual(first.reason, REASON_MAX_DD)
        self.assertEqual(first.reason_value, -10.0)
        self.assertEqual(first.shares, 200)

        engine._decide_sells(dates[3], dates[4])
        second = engine.result.fills[-1]
        self.assertEqual(second.reason, REASON_MAX_DD)
        self.assertEqual(second.reason_value, -20.0)
        self.assertEqual(second.shares, 200)


class TestBuyBudget(unittest.TestCase):
    def test_buy_shares_whole_lots(self):
        self.assertEqual(buy_shares(10.0, 100, 2000), 200)
        self.assertEqual(buy_shares(10.0, 100, 2500), 200)
        self.assertEqual(buy_shares(10.0, 100, 3000), 300)
        self.assertEqual(buy_shares(2.54, 100, 2000), 700)
        # 一手金额超过 budget：忽略预算，仍买 1 手
        self.assertEqual(buy_shares(21.43, 100, 2000), 100)
        # 科创板一手 200 股
        self.assertEqual(buy_shares(10.0, 200, 3000), 200)
        self.assertEqual(buy_shares(10.0, 200, 5000), 400)
        # 未配置 budget 时保持一手
        self.assertEqual(buy_shares(10.0, 100, None), 100)

    def test_engine_uses_budget_at_fill_price(self):
        dates = mk_dates(3)
        st = mk_stock(src="000001-测试", code="000001", name="测试",
                      dates=dates, close=[9.0, 10.0, 10.0])
        cfg = mk_cfg()
        cfg["buy"]["budget"] = 2500
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, cfg)
        trade = res.trades[0]
        self.assertEqual(trade.buy_price, 10.0)
        self.assertEqual(trade.shares, 200)
        buy = next(f for f in res.fills if f.side == "B")
        self.assertEqual(buy.shares, 200)

    def test_engine_budget_smaller_than_one_lot_buys_one_lot(self):
        dates = mk_dates(3)
        st = mk_stock(src="000001-测试", code="000001", name="测试",
                      dates=dates, close=[9.0, 10.0, 10.0])
        cfg = mk_cfg()
        cfg["buy"]["budget"] = 500
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, cfg)
        self.assertEqual(res.trades[0].shares, 100)


class TestConfigPaperPath(unittest.TestCase):
    def test_repo_config_has_paper_path(self):
        cfg = load_paper_config(PROJECT_ROOT / "config" / "paper_trading.json",
                                check_paths=False)
        self.assertIn("paper_path", cfg["record"])
        self.assertEqual(Path(cfg["record"]["paper_path"]).name, "paper_trading")
        self.assertEqual(cfg["buy"]["budget"], 2000.0)


if __name__ == "__main__":
    unittest.main()
