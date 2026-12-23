# -*- coding: utf-8 -*-
"""weekday 演习（drill）单元测试：严格 K+1、pending/state、当日触发。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paper_trading.drill import (
    PREDICTION_COLUMNS,
    drill_state_path,
    load_predictions_by_date,
    refresh_snapshots,
    run_drill,
)
from src.paper_trading.paper_record import (
    PaperLedger,
    list_record_files,
    validate_records,
)

DATES = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]


def mk_cfg(tmp: Path, **sell_over) -> dict:
    sell = {
        "timeout": 60,
        "max_take_profit": 10000.0,
        "max_stop_loss": -10.0,
        "max_drawdown": [-10.0, -15.0, -20.0],
        "label": "T",
        "less_confidence": 0.8,
        "mount": 0.5,
    }
    sell.update(sell_over)
    return {
        "buy": {
            "short_selling": False,
            "budget": 2000.0,
            "label": "B",
            "less_confidence": 0.9,
            "top": 3,
            "max_price": 100.0,
            "avoid_st": True,
            "avoid_new": True,
            "new_days": 60,
        },
        "sell": sell,
        "record": {
            "models": tmp / "models",
            "dataset": tmp / "dataset",
            "preprocessed": tmp / "preprocessed",
            "share_path": tmp / "share",
            "paper_path": tmp / "paper",
            "drill_path": tmp / "drill",
        },
        "output": tmp,
    }


def write_stock(tmp: Path, src: str, code: str, name: str,
                dates: list[str], open_: list[float], high: list[float],
                low: list[float], close: list[float],
                olu: list[float] | None = None,
                st: list[bool] | None = None) -> None:
    pre = tmp / "preprocessed"
    share = tmp / "share"
    pre.mkdir(parents=True, exist_ok=True)
    share.mkdir(parents=True, exist_ok=True)
    n = len(dates)
    olu = list(olu if olu is not None else [0.0] * n)
    st = list(st if st is not None else [False] * n)
    pd.DataFrame({
        "日期": dates,
        "收盘价": close,
        "是否ST": ["是" if v else "否" for v in st],
        "OLU": olu,
    }).to_csv(pre / f"{src}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "日期": dates,
        "代码": [code] * n,
        "名称": [name] * n,
        "开盘价": open_,
        "最高价": high,
        "最低价": low,
        "收盘价": close,
        "成交量": [100000] * n,
    }).to_csv(share / f"{code}-{name}.csv", index=False, encoding="utf-8-sig")


def mk_pred(date: str, rows: list[tuple[str, str, str, str, float]],
            model: str = "模型D") -> pd.DataFrame:
    return pd.DataFrame([{
        "src_name": src, "code": code, "name": name,
        "pred": pred, "conf": conf, "date": date, "model": model,
    } for src, code, name, pred, conf in rows], columns=PREDICTION_COLUMNS)


class TestDrillK1(unittest.TestCase):
    def _setup(self, tmp: Path, **sell_over):
        write_stock(
            tmp, "000001-测试", "000001", "测试", DATES,
            open_=[10.0, 10.0, 11.0, 10.5],
            high=[10.1, 10.5, 12.0, 11.0],
            low=[9.9, 9.8, 11.0, 9.4],
            close=[10.0, 10.2, 11.5, 9.5])
        return mk_cfg(tmp, **sell_over)

    def test_k1_buy_then_same_day_drawdown(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = self._setup(tmp)
            drill = tmp / "drill"

            # D1 收盘出买入信号 -> 只挂 pending，不成交
            r1 = run_drill(cfg, {DATES[0]: mk_pred(DATES[0], [
                ("000001-测试", "000001", "测试", "B", 0.95)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            self.assertEqual(r1["buys"], 0)
            self.assertEqual(r1["pending_buys"], 1)
            ledger = PaperLedger(drill, "模型D")
            self.assertEqual(len(ledger.all_rows()), 0)
            state = json.loads(drill_state_path(drill, "模型D").read_text(
                encoding="utf-8"))
            self.assertEqual(state["last_date"], DATES[0])
            self.assertEqual(len(state["pending_buys"]), 1)

            # D2 开盘成交（10 元 x budget 2000 -> 200 股）
            r2 = run_drill(cfg, {DATES[1]: mk_pred(DATES[1], [
                ("000001-测试", "000001", "测试", "N", 0.99)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            self.assertEqual(r2["buys"], 1)
            ledger = PaperLedger(drill, "模型D")
            row = ledger.to_frame().to_dict("records")[0]
            self.assertEqual(row["buy_date"], DATES[1])
            self.assertEqual(row["buy_price"], "10")
            self.assertEqual(row["buy_shares"], "200")
            self.assertEqual(row["buy_conf"], "0.95")
            self.assertEqual(row["remain_shares"], "200")
            self.assertEqual(row["high_price"], "10.5")
            self.assertEqual(row["hold_days"], "1")
            self.assertEqual(row["sell_date"], "")
            # 未卖出：current_price 取当日收盘价 10.2，profit 记浮盈 (10.2-10)*200
            self.assertEqual(row["current_price"], "10.2")
            self.assertEqual(row["profit"], "40")

            # D3 更新快照：最高 12、持仓 2 天，未触发
            r3 = run_drill(cfg, {DATES[2]: mk_pred(DATES[2], [
                ("000001-测试", "000001", "测试", "N", 0.99)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            self.assertEqual(r3["sells"], 0)
            row = PaperLedger(drill, "模型D").to_frame().to_dict("records")[0]
            self.assertEqual(row["high_price"], "12")
            self.assertEqual(row["hold_days"], "2")
            # 浮盈随每日收盘价刷新：(11.5-10)*200
            self.assertEqual(row["current_price"], "11.5")
            self.assertEqual(row["profit"], "300")

            # D4 收盘 9.5：相对最高 12 回落 -25%，触发最后一档 -20 当日清仓
            r4 = run_drill(cfg, {DATES[3]: mk_pred(DATES[3], [
                ("000001-测试", "000001", "测试", "N", 0.99)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            self.assertEqual(r4["sells"], 1)
            self.assertEqual(r4["pending_sells"], 0)
            frame = PaperLedger(drill, "模型D").to_frame()
            self.assertEqual(len(frame), 1)
            row = frame.to_dict("records")[0]
            self.assertEqual(row["sell_date"], DATES[3])
            self.assertEqual(row["sell_price"], "9.5")
            self.assertEqual(row["sell_shares"], "200")
            self.assertEqual(row["sell_reason"], "max_drawdown:-20")
            self.assertEqual(row["remain_shares"], "0")
            self.assertEqual(row["hold_days"], "3")
            self.assertEqual(row["profit"], "-100")
            self.assertEqual(validate_records(frame), [])

            # 同一交易日重复执行幂等跳过
            r5 = run_drill(cfg, {DATES[3]: mk_pred(DATES[3], [
                ("000001-测试", "000001", "测试", "N", 0.99)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            self.assertTrue(r5["skipped"])
            self.assertEqual(len(PaperLedger(drill, "模型D").to_frame()), 1)


class TestDrillPendingSell(unittest.TestCase):
    def test_take_profit_pending_next_open_and_limit_down_hang(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dates = DATES + ["2025-01-08"]
            write_stock(
                tmp, "000001-测试", "000001", "测试", dates,
                open_=[10.0, 10.0, 12.5, 12.8, 13.0],
                high=[10.1, 12.0, 13.0, 13.2, 13.5],
                low=[9.9, 9.8, 12.0, 12.5, 12.8],
                close=[10.0, 12.0, 12.8, 13.0, 13.2],
                olu=[0.0, 0.0, -1.0, 0.0, 0.0])
            cfg = mk_cfg(tmp, max_take_profit=10.0, max_stop_loss=-100.0,
                         max_drawdown=[])
            drill = tmp / "drill"
            # D1 信号
            run_drill(cfg, {dates[0]: mk_pred(dates[0], [
                ("000001-测试", "000001", "测试", "B", 0.95)])},
                calendar=dates, model_name="模型D", drill_dir=drill)
            # D2 开盘买入，收盘 +20% 触发最大止盈 -> 挂起 D3 开盘卖
            r2 = run_drill(cfg, {dates[1]: mk_pred(dates[1], [
                ("000001-测试", "000001", "测试", "B", 0.95)])},
                calendar=dates, model_name="模型D", drill_dir=drill)
            self.assertEqual(r2["buys"], 1)
            self.assertEqual(r2["pending_sells"], 1)
            self.assertEqual(len(PaperLedger(drill, "模型D").to_frame()), 1)
            state = json.loads(drill_state_path(drill, "模型D").read_text(
                encoding="utf-8"))
            self.assertEqual(state["pending_sells"][0]["reason"],
                             "max_take_profit")

            # D3 开盘跌停：卖出挂起，不成交
            r3 = run_drill(cfg, {dates[2]: mk_pred(dates[2], [
                ("000001-测试", "000001", "测试", "N", 0.99)])},
                calendar=dates, model_name="模型D", drill_dir=drill)
            self.assertEqual(r3["sells"], 0)
            self.assertEqual(r3["pending_sells"], 1)

            # D4 开盘不再跌停：按 D4 开盘价 12.8 成交
            r4 = run_drill(cfg, {dates[3]: mk_pred(dates[3], [
                ("000001-测试", "000001", "测试", "N", 0.99)])},
                calendar=dates, model_name="模型D", drill_dir=drill)
            self.assertEqual(r4["sells"], 1)
            self.assertEqual(r4["pending_sells"], 0)
            row = PaperLedger(drill, "模型D").to_frame().to_dict("records")[0]
            self.assertEqual(row["sell_date"], dates[3])
            self.assertEqual(row["sell_price"], "12.8")
            self.assertEqual(row["sell_reason"], "max_take_profit")
            self.assertEqual(row["remain_shares"], "0")
            # 高点包含成交日最高价 13.2
            self.assertEqual(row["high_price"], "13.2")
            self.assertEqual(row["hold_days"], "3")
            # 卖出行 current_price 填卖出成交价
            self.assertEqual(row["current_price"], "12.8")
            # budget 2000 / (10*100)=2 手 = 200 股 -> (12.8-10)*200
            self.assertEqual(row["profit"], "560")


class TestDrillAiSellAndFilter(unittest.TestCase):
    def test_ai_sell_partial_two_batches(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            write_stock(
                tmp, "000001-测试", "000001", "测试", DATES,
                open_=[10.0, 10.0, 11.0, 11.5],
                high=[10.1, 11.0, 11.5, 12.0],
                low=[9.9, 9.8, 10.8, 11.2],
                close=[10.0, 10.8, 11.2, 11.8])
            cfg = mk_cfg(tmp, max_stop_loss=-100.0, max_drawdown=[],
                         max_take_profit=10000.0)
            drill = tmp / "drill"
            # D1 B 信号
            run_drill(cfg, {DATES[0]: mk_pred(DATES[0], [
                ("000001-测试", "000001", "测试", "B", 0.95)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            # D2 开盘买入；D2 收盘出现 T 标签 -> 挂起 D3 开盘卖一半
            r2 = run_drill(cfg, {DATES[1]: mk_pred(DATES[1], [
                ("000001-测试", "000001", "测试", "T", 0.9)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            self.assertEqual(r2["buys"], 1)
            self.assertEqual(r2["pending_sells"], 1)

            # D3 开盘卖一半（200 -> 卖出 100，剩 100）；D3 再出 T -> 挂起 D4
            r3 = run_drill(cfg, {DATES[2]: mk_pred(DATES[2], [
                ("000001-测试", "000001", "测试", "T", 0.92)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            self.assertEqual(r3["sells"], 1)
            self.assertEqual(r3["pending_sells"], 1)
            rows = PaperLedger(drill, "模型D").to_frame().to_dict("records")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["sell_seq"], "1")
            self.assertEqual(rows[0]["sell_price"], "11")
            self.assertEqual(rows[0]["sell_shares"], "100")
            self.assertEqual(rows[0]["sell_reason"], "ai")
            self.assertEqual(rows[0]["sell_conf"], "0.9")
            self.assertEqual(rows[0]["remain_shares"], "100")

            # D4 开盘卖出剩余 100，新增第二行，买入字段为 "-"
            r4 = run_drill(cfg, {DATES[3]: mk_pred(DATES[3], [
                ("000001-测试", "000001", "测试", "N", 0.99)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            self.assertEqual(r4["sells"], 1)
            frame = PaperLedger(drill, "模型D").to_frame()
            self.assertEqual(len(frame), 2)
            rows = frame.to_dict("records")
            self.assertEqual(rows[1]["sell_seq"], "2")
            self.assertEqual(rows[1]["sell_price"], "11.5")
            self.assertEqual(rows[1]["sell_shares"], "100")
            self.assertEqual(rows[1]["sell_reason"], "ai")
            self.assertEqual(rows[1]["sell_conf"], "0.92")
            self.assertEqual(rows[1]["buy_date"], "-")
            self.assertEqual(rows[1]["buy_price"], "-")
            self.assertEqual(rows[1]["buy_shares"], "-")
            self.assertEqual(rows[1]["remain_shares"], "0")
            self.assertEqual(rows[1]["profit"], "150")
            self.assertEqual(validate_records(frame), [])

    def test_st_filter_and_limit_up_abandon(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            write_stock(
                tmp, "000001-ST股", "000001", "ST股", DATES,
                open_=[10.0, 10.0, 10.0, 10.0],
                high=[10.1, 10.1, 10.1, 10.1],
                low=[9.9, 9.9, 9.9, 9.9],
                close=[10.0, 10.0, 10.0, 10.0],
                st=[True, True, True, True])
            write_stock(
                tmp, "000002-涨停", "000002", "涨停", DATES,
                open_=[10.0, 10.0, 10.0, 10.0],
                high=[10.1, 10.1, 10.1, 10.1],
                low=[9.9, 9.9, 9.9, 9.9],
                close=[10.0, 10.0, 10.0, 10.0],
                olu=[0.0, 1.0, 0.0, 0.0])
            cfg = mk_cfg(tmp)
            drill = tmp / "drill"
            run_drill(cfg, {DATES[0]: mk_pred(DATES[0], [
                ("000001-ST股", "000001", "ST股", "B", 0.99),
                ("000002-涨停", "000002", "涨停", "B", 0.98)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            state = json.loads(drill_state_path(drill, "模型D").read_text(
                encoding="utf-8"))
            # ST 被过滤，只剩涨停股挂单
            self.assertEqual(len(state["pending_buys"]), 1)
            self.assertEqual(state["pending_buys"][0]["src_name"], "000002-涨停")
            # D2 开盘涨停 -> 放弃买入
            r2 = run_drill(cfg, {DATES[1]: mk_pred(DATES[1], [
                ("000001-ST股", "000001", "ST股", "N", 0.99),
                ("000002-涨停", "000002", "涨停", "N", 0.99)])},
                calendar=DATES, model_name="模型D", drill_dir=drill)
            self.assertEqual(r2["buys"], 0)
            self.assertEqual(r2["pending_buys"], 0)
            self.assertEqual(len(PaperLedger(drill, "模型D").all_rows()), 0)


class TestDrillCashPooling(unittest.TestCase):
    def test_weed_out_funds_next_open_buy(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dates = [d.strftime("%Y-%m-%d")
                     for d in pd.bdate_range("2025-01-02", periods=14)]
            a_close = [10.0, 10.0, 9.95, 9.9, 9.85, 9.8, 9.75, 9.7, 9.65,
                       9.6, 9.5, 9.5, 9.5, 9.5]
            write_stock(
                tmp, "000001-甲", "000001", "甲", dates,
                open_=a_close,
                high=[round(v + 0.05, 4) for v in a_close],
                low=[round(v - 0.05, 4) for v in a_close],
                close=a_close)
            b_prices = [9.5] * 14
            write_stock(
                tmp, "000002-乙", "000002", "乙", dates,
                open_=b_prices,
                high=[9.55] * 14,
                low=[9.45] * 14,
                close=b_prices)
            cfg = mk_cfg(tmp)
            cfg["buy"]["cash_pooling"] = 2500.0
            cfg["buy"]["budget"] = 2000.0
            cfg["sell"]["weed_out"] = {"hold_days": 10}
            drill = tmp / "drill"

            def run_day(index: int):
                rows = [("000001-甲", "000001", "甲", "N", 0.5)]
                if index == 0:
                    rows = [("000001-甲", "000001", "甲", "B", 0.95)]
                elif index == 4:
                    rows = [("000002-乙", "000002", "乙", "B", 0.96)]
                elif index == 10:
                    rows = [("000002-乙", "000002", "乙", "B", 0.97)]
                return run_drill(
                    cfg, {dates[index]: mk_pred(dates[index], rows)},
                    calendar=dates, model_name="模型D", drill_dir=drill)

            # D1 挂单，D2 开盘买入甲（2000 元，剩现金 500）
            self.assertEqual(run_day(0)["pending_buys"], 1)
            self.assertEqual(run_day(1)["buys"], 1)
            # D5（持有第 4 天）信号不够 hold_days=10：资金不足也不淘汰，隔日不买
            r5 = run_day(4)
            self.assertEqual(r5["buys"], 0)
            self.assertEqual(r5["pending_buys"], 0)
            self.assertEqual(r5["pending_sells"], 0)
            # D3/D4/D6~D10 继续推进快照
            for index in (2, 3, 5, 6, 7, 8, 9):
                run_day(index)
            # D11（持有第 10 天）浮亏 5%：淘汰甲腾现金，挂次日开盘卖甲买乙
            r11 = run_day(10)
            self.assertEqual(r11["pending_sells"], 1)
            self.assertEqual(r11["pending_buys"], 1)
            state = json.loads(drill_state_path(drill, "模型D").read_text(
                encoding="utf-8"))
            self.assertEqual(state["pending_sells"][0]["reason"], "weed_out")
            self.assertEqual(state["pending_buys"][0]["src_name"],
                             "000002-乙")
            # D12 开盘：先卖甲（weed_out）再买乙
            r12 = run_day(11)
            self.assertEqual(r12["sells"], 1)
            self.assertEqual(r12["buys"], 1)
            frame = PaperLedger(drill, "模型D").to_frame()
            rows = frame.to_dict("records")
            sell_rows = [row for row in rows if row["sell_reason"] == "weed_out"]
            self.assertEqual(len(sell_rows), 1)
            self.assertEqual(sell_rows[0]["code"], "000001.SZ")
            self.assertEqual(sell_rows[0]["sell_date"], dates[11])
            self.assertEqual(sell_rows[0]["sell_price"], "9.5")
            self.assertEqual(sell_rows[0]["sell_shares"], "200")
            self.assertEqual(sell_rows[0]["remain_shares"], "0")
            buy_b = [row for row in rows
                     if row["code"] == "000002.SZ" and row["buy_date"] != "-"]
            self.assertEqual(len(buy_b), 1)
            self.assertEqual(buy_b[0]["buy_date"], dates[11])
            self.assertEqual(buy_b[0]["buy_price"], "9.5")
            self.assertEqual(buy_b[0]["buy_shares"], "200")
            self.assertEqual(validate_records(frame), [])


class TestPredictionFileLoading(unittest.TestCase):
    def test_load_predictions_by_date_and_state_path(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            d = tmp / "pred-20250103"
            d.mkdir()
            from src.prediction.predict import save_predictions_csv
            save_predictions_csv(
                d,
                [{"stem": "000001-测试", "code": "000001", "name": "测试",
                  "pred": "B", "conf": 0.95, "date": DATES[1]}],
                "模型D")
            preds = load_predictions_by_date(tmp)
            self.assertEqual(list(preds), [DATES[1]])
            self.assertEqual(len(preds[DATES[1]]), 1)
            row = preds[DATES[1]].to_dict("records")[0]
            self.assertEqual(row["src_name"], "000001-测试")
            self.assertEqual(row["model"], "模型D")
            self.assertEqual(float(row["conf"]), 0.95)
            self.assertEqual(drill_state_path(tmp, "模型D").name,
                             "模型D-drill-state.json")


class TestDrillRefreshSnapshots(unittest.TestCase):
    def test_refresh_only_updates_open_trade_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            write_stock(
                tmp, "000001-测试", "000001", "测试", DATES,
                open_=[10.0, 10.0, 11.0, 10.5],
                high=[10.1, 10.5, 12.0, 11.0],
                low=[9.9, 9.8, 11.0, 9.4],
                close=[10.0, 10.2, 11.5, 9.5])
            cfg = mk_cfg(tmp)
            drill = tmp / "drill"
            # 模拟当日交易已跑完、记录里还没有 current_price 的旧行
            ledger = PaperLedger(drill, "模型D")
            ledger.add_buy("000001", "测试", DATES[1], 10.0, 200, buy_conf=0.95)
            ledger.save()

            stats = refresh_snapshots(cfg, DATES, model_name="模型D",
                                      as_of=DATES[2])
            self.assertEqual(stats["updated"], 1)
            self.assertEqual(stats["open"], 1)
            row = PaperLedger(drill, "模型D").to_frame().to_dict("records")[0]
            self.assertEqual(row["high_price"], "12")
            self.assertEqual(row["current_price"], "11.5")
            self.assertEqual(row["hold_days"], "2")
            self.assertEqual(row["remain_shares"], "200")
            # 浮盈：(11.5-10)*200
            self.assertEqual(row["profit"], "300")
            self.assertEqual(row["sell_date"], "")
            # 不推进 state、不产生 pending
            self.assertFalse(drill_state_path(drill, "模型D").exists())

    def test_refresh_infers_model_name_from_record_file(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            write_stock(
                tmp, "000001-测试", "000001", "测试", DATES,
                open_=[10.0, 10.0, 10.0, 10.0],
                high=[10.0, 10.0, 10.0, 10.0],
                low=[10.0, 10.0, 10.0, 10.0],
                close=[10.0, 10.0, 10.6, 10.0])
            cfg = mk_cfg(tmp)
            drill = tmp / "drill"
            ledger = PaperLedger(drill, "模型R")
            ledger.add_buy("000001", "测试", DATES[0], 10.0, 100)
            ledger.save()
            stats = refresh_snapshots(cfg, DATES, as_of=DATES[2])
            self.assertEqual(stats["model"], "模型R")
            row = PaperLedger(drill, "模型R").to_frame().to_dict("records")[0]
            self.assertEqual(row["current_price"], "10.6")
            self.assertEqual(row["profit"], "60")


class TestDrillConfig(unittest.TestCase):
    def test_repo_config_has_drill_path(self):
        from src.paper_trading.config import load_paper_config
        cfg = load_paper_config(PROJECT_ROOT / "config" / "paper_trading.json",
                                check_paths=False)
        self.assertIn("drill_path", cfg["record"])
        self.assertEqual(Path(cfg["record"]["drill_path"]).name,
                         "drill_trading")


if __name__ == "__main__":
    unittest.main()
