# -*- coding: utf-8 -*-
"""模拟盘交易单元测试：配置解析 / 数据装载 / 撮合引擎 / 记录导出 / GUI 数据层。

全部用例使用合成数据与临时目录，不依赖 tsai / torch / PySide6 渲染。
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gui.business.chart_model import ChartModel
from src.gui.business.data_store import (
    HOLDING_COLUMN,
    PROFIT_COLUMN,
    DataStore,
)
from src.paper_trading.config import load_paper_config
from src.paper_trading.data import (
    StockData,
    load_calendar,
    load_market,
    load_pool,
    pick_range,
)
from src.paper_trading.engine import (
    REASON_AI,
    REASON_EOD,
    REASON_MAX_DD,
    REASON_MAX_SL,
    REASON_MAX_TP,
    REASON_TIMEOUT,
    REASON_WEED_OUT,
    Engine,
    Trade,
    lot_size,
    run_engine,
    sell_shares,
)
from src.paper_trading.record import (
    FILL_PRICE_COL,
    HOLDING_COL,
    PROFIT_COL,
    TRADE_COL,
    export_records,
)
from src.paper_trading.runner import summarize_result

ITEMS = ["LU", "OLU", "HLU", "LLU", "TR"]


def mk_dates(n: int, start: str = "2025-01-02") -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, periods=n)]


def mk_cfg(**sell_over) -> dict:
    """最小模拟盘配置（测试用，默认阈值放得很宽，避免误触发）。"""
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


def mk_stock(src: str = "000001-测试", dates=None, close=None, open_=None,
             high=None, low=None, olu=None, st=None, first_abs: int = 100,
             first_date: str | None = None, code: str | None = None) -> StockData:
    dates = list(dates or mk_dates(10))
    n = len(dates)
    close = list(close if close is not None else [10.0] * n)
    open_ = list(open_ if open_ is not None else close)
    high = list(high if high is not None else
                [max(o, c) + 0.05 for o, c in zip(open_, close)])
    low = list(low if low is not None else
               [min(o, c) - 0.05 for o, c in zip(open_, close)])
    olu = list(olu if olu is not None else [0.0] * n)
    st = list(st if st is not None else [False] * n)
    abs_idx = list(range(first_abs, first_abs + n))
    code = code or src.split("-")[0]
    name = src.split("-")[1] if "-" in src else src
    return StockData(src, code, name, dates, abs_idx, open_, high, low,
                     close, olu, st, first_date or dates[0])


class TestSellShares(unittest.TestCase):
    def test_lot_size(self):
        self.assertEqual(lot_size("688001"), 200)
        self.assertEqual(lot_size("689001"), 200)
        self.assertEqual(lot_size("000001"), 100)
        self.assertEqual(lot_size("300001"), 100)

    def test_single_lot_sells_all(self):
        # 一手 100 股卖 50% → 不足整手，连带全部卖出
        self.assertEqual(sell_shares(100, 100, 0.5), 100)
        self.assertEqual(sell_shares(200, 200, 0.5), 200)

    def test_round_down_to_lot(self):
        self.assertEqual(sell_shares(300, 100, 0.5), 100)
        self.assertEqual(sell_shares(500, 100, 0.5), 200)

    def test_remainder_below_lot_sells_all(self):
        # 卖出 200 后剩 100（正好一手）→ 保留；剩 50 则一并卖出
        self.assertEqual(sell_shares(200, 100, 1.0), 200)
        self.assertEqual(sell_shares(0, 100, 0.5), 0)


class TestEngineBuy(unittest.TestCase):
    def test_buy_at_next_open(self):
        dates = mk_dates(3)
        st = mk_stock(dates=dates, close=[10.0, 11.0, 12.0],
                      open_=[10.0, 11.0, 12.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, mk_cfg())
        self.assertEqual(len(res.trades), 1)
        trade = res.trades[0]
        self.assertEqual(trade.buy_date, dates[1])
        self.assertEqual(trade.buy_price, 11.0)
        self.assertEqual(trade.shares, 100)
        # 区间末按最后一天收盘价清仓
        self.assertFalse(trade.is_open)
        self.assertAlmostEqual(trade.profit(float("nan")), 100.0)

    def test_top_n_by_confidence(self):
        dates = mk_dates(3)
        market = {}
        sig = {}
        for i, conf in enumerate([0.90, 0.99, 0.92, 0.95, 0.80]):
            st = mk_stock(src=f"00000{i}-股{i}", dates=dates, first_abs=100)
            market[st.src_name] = st
            sig[st.src_name] = ("B", conf)
        res = run_engine(market, dates, dates, {dates[0]: sig}, mk_cfg())
        bought = {t.src_name for t in res.trades}
        self.assertEqual(len(bought), 3)
        self.assertEqual(bought, {"000001-股1", "000002-股2", "000003-股3"})

    def test_low_confidence_skipped(self):
        dates = mk_dates(3)
        st = mk_stock(dates=dates)
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.5)}}, mk_cfg())
        self.assertEqual(res.trades, [])

    def test_limit_up_skipped(self):
        dates = mk_dates(3)
        st = mk_stock(dates=dates, olu=[0.0, 1.0, 0.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, mk_cfg())
        self.assertEqual(res.trades, [])

    def test_max_price_filter(self):
        dates = mk_dates(3)
        st = mk_stock(dates=dates, close=[120.0, 121.0, 122.0],
                      open_=[120.0, 121.0, 122.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, mk_cfg())
        self.assertEqual(res.trades, [])

    def test_st_filter(self):
        dates = mk_dates(3)
        st = mk_stock(dates=dates, st=[True, True, True])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, mk_cfg())
        self.assertEqual(res.trades, [])

    def test_repeat_buy_creates_separate_trades(self):
        dates = mk_dates(4)
        st = mk_stock(dates=dates, close=[10.0, 11.0, 12.0, 13.0],
                      open_=[10.0, 11.0, 12.0, 13.0])
        signals = {dates[0]: {st.src_name: ("B", 0.95)},
                   dates[1]: {st.src_name: ("B", 0.95)}}
        res = run_engine({st.src_name: st}, dates, dates, signals, mk_cfg())
        self.assertEqual(len(res.trades), 2)
        self.assertEqual([t.buy_price for t in res.trades], [11.0, 12.0])
        self.assertEqual([t.shares for t in res.trades], [100, 100])


class TestEngineSell(unittest.TestCase):
    def test_max_stop_loss(self):
        dates = mk_dates(4)
        st = mk_stock(dates=dates, close=[10.0, 10.0, 7.0, 7.5],
                      open_=[10.0, 10.0, 7.0, 7.5],
                      high=[10.0, 10.0, 7.0, 7.5],
                      low=[10.0, 10.0, 7.0, 7.5])
        cfg = mk_cfg(max_stop_loss=-20.0)
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, cfg)
        trade = res.trades[0]
        self.assertEqual(trade.close_reason, REASON_MAX_SL)
        # 当日触发：D2 收盘 -30% 命中，即以 D2 收盘价 7.0 卖出（不等 D3 开盘）
        self.assertEqual(trade.close_date, dates[2])
        self.assertAlmostEqual(trade.sold_amount, 7.0 * 100)
        sells = [f for f in res.fills if f.side == "S"]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0].date, dates[2])
        self.assertAlmostEqual(sells[0].price, 7.0)

    def test_max_stop_loss_not_on_buy_day(self):
        # 买入当天（D1 开盘 10、收盘 7 = -30%）不触发；D2 收盘仍 -30% 才触发
        dates = mk_dates(4)
        st = mk_stock(dates=dates, close=[10.0, 7.0, 7.0, 7.0],
                      open_=[10.0, 10.0, 7.0, 7.0],
                      high=[10.0, 10.0, 7.0, 7.0],
                      low=[10.0, 7.0, 7.0, 7.0])
        cfg = mk_cfg(max_stop_loss=-20.0)
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, cfg)
        trade = res.trades[0]
        self.assertEqual(trade.buy_date, dates[1])
        self.assertEqual(trade.close_reason, REASON_MAX_SL)
        self.assertEqual(trade.close_date, dates[2])
        sells = [f for f in res.fills if f.side == "S"]
        self.assertEqual([f.date for f in sells], [dates[2]])

    def test_same_day_sell_uses_close_not_open(self):
        # 触发日开盘 8.0、收盘 6.5：当日触发必须按收盘价 6.5 成交，不能用开盘价
        dates = mk_dates(4)
        st = mk_stock(dates=dates, close=[10.0, 10.0, 6.5, 6.5],
                      open_=[10.0, 10.0, 8.0, 6.5],
                      high=[10.0, 10.0, 8.0, 6.5],
                      low=[10.0, 10.0, 6.5, 6.5])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}},
                         mk_cfg(max_stop_loss=-20.0))
        trade = res.trades[0]
        self.assertEqual(trade.close_reason, REASON_MAX_SL)
        self.assertEqual(trade.close_date, dates[2])
        self.assertAlmostEqual(trade.sold_amount, 6.5 * 100)
        sells = [f for f in res.fills if f.side == "S"]
        self.assertAlmostEqual(sells[0].price, 6.5)

    def test_same_day_sell_ignores_open_limit_down(self):
        # 触发日开盘跌停（OLU=-1）：当日触发的卖出按收盘价成交，不进挂起队列，
        # 次日不再补卖
        dates = mk_dates(4)
        st = mk_stock(dates=dates, close=[10.0, 10.0, 7.0, 7.0],
                      open_=[10.0, 10.0, 7.0, 7.0],
                      high=[10.0, 10.0, 7.0, 7.0],
                      low=[10.0, 10.0, 7.0, 7.0],
                      olu=[0.0, 0.0, -1.0, -1.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}},
                         mk_cfg(max_stop_loss=-20.0))
        trade = res.trades[0]
        self.assertEqual(trade.close_date, dates[2])
        sells = [f for f in res.fills if f.side == "S"]
        self.assertEqual([(f.date, f.shares) for f in sells], [(dates[2], 100)])

    def test_same_day_sell_on_last_trade_date(self):
        # 区间最后一个交易日收盘触发：当日收盘价成交，原因仍记 max_stop_loss
        # （不是区间末清仓 eod_close）
        dates = mk_dates(3)
        st = mk_stock(dates=dates, close=[10.0, 10.0, 7.0],
                      open_=[10.0, 10.0, 8.0],
                      high=[10.0, 10.0, 8.0],
                      low=[10.0, 10.0, 7.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}},
                         mk_cfg(max_stop_loss=-20.0))
        trade = res.trades[0]
        self.assertEqual(trade.close_reason, REASON_MAX_SL)
        self.assertEqual(trade.close_date, dates[2])
        self.assertAlmostEqual(trade.sold_amount, 7.0 * 100)
        sells = [f for f in res.fills if f.side == "S"]
        self.assertEqual(len(sells), 1)

    def test_take_profit_still_next_open(self):
        # 最大止盈不改为当日触发：D2 收盘 +20% 命中，D3 开盘价 12.5 成交
        dates = mk_dates(4)
        st = mk_stock(dates=dates, close=[10.0, 10.0, 12.0, 12.5],
                      open_=[10.0, 10.0, 12.0, 12.5],
                      high=[10.0, 10.0, 12.0, 12.5],
                      low=[10.0, 10.0, 12.0, 12.5])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}},
                         mk_cfg(max_take_profit=10.0))
        trade = res.trades[0]
        self.assertEqual(trade.close_reason, REASON_MAX_TP)
        self.assertEqual(trade.close_date, dates[3])
        sells = [f for f in res.fills if f.side == "S"]
        self.assertEqual([(f.date, f.price) for f in sells], [(dates[3], 12.5)])

    def test_max_drawdown_last_level_clears(self):
        # 持仓期最高 12，D2 收盘 8：(8-12)/8 = -50%，-10/-20/-30 三档全满足，
        # 单日只执行最深一档（最后一档）→ 当日收盘价 8.0 清仓，不累计减仓
        dates = mk_dates(4)
        st = mk_stock(dates=dates, close=[10.0, 12.0, 8.0, 8.0],
                      open_=[10.0, 12.0, 8.0, 8.0],
                      high=[10.0, 12.0, 8.0, 8.0],
                      low=[10.0, 12.0, 8.0, 8.0])
        cfg = mk_cfg(max_drawdown=[-10.0, -20.0, -30.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, cfg)
        trade = res.trades[0]
        self.assertEqual(trade.close_reason, REASON_MAX_DD)
        self.assertEqual(trade.close_date, dates[2])
        sells = [f for f in res.fills if f.side == "S"]
        self.assertEqual(len(sells), 1)
        self.assertAlmostEqual(trade.sold_amount, 8.0 * 100)

    def test_max_drawdown_not_on_buy_day(self):
        # 买入当天：最高 10、收盘 8.5 → 回落 -17.6% 命中 -10 档，但买入当天不触发；
        # 次日（D2）收盘仍是 8.5，才当日触发并以 D2 收盘价成交
        dates = mk_dates(4)
        st = mk_stock(dates=dates, close=[10.0, 8.5, 8.5, 8.5],
                      open_=[10.0, 10.0, 8.5, 8.5],
                      high=[10.0, 10.0, 10.0, 10.0],
                      low=[10.0, 8.5, 8.5, 8.5])
        cfg = mk_cfg(max_drawdown=[-10.0, -20.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, cfg)
        trade = res.trades[0]
        self.assertEqual(trade.buy_date, dates[1])
        self.assertEqual(trade.close_reason, REASON_MAX_DD)
        self.assertEqual(trade.close_date, dates[2])
        # 买入当天不判定 → 档位未被消费，次日命中第 1 档后才推进到 1
        self.assertEqual(trade.dd_stage, 1)
        sells = [f for f in res.fills if f.side == "S"]
        self.assertEqual([(f.date, f.price) for f in sells], [(dates[2], 8.5)])

    def test_same_day_drawdown_partial_then_clear(self):
        # 多手持仓：中间档当日收盘价卖一半，次日最后一档当日收盘价清仓
        dates = mk_dates(5)
        st = mk_stock(src="688001-科创", dates=dates,
                      close=[10.0, 12.0, 10.5, 9.0, 9.0],
                      open_=[10.0, 10.0, 10.5, 9.0, 9.0],
                      high=[10.0, 12.0, 11.0, 10.0, 9.0],
                      low=[10.0, 10.0, 10.0, 9.0, 9.0])
        cfg = mk_cfg(max_drawdown=[-10.0, -20.0])
        engine = Engine({st.src_name: st}, dates, dates, {}, cfg)
        trade = Trade(1, st.src_name, st.code, st.name, dates[0], 10.0, 400, 400)
        engine._trades.append(trade)

        # D2 收盘 10.5：(10.5-12)/10.5 = -14.3% → 第 1 档，当日卖一半
        engine._decide_sells(dates[2], dates[3])
        self.assertEqual(trade.dd_stage, 1)
        self.assertEqual(trade.remaining, 200)

        # D3 收盘 9.0：(9-12)/9 = -33.3% → 最后一档，当日清仓剩余
        engine._decide_sells(dates[3], dates[4])
        self.assertEqual(trade.dd_stage, 2)
        self.assertFalse(trade.is_open)
        self.assertEqual(trade.close_reason, REASON_MAX_DD)
        sells = [(f.date, f.price, f.shares) for f in engine.result.fills
                 if f.side == "S"]
        self.assertEqual(sells, [(dates[2], 10.5, 200), (dates[3], 9.0, 200)])

    def test_max_drawdown_mid_level_clears_single_lot(self):
        # 一手无法拆半：中间档 -10 触发时直接清仓（与卖出标签规则一致）
        dates = mk_dates(5)
        st = mk_stock(dates=dates, close=[10.0, 12.0, 10.5, 10.5, 10.5],
                      open_=[10.0, 10.0, 12.0, 10.5, 10.5],
                      high=[10.0, 12.0, 12.0, 10.5, 10.5],
                      low=[10.0, 10.0, 10.5, 10.5, 10.5])
        cfg = mk_cfg(max_drawdown=[-10.0, -20.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, cfg)
        trade = res.trades[0]
        # D2 收盘 10.5：(10.5-12)/10.5 = -14.3% → 中间档 → 一手全卖 → 当日收盘价成交
        self.assertEqual(trade.close_reason, REASON_MAX_DD)
        self.assertEqual(trade.close_date, dates[2])
        self.assertEqual(trade.dd_stage, 1)
        sells = [f for f in res.fills if f.side == "S"]
        self.assertEqual([f.shares for f in sells], [100])
        self.assertAlmostEqual(sells[0].price, 10.5)

    def test_max_drawdown_deepest_level_consumes_shallower(self):
        # (8-12)/8 = -50% 同时满足 -10 / -20 两档：只执行最深档（清仓），
        # 且两档一并标记为已消费（dd_stage=2），后续不再重复判定
        dates = mk_dates(4)
        st = mk_stock(dates=dates, close=[10.0, 12.0, 8.0, 8.0],
                      open_=[10.0, 12.0, 8.0, 8.0],
                      high=[10.0, 12.0, 8.0, 8.0],
                      low=[10.0, 12.0, 8.0, 8.0])
        cfg = mk_cfg(max_drawdown=[-10.0, -20.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, cfg)
        trade = res.trades[0]
        self.assertEqual(trade.dd_stage, 2)
        self.assertEqual(trade.close_reason, REASON_MAX_DD)
        self.assertEqual(trade.close_date, dates[2])
        sells = [f for f in res.fills if f.side == "S"]
        self.assertEqual([f.shares for f in sells], [100])

    def test_max_drawdown_partial_when_multiple_lots(self):
        # 多手持仓（4 手 400 股）时：中间档卖一半，最后一档清仓剩余
        dates = mk_dates(4)
        st = mk_stock(src="688001-科创", dates=dates,
                      close=[10.0, 12.0, 10.5, 9.0],
                      open_=[10.0, 10.0, 10.5, 9.0],
                      high=[10.0, 12.0, 11.0, 10.0],
                      low=[10.0, 10.0, 10.0, 9.0])
        cfg = mk_cfg(max_drawdown=[-10.0, -20.0])
        engine = Engine({st.src_name: st}, dates, dates, {}, cfg)
        trade = Trade(1, st.src_name, st.code, st.name, dates[0], 10.0, 400, 400)
        # D2 收盘 10.5：(10.5-12)/10.5 = -14.3% → 中间档卖一半（200 股）
        reason, shares = engine._drawdown_decision(trade, st, 0, 2, 10.5)
        self.assertEqual(reason, REASON_MAX_DD)
        self.assertEqual(shares, 200)
        self.assertEqual(trade.dd_stage, 1)
        # D3 收盘 9.0：(9-12)/9 = -33.3% → 最后一档 → 剩余全部清仓
        trade.remaining = 200
        reason, shares = engine._drawdown_decision(trade, st, 0, 3, 9.0)
        self.assertEqual(reason, REASON_MAX_DD)
        self.assertEqual(shares, 200)
        self.assertEqual(trade.dd_stage, 2)

    def test_max_drawdown_stage_not_repeated_after_rebound(self):
        # -10 档已消费后，反弹创新高再回落：当日收盘 11.5、买入价 10、持仓最高 13 →
        # (11.5-13)/10 = -15%，未达 -20 档，不再触发
        dates = mk_dates(5)
        st = mk_stock(src="688001-科创", dates=dates,
                      close=[10.0, 12.0, 13.0, 13.0, 11.5],
                      open_=[10.0, 10.0, 12.0, 13.0, 13.0],
                      high=[10.0, 12.0, 13.0, 13.0, 11.5],
                      low=[10.0, 10.0, 12.0, 13.0, 11.5])
        cfg = mk_cfg(max_drawdown=[-10.0, -20.0])
        engine = Engine({st.src_name: st}, dates, dates, {}, cfg)
        trade = Trade(1, st.src_name, st.code, st.name, dates[0], 10.0, 400, 200)
        trade.dd_stage = 1
        reason, shares = engine._drawdown_decision(trade, st, 0, 4, 11.5)
        self.assertIsNone(reason)
        self.assertEqual(shares, 0)
        self.assertEqual(trade.dd_stage, 1)

    def test_drawdown_uses_buy_price_denominator(self):
        # 分母为买入成交价 B：买入 10，持仓期最高 13，当日收盘 11.5 →
        # (11.5-13)/10 = -15%（收盘价口径 -13.0% 不会命中 -15 档）
        dates = mk_dates(3)
        st = mk_stock(src="688001-科创", dates=dates,
                      close=[10.0, 13.0, 11.5],
                      open_=[10.0, 10.0, 13.0],
                      high=[10.0, 13.0, 11.5],
                      low=[10.0, 10.0, 11.5])
        cfg = mk_cfg(max_drawdown=[-12.0, -15.0])
        engine = Engine({st.src_name: st}, dates, dates, {}, cfg)
        trade = Trade(1, st.src_name, st.code, st.name, dates[0], 10.0, 400, 400)
        reason, shares = engine._drawdown_decision(trade, st, 0, 2, 11.5)
        self.assertEqual(reason, REASON_MAX_DD)
        # -15% 同时命中 -12 / -15 两档：单日只执行最深一档（最后一档，清仓）
        self.assertEqual(shares, 400)
        self.assertEqual(trade.dd_stage, 2)

    def test_timeout_uses_hold_days(self):
        dates = mk_dates(4)
        st = mk_stock(dates=dates)
        cfg = mk_cfg(timeout=2)
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, cfg)
        trade = res.trades[0]
        self.assertEqual(trade.close_date, dates[3])
        self.assertEqual(trade.close_reason, REASON_TIMEOUT)

    def test_ai_sell_fifo_only_first_trade(self):
        dates = mk_dates(6)
        st = mk_stock(dates=dates)
        signals = {dates[0]: {st.src_name: ("B", 0.95)},
                   dates[1]: {st.src_name: ("B", 0.95)},
                   dates[2]: {st.src_name: ("T", 0.95)}}
        res = run_engine({st.src_name: st}, dates, dates, signals, mk_cfg())
        self.assertEqual(len(res.trades), 2)
        first, second = res.trades
        # 第一笔被 T 信号（FIFO）卖出并清仓（一手不足整手 → 全部卖出）
        self.assertFalse(first.is_open)
        self.assertEqual(first.close_reason, REASON_AI)
        # 第二笔不受影响，直到区间末收盘价清仓
        self.assertEqual(second.close_reason, REASON_EOD)

    def test_limit_down_delays_sell(self):
        dates = mk_dates(5)
        st = mk_stock(dates=dates, close=[10.0, 10.0, 12.0, 12.0, 12.0],
                      open_=[10.0, 10.0, 12.0, 12.0, 12.0],
                      high=[10.0, 10.0, 12.0, 12.0, 12.0],
                      low=[10.0, 10.0, 12.0, 12.0, 12.0],
                      olu=[0.0, 0.0, 0.0, -1.0, 0.0])
        cfg = mk_cfg(max_take_profit=10.0)
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, cfg)
        trade = res.trades[0]
        # D2 触发最大止盈 → D3 跌停无法卖出 → D4 开盘成交
        self.assertEqual(trade.close_date, dates[4])
        self.assertEqual(trade.close_reason, REASON_MAX_TP)

    def test_eod_close_uses_last_close(self):
        dates = mk_dates(3)
        st = mk_stock(dates=dates, close=[10.0, 10.0, 13.0],
                      open_=[10.0, 11.0, 13.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, mk_cfg())
        trade = res.trades[0]
        self.assertEqual(trade.close_reason, REASON_EOD)
        self.assertAlmostEqual(trade.sold_amount, 13.0 * 100)
        self.assertAlmostEqual(trade.profit(float("nan")), 200.0)

    def test_daily_snapshot_keeps_final_profit(self):
        dates = mk_dates(3)
        st = mk_stock(dates=dates, close=[10.0, 10.0, 13.0],
                      open_=[10.0, 11.0, 13.0])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}}, mk_cfg())
        last = res.trade_dates[-1]
        self.assertAlmostEqual(res.daily_profit[last][st.src_name], 200.0)
        self.assertEqual(res.daily_holdings[last].get(st.src_name, 0), 0)


class TestEngineCashConstraint(unittest.TestCase):
    def _cfg(self, cash: float) -> dict:
        cfg = mk_cfg()
        cfg["buy"]["budget"] = 2000.0
        cfg["buy"]["cash_pooling"] = cash
        cfg["sell"]["weed_out"] = {"hold_days": 10}
        return cfg

    def test_cash_pooling_limits_buys(self):
        dates = mk_dates(3)
        market = {}
        sig = {}
        for i, conf in enumerate([0.99, 0.98, 0.97]):
            st = mk_stock(src=f"00000{i}-股{i}", dates=dates,
                          close=[10.0] * 3, open_=[10.0] * 3)
            market[st.src_name] = st
            sig[st.src_name] = ("B", conf)
        # 资金池 2500、单笔 2000：当天只能买 1 笔（无持仓可淘汰）
        res = run_engine(market, dates, dates, {dates[0]: sig},
                         self._cfg(2500.0))
        self.assertEqual(len(res.trades), 1)
        self.assertEqual(res.trades[0].src_name, "000000-股0")

    def test_weed_out_funds_new_buy(self):
        dates = mk_dates(14)
        a_close = [10.0, 10.0, 9.95, 9.9, 9.85, 9.8, 9.75, 9.7, 9.65, 9.6,
                   9.5, 9.5, 9.5, 9.5]
        a = mk_stock(src="000001-甲", dates=dates, close=a_close,
                     open_=a_close)
        b_close = [9.5] * 14
        b = mk_stock(src="000002-乙", dates=dates, close=b_close,
                     open_=b_close)
        market = {a.src_name: a, b.src_name: b}
        signals = {
            dates[0]: {a.src_name: ("B", 0.95)},
            # 持有第 4 天：不满足 weed_out.hold_days=10 -> 资金不足放弃
            dates[4]: {b.src_name: ("B", 0.96)},
            # 持有第 10 天：满足 -> 淘汰甲，次日开盘卖甲买乙
            dates[10]: {b.src_name: ("B", 0.97)},
        }
        res = run_engine(market, dates, dates, signals, self._cfg(2500.0))
        weed_sells = [f for f in res.fills
                      if f.side == "S" and f.reason == REASON_WEED_OUT]
        self.assertEqual(len(weed_sells), 1)
        self.assertEqual(weed_sells[0].date, dates[11])
        self.assertEqual(weed_sells[0].src_name, a.src_name)
        buys_b = [f for f in res.fills
                  if f.side == "B" and f.src_name == b.src_name]
        self.assertEqual(len(buys_b), 1)
        self.assertEqual(buys_b[0].date, dates[11])
        self.assertEqual(len(res.trades), 2)
        trade_a = next(t for t in res.trades if t.src_name == a.src_name)
        self.assertEqual(trade_a.close_reason, REASON_WEED_OUT)


class TestSummarize(unittest.TestCase):
    def test_summary_fields(self):
        dates = mk_dates(4)
        st = mk_stock(dates=dates, close=[10.0, 10.0, 12.0, 12.5],
                      open_=[10.0, 10.0, 12.0, 12.5])
        res = run_engine({st.src_name: st}, dates, dates,
                         {dates[0]: {st.src_name: ("B", 0.95)}},
                         mk_cfg(max_take_profit=5.0))
        stats = summarize_result(res, {st.src_name: st})
        self.assertEqual(stats["trades"], 1)
        self.assertEqual(stats["closed"], 1)
        self.assertEqual(stats["wins"], 1)
        self.assertAlmostEqual(stats["profit"], (12.5 - 10.0) * 100)
        self.assertAlmostEqual(stats["cost"], 10.0 * 100)
        self.assertGreater(stats["peak_exposure"], 0.0)
        self.assertIsNotNone(stats["exposure_return"])
        self.assertEqual(stats["start"], dates[0])
        self.assertEqual(stats["end"], dates[-1])


class TestConfig(unittest.TestCase):
    def _write(self, tmp: Path, payload: dict) -> Path:
        path = tmp / "paper_trading.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def _base(self) -> dict:
        return {
            "buy": {"short_selling": False,
                    "AI": {"label": "B", "less_confidence": 0.9, "top": 3},
                    "prohibitions": {"max_price": 100, "ST": True, "new": True}},
            "sell": {"timeout": 40, "max_drawdown": [-10, -20],
                     "max_take_profit": 50, "max_stop_loss": -20,
                     "AI": {"label": "T", "less_confidence": 0.9, "mount": 0.5}},
            "record": {"models": "m", "dataset": "d", "preprocessed": "p",
                       "days": 90,
                       "share": {"path": "s", "item": ["日期", "收盘价"]}},
            "output": "out",
        }

    def test_cash_pooling_and_weed_out_parse(self):
        payload = self._base()
        payload["buy"]["cash_pooling"] = 100000
        payload["sell"]["weed_out"] = {"hold_days": 10}
        with tempfile.TemporaryDirectory() as td:
            cfg = load_paper_config(self._write(Path(td), payload),
                                    check_paths=False)
        self.assertEqual(cfg["buy"]["cash_pooling"], 100000.0)
        self.assertEqual(cfg["sell"]["weed_out"], {"hold_days": 10})

    def test_cash_pooling_default_none(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = load_paper_config(self._write(Path(td), self._base()),
                                    check_paths=False)
        self.assertIsNone(cfg["buy"]["cash_pooling"])
        self.assertEqual(cfg["sell"]["weed_out"], {"hold_days": None})

    def test_cash_pooling_invalid(self):
        payload = self._base()
        payload["buy"]["cash_pooling"] = 0
        with tempfile.TemporaryDirectory() as td:
            path = self._write(Path(td), payload)
            with self.assertRaises(ValueError):
                load_paper_config(path, check_paths=False)

    def test_weed_out_hold_days_invalid(self):
        payload = self._base()
        payload["sell"]["weed_out"] = {"hold_days": 0}
        with tempfile.TemporaryDirectory() as td:
            path = self._write(Path(td), payload)
            with self.assertRaises(ValueError):
                load_paper_config(path, check_paths=False)

    def test_repo_config_cash_pooling(self):
        cfg = load_paper_config(PROJECT_ROOT / "config" / "paper_trading.json",
                                check_paths=False)
        self.assertEqual(cfg["buy"]["cash_pooling"], 50000.0)
        self.assertEqual(cfg["sell"]["weed_out"], {"hold_days": 10})

    def test_parse_ok(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_paper_config(self._write(tmp, self._base()),
                                    check_paths=False)
        self.assertEqual(cfg["buy"]["top"], 3)
        self.assertTrue(cfg["buy"]["avoid_st"])
        self.assertTrue(cfg["buy"]["avoid_new"])
        self.assertEqual(cfg["buy"]["new_days"], 60)
        self.assertEqual(cfg["sell"]["mount"], 0.5)
        self.assertEqual(cfg["sell"]["max_drawdown"], [-10.0, -20.0])
        self.assertNotIn("window", cfg["sell"])
        self.assertEqual(cfg["record"]["days"], 90)
        self.assertEqual(cfg["record"]["share_item"], ["日期", "收盘价"])

    def test_short_selling_rejected(self):
        payload = self._base()
        payload["buy"]["short_selling"] = True
        with tempfile.TemporaryDirectory() as td:
            path = self._write(Path(td), payload)
            with self.assertRaises(NotImplementedError):
                load_paper_config(path, check_paths=False)

    def test_invalid_mount(self):
        payload = self._base()
        payload["sell"]["AI"]["mount"] = 1.5
        with tempfile.TemporaryDirectory() as td:
            path = self._write(Path(td), payload)
            with self.assertRaises(ValueError):
                load_paper_config(path, check_paths=False)

    def test_deprecated_window_fields_rejected(self):
        for key in ("window", "win_take_profit", "win_stop_loss"):
            payload = self._base()
            payload["sell"][key] = -8
            with tempfile.TemporaryDirectory() as td:
                path = self._write(Path(td), payload)
                with self.assertRaises(ValueError):
                    load_paper_config(path, check_paths=False)

    def test_max_drawdown_must_be_negative(self):
        payload = self._base()
        payload["sell"]["max_drawdown"] = [10, -20]
        with tempfile.TemporaryDirectory() as td:
            path = self._write(Path(td), payload)
            with self.assertRaises(ValueError):
                load_paper_config(path, check_paths=False)

    def test_max_drawdown_must_be_strictly_decreasing(self):
        payload = self._base()
        payload["sell"]["max_drawdown"] = [-10, -10]
        with tempfile.TemporaryDirectory() as td:
            path = self._write(Path(td), payload)
            with self.assertRaises(ValueError):
                load_paper_config(path, check_paths=False)

    def test_max_drawdown_empty_disables_ladder(self):
        payload = self._base()
        payload["sell"]["max_drawdown"] = []
        with tempfile.TemporaryDirectory() as td:
            path = self._write(Path(td), payload)
            cfg = load_paper_config(path, check_paths=False)
        self.assertEqual(cfg["sell"]["max_drawdown"], [])

    def test_repo_config_loads(self):
        cfg = load_paper_config(PROJECT_ROOT / "config" / "paper_trading.json",
                                check_paths=False)
        self.assertIn("preprocessed", cfg["record"])
        self.assertEqual(cfg["sell"]["max_drawdown"], [-10.0, -15.0, -20.0])


class TestData(unittest.TestCase):
    def _build(self, tmp: Path, n: int = 8):
        dataset = tmp / "dataset"
        preprocessed = tmp / "preprocessed"
        share = tmp / "share"
        for p in (dataset, preprocessed, share):
            p.mkdir(parents=True, exist_ok=True)
        src = "000001-测试"
        (dataset / src).mkdir(parents=True, exist_ok=True)
        dates = mk_dates(n)
        idx = np.arange(n)
        pd.DataFrame({
            "日期": dates,
            "收盘价": 10.0 + idx,
            "是否ST": ["否"] * n,
            "OLU": [0.0] * n,
            "LU": [0.1] * n,
            "HLU": [-0.1] * n,
            "LLU": [0.1] * n,
            "TR": [1.0] * n,
            "峰值标签": ["N"] * n,
        }).to_csv(preprocessed / f"{src}.csv", index=False, encoding="utf-8-sig")
        # share 文件名故意用半角名称，验证按代码匹配；
        # share 价格刻意与 preprocessed 不同（模拟复权 / 未复权差异），
        # 验证成交与窗口统一采用 share 原始价。
        pd.DataFrame({
            "日期": dates,
            "代码": ["000001"] * n,
            "名称": ["测试"] * n,
            "开盘价": 20.0 + idx,
            "最高价": 20.5 + idx,
            "最低价": 19.5 + idx,
            "收盘价": 20.0 + idx,
            "成交量": [1000] * n,
        }).to_csv(share / "000001-测试.csv", index=False, encoding="utf-8-sig")
        return dataset, preprocessed, share, src, dates

    def test_calendar_and_range(self):
        with tempfile.TemporaryDirectory() as td:
            dataset, preprocessed, _, _, dates = self._build(Path(td))
            pool = load_pool(dataset)
            self.assertEqual(pool, ["000001-测试"])
            calendar = load_calendar(pool, preprocessed)
            self.assertEqual(calendar, dates)
            warm, trade = pick_range(calendar, days=3, warmup=2, seed=42)
            self.assertEqual(len(warm), 2)
            self.assertEqual(len(trade), 3)
            self.assertEqual(warm + trade, dates[0:5])

    def test_pick_range_insufficient(self):
        with self.assertRaises(ValueError):
            pick_range(mk_dates(3), days=10, warmup=1)

    def test_load_market_keeps_slice(self):
        with tempfile.TemporaryDirectory() as td:
            dataset, preprocessed, share, src, dates = self._build(Path(td))
            pool = load_pool(dataset)
            warm, trade = pick_range(dates, days=4, warmup=2, seed=42)
            market = load_market(pool, preprocessed, share, ITEMS,
                                 keep_dates=warm + trade)
            st = market[src]
            self.assertEqual(st.dates, warm + trade)
            self.assertEqual(st.abs_idx[0], 0)
            self.assertEqual(st.code, "000001")
            self.assertEqual(st.name, "测试")
            # 开高低收统一来自 share（原始价），不用 preprocessed 的复权收盘价
            self.assertAlmostEqual(st.open[0], 20.0)
            self.assertAlmostEqual(st.high[0], 20.5)
            self.assertAlmostEqual(st.low[0], 19.5)
            self.assertAlmostEqual(st.close[0], 20.0)


class TestRecord(unittest.TestCase):
    def test_export_csv(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            share = tmp / "share"
            share.mkdir()
            dates = mk_dates(4)
            st = mk_stock(dates=dates, close=[10.0, 11.0, 12.0, 12.5],
                          open_=[10.0, 11.0, 12.0, 12.5])
            pd.DataFrame({
                "日期": dates,
                "代码": [st.code] * 4,
                "名称": [st.name] * 4,
                "开盘价": st.open,
                "最高价": st.high,
                "最低价": st.low,
                "收盘价": st.close,
                "成交量": [1000] * 4,
            }).to_csv(share / f"{st.src_name}.csv", index=False,
                      encoding="utf-8-sig")
            res = run_engine({st.src_name: st}, dates, dates,
                             {dates[0]: {st.src_name: ("B", 0.95)}},
                             mk_cfg(max_take_profit=5.0))
            out_dir, files = export_records(
                res, {st.src_name: st}, tmp / "out", "模型A", share)
            self.assertTrue(out_dir.name.startswith("模型A-"))
            self.assertEqual(len(files), 1)
            self.assertTrue(files[0].name.endswith("-paper-trading.csv"))
            df = pd.read_csv(files[0], encoding="utf-8-sig")
            for col in (TRADE_COL, FILL_PRICE_COL, HOLDING_COL, PROFIT_COL):
                self.assertIn(col, df.columns)
            marks = [m for m in df[TRADE_COL].dropna().tolist() if m]
            self.assertIn("B", marks)
            self.assertIn("S", marks)
            self.assertGreater(float(df[PROFIT_COL].iloc[-1]), 0.0)


class TestGuiLayout(unittest.TestCase):
    def test_paper_trading_layout(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "测试-paper-trading.csv"
            dates = mk_dates(5)
            pd.DataFrame({
                "日期": dates,
                "代码": ["000001"] * 5,
                "名称": ["测试"] * 5,
                "开盘价": [10.0, 11.0, 12.0, 13.0, 14.0],
                "最高价": [10.5, 11.5, 12.5, 13.5, 14.5],
                "最低价": [9.5, 10.5, 11.5, 12.5, 13.5],
                "收盘价": [10.2, 11.2, 12.2, 13.2, 14.2],
                "交易": ["", "B", "", "S", ""],
                "成交价": [np.nan, 11.0, np.nan, 13.0, np.nan],
                "持仓股票数目": [0, 100, 100, 0, 0],
                "利润": [0.0, 20.0, 120.0, 200.0, 200.0],
            }).to_csv(path, index=False, encoding="utf-8-sig")

            store = DataStore()
            store.load_file(path)
            self.assertTrue(store.is_paper_trading)
            self.assertTrue(store.has_ohlc)
            ohlc = store.get_ohlc()
            self.assertEqual(len(ohlc), 4)
            self.assertAlmostEqual(float(ohlc[1][0]), 10.5)
            marks = store.get_trade_marks()
            self.assertEqual(list(marks), ["", "B", "", "S", ""])

            model = ChartModel(store)
            model.load_paper_layout()
            self.assertGreaterEqual(len(model.sub_wins), 2)
            candle = model.sub_wins[0]
            self.assertEqual(candle.kind, "candle")
            bar = model.sub_wins[1]
            self.assertEqual(bar.kind, "bar")
            columns = {(s.column, s.side) for s in bar.series}
            self.assertIn((HOLDING_COLUMN, "left"), columns)
            self.assertIn((PROFIT_COLUMN, "right"), columns)


if __name__ == "__main__":
    unittest.main()
