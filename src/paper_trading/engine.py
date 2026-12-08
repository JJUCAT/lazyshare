# -*- coding: utf-8 -*-
"""模拟盘交易引擎：交易日循环 + 单笔交易账本 + 买卖撮合。

规则见 paper_trading.md，要点：
    - K 日收盘后产生指令，K+1 日开盘价成交；
    - 资金无限，不做现金约束；
    - 每笔买入独立成一个 Trade，成本 / 买入日 / 收益分别记录；
    - 止盈 / 止损 / 超时都只看该笔自己的买入价、买入日与持仓窗口；
    - 卖出标签按 FIFO 只作用于该股最早的一笔未平仓交易，按剩余股数减仓；
    - 开盘涨停放弃买入，开盘跌停卖出指令挂起、逐日重试；
    - 交易区间最后一个交易日：未平仓交易按当日收盘价清仓。

本模块只依赖 math，不依赖 pandas / torch，便于单元测试。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from src.paper_trading.config import LIMIT_TOL, PRICE_EPS

# 一手股数：科创板 200 股，其余 100 股
LOT_STAR = 200
LOT_MAIN = 100
_STAR_PREFIXES = ("688", "689")

# 卖出原因
REASON_TIMEOUT = "timeout"
REASON_MAX_TP = "max_take_profit"
REASON_MAX_SL = "max_stop_loss"
REASON_WIN_TP = "win_take_profit"
REASON_WIN_SL = "win_stop_loss"
REASON_AI = "ai"
REASON_EOD = "eod_close"


def lot_size(code: str) -> int:
    """按代码判断一手股数（科创板 200，其余 100）。"""
    return LOT_STAR if str(code).strip()[:3] in _STAR_PREFIXES else LOT_MAIN


def sell_shares(remaining: int, lot: int, mount: float) -> int:
    """按 mount 比例计算减仓股数（整手向下取整）。

    - 结果不足 1 手：连带卖出全部剩余（paper_trading.md 卖出策略第 4 条）；
    - 卖出后剩余不足 1 手：剩余一并卖出。
    """
    remaining = int(remaining)
    if remaining <= 0:
        return 0
    raw = int(math.floor(remaining * float(mount) + 1e-9))
    shares = (raw // lot) * lot
    if shares < lot:
        return remaining
    if remaining - shares < lot:
        return remaining
    return shares


def _finite(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


@dataclass
class Trade:
    """单笔交易（一次买入 + 若干次卖出）。"""

    trade_id: int
    src_name: str
    code: str
    name: str
    buy_date: str
    buy_price: float
    shares: int
    remaining: int
    sold_amount: float = 0.0
    close_date: str = ""
    close_reason: str = ""

    @property
    def is_open(self) -> bool:
        return self.remaining > 0

    def cost(self) -> float:
        return self.buy_price * self.shares

    def profit(self, last_close: float) -> float:
        """单笔利润 = 已卖金额 + 剩余股数 x 当前收盘价 - 成本（不含手续费）。"""
        price = last_close if _finite(last_close) else self.buy_price
        return self.sold_amount + self.remaining * price - self.cost()


@dataclass
class Fill:
    """一条成交记录（用于记录导出与测试断言）。"""

    date: str
    src_name: str
    code: str
    name: str
    side: str            # "B" / "S"
    price: float
    shares: int
    trade_id: int
    reason: str = ""


@dataclass
class Order:
    """待次日开盘执行的指令。"""

    kind: str            # "buy" / "sell"
    src_name: str
    decision_date: str
    trade_id: int = -1
    shares: int = 0
    reason: str = ""


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    # {日期: {源名: 持仓股数}} / {日期: {源名: 该股当日全部单笔利润之和}}
    daily_holdings: dict[str, dict[str, int]] = field(default_factory=dict)
    daily_profit: dict[str, dict[str, float]] = field(default_factory=dict)
    trade_dates: list[str] = field(default_factory=list)


class Engine:
    """交易日循环引擎。"""

    def __init__(self, market: dict, calendar: list[str],
                 trade_dates: list[str], signals: dict, cfg: dict):
        self.market = market
        self.calendar = list(calendar)
        self.trade_dates = list(trade_dates)
        self.trade_set = set(trade_dates)
        self.signals = signals or {}
        self.buy_cfg = cfg["buy"]
        self.sell_cfg = cfg["sell"]
        self.result = BacktestResult(trade_dates=list(trade_dates))
        self._trades: list[Trade] = []
        self._pending: list[Order] = []
        self._next_id = 0
        self._market_earliest = min(
            (st.first_date for st in market.values() if st.dates), default="")

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def run(self) -> BacktestResult:
        dates = self.calendar
        for i, date in enumerate(dates):
            self._execute_open(date)
            if date in self.trade_set:
                self._decide_close(date, dates[i + 1] if i + 1 < len(dates) else None)
                self._snapshot(date)
        self._close_at_end()
        return self.result

    # ------------------------------------------------------------------
    # 开盘执行（K+1 日）
    # ------------------------------------------------------------------
    def _execute_open(self, date: str) -> None:
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        for order in pending:
            st = self.market.get(order.src_name)
            if st is None or not st.has(date):
                # 停牌 / 无行情：买单放弃，卖单挂起
                if order.kind == "sell":
                    self._pending.append(order)
                else:
                    logging.debug("%s %s 无行情，放弃买入", date, order.src_name)
                continue
            olu = st.value(st.olu, date)
            price = st.value(st.open, date)
            if order.kind == "buy":
                if _finite(olu) and olu >= LIMIT_TOL:
                    logging.debug("%s %s 开盘涨停，放弃买入", date, order.src_name)
                    continue
                if not _finite(price) or price <= 0:
                    continue
                self._open_trade(order, st, date, price)
            else:
                if _finite(olu) and olu <= -LIMIT_TOL:
                    logging.debug("%s %s 开盘跌停，卖出挂起", date, order.src_name)
                    self._pending.append(order)
                    continue
                if not _finite(price) or price <= 0:
                    self._pending.append(order)
                    continue
                self._fill_sell(order, st, date, price)

    def _open_trade(self, order: Order, st, date: str, price: float) -> None:
        lot = lot_size(st.code)
        self._next_id += 1
        trade = Trade(self._next_id, st.src_name, st.code, st.name, date,
                      price, lot, lot)
        self._trades.append(trade)
        self.result.trades.append(trade)
        self.result.fills.append(Fill(date, st.src_name, st.code, st.name,
                                      "B", price, lot, trade.trade_id, "ai_buy"))
        logging.info("买入 %s %s %.3f x %d 股（第 %d 笔）",
                     date, st.src_name, price, lot, trade.trade_id)

    def _fill_sell(self, order: Order, st, date: str, price: float) -> None:
        trade = next((t for t in self._trades if t.trade_id == order.trade_id), None)
        if trade is None or not trade.is_open:
            return
        shares = min(int(order.shares), trade.remaining)
        if shares <= 0:
            return
        trade.sold_amount += price * shares
        trade.remaining -= shares
        if trade.remaining <= 0:
            trade.remaining = 0
            trade.close_date = date
            trade.close_reason = order.reason
        self.result.fills.append(Fill(date, st.src_name, st.code, st.name,
                                      "S", price, shares, trade.trade_id,
                                      order.reason))
        logging.info("卖出 %s %s %.3f x %d 股（第 %d 笔，%s）",
                     date, st.src_name, price, shares, trade.trade_id, order.reason)

    # ------------------------------------------------------------------
    # 收盘后：卖出判定 + 买入候选
    # ------------------------------------------------------------------
    def _decide_close(self, date: str, next_date: str | None) -> None:
        self._decide_sells(date, next_date)
        if next_date is not None and next_date in self.trade_set:
            self._decide_buys(date)

    def _decide_sells(self, date: str, next_date: str | None) -> None:
        # 已挂起的卖出指令不再重复生成
        pending_ids = {o.trade_id for o in self._pending if o.kind == "sell"}
        # 卖出标签按 FIFO 只作用于该股最早的一笔未平仓交易
        fifo_first: dict[str, int] = {}
        for t in self._trades:
            if t.is_open and t.trade_id not in pending_ids:
                cur = fifo_first.get(t.src_name)
                if cur is None or t.trade_id < cur:
                    fifo_first[t.src_name] = t.trade_id
        for trade in list(self._trades):
            if not trade.is_open or trade.trade_id in pending_ids:
                continue
            st = self.market.get(trade.src_name)
            if st is None or not st.has(date) or not st.has(trade.buy_date):
                continue
            allow_ai = fifo_first.get(trade.src_name) == trade.trade_id
            reason, shares = self._sell_decision(trade, st, date, allow_ai=allow_ai)
            if reason is None:
                continue
            if next_date is None:
                continue  # 区间末由收盘价清仓处理
            self._pending.append(Order("sell", trade.src_name, date,
                                       trade_id=trade.trade_id,
                                       shares=shares, reason=reason))

    def _sell_decision(self, trade: Trade, st, date: str,
                       allow_ai: bool = True):
        """单笔卖出判定，返回 (原因, 卖出股数)；无触发返回 (None, 0)。

        allow_ai=False 时忽略卖出标签（该股有更早的未平仓交易，按 FIFO 轮不到它）。
        """
        idx = st.pos[date]
        buy_idx = st.pos[trade.buy_date]
        close = st.close[idx]
        if not _finite(close) or close <= 0:
            return None, 0
        s = self.sell_cfg
        held = idx - buy_idx + 1
        pnl = (close - trade.buy_price) / trade.buy_price

        if held >= s["timeout"]:
            return REASON_TIMEOUT, trade.remaining
        if pnl >= s["max_take_profit"] / 100.0:
            return REASON_MAX_TP, trade.remaining
        if pnl <= s["max_stop_loss"] / 100.0:
            return REASON_MAX_SL, trade.remaining

        # 窗口：该笔买入日 ~ date 的最近 window 个交易日（含两端）
        start = max(buy_idx, idx - s["window"] + 1)
        highs = [v for v in st.high[start:idx + 1] if _finite(v)]
        lows = [v for v in st.low[start:idx + 1] if _finite(v)]
        if highs and lows:
            wH, wL = max(highs), min(lows)
            if wL > 0 and (close - wL) / wL >= s["win_take_profit"] / 100.0:
                return REASON_WIN_TP, trade.remaining
            if wH > 0 and (close - wH) / wH <= s["win_stop_loss"] / 100.0:
                return REASON_WIN_SL, trade.remaining

        if allow_ai and self._has_sell_signal(date, trade.src_name):
            lot = lot_size(trade.code)
            return REASON_AI, sell_shares(trade.remaining, lot, s["mount"])
        return None, 0

    def _has_sell_signal(self, date: str, src_name: str) -> bool:
        sig = (self.signals.get(date) or {}).get(src_name)
        if not sig:
            return False
        label, conf = sig
        if label != self.sell_cfg["label"]:
            return False
        return conf is not None and conf >= self.sell_cfg["less_confidence"]

    def _decide_buys(self, date: str) -> None:
        candidates = self._buy_candidates(date)
        for src_name in candidates:
            self._pending.append(Order("buy", src_name, date))

    def _buy_candidates(self, date: str) -> list[str]:
        """当天全市场买入标签信号，过滤后按置信度降序取前 top。"""
        b = self.buy_cfg
        sig = self.signals.get(date) or {}
        scored: list[tuple[float, str]] = []
        for src_name, (label, conf) in sig.items():
            if label != b["label"]:
                continue
            if conf is None or conf < b["less_confidence"]:
                continue
            st = self.market.get(src_name)
            if st is None or not st.has(date):
                continue
            close = st.value(st.close, date)
            if not _finite(close) or close <= 0:
                continue
            if close >= b["max_price"] - PRICE_EPS:
                continue
            if b["avoid_st"] and st.is_st[st.pos[date]]:
                continue
            if b["avoid_new"] and self._is_new_stock(st, date, b["new_days"]):
                continue
            scored.append((float(conf), src_name))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [src for _, src in scored[:int(b["top"])]]

    def _is_new_stock(self, st, date: str, new_days: int) -> bool:
        """上市未满 new_days 个交易日视为新股。

        以 preprocessed 中该股首行为上市日近似；若首行就是全市场最早日
        （说明上市日在数据起点之前），则无法判定，视为老股。
        abs_items 为该行在完整历史中的行号（StockData.abs_idx）。
        """
        abs_i = st.abs_index(date)
        if abs_i is None:
            return True
        if not self._market_earliest or st.first_date <= self._market_earliest:
            return False
        return abs_i < int(new_days)

    # ------------------------------------------------------------------
    # 日终快照 / 区间末清仓
    # ------------------------------------------------------------------
    def _snapshot(self, date: str) -> None:
        """记录当日每股持仓股数与单笔利润之和（含已平仓交易的累计利润）。"""
        holdings: dict[str, int] = {}
        profits: dict[str, float] = {}
        for trade in self._trades:
            st = self.market.get(trade.src_name)
            close = st.value(st.close, date) if st is not None else float("nan")
            if trade.remaining > 0:
                holdings[trade.src_name] = (holdings.get(trade.src_name, 0)
                                            + trade.remaining)
            profits[trade.src_name] = (profits.get(trade.src_name, 0.0)
                                       + trade.profit(close))
        self.result.daily_holdings[date] = holdings
        self.result.daily_profit[date] = profits

    def _close_at_end(self) -> None:
        if not self.trade_dates:
            return
        last = self.trade_dates[-1]
        for trade in self._trades:
            if not trade.is_open:
                continue
            st = self.market.get(trade.src_name)
            price = float("nan")
            if st is not None:
                if st.has(last):
                    price = st.value(st.close, last)
                else:
                    # 当日停牌：取最近一个有效收盘价
                    for v in reversed(st.close):
                        if _finite(v):
                            price = v
                            break
            if not _finite(price):
                price = trade.buy_price
            shares = trade.remaining
            trade.sold_amount += price * shares
            trade.remaining = 0
            trade.close_date = last
            trade.close_reason = REASON_EOD
            self.result.fills.append(Fill(last, trade.src_name, trade.code,
                                          trade.name, "S", price, shares,
                                          trade.trade_id, REASON_EOD))
            logging.info("区间末清仓 %s %s %.3f x %d 股（第 %d 笔）",
                         last, trade.src_name, price, shares, trade.trade_id)
        # 用清仓后的状态刷新最后一天的快照
        self._snapshot(last)


def run_engine(market: dict, calendar: list[str], trade_dates: list[str],
               signals: dict, cfg: dict) -> BacktestResult:
    """便捷函数：跑一遍完整回测。"""
    return Engine(market, calendar, trade_dates, signals, cfg).run()
