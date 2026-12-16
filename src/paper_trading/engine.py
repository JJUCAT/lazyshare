# -*- coding: utf-8 -*-
"""模拟盘交易引擎：交易日循环 + 单笔交易账本 + 买卖撮合。

规则见 paper_trading.md，要点：
    - K 日收盘后产生指令，K+1 日开盘价成交（超时 / 最大止盈 / 卖出标签）；
    - 最大止损 / 最大回落阶梯改为**当日触发**：K 日收盘后判定命中即以 K 日
      收盘价成交，不等次日开盘；这两种规则在买入成交当天不触发；
    - buy.cash_pooling 缺省时资金无限；配置后按 K 日收盘估算可用现金
      （现金余额 + 在途卖单预估回款），现金不足时按 sell.weed_out 淘汰
      亏损最大且持有达标的持仓腾现金，仍不足则放弃该笔买入（隔日不买入）；
    - 每笔买入独立成一个 Trade，成本 / 买入日 / 收益分别记录；
    - 超时 / 最大止盈 / 最大止损 / 最大回落都只看该笔自己的买入价与买入日；
    - 最大回落为阶梯数组：单日只触发最深的一档，中间档卖出剩余一半，
      最后一档清仓；已触发的档位不回退；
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
REASON_MAX_DD = "max_drawdown"
REASON_AI = "ai"
REASON_EOD = "eod_close"
REASON_WEED_OUT = "weed_out"

# 当日触发（收盘后判定命中即按当日收盘价成交）的卖出原因：
# 最大止损 / 最大回落阶梯；其余原因（超时 / 最大止盈 / 卖出标签）仍次日开盘成交
SAME_DAY_REASONS = (REASON_MAX_SL, REASON_MAX_DD)

# 最大回落中间档的卖出比例（卖出一半；不足 1 手时全部卖出）
DRAWDOWN_SELL_RATIO = 0.5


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


def buy_shares(price: float, lot: int, budget: float | None) -> int:
    """按单笔预算 budget（元）计算整手买入股数，至少 1 手。

    - budget 缺省 / 非法时按 1 手；
    - 一手金额 = price x lot；预算不足一手时忽略预算仍买 1 手；
    - 向下取整到整手（科创板 200 股 / 其他 100 股）。
    """
    lot = int(lot)
    if lot <= 0:
        return 0
    if budget is None:
        return lot
    try:
        budget_value = float(budget)
    except (TypeError, ValueError):
        return lot
    if not math.isfinite(budget_value) or budget_value <= 0:
        return lot
    if (price is None or not isinstance(price, (int, float))
            or not math.isfinite(price) or price <= 0):
        return lot
    lot_cost = float(price) * lot
    if lot_cost <= 0:
        return lot
    lots = int(math.floor(budget_value / lot_cost + 1e-9))
    return max(1, lots) * lot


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
    # 已消费的最大回落档位数（下一个待判定的档位下标），一旦前进不回退
    dd_stage: int = 0
    # 最近一次命中的最大回落档位值（如 -10 / -15 / -20），仅用于成交记录归档
    dd_last_level: float | None = None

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
    # 触发该成交的模型置信度（仅 AI 买入 / AI 卖出有值）
    conf: float | None = None
    # 规则附加参数（最大回落档位值，如 -10；其它规则为空）
    reason_value: float | None = None


@dataclass
class Order:
    """待次日开盘执行的指令。"""

    kind: str            # "buy" / "sell"
    src_name: str
    decision_date: str
    trade_id: int = -1
    shares: int = 0
    reason: str = ""
    conf: float | None = None
    reason_value: float | None = None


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
        # 总资金池（元）：None 表示资金无限，不做现金约束
        self._cash: float | None = None
        cash_raw = self.buy_cfg.get("cash_pooling")
        if cash_raw is not None:
            try:
                cash_value = float(cash_raw)
            except (TypeError, ValueError):
                cash_value = float("nan")
            if math.isfinite(cash_value) and cash_value > 0:
                self._cash = cash_value
        # 资金不足淘汰：满足 hold_days 的亏损持仓按浮亏从大到小卖出腾现金
        self._weed_out_days: int | None = None
        weed_cfg = self.sell_cfg.get("weed_out") or {}
        hold_raw = (weed_cfg.get("hold_days")
                    if isinstance(weed_cfg, dict) else None)
        if hold_raw is not None:
            try:
                hold_days = int(hold_raw)
            except (TypeError, ValueError):
                hold_days = 0
            if hold_days >= 1:
                self._weed_out_days = hold_days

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
        # 先卖后买：卖出回款当日可用于买入（与 drill / A 股口径一致）
        pending.sort(key=lambda o: 0 if o.kind == "sell" else 1)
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
        shares = buy_shares(price, lot, self.buy_cfg.get("budget"))
        cost = price * shares
        if self._cash is not None:
            if cost > self._cash + PRICE_EPS:
                logging.info("资金不足，放弃买入 %s %s（需 %.2f，可用 %.2f）",
                             date, st.src_name, cost, self._cash)
                return
            self._cash -= cost
        self._next_id += 1
        trade = Trade(self._next_id, st.src_name, st.code, st.name, date,
                      price, shares, shares)
        self._trades.append(trade)
        self.result.trades.append(trade)
        self.result.fills.append(Fill(date, st.src_name, st.code, st.name,
                                      "B", price, shares, trade.trade_id, "ai_buy",
                                      conf=order.conf))
        logging.info("买入 %s %s %.3f x %d 股（第 %d 笔）",
                     date, st.src_name, price, shares, trade.trade_id)

    def _fill_sell(self, order: Order, st, date: str, price: float) -> None:
        trade = next((t for t in self._trades if t.trade_id == order.trade_id), None)
        if trade is None or not trade.is_open:
            return
        shares = min(int(order.shares), trade.remaining)
        if shares <= 0:
            return
        if self._cash is not None:
            self._cash += price * shares
        trade.sold_amount += price * shares
        trade.remaining -= shares
        if trade.remaining <= 0:
            trade.remaining = 0
            trade.close_date = date
            trade.close_reason = order.reason
        self.result.fills.append(Fill(date, st.src_name, st.code, st.name,
                                      "S", price, shares, trade.trade_id,
                                      order.reason, conf=order.conf,
                                      reason_value=order.reason_value))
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
            conf = (self._signal_conf(date, trade.src_name)
                    if reason == REASON_AI else None)
            reason_value = (trade.dd_last_level
                            if reason == REASON_MAX_DD else None)
            if reason in SAME_DAY_REASONS:
                # 当日触发：收盘后判定命中即按当日收盘价成交（不等次日开盘）
                price = st.value(st.close, date)
                if not _finite(price) or price <= 0:
                    continue
                self._fill_sell(Order("sell", trade.src_name, date,
                                      trade_id=trade.trade_id,
                                      shares=shares, reason=reason,
                                      conf=conf, reason_value=reason_value),
                                st, date, price)
                continue
            if next_date is None:
                continue  # 区间末由收盘价清仓处理
            self._pending.append(Order("sell", trade.src_name, date,
                                       trade_id=trade.trade_id,
                                       shares=shares, reason=reason,
                                       conf=conf, reason_value=reason_value))

    def _sell_decision(self, trade: Trade, st, date: str,
                       allow_ai: bool = True):
        """单笔卖出判定，返回 (原因, 卖出股数)；无触发返回 (None, 0)。

        判定顺序（同日只执行第一条命中的规则）：
            超时 > 最大止盈 > 最大止损 > 最大回落阶梯 > 卖出标签(AI)。
        最大止损 / 最大回落阶梯：命中当日以当日收盘价成交，且买入当天不触发
        （买入成交日为第 1 个交易日，需 idx > buy_idx 才判定这两种规则）。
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
        # 买入当天不触发当日卖出规则（最大止损 / 最大回落）
        can_same_day = idx > buy_idx

        if held >= s["timeout"]:
            return REASON_TIMEOUT, trade.remaining
        if pnl >= s["max_take_profit"] / 100.0:
            return REASON_MAX_TP, trade.remaining
        if can_same_day and pnl <= s["max_stop_loss"] / 100.0:
            return REASON_MAX_SL, trade.remaining

        if can_same_day:
            reason, shares = self._drawdown_decision(trade, st, buy_idx, idx, close)
            if reason is not None:
                return reason, shares

        if allow_ai and self._has_sell_signal(date, trade.src_name):
            lot = lot_size(trade.code)
            return REASON_AI, sell_shares(trade.remaining, lot, s["mount"])
        return None, 0

    def _drawdown_decision(self, trade: Trade, st, buy_idx: int, idx: int,
                           close: float):
        """最大回落阶梯判定，返回 (原因, 卖出股数)；无触发返回 (None, 0)。

        - 命中当日即以当日收盘价成交；买入当天（idx <= buy_idx）不触发；
        - 回落幅度 = (当日收盘价 - 持仓期间最高价) / 买入成交价 x 100（%），
          买入成交价 = trade.buy_price，持仓期间最高价 = 买入日至今（含当日）
          share 最高价的最大有限值；
        - 档位按配置顺序（负数、严格递减）逐级递进，Trade.dd_stage 记录已消费档位，
          跳过更浅的档位、不回退（价格反弹创新高也不会重置）；
        - 收盘后每日只判定一次：同日跨越多档时只执行最深的一档；
        - 命中最后一档清仓，其余档位卖出剩余持仓的一半（不足 1 手则全部卖出）。
        """
        levels = self.sell_cfg["max_drawdown"]
        if not levels or trade.dd_stage >= len(levels) or idx <= buy_idx:
            return None, 0
        highs = [v for v in st.high[buy_idx:idx + 1] if _finite(v)]
        if not highs or not _finite(close) or close <= 0:
            return None, 0
        buy_price = trade.buy_price
        if not _finite(buy_price) or buy_price <= 0:
            return None, 0
        # 回落幅度以买入成交价 B 为分母：(C - H) / B x 100（%）
        drawdown = (close - max(highs)) / buy_price * 100.0
        hit = None
        for i in range(trade.dd_stage, len(levels)):
            if drawdown <= levels[i]:
                hit = i  # 继续往后找：单日只执行最深的一档
        if hit is None:
            return None, 0
        trade.dd_stage = hit + 1  # 跨过的浅档一并消费，后续不再触发
        trade.dd_last_level = levels[hit]  # 成交记录归档用（sell_reason 附带档位）
        if hit == len(levels) - 1:
            logging.info("最大回落 %.2f%% 触发最后一档 %s%%，清仓第 %d 笔",
                         drawdown, levels[hit], trade.trade_id)
            return REASON_MAX_DD, trade.remaining
        logging.info("最大回落 %.2f%% 触发第 %d 档 %s%%，减仓第 %d 笔",
                     drawdown, hit + 1, levels[hit], trade.trade_id)
        lot = lot_size(trade.code)
        return REASON_MAX_DD, sell_shares(trade.remaining, lot,
                                          DRAWDOWN_SELL_RATIO)

    def _signal_conf(self, date: str, src_name: str) -> float | None:
        sig = (self.signals.get(date) or {}).get(src_name)
        if not sig:
            return None
        _, conf = sig
        return float(conf) if conf is not None else None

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
        if self._cash is None:
            for src_name, conf in candidates:
                self._pending.append(Order("buy", src_name, date, conf=conf))
            return
        available = self._available_cash(date)
        pending_sells = {o.trade_id for o in self._pending if o.kind == "sell"}
        for src_name, conf in candidates:
            st = self.market.get(src_name)
            if st is None:
                continue
            close = st.value(st.close, date)
            if not _finite(close) or close <= 0:
                continue
            shares = buy_shares(close, lot_size(st.code),
                                self.buy_cfg.get("budget"))
            est_cost = close * shares
            if available + PRICE_EPS < est_cost:
                available, orders = self._weed_out_plan(
                    date, available, est_cost, pending_sells)
                for order in orders:
                    pending_sells.add(order.trade_id)
                    self._pending.append(order)
            if available + PRICE_EPS < est_cost:
                logging.info("资金不足且无可淘汰持仓，放弃买入 %s %s",
                             date, src_name)
                continue
            self._pending.append(Order("buy", src_name, date, conf=conf))
            available -= est_cost

    def _available_cash(self, date: str) -> float:
        """K 日收盘时估算可用现金 = 现金余额 + 在途卖单按 K 日收盘价预估回款。"""
        available = float(self._cash or 0.0)
        for order in self._pending:
            if order.kind != "sell":
                continue
            st = self.market.get(order.src_name)
            if st is None:
                continue
            close = st.value(st.close, date)
            if _finite(close) and close > 0:
                available += close * int(order.shares)
        return available

    def _weed_out_plan(self, date: str, available: float, need: float,
                       pending_sells: set[int]):
        """资金不足时按 K 日收盘价淘汰亏损最大且持有达标的持仓。

        返回 (估算可用现金, 新增卖单列表)；仅当腾出的现金足够覆盖 need 时才提交
        淘汰卖单（仍不足则整批放弃，不卖出）。
        """
        days = self._weed_out_days
        if days is None:
            return available, []
        pool = []
        for trade in self._trades:
            if not trade.is_open or trade.trade_id in pending_sells:
                continue
            st = self.market.get(trade.src_name)
            if st is None or not st.has(date) or not st.has(trade.buy_date):
                continue
            close = st.value(st.close, date)
            if not _finite(close) or close <= 0:
                continue
            held = st.pos[date] - st.pos[trade.buy_date] + 1
            if held < days:
                continue
            pnl = (close - trade.buy_price) / trade.buy_price
            if pnl >= 0:
                continue
            pool.append((pnl, trade, close))
        pool.sort(key=lambda item: item[0])
        plans: list[tuple[Trade, float, int]] = []
        planned = float(available)
        for pnl, trade, close in pool:
            if planned + PRICE_EPS >= need:
                break
            shares = trade.remaining
            if shares <= 0:
                continue
            plans.append((trade, pnl, shares))
            planned += close * shares
        if planned + PRICE_EPS < need:
            return available, []
        orders: list[Order] = []
        for trade, pnl, shares in plans:
            orders.append(Order("sell", trade.src_name, date,
                                trade_id=trade.trade_id, shares=shares,
                                reason=REASON_WEED_OUT))
            logging.info("资金不足淘汰 %s 第 %d 笔（浮亏 %.2f%%，%d 股）",
                         date, trade.trade_id, pnl * 100.0, shares)
        return planned, orders

    def _buy_candidates(self, date: str) -> list[tuple[str, float]]:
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
        return [(src, conf) for conf, src in scored[:int(b["top"])]]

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
            if self._cash is not None:
                self._cash += price * shares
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
