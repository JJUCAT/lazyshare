# -*- coding: utf-8 -*-
"""weekday 演习：读取 AI 全量预测信号，在 drill_path 上严格按 K+1 规则模拟交易。

- 每个工作日跑完 weekday 流程后，读取 pred-*/predictions.csv 的全量标签；
- 交易记录沿用实盘记录 CSV 结构（<drill_path>/<模型名>-paper-trading-trades.csv），
  pending 订单与运行状态保存在 <drill_path>/<模型名>-drill-state.json；
- 严格沿用模拟盘规则：
    * K 日收盘后判定买入（B 标签 / top / ST / 新股 / max_price / budget）并挂 pending，
      K+1 日开盘价成交（开盘涨停放弃，无行情放弃）；
    * 超时 / 最大止盈 / 卖出标签（T 标签）K 日收盘判定，K+1 日开盘价成交；
      开盘跌停 / 无行情时挂起，逐日重试；
    * 最大止损 / 最大回落阶梯在 K 日收盘判定并以 K 日收盘价当日成交，
      买入当天不触发；最大回落档位写入 sell_reason（如 max_drawdown:-15）；
    * 配置 buy.cash_pooling 后做现金约束：K 日收盘按「现金余额 + 在途卖单
      预估回款」估算可用现金；不足时按 sell.weed_out.hold_days 淘汰亏损最大的
      持仓（K 日收盘价估算回款、K+1 日开盘卖出）腾现金，仍不足则放弃该笔买入
      （隔日不买入）；K+1 日开盘按实际开盘价与实际现金复核买入；
- 同一交易日重复执行幂等跳过（按 state.last_date 判断）。
"""
from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path

import pandas as pd

from src.paper_trading.config import (
    DATE_COL,
    LIMIT_TOL,
    NEW_STOCK_DAYS,
    PRICE_EPS,
)
from src.paper_trading.data import load_market, normalize_date
from src.paper_trading.engine import (
    DRAWDOWN_SELL_RATIO,
    REASON_AI,
    REASON_MAX_DD,
    REASON_MAX_SL,
    REASON_MAX_TP,
    REASON_TIMEOUT,
    REASON_WEED_OUT,
    buy_shares,
    lot_size,
    sell_shares,
)
from src.paper_trading.paper_record import (
    BUY_REASON_AI,
    INHERIT,
    PaperLedger,
    _apply_float_profit,
    _fmt_num,
    _to_float,
    _to_int,
    _text,
    code_key,
    normalize_code,
    split_sell_reason,
)
from src.preprocess.handle.indicators import sanitize_filename

PREDICTIONS_FILE = "predictions.csv"
STATE_SUFFIX = "-drill-state.json"
PREDICTION_COLUMNS = ("src_name", "code", "name", "pred", "conf", "date", "model")


# ----------------------------------------------------------------------
# 通用小工具
# ----------------------------------------------------------------------
def _finite(value) -> bool:
    return (value is not None and isinstance(value, (int, float))
            and math.isfinite(value))


def _trade_order_key(trade_id: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", _text(trade_id))
    return (int(match.group(1)) if match else 0, _text(trade_id))


def _norm_date(value) -> str:
    return normalize_date(value) or ""


# ----------------------------------------------------------------------
# 日历 / 预测文件 / state 文件
# ----------------------------------------------------------------------
def load_weather_calendar(config_path) -> list[str]:
    """从 classify_train 原始配置的 weather 列读取完整交易日历（升序）。"""
    path = Path(config_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logging.warning("[drill] 读取预测配置失败 %s: %s", path, exc)
        return []
    weather = _text(raw.get("weather"))
    if not weather:
        return []
    weather_path = Path(weather).expanduser()
    if not weather_path.exists():
        logging.warning("[drill] weather 文件不存在: %s", weather_path)
        return []
    try:
        df = pd.read_csv(weather_path, encoding="utf-8-sig", usecols=[DATE_COL])
    except Exception as exc:  # noqa: BLE001
        logging.warning("[drill] 读取 weather 失败 %s: %s", weather_path, exc)
        return []
    dates = {d for d in (_norm_date(v) for v in df[DATE_COL].tolist()) if d}
    return sorted(dates)


def load_predictions_by_date(predict_root, end_date: str | None = None
                             ) -> dict[str, pd.DataFrame]:
    """扫描 pred-*/predictions.csv，返回 {信号交易日: 全量预测 DataFrame}。

    同一信号交易日存在多个文件时取修改时间最新的一个覆盖。
    """
    root = Path(predict_root).expanduser()
    if not root.is_dir():
        return {}
    files = sorted(root.glob(f"pred-*/{PREDICTIONS_FILE}"),
                   key=lambda p: (p.stat().st_mtime, str(p)))
    by_date: dict[str, pd.DataFrame] = {}
    required = {"src_name", "code", "name", "pred", "conf", "date"}
    for path in files:
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False,
                             encoding="utf-8-sig")
        except Exception as exc:  # noqa: BLE001
            logging.warning("[drill] 读取预测信号失败 %s: %s", path, exc)
            continue
        if not required.issubset(df.columns):
            logging.warning("[drill] 预测信号缺少必要列: %s", path)
            continue
        df = df.assign(date=[_norm_date(v) for v in df["date"].tolist()])
        for date, group in df.groupby("date", sort=False):
            if not date:
                continue
            if end_date and date > end_date:
                continue
            by_date[date] = group.reset_index(drop=True)
    return by_date


def latest_model_name(predictions_by_date: dict[str, pd.DataFrame],
                      latest_date: str, fallback_models_dir=None) -> str:
    """取最新预测日 predictions.csv 里的模型名；缺失时回退到 models 目录最新 .pkl。"""
    df = predictions_by_date.get(latest_date)
    if df is not None and "model" in df.columns:
        for value in df["model"].tolist():
            name = _text(value)
            if name:
                return name
    if fallback_models_dir:
        models = Path(str(fallback_models_dir)).expanduser()
        if models.is_dir():
            pkls = list(models.rglob("*.pkl"))
            if pkls:
                return max(pkls, key=lambda p: p.stat().st_mtime).stem
    return "model"


def drill_state_path(drill_dir, model_name: str) -> Path:
    safe = sanitize_filename(_text(model_name)) or "model"
    return Path(drill_dir).expanduser() / f"{safe}{STATE_SUFFIX}"


def _load_state(path: Path) -> dict:
    if not path.exists():
        return {"last_date": "", "pending_buys": [], "pending_sells": []}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logging.warning("[drill] 读取演习状态失败 %s: %s", path, exc)
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    return {
        "last_date": _norm_date(raw.get("last_date")),
        "pending_buys": [o for o in (raw.get("pending_buys") or [])
                         if isinstance(o, dict)],
        "pending_sells": [o for o in (raw.get("pending_sells") or [])
                          if isinstance(o, dict)],
    }


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(path)


# ----------------------------------------------------------------------
# 行情 / 记录读取
# ----------------------------------------------------------------------
def _code_to_src_map(preprocessed_dir) -> dict[str, str]:
    directory = Path(preprocessed_dir).expanduser()
    mapping: dict[str, str] = {}
    if not directory.is_dir():
        return mapping
    for path in directory.glob("*.csv"):
        code = path.stem.split("-")[0].strip()
        if code.isdigit():
            code = code.zfill(6)
        mapping.setdefault(code, path.stem)
    return mapping


def _load_drill_market(needed_srcs: set[str], record: dict) -> dict:
    if not needed_srcs:
        return {}
    try:
        return load_market(sorted(needed_srcs), record["preprocessed"],
                           record["share_path"], [], keep_dates=None,
                           log_every=0)
    except ValueError as exc:
        logging.warning("[drill] 行情装载为空: %s", exc)
        return {}


def _ledger_groups(ledger: PaperLedger) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for part in sorted(ledger.parts):
        for row in ledger.parts[part]:
            groups.setdefault(row["trade_id"], []).append(row)
    return groups


def _collect_open_trades(ledger: PaperLedger, levels: list[float],
                         code_to_src: dict[str, str],
                         market: dict) -> list[dict]:
    groups = _ledger_groups(ledger)
    trades: list[dict] = []
    for trade_id, rows in groups.items():
        buy_row = next((r for r in rows if r["buy_date"] != INHERIT), None)
        if buy_row is None:
            continue
        buy_price = _to_float(buy_row["buy_price"])
        buy_shares_count = _to_int(buy_row["buy_shares"])
        if buy_price is None or buy_shares_count is None:
            continue
        sell_rows = [r for r in rows if r["sell_date"]]
        sold = sum(_to_int(r["sell_shares"]) or 0 for r in sell_rows)
        remaining = buy_shares_count - sold
        if remaining <= 0:
            continue
        code = normalize_code(buy_row["code"])
        key = code_key(code)
        src_name = code_to_src.get(key, "")
        if not src_name:
            src_name = next((k for k, st in market.items() if st.code == key), "")
        last_row = rows[-1]
        high = _to_float(last_row.get("high_price"))
        hold = _to_int(last_row.get("hold_days"))
        dd_stage = 0
        for row in sell_rows:
            base, level = split_sell_reason(row["sell_reason"])
            if base != REASON_MAX_DD or level is None:
                continue
            for i, value in enumerate(levels):
                if abs(float(value) - level) < 1e-6:
                    dd_stage = max(dd_stage, i + 1)
                    break
        trades.append({
            "trade_id": trade_id,
            "src_name": src_name,
            "code": code,
            "share_name": buy_row["share_name"],
            "buy_date": buy_row["buy_date"],
            "buy_price": buy_price,
            "buy_shares": buy_shares_count,
            "remaining": remaining,
            "high_price": high,
            "hold_days": hold,
            "dd_stage": dd_stage,
            "last_row": last_row,
        })
    return trades


def _trade_remaining(rows: list[dict]) -> int:
    buy_row = next((r for r in rows if r["buy_date"] != INHERIT), None)
    if buy_row is None:
        return 0
    buy_shares_count = _to_int(buy_row["buy_shares"]) or 0
    sold = sum(_to_int(r["sell_shares"]) or 0 for r in rows if r["sell_date"])
    return buy_shares_count - sold


def _max_high_between(st, start_date: str, end_date: str) -> float | None:
    if st is None:
        return None
    start = st.pos.get(start_date)
    if start is None:
        candidates = [i for i, d in enumerate(st.dates) if d >= start_date]
        if not candidates:
            return None
        start = candidates[0]
    end = st.pos.get(end_date)
    if end is None or end < start:
        return None
    values = [v for v in st.high[start:end + 1] if _finite(v)]
    return max(values) if values else None


def _hold_days(st, buy_date: str, end_date: str,
               calendar_pos: dict[str, int]) -> int | None:
    if st is not None:
        i = st.pos.get(buy_date)
        j = st.pos.get(end_date)
        if i is not None and j is not None and j >= i:
            return j - i + 1
    if buy_date in calendar_pos and end_date in calendar_pos:
        days = calendar_pos[end_date] - calendar_pos[buy_date] + 1
        if days >= 1:
            return days
    return None


def _update_snapshot(row: dict, high=None, hold_days=None,
                     current_price=None) -> None:
    """刷新一行快照：最高价 / 持仓天数 / 当前价（current_price 同时重算浮盈）。"""
    if _finite(high):
        previous = _to_float(row.get("high_price"))
        new_high = max(previous, high) if previous is not None else high
        row["high_price"] = _fmt_num(new_high)
    if hold_days is not None:
        row["hold_days"] = str(int(hold_days))
    if _finite(current_price) and current_price > 0:
        row["current_price"] = _fmt_num(current_price)
        _apply_float_profit(row)


def _cash_balance(ledger: PaperLedger, cash_pooling) -> float | None:
    """现金余额 = cash_pooling - 累计买入金额 + 累计卖出回款。"""
    if cash_pooling is None:
        return None
    cash = float(cash_pooling)
    for rows in _ledger_groups(ledger).values():
        buy_row = next((r for r in rows if r["buy_date"] != INHERIT), None)
        if buy_row is None:
            continue
        buy_price = _to_float(buy_row["buy_price"])
        buy_shares_count = _to_int(buy_row["buy_shares"])
        if buy_price is not None and buy_shares_count is not None:
            cash -= buy_price * buy_shares_count
        for row in rows:
            if not row["sell_date"]:
                continue
            sell_price = _to_float(row["sell_price"])
            sell_shares_count = _to_int(row["sell_shares"])
            if sell_price is not None and sell_shares_count is not None:
                cash += sell_price * sell_shares_count
    return cash


def _pending_sell_proceeds(orders: list[dict], market: dict,
                           date: str) -> float:
    """K 日收盘价估算在途卖单的预计回款。"""
    total = 0.0
    for order in orders:
        src = _text(order.get("src_name"))
        shares = _to_int(order.get("shares")) or 0
        st = market.get(src)
        if st is None or shares <= 0 or not st.has(date):
            continue
        close = st.value(st.close, date)
        if _finite(close) and close > 0:
            total += close * shares
    return total


def _weed_out_plan(ledger: PaperLedger, levels: list[float],
                   code_to_src: dict[str, str], market: dict,
                   calendar_pos: dict[str, int], date: str,
                   available: float, need: float,
                   pending_sell_ids: set[str], weed_days: int | None):
    """资金不足时按 K 日收盘价淘汰亏损最大且持有达标的持仓。

    - 候选：未平仓、未挂卖单、hold_days >= weed_days 且浮亏（收盘价 < 买入价）；
    - 排序：浮亏比例从大到小（pnl 升序），不够再卖下一笔；
    - 仅当估算回款足以覆盖 need 时才提交淘汰卖单，仍不足则整批放弃（不卖出）。
    返回 (估算可用现金, 新增 pending 卖单列表)。
    """
    if not weed_days:
        return available, []
    pool: list[tuple[float, float, dict]] = []
    for trade in _collect_open_trades(ledger, levels, code_to_src, market):
        tid = _text(trade["trade_id"])
        if tid in pending_sell_ids or trade["remaining"] <= 0:
            continue
        st = market.get(trade["src_name"])
        if st is None or not st.has(date):
            continue
        close = st.value(st.close, date)
        buy_price = trade["buy_price"]
        if (not _finite(close) or close <= 0
                or not _finite(buy_price) or buy_price <= 0):
            continue
        held = trade.get("hold_days")
        if held is None:
            held = _hold_days(st, trade["buy_date"], date, calendar_pos)
        if held is None or held < weed_days:
            continue
        pnl = (close - buy_price) / buy_price
        if pnl >= 0:
            continue
        pool.append((pnl, close, trade))
    pool.sort(key=lambda item: item[0])
    plans: list[tuple[float, float, dict]] = []
    planned = float(available)
    for pnl, close, trade in pool:
        if planned + PRICE_EPS >= need:
            break
        shares = int(trade["remaining"])
        if shares <= 0:
            continue
        plans.append((pnl, close, trade))
        planned += close * shares
    if planned + PRICE_EPS < need:
        return available, []
    orders: list[dict] = []
    for pnl, close, trade in plans:
        shares = int(trade["remaining"])
        orders.append({
            "trade_id": _text(trade["trade_id"]),
            "src_name": trade["src_name"],
            "code": trade["code"],
            "decision_date": date,
            "shares": shares,
            "reason": REASON_WEED_OUT,
            "conf": None,
        })
        logging.info("[drill] 资金不足淘汰 %s 第 %s 笔（浮亏 %.2f%%，%d 股）",
                     date, trade["trade_id"], pnl * 100.0, shares)
    return planned, orders


def _is_new_stock(st, date: str, market_earliest: str,
                  new_days: int) -> bool:
    abs_i = st.abs_index(date)
    if abs_i is None:
        return True
    if not market_earliest or st.first_date <= market_earliest:
        return False
    return abs_i < int(new_days)


# ----------------------------------------------------------------------
# 演习主流程
# ----------------------------------------------------------------------
def latest_record_model_name(drill_root) -> str:
    """从 drill_path 已有记录文件名推断模型名（多份时取最近修改的一份）。"""
    directory = Path(drill_root).expanduser()
    if not directory.is_dir():
        return ""
    suffix = "-paper-trading-trades"
    best_name, best_mtime = "", -1.0
    for path in directory.glob(f"*{suffix}*.csv"):
        name = path.stem.split(suffix)[0]
        if not name:
            continue
        mtime = path.stat().st_mtime
        if mtime > best_mtime:
            best_name, best_mtime = name, mtime
    return best_name


def refresh_snapshots(cfg: dict, calendar: list[str] | None = None,
                      model_name: str | None = None,
                      drill_dir=None, as_of: str | None = None) -> dict:
    """只刷新未清仓交易的快照（high_price / current_price / hold_days / 浮盈）。

    不下单、不推进 state、不写 pending，用于「已处理完当日交易」后补刷 current_price
    与浮盈（同交易日重复执行 run_drill 会幂等跳过，此时用它刷新记录）。
    日期默认取 state.last_date（或 --as-of），按该日收盘价刷新。
    """
    record = cfg.get("record") or {}
    if drill_dir is not None:
        drill_root = Path(drill_dir)
    elif record.get("drill_path") is not None:
        drill_root = Path(record["drill_path"])
    else:
        drill_root = Path("drill_path")
    drill_root = drill_root.expanduser()
    if not model_name:
        model_name = latest_record_model_name(drill_root)
    if not model_name:
        logging.warning("[drill] %s 下没有交易记录文件，无法刷新快照", drill_root)
        return {"updated": 0, "open": 0, "date": "", "model": ""}
    ledger = PaperLedger(drill_root, model_name)
    state = _load_state(drill_state_path(drill_root, model_name))
    calendar_sorted = sorted({d for d in (_norm_date(v) for v in (calendar or []))
                              if d})
    calendar_pos = {d: i for i, d in enumerate(calendar_sorted)}
    date = (_norm_date(as_of) or state["last_date"]
            or (calendar_sorted[-1] if calendar_sorted else ""))
    if not date:
        logging.warning("[drill] 未指定日期且无交易日历，跳过快照刷新")
        return {"updated": 0, "open": 0, "date": "", "model": model_name}

    levels = [float(v) for v in (cfg.get("sell") or {}).get("max_drawdown") or []]
    code_to_src = _code_to_src_map(record.get("preprocessed", ""))
    needed: set[str] = set()
    for _tid, rows in _ledger_groups(ledger).items():
        buy_row = next((r for r in rows if r["buy_date"] != INHERIT), None)
        if buy_row is None or _trade_remaining(rows) <= 0:
            continue
        src = code_to_src.get(code_key(buy_row["code"]), "")
        if src:
            needed.add(src)
    market = _load_drill_market(needed, record)
    trades = _collect_open_trades(ledger, levels, code_to_src, market)
    updated = 0
    for trade in trades:
        st = market.get(trade["src_name"])
        if st is None or not st.has(date):
            continue
        row = trade["last_row"]
        row["remain_shares"] = str(int(trade["remaining"]))
        high = _max_high_between(st, trade["buy_date"], date)
        hold = _hold_days(st, trade["buy_date"], date, calendar_pos)
        _update_snapshot(row, high, hold, st.value(st.close, date))
        updated += 1
        logging.info(
            "[drill] 刷新快照 %s %s：current_price=%s，remain=%s，hold=%s，profit=%s",
            trade["trade_id"], trade["share_name"], row.get("current_price", ""),
            row.get("remain_shares", ""), row.get("hold_days", ""),
            row.get("profit", ""))
    if updated:
        ledger.save()
    logging.info("[drill] 快照刷新完成 %s：%d/%d 笔未清仓（日期 %s，模型 %s）",
                 drill_root, updated, len(trades), date, model_name)
    return {"updated": updated, "open": len(trades), "date": date,
            "model": model_name}


def run_drill(cfg: dict, predictions_by_date: dict[str, pd.DataFrame],
              calendar: list[str] | None = None,
              model_name: str | None = None,
              drill_dir=None, as_of: str | None = None) -> dict:
    """执行一次 weekday 演习（可补跑上次处理日之后的所有交易日）。"""
    if not predictions_by_date:
        logging.warning("[drill] 没有可用的 predictions.csv，跳过演习")
        return {"skipped": True, "reason": "no_predictions"}
    dates = sorted(d for d in predictions_by_date if d)
    if as_of:
        as_of_date = _norm_date(as_of)
        dates = [d for d in dates if d <= as_of_date]
    if not dates:
        logging.warning("[drill] 截止 %s 没有预测信号，跳过演习", as_of)
        return {"skipped": True, "reason": "no_predictions"}
    latest_date = dates[-1]

    record = cfg.get("record") or {}
    if drill_dir is not None:
        drill_root = Path(drill_dir)
    elif record.get("drill_path") is not None:
        drill_root = Path(record["drill_path"])
    else:
        drill_root = Path("drill_path")
    drill_root = drill_root.expanduser()
    drill_root.mkdir(parents=True, exist_ok=True)
    if not model_name:
        model_name = latest_model_name(predictions_by_date, latest_date,
                                       record.get("models"))
    ledger = PaperLedger(drill_root, model_name)
    state_path = drill_state_path(drill_root, model_name)
    state = _load_state(state_path)
    last_date = state["last_date"]
    if last_date and last_date >= latest_date:
        logging.info("[drill] 已处理到 %s（最新预测日 %s），跳过",
                     last_date, latest_date)
        return {"skipped": True, "model": model_name, "last_date": last_date}

    calendar_sorted = sorted({d for d in (_norm_date(v) for v in (calendar or []))
                              if d})
    calendar_pos = {d: i for i, d in enumerate(calendar_sorted)}
    if not last_date:
        process_dates = [latest_date]
    else:
        process_dates = [d for d in calendar_sorted
                         if last_date < d <= latest_date]
        if latest_date not in process_dates:
            process_dates = sorted(set(process_dates) | {latest_date})

    pending_buys = list(state["pending_buys"])
    pending_sells = list(state["pending_sells"])
    levels = [float(v) for v in (cfg.get("sell") or {}).get("max_drawdown") or []]
    sell_cfg = cfg.get("sell") or {}
    buy_cfg = cfg.get("buy") or {}
    cash_pooling = buy_cfg.get("cash_pooling")
    if cash_pooling is not None:
        try:
            cash_pooling = float(cash_pooling)
        except (TypeError, ValueError):
            cash_pooling = None
        else:
            if not math.isfinite(cash_pooling) or cash_pooling <= 0:
                cash_pooling = None
    weed_cfg = sell_cfg.get("weed_out") or {}
    weed_days = None
    if isinstance(weed_cfg, dict) and weed_cfg.get("hold_days") is not None:
        try:
            weed_days = int(weed_cfg.get("hold_days"))
        except (TypeError, ValueError):
            weed_days = None
        if weed_days is not None and weed_days < 1:
            weed_days = None

    code_to_src = _code_to_src_map(record.get("preprocessed", ""))
    pred_records: dict[str, list[dict]] = {
        d: predictions_by_date[d].to_dict("records")
        for d in process_dates if d in predictions_by_date
    }

    # 收集需要行情的股票：未清仓持仓 + pending + 预测买入候选 + 持仓的卖出标签
    needed: set[str] = set()
    for rows in _ledger_groups(ledger).values():
        if _trade_remaining(rows) <= 0:
            continue
        buy_row = next((r for r in rows if r["buy_date"] != INHERIT), None)
        if buy_row is not None:
            src = code_to_src.get(code_key(buy_row["code"]), "")
            if src:
                needed.add(src)
    for order in pending_sells + pending_buys:
        src = _text(order.get("src_name"))
        if not src and order.get("code"):
            src = code_to_src.get(code_key(order.get("code")), "")
        if src:
            needed.add(src)
    possible_hold = set(needed)
    for order in pending_buys:
        src = _text(order.get("src_name"))
        if src:
            possible_hold.add(src)
    buy_label = _text(buy_cfg.get("label")) or "B"
    buy_conf_min = _to_float(buy_cfg.get("less_confidence"))
    if buy_conf_min is None:
        buy_conf_min = 0.0
    sell_label = _text(sell_cfg.get("label")) or "T"
    sell_conf_min = _to_float(sell_cfg.get("less_confidence"))
    if sell_conf_min is None:
        sell_conf_min = 1.0
    for date in process_dates:
        for row in pred_records.get(date, []):
            src = _text(row.get("src_name"))
            pred = _text(row.get("pred"))
            conf = _to_float(row.get("conf"))
            if not src or conf is None:
                continue
            if pred == buy_label and conf >= buy_conf_min:
                needed.add(src)
            elif (pred == sell_label and conf >= sell_conf_min
                  and src in possible_hold):
                needed.add(src)
    market = _load_drill_market(needed, record)
    market_earliest = (calendar_sorted[0] if calendar_sorted else
                       min((st.first_date for st in market.values() if st.dates),
                           default=""))

    stats = {
        "skipped": False,
        "model": model_name,
        "days": 0,
        "buys": 0,
        "sells": 0,
        "pending_buys": 0,
        "pending_sells": 0,
        "last_date": last_date,
    }

    for date in process_dates:
        rows_pred = pred_records.get(date, [])
        signals: dict[str, tuple[str, float]] = {}
        for row in rows_pred:
            src = _text(row.get("src_name"))
            conf = _to_float(row.get("conf"))
            if not src or conf is None:
                continue
            previous = signals.get(src)
            if previous is None or conf > previous[1]:
                signals[src] = (_text(row.get("pred")), conf)

        # 1) 执行上一交易日挂起的卖出（K+1 开盘，跌停 / 无行情挂起）
        still_pending_sells: list[dict] = []
        trade_map = {t["trade_id"]: t for t in
                     _collect_open_trades(ledger, levels, code_to_src, market)}
        for order in pending_sells:
            tid = _text(order.get("trade_id"))
            trade = trade_map.get(tid)
            if trade is None or trade["remaining"] <= 0:
                continue
            src = _text(order.get("src_name")) or trade["src_name"]
            st = market.get(src)
            if st is None or not st.has(date):
                still_pending_sells.append(order)
                continue
            olu = st.value(st.olu, date)
            if _finite(olu) and olu <= -LIMIT_TOL:
                still_pending_sells.append(order)
                continue
            price = st.value(st.open, date)
            if not _finite(price) or price <= 0:
                still_pending_sells.append(order)
                continue
            shares = min(_to_int(order.get("shares")) or trade["remaining"],
                         trade["remaining"])
            if shares <= 0:
                continue
            high = _max_high_between(st, trade["buy_date"], date)
            hold = _hold_days(st, trade["buy_date"], date, calendar_pos)
            ledger.add_sell(
                tid, date, price, shares, _text(order.get("reason")),
                sell_conf=order.get("conf"), high_price=high,
                hold_days=hold, dd_level=order.get("reason_value"))
            trade["remaining"] -= shares
            stats["sells"] += 1
            logging.info("[drill] 卖出 %s %s %.3f x %d 股（%s，%s）",
                         date, src, price, shares, tid,
                         _text(order.get("reason")))
        pending_sells = still_pending_sells

        # 2) 执行上一交易日挂起的买入（K+1 开盘，涨停 / 无行情 / 现金不足放弃）
        for order in pending_buys:
            src = _text(order.get("src_name"))
            st = market.get(src)
            if st is None or not st.has(date):
                logging.info("[drill] %s %s 无行情，放弃买入", date, src)
                continue
            olu = st.value(st.olu, date)
            if _finite(olu) and olu >= LIMIT_TOL:
                logging.info("[drill] %s %s 开盘涨停，放弃买入", date, src)
                continue
            price = st.value(st.open, date)
            if not _finite(price) or price <= 0:
                logging.info("[drill] %s %s 开盘价无效，放弃买入", date, src)
                continue
            lot = lot_size(st.code)
            shares = buy_shares(price, lot, buy_cfg.get("budget"))
            if cash_pooling is not None:
                cash = _cash_balance(ledger, cash_pooling)
                cost = price * shares
                if cash is None or cost > cash + PRICE_EPS:
                    logging.info(
                        "[drill] %s %s 现金不足，放弃买入（需 %.2f，可用 %.2f）",
                        date, src, cost, cash if cash is not None else 0.0)
                    continue
            name = st.name or _text(order.get("name"))
            conf = _to_float(order.get("conf"))
            tid = ledger.add_buy(
                st.code, name, date, price, shares,
                buy_reason=BUY_REASON_AI, buy_conf=conf,
                current_price=price, hold_days=1)
            stats["buys"] += 1
            logging.info("[drill] 买入 %s %s %.3f x %d 股（%s）",
                         date, src, price, shares, tid)
        pending_buys = []

        # 3) 更新当日收盘快照（每笔交易独立计算买入至今最高价 / 持仓交易日数）
        trades = _collect_open_trades(ledger, levels, code_to_src, market)
        for trade in trades:
            st = market.get(trade["src_name"])
            if st is None or not st.has(date):
                continue
            high = _max_high_between(st, trade["buy_date"], date)
            hold = _hold_days(st, trade["buy_date"], date, calendar_pos)
            close = st.value(st.close, date)
            _update_snapshot(trade["last_row"], high, hold, close)
            if _finite(high):
                trade["high_price"] = (max(trade["high_price"], high)
                                       if trade["high_price"] is not None
                                       else high)
            if hold is not None:
                trade["hold_days"] = hold

        # 4) 收盘后卖出判定（超时 > 止盈 > 止损 > 最大回落 > 卖出标签）
        pending_ids = {_text(o.get("trade_id")) for o in pending_sells}
        fifo_first: dict[str, str] = {}
        for trade in trades:
            if trade["trade_id"] in pending_ids:
                continue
            src = trade["src_name"]
            current = fifo_first.get(src)
            if current is None or (_trade_order_key(trade["trade_id"])
                                   < _trade_order_key(current)):
                fifo_first[src] = trade["trade_id"]
        new_pending_sells: list[dict] = []
        for trade in trades:
            tid = trade["trade_id"]
            if tid in pending_ids:
                continue
            st = market.get(trade["src_name"])
            if st is None or not st.has(date):
                continue
            close = st.value(st.close, date)
            if not _finite(close) or close <= 0:
                continue
            buy_price = trade["buy_price"]
            if not _finite(buy_price) or buy_price <= 0:
                continue
            held = trade["hold_days"]
            if held is None:
                held = _hold_days(st, trade["buy_date"], date, calendar_pos)
                if held is not None:
                    _update_snapshot(trade["last_row"], None, held)
                    trade["hold_days"] = held
            pnl = (close - buy_price) / buy_price
            can_same_day = date > trade["buy_date"]
            reason = ""
            shares = 0
            immediate = False
            sell_conf = None
            dd_level = None

            if held is not None and held >= int(sell_cfg["timeout"]):
                reason, shares = REASON_TIMEOUT, trade["remaining"]
            elif pnl >= float(sell_cfg["max_take_profit"]) / 100.0:
                reason, shares = REASON_MAX_TP, trade["remaining"]
            elif can_same_day and pnl <= float(sell_cfg["max_stop_loss"]) / 100.0:
                reason, shares = REASON_MAX_SL, trade["remaining"]
                immediate = True
            else:
                if can_same_day and levels and trade["dd_stage"] < len(levels):
                    high = trade["high_price"]
                    if _finite(high) and high > 0:
                        drawdown = (close - high) / buy_price * 100.0
                        hit = None
                        for i in range(trade["dd_stage"], len(levels)):
                            if drawdown <= levels[i]:
                                hit = i
                        if hit is not None:
                            dd_level = levels[hit]
                            if hit == len(levels) - 1:
                                shares = trade["remaining"]
                            else:
                                shares = sell_shares(
                                    trade["remaining"],
                                    lot_size(trade["code"]),
                                    DRAWDOWN_SELL_RATIO)
                            reason = REASON_MAX_DD
                            immediate = True
                if not reason and fifo_first.get(trade["src_name"]) == tid:
                    signal = signals.get(trade["src_name"])
                    if signal is not None:
                        label, conf = signal
                        if (label == sell_label and conf is not None
                                and conf >= sell_conf_min):
                            reason = REASON_AI
                            shares = sell_shares(
                                trade["remaining"],
                                lot_size(trade["code"]),
                                float(sell_cfg.get("mount", 1.0)))
                            sell_conf = conf

            if not reason or shares <= 0:
                continue
            if immediate:
                ledger.add_sell(
                    tid, date, close, shares, reason,
                    sell_conf=None, high_price=trade["high_price"],
                    hold_days=trade["hold_days"], dd_level=dd_level)
                stats["sells"] += 1
                logging.info("[drill] 当日卖出 %s %s %.3f x %d 股（%s，%s）",
                             date, trade["src_name"], close, shares, tid, reason)
            else:
                new_pending_sells.append({
                    "trade_id": tid,
                    "src_name": trade["src_name"],
                    "code": trade["code"],
                    "decision_date": date,
                    "shares": int(shares),
                    "reason": reason,
                    "conf": sell_conf,
                })
                logging.info("[drill] 挂起卖出 %s %s x %d 股（%s，%s）",
                             date, trade["src_name"], shares, tid, reason)

        # 5) 收盘后买入候选 -> 挂起下一交易日开盘买入
        top = max(1, int(buy_cfg.get("top", 1)))
        max_price = float(buy_cfg.get("max_price", float("inf")))
        avoid_st = bool(buy_cfg.get("avoid_st", True))
        avoid_new = bool(buy_cfg.get("avoid_new", True))
        new_days = int(buy_cfg.get("new_days", NEW_STOCK_DAYS))
        scored: list[tuple[float, str, str, str]] = []
        for row in rows_pred:
            if _text(row.get("pred")) != buy_label:
                continue
            conf = _to_float(row.get("conf"))
            if conf is None or conf < buy_conf_min:
                continue
            src = _text(row.get("src_name"))
            st = market.get(src)
            if st is None or not st.has(date):
                continue
            close = st.value(st.close, date)
            if not _finite(close) or close <= 0:
                continue
            if close >= max_price - PRICE_EPS:
                continue
            if avoid_st and st.is_st[st.pos[date]]:
                continue
            if avoid_new and _is_new_stock(st, date, market_earliest, new_days):
                continue
            scored.append((float(conf), src,
                           _text(row.get("code")) or st.code,
                           _text(row.get("name")) or st.name))
        scored.sort(key=lambda item: (-item[0], item[1]))
        new_pending_buys: list[dict] = []
        available: float | None = None
        pending_sell_ids = {_text(o.get("trade_id"))
                            for o in pending_sells + new_pending_sells
                            if _text(o.get("trade_id"))}
        if cash_pooling is not None:
            available = (_cash_balance(ledger, cash_pooling) or 0.0) \
                + _pending_sell_proceeds(pending_sells + new_pending_sells,
                                         market, date)
        for conf, src, code, name in scored[:top]:
            st = market.get(src)
            if available is not None and st is not None and st.has(date):
                close = st.value(st.close, date)
                if _finite(close) and close > 0:
                    est_shares = buy_shares(close, lot_size(st.code),
                                            buy_cfg.get("budget"))
                    est_cost = close * est_shares
                    if available + PRICE_EPS < est_cost:
                        available, weed_orders = _weed_out_plan(
                            ledger, levels, code_to_src, market, calendar_pos,
                            date, available, est_cost, pending_sell_ids,
                            weed_days)
                        for weed_order in weed_orders:
                            pending_sell_ids.add(
                                _text(weed_order.get("trade_id")))
                            new_pending_sells.append(weed_order)
                    if available + PRICE_EPS < est_cost:
                        logging.info(
                            "[drill] %s %s 资金不足且无可淘汰持仓，放弃买入",
                            date, src)
                        continue
                    available -= est_cost
            new_pending_buys.append({
                "src_name": src,
                "code": normalize_code(code),
                "name": name,
                "decision_date": date,
                "conf": conf,
            })
        for order in new_pending_buys:
            logging.info("[drill] 挂起买入 %s %s（conf=%.4f）",
                         date, order["src_name"], order["conf"])

        pending_sells = pending_sells + new_pending_sells
        pending_buys = new_pending_buys
        stats["days"] += 1
        stats["last_date"] = date

    ledger.save()
    state_out = {
        "model": model_name,
        "last_date": stats["last_date"] or last_date,
        "pending_buys": pending_buys,
        "pending_sells": pending_sells,
    }
    _save_state(state_path, state_out)
    stats["pending_buys"] = len(pending_buys)
    stats["pending_sells"] = len(pending_sells)
    stats["open_trades"] = len(_collect_open_trades(
        ledger, levels, code_to_src, market))
    logging.info(
        "[drill] 完成: 模型=%s，处理交易日=%d，买入=%d，卖出=%d，"
        "待开盘买入=%d，待开盘卖出=%d，未清仓=%d，记录=%s",
        model_name, stats["days"], stats["buys"], stats["sells"],
        stats["pending_buys"], stats["pending_sells"],
        stats["open_trades"], drill_root)
    return stats
