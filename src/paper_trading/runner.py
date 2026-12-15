# -*- coding: utf-8 -*-
"""模拟盘运行封装：逐股推理 + 单次回测 + 结果统计。

供 CLI（scripts/paper_trading.py）与批量抽样（scripts/paper_trading_sweep.py）共用，
避免重复实现「装载 → 推理 → 撮合 → 统计」这条链路。
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.paper_trading.data import load_market, pick_range
from src.paper_trading.engine import run_engine
from src.paper_trading.infer import Predictor


def build_signals(predictor: Predictor, market: dict, pool: list[str],
                  preprocessed_dir: Path, trade_dates: list[str],
                  log_every: int = 200) -> dict:
    """逐股推理交易区间每一天，返回 {日期: {源名: (标签, 置信度)}}。

    只读取推理所需的特征列；窗口内特征不完整（含 NaN）的日期跳过，
    与训练 / verify 的窗口口径一致。
    """
    items = list(predictor.params["items"])
    seq_len = int(predictor.params["seq_len"])
    preprocessed_dir = Path(preprocessed_dir)
    signals: dict[str, dict[str, tuple]] = {}
    ok = 0
    skipped = 0

    for n, src in enumerate(pool, 1):
        st = market.get(src)
        if st is None:
            continue
        path = preprocessed_dir / f"{src}.csv"
        if not path.exists():
            skipped += 1
            continue
        try:
            header = pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns
        except Exception as exc:  # noqa: BLE001
            logging.warning("读取预处理文件失败 %s: %s", path, exc)
            skipped += 1
            continue
        if not all(c in header for c in items):
            skipped += 1
            continue
        try:
            df = pd.read_csv(path, encoding="utf-8-sig",
                             usecols=[c for c in items if c in header])
        except Exception as exc:  # noqa: BLE001
            logging.warning("读取预处理文件失败 %s: %s", path, exc)
            skipped += 1
            continue

        targets: list[tuple[str, int]] = []
        for d in trade_dates:
            abs_i = st.abs_index(d)
            if abs_i is None:
                continue
            lo = abs_i - seq_len + 1
            if lo < 0 or abs_i >= len(df):
                continue
            if df.iloc[lo:abs_i + 1][items].isna().any().any():
                continue
            targets.append((d, abs_i))
        if not targets:
            skipped += 1
            continue

        preds = predictor.predict_rows(df, [i for _, i in targets])
        for d, abs_i in targets:
            hit = preds.get(abs_i)
            if hit is not None:
                signals.setdefault(d, {})[src] = hit
        ok += 1
        if log_every and n % log_every == 0:
            logging.info("推理进度 %d/%d（可用 %d，跳过 %d）",
                         n, len(pool), ok, skipped)

    counts: dict[str, int] = {}
    max_conf: dict[str, float] = {}
    for day_sig in signals.values():
        for label, conf in day_sig.values():
            counts[label] = counts.get(label, 0) + 1
            if conf is not None:
                max_conf[label] = max(max_conf.get(label, 0.0), float(conf))
    logging.info("推理完成：可用股票 %d 只，跳过 %d 只，信号日 %d 天",
                 ok, skipped, len(signals))
    logging.info("推理标签分布: %s（各类最高置信度 %s）",
                 counts, {k: round(v, 3) for k, v in max_conf.items()})
    return signals


def run_once(cfg: dict, predictor: Predictor, pool: list[str],
             calendar: list[str], days: int, seed: int,
             limit: int | None = None) -> dict:
    """在交易日历中按 seed 随机取区间，跑一次完整回测。

    返回 {"result", "market", "warm_dates", "trade_dates", "signals"}。
    """
    record = cfg["record"]
    seq_len = int(predictor.params["seq_len"])
    warm_dates, trade_dates = pick_range(calendar, days, warmup=seq_len, seed=seed)
    calendar_slice = list(warm_dates) + list(trade_dates)
    market = load_market(pool, record["preprocessed"], record["share_path"],
                         predictor.params["items"], keep_dates=calendar_slice,
                         limit=limit)
    signals = build_signals(predictor, market, list(market.keys()),
                            record["preprocessed"], trade_dates)
    result = run_engine(market, calendar_slice, trade_dates, signals, cfg)
    return {"result": result, "market": market, "warm_dates": warm_dates,
            "trade_dates": trade_dates, "signals": signals}


def _last_close(market: dict, trade_dates: list[str], src: str) -> float:
    st = market.get(src)
    if st is None:
        return float("nan")
    for d in reversed(trade_dates):
        v = st.value(st.close, d)
        if v == v:  # 非 NaN
            return v
    return float("nan")


def trade_rows(result, market: dict) -> list[dict]:
    """把每笔交易摊平成一行（逐笔明细，供收益归因分析）。

    利润口径与 summarize_result 一致：已卖金额 + 剩余股数 x 区间末收盘价 - 成本；
    持仓天数按交易区间内的交易日计（买入成交日记为第 1 天）。
    """
    dates = list(result.trade_dates)
    pos = {d: i for i, d in enumerate(dates)}
    rows: list[dict] = []
    for t in result.trades:
        profit = t.profit(_last_close(market, dates, t.src_name))
        cost = t.cost()
        buy_i = pos.get(t.buy_date, 0)
        close_i = pos.get(t.close_date, len(dates) - 1) if t.close_date else buy_i
        rows.append({
            "trade_id": t.trade_id,
            "code": t.code,
            "name": t.name,
            "buy_date": t.buy_date,
            "buy_price": round(t.buy_price, 4),
            "shares": int(t.shares),
            "cost": round(cost, 2),
            "close_date": t.close_date or dates[-1] if dates else "",
            "close_reason": t.close_reason or "open",
            "hold_days": int(close_i - buy_i + 1),
            "sold_amount": round(t.sold_amount, 2),
            "profit": round(profit, 4),
            "return": round(profit / cost, 6) if cost else 0.0,
        })
    return rows


def summarize_result(result, market: dict) -> dict:
    """单次回测的收益统计（含峰值资金占用与利润曲线最大回撤）。"""
    trades = list(result.trades)
    dates = list(result.trade_dates)
    profits: list[float] = []
    returns: list[float] = []
    for t in trades:
        p = t.profit(_last_close(market, dates, t.src_name))
        profits.append(p)
        cost = t.cost()
        returns.append(p / cost if cost else 0.0)

    # 峰值资金占用用每日快照（daily_holdings），不能看 trade.remaining：
    # 回测结束时未平仓交易已全部清仓，remaining 恒为 0。
    peak_exposure = 0.0
    for d in dates:
        mv = 0.0
        for src, shares in (result.daily_holdings.get(d) or {}).items():
            if shares <= 0:
                continue
            st = market.get(src)
            v = st.value(st.close, d) if st is not None else float("nan")
            if v == v:
                mv += shares * v
        peak_exposure = max(peak_exposure, mv)

    curve: list[float] = []
    for d in dates:
        curve.append(sum(result.daily_profit.get(d, {}).values()))
    drawdown = 0.0
    run_max = 0.0
    for v in curve:
        run_max = max(run_max, v)
        drawdown = min(drawdown, v - run_max)

    total = sum(profits)
    wins = sum(1 for p in profits if p > 0)
    return {
        "trades": len(trades),
        "closed": sum(1 for t in trades if not t.is_open),
        "wins": wins,
        "losses": sum(1 for p in profits if p < 0),
        "win_rate": (wins / len(trades)) if trades else 0.0,
        "profit": total,
        "avg_profit": (total / len(trades)) if trades else 0.0,
        "avg_return": (sum(returns) / len(returns)) if returns else 0.0,
        "cost": sum(t.cost() for t in trades),
        "peak_exposure": peak_exposure,
        "exposure_return": (total / peak_exposure) if peak_exposure > 0 else None,
        "max_drawdown": drawdown,
        "start": dates[0] if dates else "",
        "end": dates[-1] if dates else "",
    }
