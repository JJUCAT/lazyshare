#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比「无限资金」与「有限资金（cash_pooling + weed_out）」的模拟盘回测。

同一模型 / 股票池 / 随机区间 / 推理信号下，只切换配置：
    - 无限资金：buy.cash_pooling = None，sell.weed_out.hold_days = None
    - 有限资金：沿用 config/paper_trading.json 的 cash_pooling 与 weed_out

输出两份统计并写入 csv（默认 test_output/cash_pooling_compare-<时间>.csv）。

用法（推理需要 tsai conda 环境）：
    python3 scripts/compare_cash_pooling.py [--config config/paper_trading.json]
        [--days 200] [--seed 42] [--limit N] [--model models/*.pkl]
        [--out FILE] [-v]
"""
from __future__ import annotations

import argparse
import copy
import logging
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.paper_trading.config import (  # noqa: E402
    DEFAULT_CONFIG,
    load_paper_config,
)
from src.paper_trading.data import (  # noqa: E402
    load_calendar,
    load_market,
    load_pool,
    pick_range,
)
from src.paper_trading.engine import REASON_WEED_OUT, run_engine  # noqa: E402
from src.paper_trading.infer import (  # noqa: E402
    Predictor,
    find_latest_model,
    load_manifest,
    resolve_params,
)
from src.paper_trading.runner import (  # noqa: E402
    build_signals,
    summarize_result,
    trade_rows,
)
from src.train.data import DEFAULT_CONFIG as TRAIN_CONFIG  # noqa: E402

SUMMARY_COLUMNS = (
    "mode",
    "start",
    "end",
    "cash_pooling",
    "trades",
    "buy_fills",
    "sell_fills",
    "weed_out_fills",
    "win_rate",
    "profit",
    "avg_return",
    "peak_exposure",
    "exposure_return",
    "max_drawdown",
    "final_cash",
    "return_on_pool",
    "sell_reasons",
)


def _result_stats(result, market: dict, cfg: dict) -> dict:
    """单次回测的统计 + 资金约束相关指标。"""
    stats = summarize_result(result, market)
    buy_fills = [f for f in result.fills if f.side == "B"]
    sell_fills = [f for f in result.fills if f.side == "S"]
    reasons: dict[str, int] = {}
    for fill in sell_fills:
        reasons[fill.reason] = reasons.get(fill.reason, 0) + 1
    pool = cfg["buy"].get("cash_pooling")
    stats["buy_fills"] = len(buy_fills)
    stats["sell_fills"] = len(sell_fills)
    stats["weed_out_fills"] = reasons.get(REASON_WEED_OUT, 0)
    stats["sell_reasons"] = reasons
    stats["cash_pooling"] = pool
    if pool is None:
        stats["final_cash"] = None
        stats["return_on_pool"] = None
    else:
        pool_value = float(pool)
        stats["final_cash"] = pool_value + stats["profit"]
        stats["return_on_pool"] = stats["profit"] / pool_value
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="无限资金 vs 有限资金 模拟盘对比")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="模拟盘配置（默认 config/paper_trading.json）")
    parser.add_argument("--train-config", type=Path, default=TRAIN_CONFIG,
                        help="训练配置（模型清单缺失时用于取推理参数）")
    parser.add_argument("--model", type=Path, default=None,
                        help="模型 pkl（默认取 record.models 下最新）")
    parser.add_argument("--days", type=int, default=None,
                        help="交易区间交易日数（默认取 record.days）")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机起点种子（默认 42）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只取股票池前 N 只（快速验证）")
    parser.add_argument("--out", type=Path, default=None,
                        help="对比结果 csv 输出路径")
    parser.add_argument("-v", "--verbose", action="store_true", help="调试日志")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        from tsai.inference import load_learner  # noqa: F401
    except ModuleNotFoundError:
        logging.error(
            "未找到 tsai.inference：推理必须在 tsai conda 环境运行。\n"
            "        推荐: conda run -n tsai python scripts/compare_cash_pooling.py")
        return 1

    cfg = load_paper_config(args.config)
    record = cfg["record"]
    days = int(args.days) if args.days else record["days"]
    model_path = (Path(args.model) if args.model
                  else find_latest_model(record["models"]))
    params = resolve_params(load_manifest(model_path), args.train_config)
    logging.info("模型: %s（seq_len=%d）", model_path.name, params["seq_len"])
    predictor = Predictor(model_path, params)

    pool = load_pool(record["dataset"], limit=args.limit)
    cache = PROJECT_ROOT / "test_output" / ".paper_trading_calendar.json"
    calendar = load_calendar(pool, record["preprocessed"], cache_path=cache)
    warm_dates, trade_dates = pick_range(calendar, days,
                                         warmup=params["seq_len"],
                                         seed=args.seed)
    logging.info("股票池 %d 只，交易区间 %s ~ %s（%d 个交易日）",
                 len(pool), trade_dates[0], trade_dates[-1], len(trade_dates))

    calendar_slice = list(warm_dates) + list(trade_dates)
    market = load_market(pool, record["preprocessed"], record["share_path"],
                         params["items"], keep_dates=calendar_slice,
                         limit=args.limit)
    logging.info("可用行情: %d 只", len(market))

    signals = build_signals(predictor, market, list(market.keys()),
                            record["preprocessed"], trade_dates)

    limited_cfg = copy.deepcopy(cfg)
    unlimited_cfg = copy.deepcopy(cfg)
    unlimited_cfg["buy"]["cash_pooling"] = None
    unlimited_cfg["sell"]["weed_out"] = {"hold_days": None}

    rows: list[dict] = []
    trades_by_mode: dict[str, list[dict]] = {}
    for mode, mode_cfg in (("unlimited", unlimited_cfg),
                           ("limited", limited_cfg)):
        result = run_engine(market, calendar_slice, trade_dates, signals,
                            mode_cfg)
        stats = _result_stats(result, market, mode_cfg)
        stats["mode"] = mode
        rows.append(stats)
        trades_by_mode[mode] = [
            {"mode": mode, **row}
            for row in trade_rows(result, market)
        ]
        logging.info(
            "[%s] 交易 %d 笔，利润 %.2f，胜率 %.1f%%，峰值占用 %.0f，"
            "占用收益率 %s，回撤 %.2f，weed_out %d 笔",
            mode, stats["trades"], stats["profit"], stats["win_rate"] * 100,
            stats["peak_exposure"],
            ("%.2f%%" % (stats["exposure_return"] * 100)
             if stats["exposure_return"] is not None else "-"),
            stats["max_drawdown"], stats["weed_out_fills"])

    frame = pd.DataFrame(rows)
    for col in SUMMARY_COLUMNS:
        if col not in frame.columns:
            frame[col] = None
    frame = frame[list(SUMMARY_COLUMNS)]
    out = args.out or (PROJECT_ROOT / "test_output"
                       / f"cash_pooling_compare-{datetime.now():%Y%m%d-%H%M%S}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, encoding="utf-8-sig")
    trades_out = out.with_name(out.stem + "-trades.csv")
    all_trades = trades_by_mode.get("unlimited", []) + \
        trades_by_mode.get("limited", [])
    if all_trades:
        pd.DataFrame(all_trades).to_csv(trades_out, index=False,
                                        encoding="utf-8-sig")
        logging.info("逐笔明细已写入: %s", trades_out)
    logging.info("对比结果已写入: %s", out)

    print("\n==== 无限资金 vs 有限资金 对比 ====")
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
