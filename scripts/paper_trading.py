#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""启动模拟盘回测（见 paper_trading.md）。

流程：
    1. 读取 config/paper_trading.json；
    2. 取 record.models 下最新模型（含子目录），从模型清单 / 训练配置确定推理参数；
    3. 股票池 = record.dataset 的一级子目录；交易日历 = 池内日期并集，
       随机取 record.days 个连续交易日为交易区间，之前取 seq_len 个交易日为预热段；
    4. 逐股读取 record.preprocessed 的连续特征，对交易区间逐日推理（K 日收盘后）；
    5. 引擎按 K+1 开盘价撮合，导出 test_output/paper_trading_record/<模型名>-<起>-<止>/*.csv；
    6. 同时按 record.paper_path 导出实盘每笔交易记录 CSV（文件名含模型名）。

用法（推理需要 tsai conda 环境）：
    python3 scripts/paper_trading.py [--config config/paper_trading.json]
        [--model models/*.pkl] [--days 90] [--seed 42] [--limit N]
        [--out DIR] [--calendar-cache FILE] [--train-config config/classify_train.json] [-v]

    --limit N   只取股票池前 N 只（快速验证用）
    --days N    覆盖 record.days
    --seed N    随机起点种子（默认 42，固定可复现）
"""
from __future__ import annotations

import argparse
import logging
import sys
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
from src.paper_trading.engine import run_engine  # noqa: E402
from src.paper_trading.infer import (  # noqa: E402
    Predictor,
    find_latest_model,
    load_manifest,
    resolve_params,
)
from src.paper_trading.paper_record import export_result_records  # noqa: E402
from src.paper_trading.record import export_records, summarize  # noqa: E402
from src.paper_trading.runner import build_signals  # noqa: E402
from src.train.data import DEFAULT_CONFIG as TRAIN_CONFIG  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="模拟盘回测（paper trading）")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="模拟盘配置（默认 config/paper_trading.json）")
    parser.add_argument("--train-config", type=Path, default=TRAIN_CONFIG,
                        help="训练配置（模型清单缺失时用于取推理参数）")
    parser.add_argument("--model", type=Path, default=None,
                        help="模型 pkl（默认取 record.models 下最新）")
    parser.add_argument("--days", type=int, default=None,
                        help="覆盖 record.days（交易日数）")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机起点种子（默认 42）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只取股票池前 N 只（快速验证）")
    parser.add_argument("--out", type=Path, default=None,
                        help="记录输出根目录（默认取配置 output）")
    parser.add_argument("--calendar-cache", type=Path, default=None,
                        help="交易日历缓存文件（默认 test_output/.paper_trading_calendar.json）")
    parser.add_argument("-v", "--verbose", action="store_true", help="调试日志")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # 先检查 tsai 环境：推理依赖 tsai / torch，必须在 tsai conda 环境运行，
    # 否则要等日历 / 行情装载（数十分钟）之后才在推理阶段报 ModuleNotFoundError。
    try:
        from tsai.inference import load_learner  # noqa: F401
    except ModuleNotFoundError:
        logging.error(
            "未找到 tsai.inference：推理必须在 tsai conda 环境运行。\n"
            "        推荐: bash scripts/paper_trading.sh [参数...]\n"
            "        或:   conda run -n tsai python scripts/paper_trading.py [参数...]")
        return 1

    cfg = load_paper_config(args.config)
    record = cfg["record"]
    days = int(args.days) if args.days else record["days"]

    model_path = Path(args.model) if args.model else find_latest_model(record["models"])
    model_name = model_path.stem
    manifest = load_manifest(model_path)
    params = resolve_params(manifest, args.train_config)
    logging.info("模型: %s（推理参数来源: %s）", model_path.name, params["source"])
    logging.info("推理参数: seq_len=%d items=%s", params["seq_len"], params["items"])
    predictor = Predictor(model_path, params)

    pool = load_pool(record["dataset"], limit=args.limit)
    logging.info("股票池: %d 只", len(pool))

    cache = args.calendar_cache or (PROJECT_ROOT / "test_output"
                                    / ".paper_trading_calendar.json")
    calendar = load_calendar(pool, record["preprocessed"], cache_path=cache)
    warm_dates, trade_dates = pick_range(calendar, days, warmup=params["seq_len"],
                                         seed=args.seed)
    logging.info("交易区间: %s ~ %s（%d 个交易日，预热 %d 天）",
                 trade_dates[0], trade_dates[-1], len(trade_dates), len(warm_dates))

    calendar_slice = list(warm_dates) + list(trade_dates)
    market = load_market(pool, record["preprocessed"], record["share_path"],
                         params["items"], keep_dates=calendar_slice, limit=args.limit)
    logging.info("可用行情: %d 只", len(market))

    signals = build_signals(predictor, market, list(market.keys()),
                            record["preprocessed"], trade_dates)
    buy_label = cfg["buy"]["label"]
    buy_conf = cfg["buy"]["less_confidence"]
    hits = sum(1 for day in signals.values() for lab, c in day.values()
               if lab == buy_label and c is not None and c >= buy_conf)
    logging.info("满足买入条件的信号（%s 且 conf >= %.2f）: %d 个",
                 buy_label, buy_conf, hits)

    result = run_engine(market, calendar_slice, trade_dates, signals, cfg)

    out_root = Path(args.out) if args.out else cfg["output"]
    out_dir, files = export_records(result, market, out_root, model_name,
                                    record["share_path"], record["share_item"])
    paper_files = export_result_records(result, market, record["paper_path"],
                                        model_name)
    stats = summarize(result)
    logging.info("回测完成：交易 %d 笔（已平仓 %d，未平仓 %d），成交 %d 条",
                 stats["trades"], stats["closed"], stats["open"], stats["fills"])
    logging.info("已实现利润 %.2f，组合利润（含浮盈）%.2f",
                 stats["realized_profit"], stats["total_profit"])
    logging.info("记录目录: %s（%d 个文件）", out_dir, len(files))
    logging.info("实盘交易记录: %s（%d 个文件）", record["paper_path"],
                 len(paper_files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
