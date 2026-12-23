#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""weekday 演习入口：读取最新 AI 全量预测，在 record.drill_path 执行模拟交易。

流程：
    1. 扫描 test_output/pred-*/predictions.csv，取各信号交易日的全量预测；
    2. 读取 config/paper_trading.json（交易规则 + drill_path）与 classify_train.json
       的 weather 交易日历；
    3. 读取 drill_path 已有交易记录与 state JSON（pending 买卖单），
       严格按 K+1 开盘规则推进上次处理日之后的所有交易日；
    4. 交易记录写回 <drill_path>/<模型名>-paper-trading-trades.csv，
       pending/state 写回 <drill_path>/<模型名>-drill-state.json。
    5. 同一信号交易日重复执行会幂等跳过；此时可用 --refresh 只刷新未清仓持仓的
       快照（current_price / 浮盈 / high_price / hold_days），不下单、不改 state。

用法：
    python3 scripts/drill_trading.py [--config config/paper_trading.json]
        [--predict-config config/classify_train.json]
        [--predictions-root test_output] [--date YYYY-MM-DD] [--refresh] [-v]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paper_trading.config import (  # noqa: E402
    DEFAULT_CONFIG,
    load_paper_config,
)
from src.paper_trading.drill import (  # noqa: E402
    load_predictions_by_date,
    load_weather_calendar,
    refresh_snapshots,
    run_drill,
)

DEFAULT_PREDICT_CONFIG = PROJECT_ROOT / "config" / "classify_train.json"
DEFAULT_PREDICTIONS_ROOT = PROJECT_ROOT / "test_output"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="weekday 演习模拟交易")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="模拟盘配置（默认 config/paper_trading.json）")
    parser.add_argument("--predict-config", type=Path,
                        default=DEFAULT_PREDICT_CONFIG,
                        help="预测配置（用于读取 weather 交易日历）")
    parser.add_argument("--predictions-root", type=Path,
                        default=DEFAULT_PREDICTIONS_ROOT,
                        help="预测输出根目录（默认 test_output）")
    parser.add_argument("--date", type=str, default=None,
                        help="截止信号交易日 YYYY-MM-DD（默认取最新预测日）")
    parser.add_argument("--model-name", type=str, default=None,
                        help="覆盖 drill 记录文件名中的模型名（默认取 predictions.csv）")
    parser.add_argument("--refresh", action="store_true",
                        help="只刷新未清仓持仓快照（current_price / 浮盈 / high_price / "
                             "hold_days），不下单、不推进 state；同交易日重跑 drill 时用")
    parser.add_argument("-v", "--verbose", action="store_true", help="调试日志")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_paper_config(args.config)
    calendar = load_weather_calendar(args.predict_config)
    if args.refresh:
        refresh_snapshots(cfg, calendar,
                          model_name=args.model_name, as_of=args.date)
        return 0
    predictions = load_predictions_by_date(args.predictions_root,
                                           end_date=args.date)
    if not predictions:
        logging.warning("[drill] 未找到 predictions.csv（先运行预测步骤）")
        return 0
    stats = run_drill(cfg, predictions, calendar,
                      model_name=args.model_name, as_of=args.date)
    if stats.get("skipped"):
        logging.info("[drill] 跳过: %s", stats.get("reason") or
                     f"已处理到 {stats.get('last_date')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
