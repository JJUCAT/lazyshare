#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""布林带交易筛选（weekday 流程步骤）：扫描信号 → 追加邮件报告。

功能（实现在 src/prediction/bollinger.py）：
    1. 扫描最新交易日，找出「跌破 3 倍下轨后 10 日内上穿 2 倍下轨 + 放量」的
       创业板 / 沪深主板股票（次日开盘价买入 2 笔）——只在邮件里列出，不回写配置
    2. 读取 config/watch.json 的 boll_watch（人工维护），列出其中当日上穿
       2 倍 / 3 倍上轨的股票作为卖出提示
    3. 把「布林带交易」章节追加到最新 pred-<date>/prediction.log，
       邮件正文即该文件，故内容随 weekday 邮件一并发出

注意：boll_watch 由人工维护，本脚本只读取、不写入。

用法：
    python3 scripts/boll_watch.py                      # 扫描 + 追加报告
    python3 scripts/boll_watch.py --dry-run            # 只打印，不写文件
    python3 scripts/boll_watch.py --as-of 2026-11-30   # 回溯某日复盘
    python3 scripts/boll_watch.py --limit 300 -v       # 小样本调试
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction.bollinger import (  # noqa: E402
    DEFAULT_SHARE,
    DEFAULT_WATCH,
    append_to_report,
    build_lines,
    load_boll_watch,
    scan,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="布林带交易筛选：买入信号与 boll_watch 卖出提示追加到预测邮件")
    parser.add_argument("--share", type=Path, default=DEFAULT_SHARE,
                        help=f"原始日线目录（默认: {DEFAULT_SHARE}）")
    parser.add_argument("--watch", type=Path, default=DEFAULT_WATCH,
                        help=f"watch 配置（只读取 boll_watch，默认: {DEFAULT_WATCH}）")
    parser.add_argument("--period", type=int, default=25, help="布林带周期（默认 25）")
    parser.add_argument("--k", type=float, default=3.0, help="外轨倍数（默认 3）")
    parser.add_argument("--k2", type=float, default=2.0, help="内轨倍数（默认 2）")
    parser.add_argument("--vol-ma", type=int, default=5, help="买点放量均量线（默认 5）")
    parser.add_argument("--warmup", type=int, default=60,
                        help="剔除上市不足 N 个交易日的次新股（默认 60）")
    parser.add_argument("--reentry-window", type=int, default=10,
                        help="跌破 3 倍下轨后允许上穿 2 倍下轨的窗口（默认 10 日）")
    parser.add_argument("--take-profit", type=float, default=0.10,
                        help="报告展示用的止盈比例（默认 0.10）")
    parser.add_argument("--stop-loss", type=float, default=0.08,
                        help="报告展示用的止损比例（默认 0.08）")
    parser.add_argument("--top", type=int, default=10, help="邮件展示买入前 N 只（默认 10）")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="仅扫描前 N 个文件（调试）")
    parser.add_argument("--as-of", default="",
                        help="回溯扫描到指定日期（YYYY-MM-DD，默认最新交易日）")
    parser.add_argument("--no-log", action="store_true",
                        help="不把报告追加到 prediction.log")
    parser.add_argument("--dry-run", action="store_true", help="只打印，不写文件")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    if not args.share.is_dir():
        logging.error("日线目录不存在: %s", args.share)
        return 1

    watch_codes = load_boll_watch(args.watch)
    logging.info("boll_watch（人工维护，只读）%d 只: %s", len(watch_codes),
                 ",".join(watch_codes) if watch_codes else "-")

    result = scan(
        share_dir=args.share,
        watch_codes=watch_codes,
        period=args.period, k=args.k, k2=args.k2, vol_ma=args.vol_ma,
        warmup=args.warmup, window=args.reentry_window,
        workers=args.workers, limit=args.limit, as_of=args.as_of,
    )
    logging.info("扫描 %d 个文件，最新交易日 %s；买入信号 %d 只，卖出提示 %d 只",
                 result["scanned"], result["trade_date"] or "-",
                 len(result["buys"]), len(result["sells"]))

    lines = build_lines(result, top_n=args.top, period=args.period, k=args.k,
                        k2=args.k2, take_profit=args.take_profit,
                        stop_loss=args.stop_loss)
    text = "\n".join(lines)
    print(text)

    # 追加到最新预测报告（邮件正文）；买入清单只进报告，不改 watch.json
    if not args.no_log:
        if args.dry_run:
            logging.info("[dry-run] 报告将追加到最新 pred-*/prediction.log")
        else:
            path = append_to_report(lines)
            if path is None:
                logging.warning("未找到 pred-*/prediction.log，报告仅输出到终端")
            else:
                logging.info("报告已追加: %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
