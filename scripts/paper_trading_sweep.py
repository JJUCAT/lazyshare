#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模拟盘批量抽样：随机取 N 个连续交易日区间，统计平均收益。

区间起点由 seed 决定（同一 seed 区间固定可复现）；每个区间都重新装载行情、
重新推理，最后汇总平均值 / 中位数 / 正收益区间占比，并把逐区间明细写入
test_output/paper_trading_sweep-<时间>.csv。

用法（推理需要 tsai conda 环境）：
    python3 scripts/paper_trading_sweep.py --seeds 20 --days 200
        [--start-seed 0] [--limit N] [--config config/paper_trading.json]
        [--model models/*.pkl] [--out 明细csv] [-v]
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    load_pool,
)
from src.paper_trading.infer import (  # noqa: E402
    Predictor,
    find_latest_model,
    load_manifest,
    resolve_params,
)
from src.paper_trading.runner import (  # noqa: E402
    run_once,
    summarize_result,
    trade_rows,
)
from src.train.data import DEFAULT_CONFIG as TRAIN_CONFIG  # noqa: E402


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _run_task(task: dict) -> dict:
    """子进程：按 seed 跑一个区间并返回统计 + 逐笔明细（各自加载模型，互不影响）。"""
    logging.getLogger().setLevel(logging.INFO)  # 保留装载 / 推理进度，便于排查耗时
    # 必须先设置线程数：多进程并行时每进程 1 线程，单进程时用多线程
    os.environ["PAPER_TORCH_THREADS"] = str(int(task.get("threads", 1)))
    cfg = load_paper_config(task["config"], check_paths=False)
    params = resolve_params(load_manifest(task["model"]), task["train_config"])
    predictor = Predictor(task["model"], params)
    pool = load_pool(cfg["record"]["dataset"], limit=task["limit"])
    run = run_once(cfg, predictor, pool, task["calendar"], task["days"],
                   task["seed"], limit=task["limit"])
    stats = summarize_result(run["result"], run["market"])
    stats["seed"] = task["seed"]
    stats["_trade_rows"] = trade_rows(run["result"], run["market"])
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="模拟盘批量抽样（多随机区间平均收益）")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="模拟盘配置（默认 config/paper_trading.json）")
    parser.add_argument("--train-config", type=Path, default=TRAIN_CONFIG,
                        help="训练配置（模型清单缺失时用于取推理参数）")
    parser.add_argument("--model", type=Path, default=None,
                        help="模型 pkl（默认取 record.models 下最新）")
    parser.add_argument("--seeds", type=int, default=20,
                        help="随机区间个数（默认 20）")
    parser.add_argument("--start-seed", type=int, default=0,
                        help="起始 seed（默认 0，区间固定可复现）")
    parser.add_argument("--days", type=int, default=None,
                        help="每个区间的交易日数（默认取 record.days）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只取股票池前 N 只（快速验证）")
    parser.add_argument("--workers", type=int, default=1,
                        help="并行进程数（默认 1；>1 时每进程限 1 个 torch 线程）")
    parser.add_argument("--threads", type=int, default=0,
                        help="每个进程的 torch 线程数（默认 0=自动：单进程 8，多进程 1）")
    parser.add_argument("--out", type=Path, default=None,
                        help="明细 csv 输出路径（默认 test_output/paper_trading_sweep-<时间>.csv）")
    parser.add_argument("--trades-out", type=Path, default=None,
                        help="逐笔交易明细 csv（默认 test_output/paper_trading_trades-<时间>.csv）")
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
            "        推荐: bash scripts/paper_trading_sweep.sh [参数...]\n"
            "        或:   conda run -n tsai python scripts/paper_trading_sweep.py [参数...]")
        return 1

    cfg = load_paper_config(args.config)
    record = cfg["record"]
    days = int(args.days) if args.days else record["days"]

    model_path = Path(args.model) if args.model else find_latest_model(record["models"])
    params = resolve_params(load_manifest(model_path), args.train_config)
    logging.info("模型: %s（参数来源: %s，seq_len=%d）",
                 model_path.name, params["source"], params["seq_len"])
    predictor = Predictor(model_path, params)

    pool = load_pool(record["dataset"], limit=args.limit)
    cache = PROJECT_ROOT / "test_output" / ".paper_trading_calendar.json"
    calendar = load_calendar(pool, record["preprocessed"], cache_path=cache)
    logging.info("股票池 %d 只，交易日历 %d 天，计划抽样 %d 个区间（每个 %d 个交易日）",
                 len(pool), len(calendar), args.seeds, days)

    rows: list[dict] = []
    trade_details: list[dict] = []
    seeds = list(range(args.start_seed, args.start_seed + args.seeds))
    workers = max(1, int(args.workers))
    auto_threads = min(8, os.cpu_count() or 4) if workers == 1 else 1
    threads = int(args.threads) if int(args.threads) > 0 else auto_threads
    logging.info("并发 %d 进程 x %d torch 线程", workers, threads)

    def _report(i: int, stats: dict) -> None:
        logging.info("区间 %d/%d（seed=%d）%s ~ %s：交易 %d 笔，利润 %.1f 元，"
                     "峰值占用 %.0f 元，占用收益率 %s，胜率 %.0f%%，回撤 %.1f 元",
                     i, len(seeds), stats["seed"], stats["start"], stats["end"],
                     stats["trades"], stats["profit"], stats["peak_exposure"],
                     ("%.2f%%" % (stats["exposure_return"] * 100)
                      if stats["exposure_return"] is not None else "-"),
                     stats["win_rate"] * 100, stats["max_drawdown"])

    base_task = {
        "config": args.config,
        "train_config": args.train_config,
        "model": model_path,
        "calendar": calendar,
        "days": days,
        "limit": args.limit,
        "threads": threads,
    }
    def _collect(stats: dict) -> None:
        """收集统计：逐笔明细带区间标识后单独存放，避免污染区间级 DataFrame。"""
        details = stats.pop("_trade_rows", [])
        for row in details:
            trade_details.append({"seed": stats["seed"],
                                  "start": stats["start"],
                                  "end": stats["end"],
                                  **row})
        rows.append(stats)

    if workers == 1:
        for i, seed in enumerate(seeds, 1):
            logging.info("==== 区间 %d/%d（seed=%d，单进程） ====", i, len(seeds), seed)
            stats = _run_task({**base_task, "seed": seed})
            _collect(stats)
            _report(i, stats)
    else:
        logging.info("并行进程数: %d（每进程单线程推理）", workers)
        ctx = multiprocessing.get_context("spawn")  # spawn：避免 fork 与 torch 冲突
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futures = [ex.submit(_run_task, {**base_task, "seed": seed})
                       for seed in seeds]
            done = 0
            for fut in as_completed(futures):
                stats = fut.result()
                _collect(stats)
                done += 1
                _report(done, stats)

    df = pd.DataFrame(rows)
    df = df[["seed", "start", "end", "trades", "closed", "wins", "losses",
             "win_rate", "profit", "avg_profit", "avg_return", "cost",
             "peak_exposure", "exposure_return", "max_drawdown"]]
    out = args.out or (PROJECT_ROOT / "test_output"
                       / f"paper_trading_sweep-{datetime.now():%Y%m%d_%H%M%S}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")

    profits = [float(v) for v in df["profit"]]
    returns = [float(v) for v in df["exposure_return"].dropna()]
    trade_counts = [int(v) for v in df["trades"]]
    win_rates = [float(v) for v in df["win_rate"]]
    positives = sum(1 for p in profits if p > 0)
    zero_trade = sum(1 for c in trade_counts if c == 0)

    summary = {
        "区间数": len(df),
        "平均交易笔数": round(_mean(trade_counts), 2),
        "无交易区间数": zero_trade,
        "平均利润_元": round(_mean(profits), 2),
        "利润中位数_元": round(statistics.median(profits), 2) if profits else 0.0,
        "利润标准差_元": round(statistics.pstdev(profits), 2) if len(profits) > 1 else 0.0,
        "正收益区间数": positives,
        "正收益区间占比": round(positives / len(df) * 100, 1) if len(df) else 0.0,
        "平均占用收益率_%": round(_mean(returns) * 100, 2) if returns else 0.0,
        "占用收益率中位数_%": (round(statistics.median(returns) * 100, 2)
                              if returns else 0.0),
        "平均胜率_%": round(_mean(win_rates) * 100, 2),
        "利润合计_元": round(sum(profits), 2),
    }

    print("\n==== 逐区间明细 ====")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n==== 汇总 ====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n明细已保存: {out}")

    if trade_details:
        tdf = pd.DataFrame(trade_details)
        tout = args.trades_out or (PROJECT_ROOT / "test_output"
                                   / f"paper_trading_trades-{datetime.now():%Y%m%d_%H%M%S}.csv")
        tout.parent.mkdir(parents=True, exist_ok=True)
        tdf.to_csv(tout, index=False, encoding="utf-8-sig")

        by_reason = (tdf.groupby("close_reason")
                     .agg(笔数=("profit", "size"),
                          利润合计=("profit", "sum"),
                          平均收益率=("return", "mean"),
                          胜率=("profit", lambda s: float((s > 0).mean())),
                          平均持仓天数=("hold_days", "mean"))
                     .sort_values("笔数", ascending=False).round(4))
        trade_summary = {
            "逐笔数": int(len(tdf)),
            "逐笔平均收益率_%": round(float(tdf["return"].mean()) * 100, 3),
            "逐笔收益率中位数_%": round(float(tdf["return"].median()) * 100, 3),
            "逐笔胜率_%": round(float((tdf["profit"] > 0).mean()) * 100, 2),
            "逐笔平均持仓天数": round(float(tdf["hold_days"].mean()), 2),
            "逐笔利润合计_元": round(float(tdf["profit"].sum()), 2),
            "最大单笔盈利_元": round(float(tdf["profit"].max()), 2),
            "最大单笔亏损_元": round(float(tdf["profit"].min()), 2),
        }
        print("\n==== 逐笔汇总 ====")
        print(json.dumps(trade_summary, ensure_ascii=False, indent=2))
        print("\n==== 按卖出原因 ====")
        print(by_reason.to_string())
        print(f"\n逐笔明细已保存: {tout}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
