#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比「无限资金」与「有限资金（cash_pooling + weed_out）」的模拟盘回测。

同一模型 / 股票池 / 随机区间 / 推理信号下，只切换配置：
    - 无限资金：buy.cash_pooling = None，sell.weed_out.hold_days = None
    - 有限资金：沿用 config/paper_trading.json 的 cash_pooling 与 weed_out

支持多轮随机区间（--rounds N，seed 从 --start-seed 递增），最后输出逐轮明细
与汇总对比（利润 / 胜率 / 占用收益率 / 回撤 / 淘汰笔数等）。

用法（推理需要 tsai conda 环境）：
    python3 scripts/compare_cash_pooling.py [--config config/paper_trading.json]
        [--days 200] [--seed 42] [--rounds 1] [--start-seed 0] [--workers 1]
        [--limit N] [--model models/*.pkl] [--out FILE] [-v]
"""
from __future__ import annotations

import argparse
import copy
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
    "round",
    "seed",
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


def _mode_configs(cfg: dict) -> tuple[tuple[str, dict], tuple[str, dict]]:
    """返回 ((无限资金配置), (有限资金配置))，仅切换 cash_pooling / weed_out。"""
    limited_cfg = copy.deepcopy(cfg)
    unlimited_cfg = copy.deepcopy(cfg)
    unlimited_cfg["buy"]["cash_pooling"] = None
    unlimited_cfg["sell"]["weed_out"] = {"hold_days": None}
    return ("unlimited", unlimited_cfg), ("limited", limited_cfg)


def _run_round(cfg: dict, predictor: Predictor, pool: list[str],
               calendar: list[str], days: int, seed: int,
               round_no: int, limit: int | None,
               collect_trades: bool) -> tuple[list[dict], list[dict]]:
    """按 seed 取一个区间，跑无限 / 有限两种资金的回测，返回 (统计行, 逐笔明细)。"""
    record = cfg["record"]
    seq_len = int(predictor.params["seq_len"])
    warm_dates, trade_dates = pick_range(calendar, days, warmup=seq_len, seed=seed)
    logging.info("第 %d 轮（seed=%d）区间 %s ~ %s（%d 个交易日）",
                 round_no, seed, trade_dates[0], trade_dates[-1], len(trade_dates))

    calendar_slice = list(warm_dates) + list(trade_dates)
    market = load_market(pool, record["preprocessed"], record["share_path"],
                         predictor.params["items"], keep_dates=calendar_slice,
                         limit=limit)
    logging.info("可用行情: %d 只", len(market))

    signals = build_signals(predictor, market, list(market.keys()),
                            record["preprocessed"], trade_dates)

    rows: list[dict] = []
    trades: list[dict] = []
    for mode, mode_cfg in _mode_configs(cfg):
        result = run_engine(market, calendar_slice, trade_dates, signals, mode_cfg)
        stats = _result_stats(result, market, mode_cfg)
        stats["mode"] = mode
        stats["seed"] = seed
        stats["round"] = round_no
        rows.append(stats)
        if collect_trades:
            trades.extend(
                {"mode": mode, "round": round_no, "seed": seed, **row}
                for row in trade_rows(result, market)
            )
        logging.info(
            "[%s] 交易 %d 笔，利润 %.2f，胜率 %.1f%%，峰值占用 %.0f，"
            "占用收益率 %s，回撤 %.2f，weed_out %d 笔",
            mode, stats["trades"], stats["profit"], stats["win_rate"] * 100,
            stats["peak_exposure"],
            ("%.2f%%" % (stats["exposure_return"] * 100)
             if stats["exposure_return"] is not None else "-"),
            stats["max_drawdown"], stats["weed_out_fills"])
    return rows, trades


def _round_task(task: dict) -> dict:
    """子进程：按 seed 跑一轮（各自加载模型，互不影响）。"""
    logging.getLogger().setLevel(logging.INFO)
    os.environ["PAPER_TORCH_THREADS"] = str(int(task.get("threads", 1)))
    cfg = load_paper_config(task["config"], check_paths=False)
    params = resolve_params(load_manifest(task["model"]), task["train_config"])
    predictor = Predictor(task["model"], params)
    rows, trades = _run_round(cfg, predictor, task["pool"], task["calendar"],
                              task["days"], task["seed"], task["round_no"],
                              task["limit"], task["collect_trades"])
    return {"rows": rows, "trades": trades}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate(detail: pd.DataFrame, rounds: int) -> tuple[pd.DataFrame, dict]:
    """按模式汇总多轮统计，并输出配对差异。"""
    metrics = {
        "trades": ("平均交易笔数", 2),
        "profit": ("平均利润_元", 2),
        "win_rate": ("平均胜率_%", 2),
        "avg_return": ("平均单笔收益率_%", 3),
        "peak_exposure": ("平均峰值资金占用_元", 2),
        "exposure_return": ("平均占用收益率_%", 2),
        "max_drawdown": ("平均最大回撤_元", 2),
        "weed_out_fills": ("平均淘汰笔数", 2),
    }
    summary: dict[str, dict] = {}
    for mode in ("unlimited", "limited"):
        sub = detail[detail["mode"] == mode]
        profits = [float(v) for v in sub["profit"]]
        block: dict = {"轮数": int(len(sub))}
        for key, (label, nd) in metrics.items():
            vals = [float(v) for v in sub[key].dropna()]
            block[label] = round(_mean(vals), nd) if vals else None
        block["利润中位数_元"] = (round(statistics.median(profits), 2)
                              if profits else None)
        block["利润标准差_元"] = (round(statistics.pstdev(profits), 2)
                              if len(profits) > 1 else 0.0)
        block["利润合计_元"] = round(sum(profits), 2)
        block["正收益轮数"] = int(sum(1 for p in profits if p > 0))
        block["正收益轮占比_%"] = (round(block["正收益轮数"] / len(profits) * 100, 1)
                               if profits else 0.0)
        if mode == "limited":
            rop = [float(v) for v in sub["return_on_pool"].dropna()]
            block["平均资金收益率_%"] = round(_mean(rop) * 100, 2) if rop else None
            block["资金收益率中位数_%"] = (
                round(statistics.median(rop) * 100, 2) if rop else None)
            block["正收益资金收益率轮数"] = int(sum(1 for v in rop if v > 0))
        summary[mode] = block

    # 配对差异（同一 seed 的有限资金 - 无限资金）
    u = detail[detail["mode"] == "unlimited"].set_index("seed")
    l = detail[detail["mode"] == "limited"].set_index("seed")
    common = sorted(set(u.index) & set(l.index))
    diff = {
        "轮数": len(common),
        "平均利润差_元": 0.0,
        "利润差中位数_元": 0.0,
        "有限优于无限轮数": 0,
        "利润相等轮数": 0,
        "有限劣于无限轮数": 0,
        "平均交易笔数差": 0.0,
        "平均胜率差_%": 0.0,
        "平均占用收益率差_%": 0.0,
    }
    if common:
        p_diff = [float(l.loc[s, "profit"]) - float(u.loc[s, "profit"])
                  for s in common]
        diff["平均利润差_元"] = round(_mean(p_diff), 2)
        diff["利润差中位数_元"] = round(statistics.median(p_diff), 2)
        diff["有限优于无限轮数"] = sum(1 for v in p_diff if v > 0)
        diff["利润相等轮数"] = sum(1 for v in p_diff if v == 0)
        diff["有限劣于无限轮数"] = sum(1 for v in p_diff if v < 0)
        diff["平均交易笔数差"] = round(_mean(
            [float(l.loc[s, "trades"]) - float(u.loc[s, "trades"]) for s in common]), 2)
        diff["平均胜率差_%"] = round(_mean(
            [(float(l.loc[s, "win_rate"]) - float(u.loc[s, "win_rate"])) * 100
             for s in common]), 2)
        er = [(float(l.loc[s, "exposure_return"]) - float(u.loc[s, "exposure_return"])) * 100
              for s in common]
        diff["平均占用收益率差_%"] = round(_mean(er), 2)

    return detail, {"汇总": summary, "配对差异_有限减无限": diff}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="无限资金 vs 有限资金 模拟盘对比")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="模拟盘配置（默认 config/paper_trading.json）")
    parser.add_argument("--train-config", type=Path, default=TRAIN_CONFIG,
                        help="训练配置（模型清单缺失时用于取推理参数）")
    parser.add_argument("--model", type=Path, default=None,
                        help="模型 pkl（默认取 record.models 下最新）")
    parser.add_argument("--days", type=int, default=None,
                        help="每个区间的交易日数（默认取 record.days）")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机起点种子（单轮时使用；默认 42）")
    parser.add_argument("--rounds", type=int, default=1,
                        help="随机区间轮数（默认 1）；>1 时 seed 递增")
    parser.add_argument("--start-seed", type=int, default=None,
                        help="多轮时的起始 seed（默认取 --seed）")
    parser.add_argument("--workers", type=int, default=1,
                        help="并行进程数（默认 1；>1 时每进程限 1 个 torch 线程）")
    parser.add_argument("--threads", type=int, default=0,
                        help="每个进程的 torch 线程数（默认 0=自动：单进程 8，多进程 1）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只取股票池前 N 只（快速验证）")
    parser.add_argument("--out", type=Path, default=None,
                        help="对比结果 csv 输出路径（逐轮明细）")
    parser.add_argument("--no-trades", action="store_true",
                        help="不输出逐笔交易明细 csv")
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
    logging.info("股票池 %d 只，交易日历 %d 天", len(pool), len(calendar))

    rounds = max(1, int(args.rounds))
    start_seed = args.start_seed if args.start_seed is not None else args.seed
    seeds = [start_seed + i for i in range(rounds)]
    workers = max(1, int(args.workers))
    auto_threads = min(8, os.cpu_count() or 4) if workers == 1 else 1
    threads = int(args.threads) if int(args.threads) > 0 else auto_threads
    collect_trades = not args.no_trades
    logging.info("计划 %d 轮，seed=%d..%d，每轮 %d 个交易日，并发 %d 进程 x %d 线程",
                 rounds, seeds[0], seeds[-1], days, workers, threads)

    rows: list[dict] = []
    trades: list[dict] = []

    def _report(i: int, task_round: dict) -> None:
        for r in task_round["rows"]:
            if r["mode"] == "limited":
                logging.info("进度 %d/%d 完成（seed=%d）", i, rounds, r["seed"])
        rows.extend(task_round["rows"])
        trades.extend(task_round.get("trades", []))

    if workers == 1:
        for i, seed in enumerate(seeds, 1):
            round_rows, round_trades = _run_round(
                cfg, predictor, pool, calendar, days, seed, i, args.limit,
                collect_trades)
            _report(i, {"rows": round_rows, "trades": round_trades})
    else:
        base_task = {
            "config": args.config,
            "train_config": args.train_config,
            "model": model_path,
            "pool": pool,
            "calendar": calendar,
            "days": days,
            "limit": args.limit,
            "threads": threads,
            "collect_trades": collect_trades,
        }
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futures = [
                ex.submit(_round_task, {**base_task, "seed": seed, "round_no": i})
                for i, seed in enumerate(seeds, 1)
            ]
            done = 0
            for fut in as_completed(futures):
                done += 1
                _report(done, fut.result())

    detail = pd.DataFrame(rows)
    for col in SUMMARY_COLUMNS:
        if col not in detail.columns:
            detail[col] = None
    detail = detail[list(SUMMARY_COLUMNS)]
    detail = detail.sort_values(["round", "mode"],
                                key=lambda s: s.map({"limited": 0, "unlimited": 1})
                                if s.name == "mode" else s, ignore_index=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out or (PROJECT_ROOT / "test_output"
                       / f"cash_pooling_compare-{stamp}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out, index=False, encoding="utf-8-sig")

    if collect_trades and trades:
        trades_out = out.with_name(out.stem + "-trades.csv")
        pd.DataFrame(trades).to_csv(trades_out, index=False,
                                    encoding="utf-8-sig")
        logging.info("逐笔明细已写入: %s", trades_out)

    _, agg = _aggregate(detail, rounds)
    summary_out = out.with_name(out.stem + "-summary.json")
    summary_out.write_text(json.dumps(agg, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    print("\n==== 逐轮明细 ====")
    print(detail.to_string(index=False))
    print("\n==== 汇总对比 ====")
    table = pd.DataFrame(agg["汇总"]).T
    print(table.to_string())
    print("\n==== 配对差异（有限 - 无限） ====")
    print(json.dumps(agg["配对差异_有限减无限"], ensure_ascii=False, indent=2))
    logging.info("对比结果已写入: %s", out)
    logging.info("汇总 JSON 已写入: %s", summary_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
