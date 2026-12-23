#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对比 sell.max_drawdown 两套减仓档位的模拟盘收益。

同一模型 / 股票池 / 随机区间 / 推理信号下，只切换 `sell.max_drawdown`：
    - 新档：[-8, -12, -15]
    - 旧档：[-10, -15, -20]
推理每个区间只做一次，两套档位复用同一份信号，因此对比是严格配对的
（差异只来自回落减仓档位，不含推理随机性 / 区间差异）。

支持多轮随机区间（--rounds N，seed 从 --start-seed 递增），输出逐轮明细
与汇总对比（平均利润 / 胜率 / 单笔收益 / 占用收益率 / 回撤 / 各卖出原因笔数）。

用法（推理需要 tsai conda 环境）：
    conda run -n tsai python scripts/compare_drawdown.py --rounds 20 \\
        --start-seed 100 --days 200 --workers 4 --no-trades \\
        --out test_output/dd_compare.csv
    # 自定义档位（注意用 --variants= 形式，避免负号被当成选项）：
    #   --variants="-8,-12,-15;-10,-15,-20"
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
from src.paper_trading.engine import REASON_MAX_DD, run_engine  # noqa: E402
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

DEFAULT_VARIANTS = "-8,-12,-15;-10,-15,-20"
SUMMARY_COLUMNS = (
    "mode",
    "levels",
    "round",
    "seed",
    "start",
    "end",
    "trades",
    "closed",
    "wins",
    "losses",
    "win_rate",
    "profit",
    "avg_profit",
    "avg_return",
    "cost",
    "peak_exposure",
    "exposure_return",
    "max_drawdown",
    "dd_sell_fills",
    "sell_reasons",
)


def _mode_name(levels: list[float]) -> str:
    """模式名：[-8,-12,-15] -> dd_-8/-12/-15。"""
    return "dd_" + "/".join(f"{v:g}" for v in levels)


def _parse_variants(spec: str) -> list[list[float]]:
    """解析 'a,b,c;d,e,f' -> [[a,b,c],[d,e,f]]。"""
    out: list[list[float]] = []
    for chunk in spec.split(";"):
        levels = [float(x) for x in chunk.split(",") if x.strip()]
        if not levels:
            continue
        out.append(levels)
    if len(out) < 2:
        raise ValueError(f"--variants 至少需要两套档位，当前: {spec}")
    return out


def _result_stats(result, market: dict, cfg: dict) -> dict:
    """单次回测的统计 + 回落减仓笔数 / 卖出原因分布。"""
    stats = summarize_result(result, market)
    sell_fills = [f for f in result.fills if f.side == "S"]
    reasons: dict[str, int] = {}
    for fill in sell_fills:
        reasons[fill.reason] = reasons.get(fill.reason, 0) + 1
    stats["sell_reasons"] = reasons
    stats["dd_sell_fills"] = reasons.get(REASON_MAX_DD, 0)
    stats["levels"] = "/".join(f"{float(v):g}"
                               for v in cfg["sell"]["max_drawdown"])
    return stats


def _variant_configs(cfg: dict,
                     variants: list[list[float]]) -> list[tuple[str, dict]]:
    """按给定档位生成配置副本，仅切换 sell.max_drawdown。"""
    out: list[tuple[str, dict]] = []
    for levels in variants:
        variant = copy.deepcopy(cfg)
        variant["sell"]["max_drawdown"] = [float(v) for v in levels]
        out.append((_mode_name(levels), variant))
    return out


def _run_round(cfg: dict, predictor: Predictor, pool: list[str],
               calendar: list[str], days: int, seed: int,
               round_no: int, limit: int | None,
               variants: list[list[float]],
               collect_trades: bool) -> tuple[list[dict], list[dict]]:
    """按 seed 取一个区间，推理一次后跑各档位配置，返回 (统计行, 逐笔明细)。"""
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
    for mode, mode_cfg in _variant_configs(cfg, variants):
        result = run_engine(market, calendar_slice, trade_dates, signals, mode_cfg)
        stats = _result_stats(result, market, mode_cfg)
        stats["mode"] = mode
        stats["seed"] = seed
        stats["round"] = round_no
        rows.append(stats)
        if collect_trades:
            trades.extend(
                {"mode": mode, "levels": stats["levels"],
                 "round": round_no, "seed": seed, **row}
                for row in trade_rows(result, market)
            )
        logging.info(
            "[%s] 交易 %d 笔，利润 %.2f，胜率 %.1f%%，峰值占用 %.0f，"
            "占用收益率 %s，回撤 %.2f，回落减仓 %d 笔，卖出原因 %s",
            mode, stats["trades"], stats["profit"], stats["win_rate"] * 100,
            stats["peak_exposure"],
            ("%.2f%%" % (stats["exposure_return"] * 100)
             if stats["exposure_return"] is not None else "-"),
            stats["max_drawdown"], stats["dd_sell_fills"], stats["sell_reasons"])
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
                              task["limit"], task["variants"],
                              task["collect_trades"])
    return {"rows": rows, "trades": trades}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate(detail: pd.DataFrame, modes: list[str],
               ref_mode: str, alt_mode: str) -> dict:
    """按档位汇总多轮统计，并输出配对差异（alt - ref）。"""
    metrics = {
        "trades": ("平均交易笔数", 2),
        "profit": ("平均利润_元", 2),
        "win_rate": ("平均胜率_%", 2),
        "avg_return": ("平均单笔收益率_%", 3),
        "avg_profit": ("平均单笔利润_元", 2),
        "peak_exposure": ("平均峰值资金占用_元", 2),
        "exposure_return": ("平均占用收益率_%", 2),
        "max_drawdown": ("平均最大回撤_元", 2),
        "dd_sell_fills": ("平均回落减仓笔数", 2),
    }
    summary: dict[str, dict] = {}
    for mode in modes:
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
        reason_total: dict[str, int] = {}
        for cell in sub["sell_reasons"].dropna():
            for k, v in (cell or {}).items():
                reason_total[k] = reason_total.get(k, 0) + int(v)
        block["卖出原因合计"] = dict(sorted(reason_total.items(),
                                       key=lambda kv: -kv[1]))
        summary[mode] = block

    ref = detail[detail["mode"] == ref_mode].set_index("seed")
    alt = detail[detail["mode"] == alt_mode].set_index("seed")
    common = sorted(set(ref.index) & set(alt.index))
    diff: dict = {
        "轮数": len(common),
        f"平均利润差_元({alt_mode}-{ref_mode})": 0.0,
        "利润差中位数_元": 0.0,
        f"{alt_mode}优于{ref_mode}轮数": 0,
        "利润相等轮数": 0,
        f"{alt_mode}劣于{ref_mode}轮数": 0,
        "平均交易笔数差": 0.0,
        "平均胜率差_%": 0.0,
        "平均占用收益率差_%": 0.0,
        "平均回落减仓笔数差": 0.0,
    }
    if common:
        p_diff = [float(alt.loc[s, "profit"]) - float(ref.loc[s, "profit"])
                  for s in common]
        diff[f"平均利润差_元({alt_mode}-{ref_mode})"] = round(_mean(p_diff), 2)
        diff["利润差中位数_元"] = round(statistics.median(p_diff), 2)
        diff[f"{alt_mode}优于{ref_mode}轮数"] = sum(1 for v in p_diff if v > 0)
        diff["利润相等轮数"] = sum(1 for v in p_diff if v == 0)
        diff[f"{alt_mode}劣于{ref_mode}轮数"] = sum(1 for v in p_diff if v < 0)
        diff["平均交易笔数差"] = round(_mean(
            [float(alt.loc[s, "trades"]) - float(ref.loc[s, "trades"])
             for s in common]), 2)
        diff["平均胜率差_%"] = round(_mean(
            [(float(alt.loc[s, "win_rate"]) - float(ref.loc[s, "win_rate"])) * 100
             for s in common]), 2)
        er = [(float(alt.loc[s, "exposure_return"])
               - float(ref.loc[s, "exposure_return"])) * 100 for s in common]
        diff["平均占用收益率差_%"] = round(_mean(er), 2)
        diff["平均回落减仓笔数差"] = round(_mean(
            [float(alt.loc[s, "dd_sell_fills"]) - float(ref.loc[s, "dd_sell_fills"])
             for s in common]), 2)
    return {"汇总": summary, "配对差异": diff}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="sell.max_drawdown 档位对比")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="模拟盘配置（默认 config/paper_trading.json）")
    parser.add_argument("--train-config", type=Path, default=TRAIN_CONFIG,
                        help="训练配置（模型清单缺失时用于取推理参数）")
    parser.add_argument("--model", type=Path, default=None,
                        help="模型 pkl（默认取 record.models 下最新）")
    parser.add_argument("--days", type=int, default=None,
                        help="每个区间的交易日数（默认取 record.days）")
    parser.add_argument("--rounds", type=int, default=20,
                        help="随机区间轮数（默认 20），seed 递增")
    parser.add_argument("--start-seed", type=int, default=100,
                        help="起始 seed（默认 100）")
    parser.add_argument("--variants", type=str, default=DEFAULT_VARIANTS,
                        help="两套档位，用分号分隔（默认 %s）；"
                             "配对差异为 后一套 - 前一套" % DEFAULT_VARIANTS)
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
            "        推荐: conda run -n tsai python scripts/compare_drawdown.py")
        return 1

    try:
        variants = _parse_variants(args.variants)
    except ValueError as exc:
        logging.error("%s", exc)
        return 1
    modes = [_mode_name(v) for v in variants]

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
    logging.info("股票池 %d 只，交易日历 %d 天，档位 %s",
                 len(pool), len(calendar), {m: v for m, v in zip(modes, variants)})

    rounds = max(1, int(args.rounds))
    seeds = [args.start_seed + i for i in range(rounds)]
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
            if r["mode"] == modes[0]:
                logging.info("进度 %d/%d 完成（seed=%d）", i, rounds, r["seed"])
        rows.extend(task_round["rows"])
        trades.extend(task_round.get("trades", []))

    if workers == 1:
        for i, seed in enumerate(seeds, 1):
            round_rows, round_trades = _run_round(
                cfg, predictor, pool, calendar, days, seed, i, args.limit,
                variants, collect_trades)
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
            "variants": variants,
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
    order = {m: i for i, m in enumerate(modes)}
    detail = detail.sort_values(
        ["round", "mode"],
        key=lambda s: s.map(order) if s.name == "mode" else s,
        ignore_index=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out or (PROJECT_ROOT / "test_output"
                       / f"dd_compare-{stamp}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out, index=False, encoding="utf-8-sig")

    if collect_trades and trades:
        trades_out = out.with_name(out.stem + "-trades.csv")
        pd.DataFrame(trades).to_csv(trades_out, index=False,
                                    encoding="utf-8-sig")
        logging.info("逐笔明细已写入: %s", trades_out)

    agg = _aggregate(detail, modes, modes[0], modes[1])
    summary_out = out.with_name(out.stem + "-summary.json")
    summary_out.write_text(json.dumps(agg, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    print("\n==== 逐轮明细 ====")
    show = detail.drop(columns=["sell_reasons"])
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n==== 汇总对比 ====")
    print(pd.DataFrame(agg["汇总"]).T.to_string())
    print("\n==== 配对差异（%s - %s） ====" % (modes[1], modes[0]))
    print(json.dumps(agg["配对差异"], ensure_ascii=False, indent=2))
    logging.info("对比结果已写入: %s", out)
    logging.info("汇总 JSON 已写入: %s", summary_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
