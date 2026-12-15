#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模拟盘收益分析：读取 sweep 明细 + 逐笔明细，输出收益归因报告。

用法：
    python3 scripts/analyze_paper_trading.py                    # 取 test_output 下最新的两个 csv
    python3 scripts/analyze_paper_trading.py --sweep a.csv --trades b.csv [--out report.md]

输出内容：
    1. 区间级：利润 / 占用收益率 / 回撤 / 交易笔数分布，正收益区间占比；
    2. 逐笔级：收益率分位、胜率、持仓天数、收益率分桶；
    3. 卖出原因归因：各原因的笔数 / 利润 / 平均收益率；
    4. 时间维度：按买入年份的利润与胜率；
    5. 尾部交易：最大盈利 / 最大亏损各 10 笔；
    6. 资金效率：利润 / 成本、利润 / 峰值占用。
本脚本只读 csv，不加载模型，可在 base 环境运行。
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REASON_NAMES = {
    "timeout": "超时",
    "max_take_profit": "最大止盈",
    "max_stop_loss": "最大止损",
    "max_drawdown": "最大回落阶梯",
    "ai": "卖出标签(AI)",
    "eod_close": "区间末清仓",
    "open": "期末未平仓",
}


def _latest(pattern: str) -> Path | None:
    files = sorted((PROJECT_ROOT / "test_output").glob(pattern))
    return files[-1] if files else None


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _quantiles(series: pd.Series) -> dict[str, float]:
    q = series.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {f"p{int(k * 100)}": float(v) for k, v in q.items()}


def analyze(sweep_path: Path, trades_path: Path) -> str:
    """返回 markdown 报告全文。"""
    sweep = pd.read_csv(sweep_path, encoding="utf-8-sig")
    trades = pd.read_csv(trades_path, encoding="utf-8-sig")
    lines: list[str] = []
    add = lines.append

    add(f"# 模拟盘收益分析\n")
    add(f"- 区间明细: `{sweep_path.relative_to(PROJECT_ROOT)}`")
    add(f"- 逐笔明细: `{trades_path.relative_to(PROJECT_ROOT)}`\n")

    # ---------------- 1. 区间级 ----------------
    profits = sweep["profit"].astype(float)
    exp_ret = sweep["exposure_return"].dropna().astype(float)
    add("## 1. 区间级（每个区间 = 200 个交易日，全股票池）\n")
    add(f"- 区间数: {len(sweep)}")
    add(f"- 平均交易笔数: {sweep['trades'].mean():.1f} 笔")
    add(f"- 利润合计: {profits.sum():,.0f} 元，平均 {profits.mean():,.0f} 元，"
        f"中位数 {profits.median():,.0f} 元，标准差 {profits.std():,.0f} 元")
    add(f"- 正收益区间: {(profits > 0).sum()}/{len(profits)}"
        f"（{(profits > 0).mean() * 100:.0f}%）")
    add(f"- 占用收益率: 平均 {_pct(exp_ret.mean())}，中位数 {_pct(exp_ret.median())}，"
        f"最好 {_pct(exp_ret.max())}，最差 {_pct(exp_ret.min())}")
    add(f"- 区间最大回撤: 平均 {sweep['max_drawdown'].mean():,.0f} 元，"
        f"最差 {sweep['max_drawdown'].min():,.0f} 元")
    add(f"- 每区间峰值资金占用: 平均 {sweep['peak_exposure'].mean():,.0f} 元，"
        f"最大 {sweep['peak_exposure'].max():,.0f} 元")
    add(f"- 区间胜率（按笔）: 平均 {sweep['win_rate'].mean() * 100:.1f}%\n")

    worst = sweep.nsmallest(3, "profit")[["seed", "start", "end", "trades", "profit",
                                          "exposure_return"]]
    best = sweep.nlargest(3, "profit")[["seed", "start", "end", "trades", "profit",
                                        "exposure_return"]]
    add("最差 3 个区间:\n")
    add("```\n" + worst.to_string(index=False) + "\n```\n")
    add("最好 3 个区间:\n")
    add("```\n" + best.to_string(index=False) + "\n```\n")

    # ---------------- 2. 逐笔级 ----------------
    ret = trades["return"].astype(float)
    prof = trades["profit"].astype(float)
    add("## 2. 逐笔级\n")
    add(f"- 交易笔数: {len(trades)} 笔（成本合计 {trades['cost'].sum():,.0f} 元）")
    add(f"- 胜率（利润 > 0）: {(prof > 0).mean() * 100:.1f}%"
        f"（盈利 {(prof > 0).sum()} 笔 / 亏损 {(prof < 0).sum()} 笔）")
    add(f"- 平均收益率: {_pct(ret.mean())}，中位数: {_pct(ret.median())}")
    q = _quantiles(ret)
    add("- 收益率分位: " + "，".join(f"{k} {_pct(v)}" for k, v in q.items()))
    add(f"- 平均持仓天数: {trades['hold_days'].mean():.1f} 天，"
        f"中位数 {trades['hold_days'].median():.0f} 天，"
        f"最长 {trades['hold_days'].max():.0f} 天")
    add(f"- 单笔平均利润: {prof.mean():,.0f} 元（最大 {prof.max():,.0f} / "
        f"最小 {prof.min():,.0f}）")

    edges = [-1.0, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 1.0, 100.0]
    labels = ["<-20%", "-20~-15%", "-15~-10%", "-10~-5%", "-5~0%",
              "0~5%", "5~10%", "10~20%", "20~100%", ">100%"]
    bucket = pd.cut(ret, bins=edges, labels=labels, right=False)
    dist = bucket.value_counts().reindex(labels).fillna(0).astype(int)
    add("\n收益率分桶:\n")
    add("```")
    for label, cnt in dist.items():
        bar = "#" * int(cnt / max(dist.max(), 1) * 40)
        add(f"{label:>10} {cnt:>5} 笔  {bar}")
    add("```\n")

    # ---------------- 3. 卖出原因归因 ----------------
    add("## 3. 卖出原因归因\n")
    grp = trades.groupby("close_reason")
    table = pd.DataFrame({
        "笔数": grp.size(),
        "利润合计": grp["profit"].sum().round(0),
        "平均收益率": grp["return"].mean().map(lambda v: f"{v * 100:.2f}%"),
        "胜率": grp["profit"].apply(lambda s: f"{(s > 0).mean() * 100:.0f}%"),
        "平均持仓天数": grp["hold_days"].mean().round(1),
    }).sort_values("利润合计")
    table.index = [REASON_NAMES.get(i, i) for i in table.index]
    add("```\n" + table.to_string() + "\n```\n")

    total = prof.sum()
    loss = prof[prof < 0].sum()
    gain = prof[prof > 0].sum()
    add(f"- 盈利笔合计 {gain:,.0f} 元，亏损笔合计 {loss:,.0f} 元，净 {total:,.0f} 元")
    add(f"- 平均盈利 {prof[prof > 0].mean():,.0f} 元 / 平均亏损 "
        f"{prof[prof < 0].mean():,.0f} 元，盈亏比 "
        f"{abs(prof[prof > 0].mean() / prof[prof < 0].mean()):.2f}\n")

    # ---------------- 4. 时间维度 ----------------
    trades = trades.assign(year=trades["buy_date"].str[:4])
    add("## 4. 按买入年份\n")
    y = trades.groupby("year").agg(
        笔数=("profit", "size"),
        利润合计=("profit", "sum"),
        平均收益率=("return", "mean"),
        胜率=("profit", lambda s: (s > 0).mean()),
    )
    y["利润合计"] = y["利润合计"].round(0)
    y["平均收益率"] = y["平均收益率"].map(lambda v: f"{v * 100:.2f}%")
    y["胜率"] = y["胜率"].map(lambda v: f"{v * 100:.0f}%")
    add("```\n" + y.to_string() + "\n```\n")

    # ---------------- 5. 尾部 ----------------
    cols = ["seed", "code", "name", "buy_date", "close_date", "close_reason",
            "hold_days", "buy_price", "cost", "profit", "return"]
    add("## 5. 尾部交易\n")
    add("最大盈利 10 笔:\n")
    add("```\n" + trades.nlargest(10, "profit")[cols].to_string(index=False) + "\n```\n")
    add("最大亏损 10 笔:\n")
    add("```\n" + trades.nsmallest(10, "profit")[cols].to_string(index=False) + "\n```\n")

    # ---------------- 6. 资金效率 ----------------
    add("## 6. 资金效率\n")
    cost_sum = sweep["cost"].sum()
    peak_sum = sweep["peak_exposure"].sum()
    add(f"- 区间成本合计 {cost_sum:,.0f} 元 → 利润/成本 {_pct(total / cost_sum)}")
    add(f"- 区间峰值占用合计 {peak_sum:,.0f} 元 → 利润/峰值占用 {_pct(total / peak_sum)}")
    add(f"- 平均单区间周转: 买入 {sweep['trades'].mean():.0f} 笔 / "
        f"占用 {sweep['peak_exposure'].mean():,.0f} 元")
    if len(sweep) > 1:
        add(f"- 区间利润与占用收益率的相关系数: "
            f"{profits.corr(sweep['peak_exposure'].astype(float)):.3f}")
    add("")

    # ---------------- 7. 交叉维度 ----------------
    def _group(dim: pd.Series, name: str) -> None:
        g = trades.groupby(dim, observed=True).agg(
            笔数=("profit", "size"),
            利润合计=("profit", "sum"),
            平均收益率=("return", "mean"),
            胜率=("profit", lambda s: (s > 0).mean()),
            平均成本=("cost", "mean"),
        )
        g["利润合计"] = g["利润合计"].round(0)
        g["平均收益率"] = g["平均收益率"].map(lambda v: f"{v * 100:.2f}%")
        g["胜率"] = g["胜率"].map(lambda v: f"{v * 100:.0f}%")
        g["平均成本"] = g["平均成本"].round(0)
        add(f"### {name}\n")
        add("```\n" + g.to_string() + "\n```\n")

    add("## 7. 交叉维度\n")
    t2 = trades.copy()
    t2["code"] = t2["code"].astype(str).str.zfill(6)

    def _board(code: str) -> str:
        if code.startswith(("688", "689")):
            return "科创板"
        if code.startswith(("300", "301")):
            return "创业板"
        if code.startswith(("8", "4", "920")):
            return "北交所"
        return "主板"

    t2["board"] = t2["code"].map(_board)
    _group(t2["board"], "按板块")
    t2["price_bin"] = pd.cut(t2["buy_price"], [0, 5, 10, 20, 40, 80, 1e6],
                             labels=["<5", "5-10", "10-20", "20-40", "40-80", ">80"])
    _group(t2["price_bin"], "按买入价（元）")
    t2["hold_bin"] = pd.cut(t2["hold_days"], [0, 2, 4, 7, 10, 20, 60, 10 ** 6],
                            labels=["<=2", "3-4", "5-7", "8-10", "11-20",
                                    "21-60", ">60"])
    _group(t2["hold_bin"], "按持仓天数")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="模拟盘收益分析")
    parser.add_argument("--sweep", type=Path, default=None, help="区间明细 csv（默认最新）")
    parser.add_argument("--trades", type=Path, default=None, help="逐笔明细 csv（默认最新）")
    parser.add_argument("--out", type=Path, default=None, help="报告输出路径（默认只打印）")
    args = parser.parse_args(argv)

    sweep_path = args.sweep or _latest("paper_trading_sweep-*.csv")
    trades_path = args.trades or _latest("paper_trading_trades-*.csv")
    if sweep_path is None or trades_path is None:
        print("未找到 sweep / trades 明细，请先运行 scripts/paper_trading_sweep.sh", file=sys.stderr)
        return 1

    # 相对路径按项目根目录解析（analyze() 内要用 relative_to 打印简短路径）
    sweep_abs = Path(sweep_path)
    trades_abs = Path(trades_path)
    if not sweep_abs.is_absolute():
        sweep_abs = PROJECT_ROOT / sweep_abs
    if not trades_abs.is_absolute():
        trades_abs = PROJECT_ROOT / trades_abs
    report = analyze(sweep_abs.resolve(), trades_abs.resolve())
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"\n报告已保存: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
