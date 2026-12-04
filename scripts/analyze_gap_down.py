# -*- coding: utf-8 -*-
"""统计原始日线数据中的「向下跳空」事件及其后续表现。

跳（gap）定义：相邻两个交易日的 [最低价, 最高价] 区间没有交集。
向下跳空（跳跌）：今日最高价 < 昨日最低价，即整个今日价格区间都落在昨日区间之下。

统计内容（以跳跌日 D 的收盘价买入为基准）：
  1. 当日反应：D 日收盘涨跌幅（相对前收）
  2. 次日反应：D+1 开盘/收盘相对 D 收盘的涨跌
  3. 后续 T+1/3/5/10/20 日收益与上涨概率
  4. 缺口回补：D 之后多少个交易日内收盘重新站上昨日最低价（完全回补）
     及站上缺口中点（半回补）

用法：
    python scripts/analyze_gap_down.py
    python scripts/analyze_gap_down.py --min-gap -0.5 --hold 20 --workers 8
"""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHARE = Path("/Users/jucat/data/ashare/share")

COL_DATE = "日期"
COL_CODE = "代码"
COL_NAME = "名称"
COL_ST = "是否ST"
COL_OPEN = "开盘价"
COL_HIGH = "最高价"
COL_LOW = "最低价"
COL_CLOSE = "收盘价"
COL_PCLOSE = "前收盘价"
COL_VOLUME = "成交量（股）"

_COLS = [
    COL_DATE, COL_CODE, COL_NAME, COL_ST, COL_OPEN, COL_HIGH, COL_LOW,
    COL_CLOSE, COL_PCLOSE, COL_VOLUME,
]
_COLSET = set(_COLS)

# 原始股票文件名：代码-名称.csv
_FILE_RE = re.compile(r"^\d{6}[-_]")

# 主统计使用的跳空深度阈值（缺口百分比，正数）
THRESHOLDS = [0.5, 1.0, 2.0, 3.0, 5.0]

# 缺口分箱（左开右闭，单位 %）
GAP_BINS = [
    (-1.0, -0.5),
    (-2.0, -1.0),
    (-3.0, -2.0),
    (-5.0, -3.0),
    (-8.0, -5.0),
    (-100.0, -8.0),
]


# ---------------------------------------------------------------- 单文件处理
def load_csv(path: Path) -> pd.DataFrame | None:
    """读取原始 CSV（仅取所需列，兼容缺列）。"""
    try:
        df = pd.read_csv(str(path), encoding="utf-8-sig", dtype=str,
                         usecols=lambda c: c in _COLSET)
    except Exception:
        return None
    if df is None or len(df) < 3:
        return None
    for c in _COLS:
        if c not in df.columns:
            df[c] = np.nan
    return df


def events_for_file(task: tuple[str, float, int]) -> pd.DataFrame | None:
    """计算单个文件内的全部向下跳空事件。

    task: (文件路径, 最小缺口百分比（负值）, 最长观察期)
    """
    path, min_gap, hold = task
    df = load_csv(Path(path))
    if df is None:
        return None

    df = df.sort_values(COL_DATE, kind="mergesort").reset_index(drop=True)

    date = df[COL_DATE].fillna("").astype(str).to_numpy()
    high = pd.to_numeric(df[COL_HIGH], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(df[COL_LOW], errors="coerce").to_numpy(dtype=float)
    open_ = pd.to_numeric(df[COL_OPEN], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(df[COL_CLOSE], errors="coerce").to_numpy(dtype=float)
    pclose = pd.to_numeric(df[COL_PCLOSE], errors="coerce").to_numpy(dtype=float)
    vol = pd.to_numeric(df[COL_VOLUME], errors="coerce").to_numpy(dtype=float)

    ok = (
        np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
        & np.isfinite(pclose) & np.isfinite(vol)
        & (low > 0) & (high >= low) & (close > 0) & (vol > 0)
    )
    if ok.sum() < 3:
        return None

    df = df.loc[ok].reset_index(drop=True)
    date, high, low, open_, close, pclose = (
        date[ok], high[ok], low[ok], open_[ok], close[ok], pclose[ok],
    )

    n = len(df)
    prev_low = low[:-1]
    gap_pct = (high[1:] - prev_low) / prev_low * 100.0
    hit = (high[1:] < prev_low) & (gap_pct <= min_gap)
    idxs = np.nonzero(hit)[0] + 1
    if idxs.size == 0:
        return None

    code = str(df[COL_CODE].iloc[0]) if COL_CODE in df.columns else path.stem[:6]
    name = str(df[COL_NAME].iloc[0]) if COL_NAME in df.columns else path.stem[7:]
    st_col = df[COL_ST].fillna("").astype(str).to_numpy()

    rows: list[dict] = []
    for i in idxs:
        i = int(i)
        pl = low[i - 1]
        ph = high[i]
        mid = (pl + ph) / 2.0
        avail = min(hold, n - 1 - i)

        rec = {
            "date": date[i],
            "code": code,
            "name": name,
            "is_st": (st_col[i] == "是") or ("ST" in name),
            "gap_pct": (ph - pl) / pl * 100.0,
            "ret_d": (close[i] / pclose[i] - 1.0) * 100.0 if pclose[i] > 0 else np.nan,
            "avail": avail,
        }

        rec["ret_o1"] = (open_[i + 1] / close[i] - 1.0) * 100.0 if i + 1 < n and open_[i + 1] > 0 else np.nan
        for k in (1, 3, 5, 10, 20):
            j = i + k
            rec[f"ret_c{k}"] = (close[j] / close[i] - 1.0) * 100.0 if j < n else np.nan

        # 缺口回补天数：收盘 >= 昨日最低价（完全回补）；收盘 >= 缺口中点（半回补）
        fill = hold + 1
        half = hold + 1
        for k in range(1, avail + 1):
            c = close[i + k]
            if fill == hold + 1 and c >= pl:
                fill = k
            if half == hold + 1 and c >= mid:
                half = k
            if fill != hold + 1 and half != hold + 1:
                break
        rec["fill_days"] = fill
        rec["half_fill_days"] = half
        rows.append(rec)

    return pd.DataFrame(rows) if rows else None


# ---------------------------------------------------------------- 统计工具
def _f(x, nd: int = 2) -> str:
    if x is None:
        return "-"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if not np.isfinite(v) else f"{v:.{nd}f}"


def _rate(mask: pd.Series, valid: pd.Series) -> float:
    """在有效样本中命中的比例（%）。"""
    total = int(valid.sum())
    if total == 0:
        return float("nan")
    return float(mask[valid].sum()) / total * 100.0


def _mean(series: pd.Series, valid: pd.Series) -> float:
    if int(valid.sum()) == 0:
        return float("nan")
    return float(series[valid].mean())


def summary_row(sub: pd.DataFrame, hold: int) -> dict:
    """给定事件子集，计算一行汇总指标。"""
    hold = hold
    full = sub["avail"] >= hold          # 后续数据足够的样本（用于回补/长周期统计）
    filled = sub["fill_days"] <= hold
    half_filled = sub["half_fill_days"] <= hold
    c1v = sub["ret_c1"].notna()
    return {
        "n": len(sub),
        "gap": sub["gap_pct"].mean(),
        "ret_d": sub["ret_d"].mean(),
        "o1": sub["ret_o1"].mean(),
        "up1": _rate(sub["ret_c1"] > 0, c1v),
        "c1": sub["ret_c1"].mean(),
        "up5": _rate(sub["ret_c5"] > 0, sub["ret_c5"].notna()),
        "c5": sub["ret_c5"].mean(),
        "up10": _rate(sub["ret_c10"] > 0, sub["ret_c10"].notna()),
        "c10": sub["ret_c10"].mean(),
        "up20": _rate(sub["ret_c20"] > 0, sub["ret_c20"].notna()),
        "c20": sub["ret_c20"].mean(),
        "fill": _rate(filled, full),
        "half": _rate(half_filled, full),
        "fill_days": sub.loc[filled & full, "fill_days"].mean(),
        "n_full": int(full.sum()),
    }


def table_rows(ev: pd.DataFrame, hold: int, thresholds=THRESHOLDS) -> list[str]:
    """生成「按缺口深度」的 markdown 表格。"""
    lines = [
        f"| 缺口 ≤ | 样本数 | 平均缺口% | 当日涨幅% | 次日开盘% | 次日上涨率% | 次日收益% "
        f"| T+5上涨率% | T+5收益% | T+10上涨率% | T+10收益% | T+20上涨率% | T+20收益% "
        f"| {hold}日内完全回补率% | 半回补率% | 平均回补天数 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for thr in thresholds:
        sub = ev[ev["gap_pct"] <= -thr]
        if len(sub) == 0:
            continue
        s = summary_row(sub, hold)
        lines.append(
            "| %.1f%% | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                thr, s["n"], _f(s["gap"], 2), _f(s["ret_d"], 2), _f(s["o1"], 2),
                _f(s["up1"], 1), _f(s["c1"], 2), _f(s["up5"], 1), _f(s["c5"], 2),
                _f(s["up10"], 1), _f(s["c10"], 2), _f(s["up20"], 1), _f(s["c20"], 2),
                _f(s["fill"], 1), _f(s["half"], 1), _f(s["fill_days"], 1),
            )
        )
    return lines


def fill_curve_rows(ev: pd.DataFrame, hold: int) -> list[str]:
    """累计回补曲线：后续第 k 个交易日内收盘回到昨日最低价之上的比例。"""
    ks = [1, 2, 3, 5, 10, 20]
    ks = [k for k in ks if k <= hold]
    head = "| 缺口 ≤ | 样本数 | " + " | ".join(f"{k}日内回补率%" for k in ks) + " |"
    lines = [head, "|---|" + "---|" * (len(ks) + 1)]
    for thr in THRESHOLDS:
        sub = ev[(ev["gap_pct"] <= -thr) & (ev["avail"] >= hold)]
        n = len(sub)
        if n == 0:
            continue
        cells = [_f((sub["fill_days"] <= k).sum() / n * 100.0, 1) for k in ks]
        lines.append(f"| {thr:.1f}% | {n} | " + " | ".join(cells) + " |")
    return lines


def gap_bin_rows(ev: pd.DataFrame, hold: int) -> list[str]:
    lines = [
        f"| 缺口区间% | 样本数 | 次日上涨率% | 次日收益% | T+5收益% | T+20收益% | {hold}日内回补率% |",
        "|---|---|---|---|---|---|---|",
    ]
    for lo, hi in GAP_BINS:
        sub = ev[(ev["gap_pct"] > lo) & (ev["gap_pct"] <= hi)]
        if len(sub) == 0:
            continue
        s = summary_row(sub, hold)
        lines.append(
            "| (%s, %s] | %d | %s | %s | %s | %s | %s |"
            % (_f(lo, 1), _f(hi, 1), s["n"], _f(s["up1"], 1), _f(s["c1"], 2),
               _f(s["c5"], 2), _f(s["c20"], 2), _f(s["fill"], 1))
        )
    return lines


def year_rows(ev: pd.DataFrame, hold: int, thr: float = 1.0) -> list[str]:
    sub = ev[ev["gap_pct"] <= -thr].copy()
    if len(sub) == 0:
        return []
    sub["year"] = sub["date"].str.slice(0, 4)
    lines = [
        f"| 年份 | 样本数 | 次日上涨率% | 次日收益% | T+5上涨率% | T+5收益% | {hold}日内回补率% |",
        "|---|---|---|---|---|---|---|",
    ]
    for year, g in sub.groupby("year", sort=True):
        s = summary_row(g, hold)
        lines.append(
            "| %s | %d | %s | %s | %s | %s | %s |"
            % (year, s["n"], _f(s["up1"], 1), _f(s["c1"], 2),
               _f(s["up5"], 1), _f(s["c5"], 2), _f(s["fill"], 1))
        )
    return lines


def st_rows(ev: pd.DataFrame, hold: int, thr: float = 1.0) -> list[str]:
    sub = ev[ev["gap_pct"] <= -thr]
    lines = [
        f"| 类型 | 样本数 | 次日上涨率% | 次日收益% | T+5收益% | T+20收益% | {hold}日内回补率% |",
        "|---|---|---|---|---|---|---|",
    ]
    for flag, label in ((False, "非ST"), (True, "ST/退市")):
        part = sub[sub["is_st"] == flag]
        if len(part) == 0:
            continue
        s = summary_row(part, hold)
        lines.append(
            "| %s | %d | %s | %s | %s | %s | %s |"
            % (label, s["n"], _f(s["up1"], 1), _f(s["c1"], 2),
               _f(s["c5"], 2), _f(s["c20"], 2), _f(s["fill"], 1))
        )
    return lines


# ---------------------------------------------------------------- 主流程
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="向下跳空（今高<昨低）后的走势统计")
    p.add_argument("--share", default=str(DEFAULT_SHARE), help="原始股票数据目录")
    p.add_argument("--min-gap", type=float, default=-0.5,
                   help="纳入明细的最小向下缺口百分比（<= 该值），默认 -0.5")
    p.add_argument("--hold", type=int, default=20, help="最长观察期（交易日），默认 20")
    p.add_argument("--workers", type=int, default=8, help="进程数")
    p.add_argument("--limit", type=int, default=0, help="仅处理前 N 个文件（调试用）")
    p.add_argument("--out", default=str(PROJECT_ROOT / "test_output" / "gap_down_stats.md"))
    p.add_argument("--events-csv", default=str(PROJECT_ROOT / "test_output" / "gap_down_events.csv"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    share = Path(args.share)
    if not share.exists():
        print(f"[错误] 目录不存在：{share}", file=sys.stderr)
        return 1

    files = sorted(p for p in share.iterdir() if p.is_file() and _FILE_RE.match(p.name))
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        print(f"[错误] 未找到股票 CSV：{share}", file=sys.stderr)
        return 1

    print(f"待处理文件：{len(files)} 个（缺口 ≤ {args.min_gap}%，观察期 {args.hold} 日）")

    tasks = [(str(p), args.min_gap, args.hold) for p in files]
    chunks: list[pd.DataFrame] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for df in ex.map(events_for_file, tasks, chunksize=16):
            done += 1
            if df is not None and len(df):
                chunks.append(df)
            if done % 500 == 0:
                print(f"  进度 {done}/{len(files)}，累计事件 {sum(len(c) for c in chunks)}")

    if not chunks:
        print("[提示] 未发现符合条件的跳空事件。")
        return 0

    ev = pd.concat(chunks, ignore_index=True)
    print(f"事件总数：{len(ev)}（覆盖 {ev['code'].nunique()} 只股票，"
          f"{ev['date'].min()} ~ {ev['date'].max()}）")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    event_csv = Path(args.events_csv)
    event_csv.parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(event_csv, index=False, encoding="utf-8-sig")

    lines: list[str] = []
    lines.append("# 向下跳空（今高 < 昨低）后的走势统计")
    lines.append("")
    lines.append(f"- 数据源：`{share}`")
    lines.append(f"- 事件数：{len(ev)}，股票数：{ev['code'].nunique()}，"
                 f"区间：{ev['date'].min()} ~ {ev['date'].max()}")
    lines.append("- 定义：相邻两日 [最低价, 最高价] 区间无交集且今日区间整体在昨日下方（今高 < 昨低）")
    lines.append("- 清洗：剔除停牌（成交量=0）与价格缺失行；前复权数据")
    lines.append(f"- 基准：跳跌日 D 收盘价买入；持有期为交易日；回补=收盘 ≥ 昨日最低价")
    lines.append(f"- 明细：`{event_csv}`")
    lines.append("")

    lines.append("## 一、按缺口深度（当日 D 收盘买入）")
    lines.append("")
    lines += table_rows(ev, args.hold)
    lines.append("")

    lines.append("## 二、缺口回补进度（同一批样本，分母为观察期数据完整的样本）")
    lines.append("")
    lines += fill_curve_rows(ev, args.hold)
    lines.append("")

    lines.append("## 三、按缺口区间分箱")
    lines.append("")
    lines += gap_bin_rows(ev, args.hold)
    lines.append("")

    lines.append("## 四、按年份（缺口 ≤ 1%）")
    lines.append("")
    lines += year_rows(ev, args.hold)
    lines.append("")

    lines.append("## 五、ST 与非 ST（缺口 ≤ 1%）")
    lines.append("")
    lines += st_rows(ev, args.hold)
    lines.append("")

    text = "\n".join(lines)
    out_path.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\n已写入：{out_path}")
    print(f"事件明细：{event_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
