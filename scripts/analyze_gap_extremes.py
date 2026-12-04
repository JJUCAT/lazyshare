# -*- coding: utf-8 -*-
"""统计「跳空」事件后 20 个交易日内的最大涨跌幅概率。

跳空定义（相邻两日价格区间无交集）：
  跳跌：次日最高价 < 今日最低价（次日整个价格区间都在今日下方）
  跳涨：次日最低价 > 今日最高价（次日整个价格区间都在今日上方）

统计口径：
  基准价 P0 = 跳空日（次日）收盘价（可用 --base 切换）
  观察窗口 = 跳空日之后的 hold 个交易日（默认 20）
  最大跌幅 = (P0 - min(窗口内最低价)) / P0
  最大涨幅 = (max(窗口内最高价) - P0) / P0
  分别统计 10% / 20% / 30% / 40% 阈值被触及的概率，以及首次触及所需天数

用法：
    python3 scripts/analyze_gap_extremes.py
    python3 scripts/analyze_gap_extremes.py --hold 20 --min-gap 0.5 --base close
"""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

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
COL_VOLUME = "成交量（股）"

_COLS = [
    COL_DATE, COL_CODE, COL_NAME, COL_ST, COL_OPEN, COL_HIGH, COL_LOW,
    COL_CLOSE, COL_VOLUME,
]
_COLSET = set(_COLS)
_FILE_RE = re.compile(r"^\d{6}[-_]")

# 缺口幅度分档阈值（正数，%）
THRESHOLDS = [0.5, 1.0, 2.0, 3.0, 5.0]
# 幅度阈值（最大涨/跌幅）
LEVELS = [10, 20, 30, 40]
# 缺口区间分箱（对跳跌取绝对值）
GAP_BINS = [(0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 100.0)]

# 全市场交易日历（日期 -> 序号），由进程池 worker 经 initializer 加载一次
_CAL_POS: dict[str, int] | None = None


def _init_worker(cal: list[str] | None) -> None:
    """进程池 worker 初始化：加载交易日历。"""
    global _CAL_POS
    _CAL_POS = {d: i for i, d in enumerate(cal)} if cal else None


def read_dates(path_str: str) -> list[str]:
    """读取单个文件的全部日期（用于构建交易日历并集）。"""
    try:
        s = pd.read_csv(path_str, encoding="utf-8-sig", usecols=[COL_DATE], dtype=str)[COL_DATE]
    except Exception:
        return []
    return s.dropna().astype(str).unique().tolist()


# ---------------------------------------------------------------- 读取与事件
def load_csv(path: Path) -> pd.DataFrame | None:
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


def board_of(code: str) -> str:
    """按代码前缀判断板块（影响涨跌停幅度）。"""
    if code.startswith(("688", "689")):
        return "科创板"
    if code.startswith(("300", "301")):
        return "创业板"
    if code.startswith(("8", "4", "92")):
        return "北交所"
    return "主板"


def keep_indices(idx: np.ndarray, pos: np.ndarray, n: int, hold: int,
                 warmup: int, lookback: int) -> np.ndarray:
    """剔除新股与停复牌造成的伪跳空。

    - warmup > 0：事件日距该股首条数据至少 warmup 个交易日（排除新股/次新股）
    - 事件日与前一交易日必须是交易日历上相邻的两天（排除停牌复牌缺口）
    - 事件日前 lookback 个交易日内无停牌（排除复牌后连续跳空）
    - 事件后 hold 个交易日窗口内无停牌（保证观察窗口完整）
    """
    if idx.size == 0:
        return idx
    idx = idx[idx + hold < n]
    if idx.size == 0:
        return idx
    keep = (idx >= 1) & (pos[idx] - pos[idx - 1] == 1)
    if warmup > 0:
        keep &= (pos[idx] - pos[0]) >= warmup
    if lookback > 0:
        prev = idx - 1
        start = prev - lookback
        keep &= (start >= 0)
        keep &= (pos[np.clip(prev, 0, n - 1)] - pos[np.clip(start, 0, n - 1)] == lookback)
    keep &= (pos[idx + hold] - pos[idx] == hold)
    return idx[keep]


def events_for_file(task: tuple[str, float, int, str, int, int, bool]) -> pd.DataFrame | None:
    """计算单个文件内全部跳空事件及窗口内最大涨跌幅。

    task: (文件路径, 最小缺口幅度%, 观察期, 基准价模式 close|edge,
           新股观察期, 停牌回溯期, 是否跳过过滤)
    """
    path, min_gap, hold, base_mode, warmup, lookback, no_filter = task
    df = load_csv(Path(path))
    if df is None:
        return None
    df = df.sort_values(COL_DATE, kind="mergesort").reset_index(drop=True)

    date = df[COL_DATE].fillna("").astype(str).to_numpy()
    high = pd.to_numeric(df[COL_HIGH], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(df[COL_LOW], errors="coerce").to_numpy(dtype=float)
    open_ = pd.to_numeric(df[COL_OPEN], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(df[COL_CLOSE], errors="coerce").to_numpy(dtype=float)
    vol = pd.to_numeric(df[COL_VOLUME], errors="coerce").to_numpy(dtype=float)

    ok = (
        np.isfinite(high) & np.isfinite(low) & np.isfinite(close) & np.isfinite(vol)
        & (low > 0) & (high >= low) & (close > 0) & (vol > 0)
    )
    if ok.sum() < hold + 2:
        return None

    df = df.loc[ok].reset_index(drop=True)
    date, high, low, open_, close = date[ok], high[ok], low[ok], open_[ok], close[ok]
    n = len(df)
    if n < hold + 2:
        return None

    # 该股每个交易日在全市场日历上的位置（用于识别停牌）
    if _CAL_POS is not None:
        pos = np.array([_CAL_POS.get(d, -1) for d in date], dtype=np.int64)
    else:
        pos = np.arange(n, dtype=np.int64)

    prev_high = high[:-1]
    prev_low = low[:-1]
    gap_down_pct = (high[1:] - prev_low) / prev_low * 100.0   # 负值
    gap_up_pct = (low[1:] - prev_high) / prev_high * 100.0    # 正值

    idx_d = np.nonzero((high[1:] < prev_low) & (gap_down_pct <= -min_gap))[0] + 1
    idx_u = np.nonzero((low[1:] > prev_high) & (gap_up_pct >= min_gap))[0] + 1
    if not no_filter:
        idx_d = keep_indices(idx_d, pos, n, hold, warmup, lookback)
        idx_u = keep_indices(idx_u, pos, n, hold, warmup, lookback)

    # 未来窗口最低价 / 最高价（第 i 行 = low[i+1..i+hold]）
    sw_low = sliding_window_view(low[1:], hold)
    sw_high = sliding_window_view(high[1:], hold)
    max_i = len(sw_low) - 1  # 事件索引上限（含）

    code = str(df[COL_CODE].iloc[0]) if COL_CODE in df.columns else path.stem[:6]
    name = str(df[COL_NAME].iloc[0]) if COL_NAME in df.columns else path.stem[7:]
    st_col = df[COL_ST].fillna("").astype(str).to_numpy()
    board = board_of(code)

    rows: list[dict] = []
    for direction, idxs in (("down", idx_d), ("up", idx_u)):
        idxs = idxs[idxs <= max_i]
        if idxs.size == 0:
            continue
        if base_mode == "edge":
            base = low[idxs] if direction == "down" else high[idxs]
        else:
            base = close[idxs]
        w_low = sw_low[idxs]
        w_high = sw_high[idxs]
        with np.errstate(divide="ignore", invalid="ignore"):
            drop_mat = (base[:, None] - w_low) / base[:, None] * 100.0
            rise_mat = (w_high - base[:, None]) / base[:, None] * 100.0
        max_drop = drop_mat.max(axis=1)
        max_rise = rise_mat.max(axis=1)

        for j, i in enumerate(idxs):
            i = int(i)
            rec = {
                "direction": direction,
                "date": date[i],
                "code": code,
                "name": name,
                "board": board,
                "is_st": (st_col[i] == "是") or ("ST" in name),
                "gap_pct": (high[i] - low[i - 1]) / low[i - 1] * 100.0 if direction == "down"
                else (low[i] - high[i - 1]) / high[i - 1] * 100.0,
                "base": float(base[j]),
                "max_drop": float(max_drop[j]),
                "max_rise": float(max_rise[j]),
            }
            # 首次触及各阈值的天数（1-based，未触及为 0）
            for lv in LEVELS:
                hit = np.nonzero(drop_mat[j] >= lv)[0]
                rec[f"days_drop{lv}"] = int(hit[0] + 1) if hit.size else 0
                hit = np.nonzero(rise_mat[j] >= lv)[0]
                rec[f"days_rise{lv}"] = int(hit[0] + 1) if hit.size else 0
            rows.append(rec)

    return pd.DataFrame(rows) if rows else None


# ---------------------------------------------------------------- 统计工具
def _f(x, nd: int = 2) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if not np.isfinite(v) else f"{v:.{nd}f}"


def prob_table(ev: pd.DataFrame, col: str, label: str, side: str, hold: int,
               thresholds=THRESHOLDS) -> list[str]:
    """按缺口幅度分档，统计窗口内最大涨/跌幅触及各阈值的概率。

    side: down=按跳跌样本（缺口为负，取 <= -thr）；up=跳涨样本（缺口为正，取 >= thr）
    """
    tag = "drop" if col == "max_drop" else "rise"
    head = (f"| 缺口幅度 ≥ | 样本数 | {label}均值% | {label}中位% | "
            + " | ".join(f"≥{lv}%概率" for lv in LEVELS)
            + " | 达20%平均天数 |")
    lines = [head, "|---|" + "---|" * (len(LEVELS) + 4)]
    for thr in thresholds:
        sub = ev[ev["gap_pct"] <= -thr] if side == "down" else ev[ev["gap_pct"] >= thr]
        if len(sub) == 0:
            continue
        cells = []
        for lv in LEVELS:
            cells.append(_f((sub[col] >= lv).mean() * 100.0, 1))
        d20 = sub.loc[sub[f"days_{tag}20"] > 0, f"days_{tag}20"]
        lines.append(
            f"| {thr:.1f}% | {len(sub)} | {_f(sub[col].mean())} | {_f(sub[col].median())} | "
            + " | ".join(cells) + f" | {_f(d20.mean(), 1)} |"
        )
    return lines


def bin_table(ev: pd.DataFrame, col: str, label: str, hold: int) -> list[str]:
    head = (f"| 缺口区间% | 样本数 | {label}均值% | "
            + " | ".join(f"≥{lv}%概率" for lv in LEVELS) + " |")
    lines = [head, "|---|" + "---|" * (len(LEVELS) + 2)]
    for lo, hi in GAP_BINS:
        g = ev["gap_pct"].abs()
        sub = ev[(g >= lo) & (g < hi)]
        if len(sub) == 0:
            continue
        cells = [_f((sub[col] >= lv).mean() * 100.0, 1) for lv in LEVELS]
        lines.append(f"| [{lo:g}, {hi:g}) | {len(sub)} | {_f(sub[col].mean())} | "
                     + " | ".join(cells) + " |")
    return lines


def group_table(ev: pd.DataFrame, col: str, label: str, key: str, hold: int,
                thr: float = 1.0) -> list[str]:
    sub = ev[ev["gap_pct"].abs() >= thr]
    if len(sub) == 0:
        return []
    head = (f"| {key} | 样本数 | {label}均值% | "
            + " | ".join(f"≥{lv}%概率" for lv in LEVELS) + " |")
    lines = [head, "|---|" + "---|" * (len(LEVELS) + 2)]
    for name, g in sub.groupby(key, sort=True):
        cells = [_f((g[col] >= lv).mean() * 100.0, 1) for lv in LEVELS]
        lines.append(f"| {name} | {len(g)} | {_f(g[col].mean())} | " + " | ".join(cells) + " |")
    return lines


def year_table(ev: pd.DataFrame, col: str, label: str, hold: int, thr: float = 1.0) -> list[str]:
    sub = ev[ev["gap_pct"].abs() >= thr].copy()
    if len(sub) == 0:
        return []
    sub["year"] = sub["date"].str.slice(0, 4)
    head = (f"| 年份 | 样本数 | {label}均值% | "
            + " | ".join(f"≥{lv}%概率" for lv in LEVELS) + " |")
    lines = [head, "|---|" + "---|" * (len(LEVELS) + 2)]
    for year, g in sub.groupby("year", sort=True):
        cells = [_f((g[col] >= lv).mean() * 100.0, 1) for lv in LEVELS]
        lines.append(f"| {year} | {len(g)} | {_f(g[col].mean())} | " + " | ".join(cells) + " |")
    return lines


# ---------------------------------------------------------------- 主流程
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="跳空（区间无交集）后 N 日内最大涨跌幅概率统计")
    p.add_argument("--share", default=str(DEFAULT_SHARE))
    p.add_argument("--min-gap", type=float, default=0.5, help="纳入事件的最小缺口幅度%（默认 0.5）")
    p.add_argument("--hold", type=int, default=20, help="观察期交易日数（默认 20）")
    p.add_argument("--base", choices=["close", "edge"], default="close",
                   help="基准价：close=跳空日收盘价（默认），edge=跳跌取最低价/跳涨取最高价")
    p.add_argument("--warmup", type=int, default=250,
                   help="排除新股：事件日距该股首条数据至少 N 个交易日（默认 250，0=不排除）")
    p.add_argument("--susp-lookback", type=int, default=5,
                   help="停牌回溯窗口：事件前 N 个交易日内不得有停牌（默认 5，0=不检查）")
    p.add_argument("--no-filter", action="store_true",
                   help="关闭新股/停牌过滤（复现未过滤结果）")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default=str(PROJECT_ROOT / "test_output" / "gap_extreme_stats.md"))
    p.add_argument("--events-csv", default=str(PROJECT_ROOT / "test_output" / "gap_extreme_events.csv"))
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

    print(f"待处理 {len(files)} 个文件；最小缺口 {args.min_gap}%，窗口 {args.hold} 日，基准 {args.base}")
    print(f"过滤：新股观察期 {args.warmup} 交易日，停牌回溯 {args.susp_lookback} 日，"
          f"{'已关闭过滤' if args.no_filter else '窗口内需连续交易'}")

    # 第一遍：构建全市场交易日历（用于识别停牌）
    cal: list[str] | None = None
    if not args.no_filter:
        uniq: set[str] = set()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for dates in ex.map(read_dates, [str(p) for p in files], chunksize=64):
                if dates:
                    uniq.update(dates)
        cal = sorted(uniq)
        print(f"交易日历：{len(cal)} 个交易日（{cal[0]} ~ {cal[-1]}）")

    tasks = [(str(p), args.min_gap, args.hold, args.base,
              args.warmup, args.susp_lookback, args.no_filter) for p in files]

    chunks: list[pd.DataFrame] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(cal,)) as ex:
        for df in ex.map(events_for_file, tasks, chunksize=16):
            done += 1
            if df is not None and len(df):
                chunks.append(df)
            if done % 1000 == 0:
                print(f"  进度 {done}/{len(files)}，累计事件 {sum(len(c) for c in chunks)}")

    if not chunks:
        print("[提示] 未发现跳空事件。")
        return 0

    ev = pd.concat(chunks, ignore_index=True)
    down = ev[ev["direction"] == "down"]
    up = ev[ev["direction"] == "up"]
    print(f"跳跌 {len(down)} 个（{down['code'].nunique()} 只），跳涨 {len(up)} 个"
          f"（{up['code'].nunique()} 只）；区间 {ev['date'].min()} ~ {ev['date'].max()}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.events_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(csv_path, index=False, encoding="utf-8-sig")

    L: list[str] = []
    L.append("# 跳空后 %d 个交易日内的最大涨跌幅概率" % args.hold)
    L.append("")
    L.append(f"- 数据源：`{share}`")
    L.append(f"- 区间：{ev['date'].min()} ~ {ev['date'].max()}")
    L.append(f"- 跳跌（次日最高 < 今日最低）：{len(down)} 个样本，{down['code'].nunique()} 只股票")
    L.append(f"- 跳涨（次日最低 > 今日最高）：{len(up)} 个样本，{up['code'].nunique()} 只股票")
    L.append(f"- 基准价 P0：{'跳空日收盘价' if args.base == 'close' else '跳跌日最低价 / 跳涨日最高价'}")
    L.append(f"- 窗口：跳空日之后 {args.hold} 个交易日；前复权")
    if args.no_filter:
        L.append("- 过滤：**已关闭**（含新股与停复牌样本）")
    else:
        L.append(f"- 过滤：已剔除新股（事件日距该股首条数据 < {args.warmup} 个交易日）、"
                 f"停复牌（跳空日与前一日在交易日历上不相邻、或前 {args.susp_lookback} 个交易日内有停牌、"
                 f"或窗口 {args.hold} 日内有停牌）；已剔除成交量=0 的停牌行")
    L.append(f"- 明细：`{csv_path}`")
    L.append("")
    L.append("## 一、跳跌后最大跌幅")
    L.append("")
    L += prob_table(down, "max_drop", "最大跌幅", "down", args.hold)
    L.append("")
    L.append("## 二、跳涨后最大涨幅")
    L.append("")
    L += prob_table(up, "max_rise", "最大涨幅", "up", args.hold)
    L.append("")
    L.append("## 三、跳跌后最大涨幅（反向参考）")
    L.append("")
    L += prob_table(down, "max_rise", "最大涨幅", "down", args.hold)
    L.append("")
    L.append("## 四、跳涨后最大跌幅（反向参考）")
    L.append("")
    L += prob_table(up, "max_drop", "最大跌幅", "up", args.hold)
    L.append("")
    L.append("## 五、按缺口区间分箱：跳跌后最大跌幅")
    L.append("")
    L += bin_table(down, "max_drop", "最大跌幅", args.hold)
    L.append("")
    L.append("## 六、按缺口区间分箱：跳涨后最大涨幅")
    L.append("")
    L += bin_table(up, "max_rise", "最大涨幅", args.hold)
    L.append("")
    L.append("## 七、按板块（缺口 ≥ 1%，跳跌最大跌幅）")
    L.append("")
    L += group_table(down, "max_drop", "最大跌幅", "board", args.hold)
    L.append("")
    L.append("## 八、按板块（缺口 ≥ 1%，跳涨最大涨幅）")
    L.append("")
    L += group_table(up, "max_rise", "最大涨幅", "board", args.hold)
    L.append("")
    L.append("## 九、跳跌后最大跌幅：逐年（缺口 ≥ 1%）")
    L.append("")
    L += year_table(down, "max_drop", "最大跌幅", args.hold)
    L.append("")
    L.append("## 十、跳涨后最大涨幅：逐年（缺口 ≥ 1%）")
    L.append("")
    L += year_table(up, "max_rise", "最大涨幅", args.hold)
    L.append("")

    text = "\n".join(L)
    out_path.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\n已写入：{out_path}\n明细：{csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
