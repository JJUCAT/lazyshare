# -*- coding: utf-8 -*-
"""布林带双轨策略：买入信号日可计算特征的胜率预测力研究。

买入信号日 t 定义（与 analyze_bollinger.py 一致）：
  前 10 个交易日内出现过「最低价 < LOWER3（3 倍下轨）」，
  且 t 日最低价上穿 LOWER2（2 倍下轨）  → t+1 日开盘买入 2 笔

本脚本只使用 t 日及之前的数据构造特征（无未来函数），
检验哪些特征与「该批次的后续收益率 / 是否盈利」相关。

特征清单（均在信号日 t 取值）：
  间隔天数     t 与最近一次跌破 LOWER3 的间隔（交易的"反应速度"）
  跌破深度     过去 11 日最低价相对 LOWER3 的偏离（负值越大越深）
  反弹幅度     信号日最低价相对过去 11 日最低价的涨幅
  收盘z值      (收盘价 - MB) / STD，价格在带内的相对位置
  带宽占比     (UPPER2 - LOWER2) / MB，波动率代理
  量比MA5      成交量 / 5 日均量
  量比MA25     成交量 / 25 日均量
  25日涨幅     收盘价 / 25 日前收盘价 - 1
  距60日高点   收盘价 / 60 日最高收盘 - 1（负值）
  中轨斜率20   MB / 20 日前 MB - 1
  距上轨2倍    (UPPER2 - 收盘价) / 收盘价，越小越易触发上轨卖出
  当日振幅     (最高 - 最低) / 收盘价

用法：
    python3 scripts/analyze_bollinger_features.py
    python3 scripts/analyze_bollinger_features.py --limit 500 --workers 4
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bollinger as ab  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "test_output"

FEATURES = [
    "间隔天数", "跌破深度", "反弹幅度", "收盘z值", "带宽占比",
    "量比MA5", "量比MA25", "25日涨幅", "距60日高点", "中轨斜率20",
    "距上轨2倍", "当日振幅",
]

# 特征含义（用于报告中的方向解读）
FEATURE_NOTE = {
    "间隔天数": "跌破后多少天才完成上穿，越小越说明快速止跌",
    "跌破深度": "过去 11 日最低价相对下轨的偏离，负值越大跌得越深",
    "反弹幅度": "信号日最低价相对 11 日最低点的反弹幅度",
    "收盘z值": "(收盘价-MB)/STD，越大越靠近中轨以上",
    "带宽占比": "上下轨宽度/MB，波动率越高值越大",
    "量比MA5": "当日量 / 5 日均量",
    "量比MA25": "当日量 / 25 日均量",
    "25日涨幅": "过去 25 个交易日涨跌幅",
    "距60日高点": "收盘价相对 60 日最高收盘的回撤（负值）",
    "中轨斜率20": "20 日中期均线斜率（趋势方向）",
    "距上轨2倍": "收盘价到 2 倍上轨的距离，越小越容易卖出",
    "当日振幅": "信号日振幅",
}


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def batch_features(task: tuple) -> pd.DataFrame | None:
    (path_str, period, k, k2, ddof, vol_ma, buy_units, reentry_window,
     sl_val, fee, warmup, exclude_st, exclude_loss) = task
    path = Path(path_str)
    if not ab._FILE_RE.match(path.name):
        return None
    try:
        df = pd.read_csv(path_str, encoding="utf-8-sig", dtype=str,
                         usecols=lambda x: x in ab._COLSET)
    except Exception:
        return None
    if df is None or len(df) < period + 60:
        return None
    for col in ab.RAW_COLS:
        if col not in df.columns:
            df[col] = np.nan
    df = df.sort_values(ab.COL_DATE, kind="mergesort")

    o = _num(df, ab.COL_OPEN)
    h = _num(df, ab.COL_HIGH)
    l = _num(df, ab.COL_LOW)
    c = _num(df, ab.COL_CLOSE)
    v = _num(df, ab.COL_VOLUME)
    pe = _num(df, ab.COL_PE)

    ok = (np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
          & (o > 0) & (h > 0) & (l > 0) & (c > 0) & (h >= l))
    if np.isfinite(v).any():
        ok &= np.isfinite(v) & (v > 0)
    if int(ok.sum()) < period + 60:
        return None

    df = df.loc[ok]
    date = df[ab.COL_DATE].fillna("").astype(str).to_numpy()
    o, h, l, c, v, pe = o[ok], h[ok], l[ok], c[ok], v[ok], pe[ok]
    n = c.size

    code = path.stem[:6]
    nm_arr = df[ab.COL_NAME].fillna("").astype(str).to_numpy()
    board = ab.board_of(code)

    parts: list[np.ndarray] = []
    if exclude_st:
        st_arr = df[ab.COL_ST].fillna("").astype(str).str.strip().str.upper().to_numpy()
        st_flag = np.array([s in ("是", "1", "TRUE", "Y", "YES", "ST") for s in st_arr],
                           dtype=bool)
        name_flag = np.array(["ST" in str(nm).upper() for nm in nm_arr], dtype=bool)
        parts.append(st_flag | name_flag)
    if exclude_loss:
        parts.append(~(np.isfinite(pe) & (pe > 0)))
    block_mask = np.logical_or.reduce(parts) if len(parts) > 1 else (parts[0] if parts else None)

    buy_trigger, sell2, sell3, vol_ratio = ab.compute_signals(
        c, h, l, v, period, k, k2, ddof, vol_ma, warmup, reentry_window, block_mask)

    # ---------------- 特征（仅使用 t 及之前的数据）
    cs = pd.Series(c)
    roll = cs.rolling(period, min_periods=period)
    mb = roll.mean().to_numpy(dtype=float)
    sd = roll.std(ddof=ddof).to_numpy(dtype=float)
    lower3 = mb - k * sd
    lower2 = mb - k2 * sd
    upper2 = mb + k2 * sd

    idx = np.arange(n, dtype=float)
    broke3 = np.isfinite(lower3) & (l < lower3)
    last_break = np.maximum.accumulate(np.where(broke3, idx, -1.0))
    with np.errstate(invalid="ignore"):
        wait = np.where(last_break >= 0, idx - last_break, np.nan)

    low_min11 = pd.Series(l).rolling(11, min_periods=1).min().to_numpy(dtype=float)
    vol5 = pd.Series(v).rolling(5, min_periods=5).mean().to_numpy(dtype=float)
    vol25 = pd.Series(v).rolling(25, min_periods=25).mean().to_numpy(dtype=float)
    c_prev25 = cs.shift(25).to_numpy(dtype=float)
    c_max60 = cs.rolling(60, min_periods=60).max().to_numpy(dtype=float)
    mb_prev20 = pd.Series(mb).shift(20).to_numpy(dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        feats = {
            "间隔天数": wait,
            "跌破深度": low_min11 / lower3 - 1.0,
            "反弹幅度": l / low_min11 - 1.0,
            "收盘z值": (c - mb) / sd,
            "带宽占比": (upper2 - lower2) / mb,
            "量比MA5": v / vol5,
            "量比MA25": v / vol25,
            "25日涨幅": c / c_prev25 - 1.0,
            "距60日高点": c / c_max60 - 1.0,
            "中轨斜率20": mb / mb_prev20 - 1.0,
            "距上轨2倍": (upper2 - c) / c,
            "当日振幅": (h - l) / c,
        }

    recs = ab.simulate(o, h, l, c, date, buy_trigger, sell2, sell3, buy_units,
                       sl_val, None, fee, vol_ratio, block_mask)
    if not recs:
        return None

    rows = []
    for rec in recs:
        si = int(rec["signal_idx"])
        row = {
            "batch": f"{code}#{rec['batch']}",
            "code": code,
            "name": str(nm_arr[si]).strip() or path.stem[7:],
            "board": board,
            "buy_date": rec["buy_date"],
            "ret": rec["ret"],
            "days": rec["days"],
            "reason": rec["reason"],
            "vol_ratio": rec.get("vol_ratio", np.nan),
        }
        for key in FEATURES:
            row[key] = float(feats[key][si]) if np.isfinite(feats[key][si]) else np.nan
        rows.append(row)

    dfr = pd.DataFrame(rows)
    agg = {"ret": ("ret", "mean"), "days": ("days", "mean"),
           "buy_date": ("buy_date", "first"), "name": ("name", "first")}
    for key in FEATURES:
        agg[key] = (key, "first")
    g = dfr.groupby("batch").agg(**agg).reset_index()
    g["code"] = code
    g["board"] = board
    return g


# ---------------------------------------------------------------- 统计
def _spearman(x: pd.Series, y: pd.Series) -> float:
    """秩相关（不依赖 scipy）：先取平均秩，再算 Pearson。"""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(d) < 200 or d["x"].nunique() < 3 or d["y"].nunique() < 2:
        return float("nan")
    rx = d["x"].rank(method="average").to_numpy(dtype=float)
    ry = d["y"].rank(method="average").to_numpy(dtype=float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if den <= 0:
        return float("nan")
    return float((rx * ry).sum() / den)


def rank_features(data: pd.DataFrame) -> list[dict]:
    """计算每个特征的预测力并排序。"""
    rows: list[dict] = []
    win = (data["ret"] > 0).astype(float)
    for key in FEATURES:
        x = data[key]
        ic_ret = _spearman(x, data["ret"])
        ic_win = _spearman(x, win)
        q = pd.qcut(x, 5, labels=False, duplicates="drop")
        grp = data.groupby(q).agg(n=("ret", "size"),
                                  wr=("ret", lambda s: float((s > 0).mean())))
        grp = grp[grp["n"] >= 100]
        if grp.empty:
            continue
        rows.append({
            "key": key,
            "n": int(x.notna().sum()),
            "ic_ret": ic_ret,
            "ic_win": ic_win,
            "best": float(grp["wr"].max()),
            "worst": float(grp["wr"].min()),
        })
    rows.sort(key=lambda r: -abs(r["ic_win"]) if np.isfinite(r["ic_win"]) else 0)
    return rows


def describe(rows: list[dict], base_wr: float) -> list[str]:
    lines = ["| 特征 | 有效样本 | Spearman(收益) | Spearman(盈利) | 最佳五分位胜率 | 最差五分位胜率 | 最大提升 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lift = (r["best"] - base_wr) * 100.0
        lines.append(f"| {r['key']} | {r['n']} | {r['ic_ret']:+.4f} | {r['ic_win']:+.4f} | "
                     f"{r['best']:.2%} | {r['worst']:.2%} | {lift:+.2f}pp |")
    return lines


def quintile_tables(data: pd.DataFrame, keys: list[str]) -> list[str]:
    lines: list[str] = []
    for key in keys:
        x = data[key]
        q = pd.qcut(x, 5, labels=False, duplicates="drop")
        if q.nunique() < 2:
            continue
        edges = [float(x.quantile(p)) for p in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
        lines.append(f"### {key}  （{FEATURE_NOTE.get(key, '')}）")
        lines.append("")
        lines.append("| 分位 | 区间 | 批次 | 胜率 | 平均收益 | 几何均值 |")
        lines.append("|---|---|---|---|---|---|")
        for k in sorted(data.groupby(q).size().index):
            sub = data[q == k]
            if len(sub) < 50:
                continue
            lo = edges[int(k)] if int(k) < len(edges) else np.nan
            hi = edges[int(k) + 1] if int(k) + 1 < len(edges) else np.nan
            geo = float(np.expm1(np.log1p(sub["ret"]).mean()))
            lines.append(f"| Q{int(k)+1} | {lo:.4g} ~ {hi:.4g} | {len(sub)} | "
                         f"{float((sub['ret'] > 0).mean()):.2%} | "
                         f"{float(sub['ret'].mean()):+.2%} | {geo:+.2%} |")
        lines.append("")
    return lines


def combo_table(data: pd.DataFrame) -> list[str]:
    """双条件组合的朴素提升示例（用中位数切分，避免过度拟合）。"""
    combos = [
        ("间隔天数 ≤ 5", data["间隔天数"] <= 5),
        ("间隔天数 ≥ 8", data["间隔天数"] >= 8),
        ("收盘z值 ≤ -1", data["收盘z值"] <= -1.0),
        ("收盘z值 ≥ 0", data["收盘z值"] >= 0.0),
        ("距上轨2倍 ≤ 10%", data["距上轨2倍"] <= 0.10),
        ("距上轨2倍 ≥ 15%", data["距上轨2倍"] >= 0.15),
        ("中轨斜率20 ≥ 0（中期向上）", data["中轨斜率20"] >= 0.0),
        ("中轨斜率20 < 0（中期向下）", data["中轨斜率20"] < 0.0),
        ("距60日高点 ≥ -10%（接近高点）", data["距60日高点"] >= -0.10),
        ("距60日高点 ≤ -30%（深跌）", data["距60日高点"] <= -0.30),
        ("量比MA5 ≥ 1.5", data["量比MA5"] >= 1.5),
        ("间隔≤5 且 中轨向上", (data["间隔天数"] <= 5) & (data["中轨斜率20"] >= 0)),
        ("间隔≤5 且 距高点≥-10%", (data["间隔天数"] <= 5) & (data["距60日高点"] >= -0.10)),
        ("中轨向上 且 距高点≥-10%", (data["中轨斜率20"] >= 0) & (data["距60日高点"] >= -0.10)),
        ("中轨向下 且 深跌≥30%", (data["中轨斜率20"] < 0) & (data["距60日高点"] <= -0.30)),
    ]
    lines = ["| 条件 | 批次 | 占比 | 胜率 | 平均收益 | 几何均值 |", "|---|---|---|---|---|---|"]
    for label, mask in combos:
        sub = data[mask.fillna(False)]
        if len(sub) < 100:
            continue
        geo = float(np.expm1(np.log1p(sub["ret"]).mean()))
        lines.append(f"| {label} | {len(sub)} | {len(sub)/len(data):.1%} | "
                     f"{float((sub['ret'] > 0).mean()):.2%} | "
                     f"{float(sub['ret'].mean()):+.2%} | {geo:+.2%} |")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description="布林带双轨策略买入信号日特征与胜率研究")
    ap.add_argument("--period", type=int, default=25)
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--k2", type=float, default=2.0)
    ap.add_argument("--ddof", type=int, default=0)
    ap.add_argument("--vol-ma", type=int, default=5)
    ap.add_argument("--buy-units", type=int, default=2)
    ap.add_argument("--reentry-window", type=int, default=10)
    ap.add_argument("--stop-loss", type=float, default=0.0)
    ap.add_argument("--fee", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--exclude-st", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--exclude-loss", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(OUT_DIR / "bollinger_feature_study.md"))
    ap.add_argument("--csv", default=str(OUT_DIR / "bollinger_batch_features.csv"))
    args = ap.parse_args()

    share = ab.DEFAULT_SHARE
    files = sorted(p for p in share.iterdir() if p.is_file() and ab._FILE_RE.match(p.name))
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        print(f"[错误] 未找到股票 CSV：{share}", file=sys.stderr)
        return 1

    sl_val = args.stop_loss if args.stop_loss > 0 else None
    tasks = [(str(p), args.period, args.k, args.k2, args.ddof, args.vol_ma,
              args.buy_units, args.reentry_window, sl_val, args.fee,
              args.warmup, args.exclude_st, args.exclude_loss) for p in files]

    print(f"待处理 {len(files)} 个文件，提取 {len(FEATURES)} 个信号日特征…")
    chunks: list[pd.DataFrame] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for g in ex.map(batch_features, tasks, chunksize=16):
            done += 1
            if g is not None and len(g):
                chunks.append(g)
            if done % 1000 == 0:
                print(f"  进度 {done}/{len(files)}")

    if not chunks:
        print("[提示] 无样本。")
        return 0

    data = pd.concat(chunks, ignore_index=True)
    data = data[data["days"] > 0].reset_index(drop=True)
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(csv_path, index=False, encoding="utf-8-sig")

    base_wr = float((data["ret"] > 0).mean())
    base_avg = float(data["ret"].mean())
    base_geo = float(np.expm1(np.log1p(data["ret"]).mean()))

    L: list[str] = []
    L.append("# 布林带双轨策略：买入信号日特征与后续胜率的关系")
    L.append("")
    L.append(f"- 样本：{len(data):,} 个开仓批次（{data['code'].nunique():,} 只股票），"
             f"{data['buy_date'].min()} ~ {data['buy_date'].max()}")
    L.append(f"- 基准（全样本批次口径）：胜率 {base_wr:.2%}，平均收益 {base_avg:+.2%}，"
             f"几何均值 {base_geo:+.2%}")
    L.append("- 特征全部取自买入信号日（t 日）及之前，不含未来数据；"
             "收益率 = 该批次 2 笔的均值")
    L.append(f"- 明细：`{csv_path}`")
    L.append("")
    L.append("## 一、特征预测力总览（按 |Spearman(盈利)| 排序）")
    L.append("")
    ranked = rank_features(data)
    L += describe(ranked, base_wr)
    L.append("")
    L.append("> Spearman(收益) 为特征值与批次收益率的秩相关，"
             "Spearman(盈利) 为特征值与「是否盈利」的秩相关；"
             "「最大提升」= 最佳五分位胜率 − 基准胜率。")
    L.append("")

    top = [r["key"] for r in ranked[:6]]
    L.append("## 二、Top 6 特征的五分位分组（批次口径）")
    L.append("")
    L += quintile_tables(data, top)
    L.append("## 三、朴素条件组合检验")
    L.append("")
    L += combo_table(data)
    L.append("")
    L.append("## 四、解读")
    L.append("")
    L.append("- 上表任一单条件都**不使用未来数据**，可在买入前（t 日收盘后）计算并用于仓位/过滤决策。")
    L.append("- 组合条件的提升幅度需要与「样本量损失」权衡：覆盖率过低的条件即使胜率很高，也不稳定。")
    L.append("- 建议只采用「单调性强（五分位胜率随分位单调变化）+ 相关系数绝对值大 + 覆盖率 ≥ 20%」的特征。")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(L)
    out_path.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\n已写入：{out_path}\n明细：{csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
