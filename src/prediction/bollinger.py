# -*- coding: utf-8 -*-
"""布林带交易：实盘信号扫描（创业板 + 沪深主板）与 boll_watch 卖出监控。

策略口径与 scripts/analyze_bollinger.py 回测完全一致：
    指标：MB = 收盘价 25 日 SMA；UPPER2/LOWER2 = MB ± 2×STD；UPPER3/LOWER3 = MB ± 3×STD
    买入（信号日 K）：前 10 个交易日内最低价曾跌破 LOWER3；
                      K 日最低价上穿 LOWER2（前日 ≤ LOWER2、当日 > LOWER2）；
                      K 日成交量 > M5；非 ST、滚动市盈率 > 0、上市 ≥ 60 个交易日；
                      板块属于沪深主板或创业板 → 次日开盘价买入 2 笔
    卖出提示（config/watch.json 的 boll_watch 内）：
                      K 日最高价上穿 UPPER2（卖 1 笔）/ 上穿 UPPER3（再卖 1 笔）

config/watch.json 结构（boll_watch 由人工维护，本模块只读不写）：
    {"watch": [...], "boll_watch": ["600158", "300123"]}

本模块只负责：扫描信号、读取 boll_watch、生成报告文本行；
报告文本由 scripts/boll_watch.py 追加到 pred-<date>/prediction.log（邮件正文即该文件）。
买入清单只出现在邮件里，不会回写 watch.json。
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SHARE = Path("/Users/jucat/data/ashare/share")
DEFAULT_WATCH = PROJECT_ROOT / "config" / "watch.json"
TEST_OUTPUT = PROJECT_ROOT / "test_output"

COL_DATE = "日期"
COL_CODE = "代码"
COL_NAME = "名称"
COL_ST = "是否ST"
COL_OPEN = "开盘价"
COL_HIGH = "最高价"
COL_LOW = "最低价"
COL_CLOSE = "收盘价"
COL_VOLUME = "成交量（股）"
COL_PE = "滚动市盈率"
COL_MV = "总市值（元）"

_RAW = [COL_DATE, COL_CODE, COL_NAME, COL_ST, COL_OPEN, COL_HIGH, COL_LOW,
        COL_CLOSE, COL_VOLUME, COL_PE, COL_MV]
_COLS = set(_RAW)

# 只交易这两个大板块
TARGET_BOARDS = ("沪深主板", "创业板")

REASON_U2 = "上穿2倍上轨"
REASON_U3 = "上穿3倍上轨"


def board_of(code: str) -> str:
    """大板块：沪深主板 / 创业板 / 科创板 / 北交所（与回测脚本一致）。"""
    if code.startswith(("688", "689")):
        return "科创板"
    if code.startswith(("300", "301", "302")):
        return "创业板"
    if code.startswith(("8", "4", "92")):
        return "北交所"
    return "沪深主板"


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


# ---------------------------------------------------------------- 单文件扫描
def scan_file(task: tuple):
    """扫描单个股票文件。

    返回 (最新交易日, payload)；payload 为 None 表示无买入/卖出信号。
    只使用最新一根 K 线（及之前）的数据，无未来函数。
    """
    (path_str, period, k, k2, vol_ma, warmup, window, watch_codes, as_of) = task
    path = Path(path_str)
    code = path.stem[:6]
    if not code.isdigit():
        return None
    try:
        df = pd.read_csv(path_str, encoding="utf-8-sig", dtype=str,
                         usecols=lambda c: c in _COLS)
    except Exception:  # noqa: BLE001
        return None
    if df is None or len(df) < period + 2:
        return None
    for col in _RAW:
        if col not in df.columns:
            df[col] = np.nan
    df = df.sort_values(COL_DATE, kind="mergesort")
    if as_of:
        df = df[df[COL_DATE].fillna("").astype(str) <= str(as_of)]
        if len(df) < period + 2:
            return None

    o = _num(df, COL_OPEN)
    h = _num(df, COL_HIGH)
    l = _num(df, COL_LOW)
    c = _num(df, COL_CLOSE)
    v = _num(df, COL_VOLUME)
    pe = _num(df, COL_PE)
    mv = _num(df, COL_MV)

    ok = (np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
          & (o > 0) & (h > 0) & (l > 0) & (c > 0) & (h >= l))
    if np.isfinite(v).any():
        ok &= np.isfinite(v) & (v > 0)
    if not ok.any():
        return None

    d = df.loc[ok].reset_index(drop=True)
    o, h, l, c = o[ok], h[ok], l[ok], c[ok]
    v, pe, mv = v[ok], pe[ok], mv[ok]
    n = c.size
    if n < period + 2:
        return None

    date_arr = d[COL_DATE].fillna("").astype(str).to_numpy()
    name_arr = d[COL_NAME].fillna("").astype(str).to_numpy()
    last_date = str(date_arr[-1])
    name = name_arr[-1].strip() or path.stem[7:]
    board = board_of(code)
    t = n - 1

    # 指标（滚动窗口，取最后一天）
    cs = pd.Series(c)
    roll = cs.rolling(period, min_periods=period)
    mb = roll.mean().to_numpy(dtype=float)
    sd = roll.std(ddof=0).to_numpy(dtype=float)
    lower2 = mb - k2 * sd
    lower3 = mb - k * sd
    upper2 = mb + k2 * sd
    upper3 = mb + k * sd
    vma = pd.Series(v).rolling(max(vol_ma, 1), min_periods=max(vol_ma, 1)).mean().to_numpy(dtype=float)

    if not (np.isfinite(lower2[t]) and np.isfinite(upper2[t]) and np.isfinite(upper3[t])):
        return (last_date, None)

    # 卖出提示（仅 boll_watch 内）
    sell: list[str] = []
    if code in watch_codes and t >= 1:
        if (np.isfinite(upper2[t]) and np.isfinite(upper2[t - 1])
                and h[t] > upper2[t] and h[t - 1] <= upper2[t - 1]):
            sell.append(REASON_U2)
        if (np.isfinite(upper3[t]) and np.isfinite(upper3[t - 1])
                and h[t] > upper3[t] and h[t - 1] <= upper3[t - 1]):
            sell.append(REASON_U3)

    # 买入信号
    buy = False
    if t >= max(warmup, 1) and board in TARGET_BOARDS:
        cross_up = bool(np.isfinite(lower2[t - 1])
                        and l[t] > lower2[t] and l[t - 1] <= lower2[t - 1])
        lo = max(0, t - window)
        seg_l = l[lo:t]
        seg_l3 = lower3[lo:t]
        broke = bool(np.any(np.isfinite(seg_l3) & (seg_l < seg_l3)))
        vol_ok = bool(np.isfinite(vma[t]) and vma[t] > 0 and v[t] > vma[t])
        pe_ok = bool(np.isfinite(pe[t]) and pe[t] > 0)
        st_arr = d[COL_ST].fillna("").astype(str).str.strip().str.upper().to_numpy()
        is_st = bool(st_arr[t] in ("是", "1", "TRUE", "Y", "YES", "ST")
                     or "ST" in name.upper())
        buy = bool(cross_up and broke and vol_ok and pe_ok and not is_st)

    if not buy and not sell:
        return (last_date, None)

    with np.errstate(divide="ignore", invalid="ignore"):
        vol_ratio = float(v[t] / vma[t]) if np.isfinite(vma[t]) and vma[t] > 0 else float("nan")
        dist_up2 = float((upper2[t] - c[t]) / c[t]) if c[t] > 0 else float("nan")
    payload = {
        "code": code,
        "name": name,
        "board": board,
        "date": last_date,
        "close": float(c[t]),
        "mv_yi": float(mv[t] / 1e8) if np.isfinite(mv[t]) else float("nan"),
        "vol_ratio": vol_ratio,
        "dist_up2": dist_up2,
        "upper2": float(upper2[t]),
        "upper3": float(upper3[t]),
        "buy": buy,
        "sell": sell,
    }
    return (last_date, payload)


# ---------------------------------------------------------------- 全市场扫描
def scan(share_dir: str | Path = DEFAULT_SHARE, watch_codes=(), period: int = 25,
         k: float = 3.0, k2: float = 2.0, vol_ma: int = 5, warmup: int = 60,
         window: int = 10, workers: int = 8, limit: int = 0,
         as_of: str = "") -> dict:
    """扫描全市场，返回 {trade_date, buys, sells, scanned}。

    buys  : 最新交易日触发买入信号的股票（沪深主板 + 创业板），按总市值降序
    sells : boll_watch 内最新交易日触发上穿 2 倍/3 倍上轨的股票
    只有最新日期等于全局最新交易日的记录才会被采纳（避免停牌股的旧数据）。
    """
    files = sorted(p for p in Path(share_dir).glob("*.csv"))
    if limit and limit > 0:
        files = files[:limit]
    if not files:
        return {"trade_date": "", "buys": [], "sells": [], "scanned": 0}

    watch_tuple = tuple(dict.fromkeys(str(c).strip() for c in watch_codes if str(c).strip()))
    tasks = [(str(p), period, k, k2, vol_ma, warmup, window, watch_tuple, as_of)
             for p in files]

    dates: Counter = Counter()
    payloads: list[dict] = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for item in ex.map(scan_file, tasks, chunksize=32):
            if not item:
                continue
            last_date, payload = item
            if last_date:
                dates[last_date] += 1
            if payload:
                payloads.append(payload)

    latest = dates.most_common(1)[0][0] if dates else ""
    rows = [r for r in payloads if r["date"] == latest]
    buys = [r for r in rows if r["buy"]]
    buys.sort(key=lambda r: (-(r["mv_yi"] if np.isfinite(r["mv_yi"]) else 0.0), r["code"]))
    sells = [r for r in rows if r["sell"]]
    sells.sort(key=lambda r: (r["code"], r["sell"]))
    return {"trade_date": latest, "buys": buys, "sells": sells,
            "scanned": len(files)}


# ---------------------------------------------------------------- 报告文本
def build_lines(result: dict, top_n: int = 10, period: int = 25, k: float = 3.0,
                k2: float = 2.0, take_profit: float = 0.10,
                stop_loss: float = 0.08) -> list[str]:
    """生成「布林带交易」报告文本行（纯文本，追加到 prediction.log）。"""
    buys = result.get("buys") or []
    sells = result.get("sells") or []
    trade_date = result.get("trade_date") or "-"

    lines: list[str] = [""]
    lines.append(f"布林带交易（{period}日，{k:g}倍/{k2:g}倍；"
                 f"止盈 {take_profit:.0%} / 止损 {stop_loss:.0%}）")
    lines.append(f"信号交易日: {trade_date}（次日开盘价买入 2 笔）")
    lines.append(f"买入信号: {len(buys)} 只（按总市值降序前 {top_n}）")

    if buys:
        header = (f"{'排名':<6}{'股票代码':<10}{'股票名称':<16}{'板块':<10}"
                  f"{'收盘价':<10}{'总市值(亿)':<14}{'量比M5':<10}{'距2倍上轨'}")
        lines.append(header)
        for i, r in enumerate(buys[:top_n], 1):
            mv = r.get("mv_yi")
            mv_txt = f"{mv:.1f}" if np.isfinite(mv) else "-"
            vr = r.get("vol_ratio")
            vr_txt = f"{vr:.2f}" if np.isfinite(vr) else "-"
            du = r.get("dist_up2")
            du_txt = f"{du * 100:.1f}%" if np.isfinite(du) else "-"
            lines.append(f"{i:<6}{r['code']:<10}{r['name']:<16}{r['board']:<10}"
                         f"{r['close']:<10.2f}{mv_txt:<14}{vr_txt:<10}{du_txt}")
    else:
        lines.append("（今日无符合条件的买入信号）")

    lines.append("")
    lines.append(f"boll_watch 卖出提示: {len(sells)} 只（名单由 config/watch.json "
                 f"手动维护；上穿 2 倍上轨卖 1 笔 / 上穿 3 倍上轨再卖 1 笔）")
    if sells:
        header2 = (f"{'股票代码':<10}{'股票名称':<16}{'收盘价':<10}"
                   f"{'触发信号':<16}{'2倍上轨':<10}{'3倍上轨'}")
        lines.append(header2)
        for r in sells:
            signal = "、".join(r["sell"])
            lines.append(f"{r['code']:<10}{r['name']:<16}{r['close']:<10.2f}"
                         f"{signal:<16}{r['upper2']:<10.2f}{r['upper3']:.2f}")
    else:
        lines.append("（boll_watch 内今日无上穿 2 倍/3 倍上轨信号）")
    return lines


# ---------------------------------------------------------------- watch.json
def load_watch_config(config_path: str | Path = DEFAULT_WATCH) -> dict:
    """读取 config/watch.json；文件不存在或损坏时返回空配置。"""
    path = Path(config_path)
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError) as exc:
        logging.warning("读取 %s 失败: %s", path, exc)
        return {}
    return cfg if isinstance(cfg, dict) else {}


def load_boll_watch(config_path: str | Path = DEFAULT_WATCH) -> list[str]:
    """读取 boll_watch 代码列表（去空白、去重、保序）。"""
    cfg = load_watch_config(config_path)
    raw = cfg.get("boll_watch")
    out: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            code = str(item).strip()
            if code and code not in out:
                out.append(code)
    return out


# ---------------------------------------------------------------- 报告落盘
def find_latest_pred_dir(test_output: str | Path = TEST_OUTPUT) -> Path | None:
    """返回 test_output 下最新的 pred-YYYYMMDD 目录。"""
    root = Path(test_output)
    if not root.is_dir():
        return None
    dirs = [p for p in root.glob("pred-*") if p.is_dir()]
    if not dirs:
        return None
    return sorted(dirs, key=lambda p: p.name)[-1]


def append_to_report(lines: list[str], pred_dir: str | Path | None = None,
                     report_name: str = "prediction.log") -> Path | None:
    """把报告行追加到 pred-<date>/prediction.log（邮件正文），返回写入路径。"""
    d = Path(pred_dir) if pred_dir else find_latest_pred_dir()
    if d is None or not d.is_dir():
        return None
    log_path = d / report_name
    text = "\n".join(lines)
    if log_path.exists():
        old = log_path.read_text(encoding="utf-8")
        if not old.endswith("\n"):
            old += "\n"
        log_path.write_text(old + text + "\n", encoding="utf-8")
    else:
        log_path.write_text(text.lstrip("\n") + "\n", encoding="utf-8")
    return log_path
