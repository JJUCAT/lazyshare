# -*- coding: utf-8 -*-
"""布林带双轨（25 日，3 倍 / 2 倍）突破策略回测与胜率统计。

指标（均基于收盘价 SMA 与标准差，ddof=0）：
  MB     = 收盘价 25 日 SMA
  UPPER3 = MB + 3 × STD，LOWER3 = MB - 3 × STD   （外轨）
  UPPER2 = MB + 2 × STD，LOWER2 = MB - 2 × STD   （内轨）

买入（形态成立后次日开盘买入 2 笔，即 2 个单位半仓）：
  1) 出现「跌破 3 倍下轨」：K 日最低价 < LOWER3
  2) 其后 10 个交易日内出现「上穿 2 倍下轨」：最低价由 ≤ LOWER2 转为 > LOWER2
  3) 形态成立日的次日开盘价买入 2 笔

卖出（次日开盘价卖出，每次 1 笔）：
  1) 上穿 2 倍上轨：最高价由 ≤ UPPER2 转为 > UPPER2 → 卖 1 笔
  2) 上穿 3 倍上轨：最高价由 ≤ UPPER3 转为 > UPPER3 → 卖 1 笔
  同一日同时上穿 2 倍与 3 倍上轨（如跳空高开）则一次卖出 2 笔（清仓）。
  止盈（默认 +10%，--take-profit 0.10）：盘中最高价触及 买入价×1.10 → 卖出 1 笔，
     每个仓位仅触发一次，剩余笔继续持有
  止损（默认 -8%，--stop-loss 0.08）：盘中最低价跌破 买入价×0.92 → 清仓（卖出全部剩余笔），
     优先于止盈判定；跳空时以开盘价成交
  超时平仓默认关闭（--max-hold N 开启，可用于扫描不同期限）
  持仓期间不重复开仓；数据末尾未清仓部分按最后收盘价平仓。

样本过滤（默认开启）：
  - 剔除上市不足 60 个交易日的次新股（--warmup 60）
  - 剔除 ST / *ST 股票（信号日或买入执行日处于 ST 状态则不开仓）
  - 剔除亏损股（信号日或买入执行日「滚动市盈率」≤ 0 或缺失则不开仓）
  - 剔除成交量为 0 的停牌行与价格缺失行
  - 可选买点放量：K 日成交量 > M5（--vol-ma 5，设 0 关闭）

胜率口径：
  - 按笔：单笔（1 个单位）含费用收益率 > 0 的比例
  - 按批次：每次开仓的 2 笔平均收益率 > 0 的比例

用法：
    python3 scripts/analyze_bollinger.py
    python3 scripts/analyze_bollinger.py --max-hold 20 30 40 60  # 超时平仓扫描
    python3 scripts/analyze_bollinger.py --vol-ma 0            # 关闭买点放量过滤
    python3 scripts/analyze_bollinger.py --no-exclude-st --no-exclude-loss --warmup 0
    python3 scripts/analyze_bollinger.py --k 3 --k2 2 --buy-units 2 --reentry-window 10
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
OUT_DIR = PROJECT_ROOT / "test_output"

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

RAW_COLS = [COL_DATE, COL_CODE, COL_NAME, COL_ST, COL_OPEN, COL_HIGH,
            COL_LOW, COL_CLOSE, COL_VOLUME, COL_PE]
_COLSET = set(RAW_COLS)
_FILE_RE = re.compile(r"^\d{6}[-_]")

REASON_U2 = "上穿2倍上轨"
REASON_U3 = "上穿3倍上轨"
REASON_TP = "止盈"
REASON_SL = "止损"
REASON_TIMEOUT = "超时平仓"
REASON_EOD = "期末平仓"

# 收益分布分档
RET_BINS = [
    ("≤ -10%", -np.inf, -0.10),
    ("-10% ~ -8%", -0.10, -0.08),
    ("-8% ~ -5%", -0.08, -0.05),
    ("-5% ~ 0%", -0.05, 0.0),
    ("0% ~ 5%", 0.0, 0.05),
    ("5% ~ 10%", 0.05, 0.10),
    ("10% ~ 20%", 0.10, 0.20),
    ("> 20%", 0.20, np.inf),
]

# 买点放量倍数分档（K 日成交量 / 均量线）
VOL_BINS = [(1.0, 1.2), (1.2, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, np.inf)]


# ---------------------------------------------------------------- 基础工具
BOARD_ORDER = ["沪深主板", "科创板", "创业板", "北交所"]
SEGMENT_ORDER = ["沪市主板", "深市主板", "创业板", "科创板", "北交所"]
EXCHANGE_ORDER = ["上交所", "深交所", "北交所"]


def segment_of(code: str) -> str:
    """细分板块：沪市主板 / 深市主板 / 创业板 / 科创板 / 北交所。"""
    if code.startswith(("688", "689")):
        return "科创板"
    if code.startswith(("300", "301", "302")):
        return "创业板"
    if code.startswith(("8", "4", "92")):
        return "北交所"
    if code.startswith("6"):
        return "沪市主板"
    return "深市主板"


def exchange_of(code: str) -> str:
    """按交易所归类：上交所 / 深交所 / 北交所。"""
    seg = segment_of(code)
    if seg == "北交所":
        return "北交所"
    if seg in ("沪市主板", "科创板"):
        return "上交所"
    return "深交所"


def board_of(code: str) -> str:
    """大板块：沪深主板 / 科创板 / 创业板 / 北交所。"""
    seg = segment_of(code)
    return "沪深主板" if seg in ("沪市主板", "深市主板") else seg


def _pct(v, nd: int = 2) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(v):
        return "∞" if v == np.inf else "-"
    return f"{v * 100:.{nd}f}%"


def _f(v, nd: int = 2) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(v):
        return "∞" if v == np.inf else "-"
    return f"{v:.{nd}f}"


# ---------------------------------------------------------------- 信号
def _cross_up(price: np.ndarray, band: np.ndarray) -> np.ndarray:
    """价格上穿 band：前一日 price <= band，当日 price > band。"""
    prev_price = np.roll(price, 1)
    prev_band = np.roll(band, 1)
    ok = (np.isfinite(price) & np.isfinite(band)
          & np.isfinite(prev_price) & np.isfinite(prev_band))
    cross = ok & (price > band) & (prev_price <= prev_band)
    cross[0] = False
    return cross


def compute_signals(close: np.ndarray, high: np.ndarray, low: np.ndarray,
                    volume: np.ndarray, period: int, k: float, k2: float,
                    ddof: int, vol_ma: int, warmup: int,
                    reentry_window: int, block_mask: np.ndarray | None
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (买入触发, 上穿2倍上轨, 上穿3倍上轨, 成交量/均量比)。

    买入触发 = 前 reentry_window 日内曾跌破 3 倍下轨 且 当日上穿 2 倍下轨。
    """
    n = close.size
    roll = pd.Series(close).rolling(period, min_periods=period)
    mid = roll.mean().to_numpy(dtype=float)
    sd = roll.std(ddof=ddof).to_numpy(dtype=float)

    lower3 = mid - k * sd
    upper3 = mid + k * sd
    lower2 = mid - k2 * sd
    upper2 = mid + k2 * sd

    # 跌破 3 倍下轨（当日最低价）
    broke3 = np.isfinite(lower3) & (low < lower3)
    # 前 reentry_window 个交易日内是否发生过跌破（不含当日）
    recent_break = (pd.Series(broke3.astype(np.int8))
                    .rolling(reentry_window, min_periods=1).max()
                    .shift(1).fillna(0).to_numpy() > 0)

    cross_l2 = _cross_up(low, lower2)
    sell2 = _cross_up(high, upper2)
    sell3 = _cross_up(high, upper3)

    buy_trigger = cross_l2 & recent_break

    vol_ratio = np.full(n, np.nan, dtype=float)
    if vol_ma and vol_ma > 0:
        vma = pd.Series(volume).rolling(vol_ma, min_periods=vol_ma).mean().to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            vol_ratio = np.where(np.isfinite(vma) & (vma > 0), volume / vma, np.nan)
        buy_trigger &= np.isfinite(vma) & (volume > vma)

    if warmup > 0:
        buy_trigger[: min(warmup, n)] = False
    if block_mask is not None:
        buy_trigger &= ~block_mask
    return buy_trigger, sell2, sell3, vol_ratio


# ---------------------------------------------------------------- 交易模拟
def simulate(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
             date: np.ndarray, buy_trigger: np.ndarray, sell2: np.ndarray,
             sell3: np.ndarray, buy_units: int, stop_loss: float | None,
             take_profit: float | None, fee: float,
             vol_ratio: np.ndarray | None = None,
             block_buy: np.ndarray | None = None,
             max_hold: int | None = None) -> list[dict]:
    """逐日模拟分笔仓位，返回每个单位的交易记录。

    买入触发日 j → j+1 日开盘买入 buy_units 个单位；
    上穿 2 倍上轨 → 次日开盘卖 1 个单位；上穿 3 倍上轨 → 次日开盘再卖 1 个单位；
    同日两者都成立则次日开盘卖 2 个单位（清仓）。
    止盈：盘中最高价触及 买入价×(1+take_profit) → 卖出 1 笔（每个仓位仅触发一次）。
    止损：盘中最低价跌破 买入价×(1-stop_loss) → 清仓（卖出全部剩余笔），优先于止盈。
    两者均遵循 T+1，从买入次日起检查；跳空时以开盘价成交。
    max_hold 为超时平仓的最大持有交易日数（None/0 表示不启用），
    达到上限后的次日开盘价清仓，reason = 超时平仓。
    """
    n = c.size
    rows: list[dict] = []
    if n < 4:
        return rows

    units: list[tuple[int, float, int]] = []  # (买入索引, 买入价, 批次号)
    pending_buy = False
    pending_sell = 0
    batch_seq = 0
    tp_done = False  # 当前批次是否已触发过止盈

    def add_trade(buy_idx: int, buy_price: float, batch: int, sell_idx: int,
                  sell_price: float, reason: str) -> None:
        cost = buy_price * (1.0 + fee)
        proceeds = sell_price * (1.0 - fee)
        rec = {
            "buy_date": str(date[buy_idx]),
            "buy_price": buy_price,
            "sell_date": str(date[sell_idx]),
            "sell_price": sell_price,
            "ret": proceeds / cost - 1.0,
            "days": int(sell_idx - buy_idx),
            "reason": reason,
            "batch": batch,
            "signal_idx": int(buy_idx - 1),
        }
        if vol_ratio is not None:
            vr = float(vol_ratio[buy_idx - 1])
            rec["vol_ratio"] = vr if np.isfinite(vr) else np.nan
        rows.append(rec)

    for i in range(n):
        # 1) 开盘：执行前一日的卖出信号
        if pending_sell and units:
            px = float(o[i])
            if np.isfinite(px) and px > 0:
                take = min(pending_sell, len(units))
                for _ in range(take):
                    bidx, bpx, batch = units.pop(0)
                    reason = REASON_U3 if sell3[i - 1] else REASON_U2
                    add_trade(bidx, bpx, batch, i, px, reason)
        pending_sell = 0

        # 2) 开盘：超时平仓（持有满 max_hold 个交易日）
        if max_hold and units and (i - units[0][0]) >= max_hold:
            px = float(o[i])
            if np.isfinite(px) and px > 0:
                for bidx, bpx, batch in units:
                    add_trade(bidx, bpx, batch, i, px, REASON_TIMEOUT)
                units.clear()
                tp_done = False

        # 3) 开盘：执行前一日的买入信号
        if pending_buy:
            pending_buy = False
            px = float(o[i])
            blocked = block_buy is not None and bool(block_buy[i])
            if not units and np.isfinite(px) and px > 0 and not blocked:
                batch_seq += 1
                tp_done = False
                for _ in range(buy_units):
                    units.append((i, px, batch_seq))

        # 4) 盘中：止损优先（清仓），其次止盈（卖 1 笔）；T+1 从买入次日起
        if units and units[0][0] < i:
            base = units[0][1]
            o_i = float(o[i])
            if stop_loss:
                sl_price = base * (1.0 - stop_loss)
                if l[i] <= sl_price:
                    px = min(sl_price, o_i) if (np.isfinite(o_i) and o_i > 0) else sl_price
                    for bidx, bpx, batch in units:
                        add_trade(bidx, bpx, batch, i, px, REASON_SL)
                    units.clear()
                    tp_done = False
            if units and take_profit and not tp_done:
                tp_price = base * (1.0 + take_profit)
                if h[i] >= tp_price:
                    px = max(tp_price, o_i) if (np.isfinite(o_i) and o_i > 0) else tp_price
                    bidx, bpx, batch = units.pop(0)
                    add_trade(bidx, bpx, batch, i, px, REASON_TP)
                    tp_done = True

        # 5) 收盘后：生成次日执行意图
        if not units and bool(buy_trigger[i]):
            pending_buy = True
        if units:
            cnt = (1 if bool(sell2[i]) else 0) + (1 if bool(sell3[i]) else 0)
            if cnt:
                pending_sell = cnt

    # 期末平仓
    if units:
        px = float(c[n - 1])
        for bidx, bpx, batch in units:
            if np.isfinite(px) and px > 0:
                add_trade(bidx, bpx, batch, n - 1, px, REASON_EOD)
    return rows


# ---------------------------------------------------------------- 单文件任务
def trades_for_file(task: tuple) -> pd.DataFrame | None:
    (path_str, period, k, k2, ddof, vol_ma, buy_units, reentry_window,
     stop_loss, take_profit, fee, warmup, exclude_st, exclude_loss, holds) = task
    path = Path(path_str)
    if not _FILE_RE.match(path.name):
        return None
    try:
        df = pd.read_csv(path_str, encoding="utf-8-sig", dtype=str,
                         usecols=lambda x: x in _COLSET)
    except Exception:
        return None
    if df is None or len(df) < period + 3:
        return None
    for col in RAW_COLS:
        if col not in df.columns:
            df[col] = np.nan
    df = df.sort_values(COL_DATE, kind="mergesort")

    o = pd.to_numeric(df[COL_OPEN], errors="coerce").to_numpy(dtype=float)
    h = pd.to_numeric(df[COL_HIGH], errors="coerce").to_numpy(dtype=float)
    l = pd.to_numeric(df[COL_LOW], errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(df[COL_CLOSE], errors="coerce").to_numpy(dtype=float)
    v = pd.to_numeric(df[COL_VOLUME], errors="coerce").to_numpy(dtype=float)
    pe = pd.to_numeric(df[COL_PE], errors="coerce").to_numpy(dtype=float)

    ok = (np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
          & (o > 0) & (h > 0) & (l > 0) & (c > 0) & (h >= l))
    if np.isfinite(v).any():
        ok &= np.isfinite(v) & (v > 0)
    if int(ok.sum()) < period + 3:
        return None

    df = df.loc[ok]
    date = df[COL_DATE].fillna("").astype(str).to_numpy()
    o, h, l, c, v, pe = o[ok], h[ok], l[ok], c[ok], v[ok], pe[ok]

    code = path.stem[:6]
    nm_arr = df[COL_NAME].fillna("").astype(str).to_numpy()
    fallback_name = nm_arr[-1].strip() if nm_arr.size and nm_arr[-1].strip() else path.stem[7:]
    board = board_of(code)

    # 不可开仓日：ST 日 / 亏损股（滚动市盈率 ≤ 0 或缺失）
    parts: list[np.ndarray] = []
    if exclude_st:
        st_arr = df[COL_ST].fillna("").astype(str).str.strip().str.upper().to_numpy()
        st_flag = np.array([s in ("是", "1", "TRUE", "Y", "YES", "ST") for s in st_arr],
                           dtype=bool)
        name_flag = np.array(["ST" in str(nm).upper() for nm in nm_arr], dtype=bool)
        parts.append(st_flag | name_flag)
    if exclude_loss:
        parts.append(~(np.isfinite(pe) & (pe > 0)))
    block_mask = np.logical_or.reduce(parts) if len(parts) > 1 else (parts[0] if parts else None)

    buy_trigger, sell2, sell3, vol_ratio = compute_signals(
        c, h, l, v, period, k, k2, ddof, vol_ma, warmup, reentry_window, block_mask)

    recs: list[dict] = []
    for hold in holds:
        part = simulate(o, h, l, c, date, buy_trigger, sell2, sell3, buy_units,
                        stop_loss, take_profit, fee, vol_ratio, block_mask,
                        max_hold=hold if hold > 0 else None)
        for rec in part:
            rec["max_hold"] = int(hold)
        recs.extend(part)
    if not recs:
        return None

    for rec in recs:
        si = int(rec.pop("signal_idx", -1))
        nm = nm_arr[si] if 0 <= si < nm_arr.size else ""
        rec.update(code=code, name=nm.strip() or fallback_name, board=board)
    return pd.DataFrame(recs)


# ---------------------------------------------------------------- 统计
def metrics(df: pd.DataFrame) -> dict:
    if df is None or len(df) == 0:
        return {"n": 0}
    ret = df["ret"].to_numpy(dtype=float)
    days = df["days"].to_numpy(dtype=float)
    n = int(ret.size)
    win = ret > 0
    nw = int(win.sum())
    nl = n - nw
    aw = float(ret[win].mean()) if nw else 0.0
    al = float(ret[~win].mean()) if nl else 0.0
    payoff = (aw / abs(al)) if (nl and al < 0) else float("inf")
    return {
        "n": n,
        "nw": nw,
        "nl": nl,
        "win_rate": nw / n,
        "avg": float(ret.mean()),
        "median": float(np.median(ret)),
        "aw": aw,
        "al": al,
        "payoff": payoff,
        "max_win": float(ret.max()),
        "max_loss": float(ret.min()),
        "days": float(days.mean()),
        "days_win": float(days[win].mean()) if nw else 0.0,
        "days_loss": float(days[~win].mean()) if nl else 0.0,
        "sum_ret": float(ret.sum()),
        "geo": float(np.expm1(np.log1p(ret).mean())),
    }


def overall_table(m: dict) -> list[str]:
    if not m.get("n"):
        return ["（无交易样本）"]
    rows = [
        ("交易笔数", str(m["n"])),
        ("盈利笔数", str(m["nw"])),
        ("亏损笔数", str(m["nl"])),
        ("**胜率（按笔）**", f"**{_pct(m['win_rate'])}**"),
        ("平均收益/笔", _pct(m["avg"])),
        ("收益中位数", _pct(m["median"])),
        ("平均盈利 / 平均亏损", f"{_pct(m['aw'])} / {_pct(m['al'])}"),
        ("盈亏比（均盈利/均亏损）", _f(m["payoff"], 2)),
        ("单笔最大盈利", _pct(m["max_win"])),
        ("单笔最大亏损", _pct(m["max_loss"])),
        ("平均持有(交易日)", _f(m["days"], 1)),
        ("盈利笔平均持有", _f(m["days_win"], 1)),
        ("亏损笔平均持有", _f(m["days_loss"], 1)),
        ("单利总收益(笔均之和)", _pct(m["sum_ret"])),
        ("单笔几何平均收益", _pct(m["geo"])),
    ]
    lines = ["| 指标 | 数值 |", "|---|---|"]
    lines += [f"| {a} | {b} |" for a, b in rows]
    return lines


def batch_table(df: pd.DataFrame, buy_units: int) -> list[str]:
    if df is None or len(df) == 0:
        return ["（无交易样本）"]
    g = df.groupby("batch")["ret"].mean()
    if g.empty:
        return ["（无交易样本）"]
    n = int(g.size)
    win = int((g > 0).sum())
    lines = [
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 开仓批次（每次 {buy_units} 笔） | {n} |",
        f"| 批次盈利 / 亏损 | {win} / {n - win} |",
        f"| **胜率（按批次）** | **{_pct(win / n)}** |",
        f"| 批次平均收益 | {_pct(float(g.mean()))} |",
        f"| 批次收益中位数 | {_pct(float(g.median()))} |",
        f"| 单批最大盈利 / 亏损 | {_pct(float(g.max()))} / {_pct(float(g.min()))} |",
    ]
    return lines


def reason_table(df: pd.DataFrame) -> list[str]:
    if df is None or len(df) == 0:
        return ["（无交易样本）"]
    lines = ["| 出场原因 | 笔数 | 占比 | 胜率 | 平均收益 | 平均持有 |",
             "|---|---|---|---|---|---|"]
    n = len(df)
    for reason in (REASON_U2, REASON_U3, REASON_TP, REASON_SL,
                   REASON_TIMEOUT, REASON_EOD):
        sub = df[df["reason"] == reason]
        if len(sub) == 0:
            continue
        lines.append(f"| {reason} | {len(sub)} | {_pct(len(sub) / n)} | "
                     f"{_pct((sub['ret'] > 0).mean())} | {_pct(sub['ret'].mean())} | "
                     f"{_f(sub['days'].mean(), 1)} |")
    return lines


def dist_table(df: pd.DataFrame) -> list[str]:
    if df is None or len(df) == 0:
        return ["（无交易样本）"]
    ret = df["ret"].to_numpy(dtype=float)
    n = ret.size
    lines = ["| 收益区间 | 笔数 | 占比 |", "|---|---|---|"]
    for label, lo, hi in RET_BINS:
        cnt = int(((ret > lo) & (ret <= hi)).sum())
        lines.append(f"| {label} | {cnt} | {_pct(cnt / n)} |")
    return lines


def vol_table(df: pd.DataFrame) -> list[str]:
    if df is None or len(df) == 0 or "vol_ratio" not in df.columns:
        return ["（未启用放量过滤或无样本）"]
    lines = ["| 信号日放量倍数（量/M5） | 笔数 | 胜率 | 平均收益 | 收益中位数 |",
             "|---|---|---|---|---|"]
    for lo, hi in VOL_BINS:
        sub = df[(df["vol_ratio"] >= lo) & (df["vol_ratio"] < hi)]
        if len(sub) == 0:
            continue
        hi_txt = "∞" if not np.isfinite(hi) else f"{hi:g}"
        lines.append(f"| [{lo:g}, {hi_txt}) | {len(sub)} | {_pct((sub['ret'] > 0).mean())} | "
                     f"{_pct(sub['ret'].mean())} | {_pct(sub['ret'].median())} |")
    return lines


def _payoff(g: pd.DataFrame) -> float:
    win = g.loc[g["ret"] > 0, "ret"]
    loss = g.loc[g["ret"] <= 0, "ret"]
    if len(win) == 0 or len(loss) == 0:
        return float("inf")
    al = float(loss.mean())
    return float(win.mean()) / abs(al) if al < 0 else float("inf")


def board_table(df: pd.DataFrame, key: str, order: list[str]) -> list[str]:
    """按板块 / 交易所 / 细分板块统计胜率（含按批次口径）。"""
    if df is None or len(df) == 0:
        return ["（无交易样本）"]
    total = len(df)
    batch_win = (df.groupby([key, "batch"])["ret"].mean()
                 .groupby(level=0).apply(lambda s: float((s > 0).mean())))
    lines = ["| 板块 | 笔数 | 占比 | 胜率(按笔) | 胜率(按批次) | 平均收益 | 收益中位数 | 盈亏比 | 平均持有 |",
             "|---|---|---|---|---|---|---|---|---|"]
    names = [n for n in order if n in set(df[key].unique())]
    names += [n for n in sorted(df[key].unique()) if n not in names]
    for name in names:
        g = df[df[key] == name]
        if len(g) == 0:
            continue
        bw = float(batch_win.get(name, float("nan")))
        lines.append(f"| {name} | {len(g)} | {_pct(len(g) / total)} | "
                     f"{_pct((g['ret'] > 0).mean())} | {_pct(bw)} | "
                     f"{_pct(g['ret'].mean())} | {_pct(g['ret'].median())} | "
                     f"{_f(_payoff(g), 2)} | {_f(g['days'].mean(), 1)} |")
    return lines


def cross_table(df: pd.DataFrame, key: str, order: list[str]) -> list[str]:
    """板块 × 出场原因交叉表（笔数 / 胜率）。"""
    if df is None or len(df) == 0:
        return ["（无交易样本）"]
    reasons = [REASON_U2, REASON_U3, REASON_EOD]
    head = "| 板块 | " + " | ".join(f"{r}(笔数/胜率)" for r in reasons) + " |"
    lines = [head, "|---" * (len(reasons) + 1) + "|"]
    names = [n for n in order if n in set(df[key].unique())]
    names += [n for n in sorted(df[key].unique()) if n not in names]
    for name in names:
        g = df[df[key] == name]
        if len(g) == 0:
            continue
        cells = []
        for reason in reasons:
            sub = g[g["reason"] == reason]
            cells.append(f"{len(sub)} / {_pct((sub['ret'] > 0).mean()) if len(sub) else '-'}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def grouped_table(df: pd.DataFrame, key: str) -> list[str]:
    if df is None or len(df) == 0:
        return ["（无交易样本）"]
    sub = df.copy()
    if key == "year":
        sub["year"] = sub["buy_date"].str.slice(0, 4)
    lines = ["| 分组 | 笔数 | 胜率 | 平均收益 | 收益中位数 | 平均持有 |",
             "|---|---|---|---|---|---|"]
    for name, g in sub.groupby(key, sort=True):
        lines.append(f"| {name} | {len(g)} | {_pct((g['ret'] > 0).mean())} | "
                     f"{_pct(g['ret'].mean())} | {_pct(g['ret'].median())} | "
                     f"{_f(g['days'].mean(), 1)} |")
    return lines


def hold_sweep_text(ev_all: pd.DataFrame, holds: list[int],
                    args: argparse.Namespace) -> str:
    """生成超时平仓扫描对比报告。"""
    L: list[str] = []
    L.append(f"# 超时平仓扫描（BOLL {args.period}日 {args.k:g}倍/{args.k2:g}倍）")
    L.append("")
    L.append("- 规则：买入后持有满 N 个交易日，次日开盘价强制平仓（reason = 超时平仓）")
    L.append(f"- 其余条件与主策略一致：买入 {args.buy_units} 笔、跌穿-上穿窗口 "
             f"{args.reentry_window} 日、买点放量 "
             f"{'M' + str(args.vol_ma) if args.vol_ma > 0 else '关闭'}、"
             f"过滤 次新{args.warmup}日/ST/PE≤0")
    L.append("")
    L.append("## 一、胜率与收益对比")
    L.append("")
    L.append("| 超时限制 | 笔数 | 胜率(按笔) | 胜率(按批次) | 平均收益 | 收益中位数 | 几何/批 | 平均持有 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for hh in holds:
        sub = ev_all[ev_all["max_hold"] == hh]
        if sub.empty:
            continue
        mm = metrics(sub)
        bw = float((sub.groupby("batch")["ret"].mean() > 0).mean())
        label = "不限制" if hh == 0 else f"{hh} 日"
        L.append(f"| {label} | {mm['n']} | {_pct(mm['win_rate'])} | {_pct(bw)} | "
                 f"{_pct(mm['avg'])} | {_pct(mm['median'])} | {_pct(mm['geo'])} | "
                 f"{_f(mm['days'], 1)} |")
    L.append("")
    L.append("## 二、出场原因构成")
    L.append("")
    L.append("| 超时限制 | 上穿2倍上轨 | 上穿3倍上轨 | 止盈 | 止损 | 超时平仓 | 期末平仓 |")
    L.append("|---|---|---|---|---|---|---|")
    for hh in holds:
        sub = ev_all[ev_all["max_hold"] == hh]
        if sub.empty:
            continue
        n = len(sub)
        label = "不限制" if hh == 0 else f"{hh} 日"
        cells = [_pct(float((sub["reason"] == r).sum()) / n, 1)
                 for r in (REASON_U2, REASON_U3, REASON_TP, REASON_SL,
                           REASON_TIMEOUT, REASON_EOD)]
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("## 三、逐年胜率对比（按笔）")
    L.append("")
    years = sorted(ev_all["buy_date"].str.slice(0, 4).unique())
    L.append("| 年份 | " + " | ".join("不限制" if h == 0 else f"{h}日" for h in holds) + " |")
    L.append("|---" * (len(holds) + 1) + "|")
    for year in years:
        cells = []
        for hh in holds:
            sub = ev_all[(ev_all["max_hold"] == hh)
                         & ev_all["buy_date"].str.startswith(year)]
            cells.append(f"{float((sub['ret'] > 0).mean()):.1%}" if len(sub) >= 50 else "-")
        L.append(f"| {year} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("## 四、口径说明")
    L.append("")
    L.append("- 超时平仓在**持有满 N 个交易日后的次日开盘**执行，与上穿上轨卖出的执行时点一致；"
             "若同一天既有上穿卖出信号又有超时，先按上穿卖出处理，剩余单位才因超时清仓。")
    L.append("- 「胜率(按批次)」= 该次开仓 2 笔的平均收益 > 0 的比例。")
    return "\n".join(L)


# ---------------------------------------------------------------- 主流程
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="布林带双轨（3 倍/2 倍）跌破-上穿策略回测与胜率统计")
    p.add_argument("--share", default=str(DEFAULT_SHARE))
    p.add_argument("--period", type=int, default=25, help="布林带周期（默认 25）")
    p.add_argument("--k", type=float, default=3.0, help="外轨标准差倍数（默认 3）")
    p.add_argument("--k2", type=float, default=2.0, help="内轨标准差倍数（默认 2）")
    p.add_argument("--ddof", type=int, default=0,
                   help="标准差自由度：0=总体标准差(默认)，1=样本标准差")
    p.add_argument("--vol-ma", type=int, default=5,
                   help="买点放量条件：K 日成交量需大于 N 日均量线（默认 5，0=不要求）")
    p.add_argument("--buy-units", type=int, default=2,
                   help="每次买入笔数/单位数（默认 2）")
    p.add_argument("--reentry-window", type=int, default=10,
                   help="跌破 3 倍下轨后允许上穿 2 倍下轨的交易日窗口（默认 10）")
    p.add_argument("--take-profit", type=float, default=0.10,
                   help="止盈比例：盘中最高价触及 买入价×(1+止盈) 时卖出 1 笔"
                        "（每个仓位仅触发一次；0 表示不止盈，默认 0.10）")
    p.add_argument("--stop-loss", type=float, default=0.08,
                   help="止损比例：盘中最低价跌破 买入价×(1-止损) 时清仓（卖出全部剩余笔；"
                        "0 表示不止损，默认 0.08）")
    p.add_argument("--fee", type=float, default=0.0,
                   help="单边费率（佣金+滑点，默认 0；如 0.001 表示买卖各收 0.1%%）")
    p.add_argument("--warmup", type=int, default=60,
                   help="排除次新股：信号日距该股首条数据至少 N 个交易日（默认 60，0=不排除）")
    p.add_argument("--exclude-st", action=argparse.BooleanOptionalAction, default=True,
                   help="剔除 ST/*ST（默认开启；--no-exclude-st 可保留）")
    p.add_argument("--exclude-loss", action=argparse.BooleanOptionalAction, default=True,
                   help="剔除亏损股：滚动市盈率 ≤ 0 或缺失则不开仓"
                        "（默认开启；--no-exclude-loss 可保留）")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="仅处理前 N 个文件（调试用）")
    p.add_argument("--max-hold", type=int, nargs="*", default=[],
                   help="超时平仓：持有满 N 个交易日后强制平仓；可传多个值做扫描"
                        "（如 --max-hold 20 30 40 60），0 或不传表示不限制")
    p.add_argument("--out", default=str(OUT_DIR / "bollinger_trade_stats.md"))
    p.add_argument("--sweep-out", default=str(OUT_DIR / "bollinger_hold_sweep.md"),
                   help="超时平仓扫描报告输出路径")
    p.add_argument("--trades-csv", default=str(OUT_DIR / "bollinger_trades.csv"))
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

    sl_val = args.stop_loss if args.stop_loss and args.stop_loss > 0 else None
    tp_val = args.take_profit if args.take_profit and args.take_profit > 0 else None
    vol_txt = f"M{args.vol_ma}" if args.vol_ma > 0 else "关闭"
    holds = [0] + sorted({int(h) for h in args.max_hold if int(h) > 0})
    hold_txt = "不限制" if len(holds) == 1 else "、".join(
        "不限制" if h == 0 else f"{h}日" for h in holds)

    print(f"待处理 {len(files)} 个文件；BOLL({args.period}) 外轨 {args.k:g}× / 内轨 "
          f"{args.k2:g}×，ddof={args.ddof}；买点放量 {vol_txt}；"
          f"每次买 {args.buy_units} 笔；跌穿-上穿窗口 {args.reentry_window} 日；"
          f"止盈 {_pct(tp_val) if tp_val else '无'}（卖1笔）/ "
          f"止损 {_pct(sl_val) if sl_val else '无'}（清仓）；"
          f"超时平仓 {hold_txt}；单边费率 {args.fee:.4%}")
    print(f"过滤：新股观察期 {args.warmup} 交易日；"
          f"{'剔除 ST/*ST' if args.exclude_st else '保留 ST'}；"
          f"{'剔除市盈率≤0/缺失' if args.exclude_loss else '不筛市盈率'}")

    tasks = [(str(p), args.period, args.k, args.k2, args.ddof, args.vol_ma,
              args.buy_units, args.reentry_window, sl_val, tp_val, args.fee,
              args.warmup, args.exclude_st, args.exclude_loss, holds)
             for p in files]

    chunks: list[pd.DataFrame] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for df in ex.map(trades_for_file, tasks, chunksize=16):
            done += 1
            if df is not None and len(df):
                chunks.append(df)
            if done % 1000 == 0:
                print(f"  进度 {done}/{len(files)}")

    if not chunks:
        print("[提示] 未产生任何交易样本。")
        return 0

    ev_all = pd.concat(chunks, ignore_index=True)
    ev_all = ev_all.sort_values(["buy_date", "code", "max_hold", "batch"]).reset_index(drop=True)
    ev_all["batch_uid"] = (ev_all["code"].astype(str) + "#" + ev_all["max_hold"].astype(str)
                           + "#" + ev_all["batch"].astype(str) + "#" + ev_all["buy_date"].astype(str))
    ev_all = ev_all.drop(columns=["batch"]).rename(columns={"batch_uid": "batch"})
    code_str = ev_all["code"].astype(str).str.zfill(6)
    ev_all["segment"] = code_str.map(segment_of)
    ev_all["exchange"] = code_str.map(exchange_of)

    # 主报告固定采用「不限制超时平仓」口径，扫描结果单独成报告
    ev = ev_all[ev_all["max_hold"] == 0].reset_index(drop=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.trades_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ev_all.to_csv(csv_path, index=False, encoding="utf-8-sig")

    m = metrics(ev)
    span = f"{ev['buy_date'].min()} ~ {ev['buy_date'].max()}"
    L: list[str] = []
    L.append(f"# 布林带双轨（{args.period}日，{args.k:g}倍/{args.k2:g}倍）"
             "跌破-上穿策略胜率")
    L.append("")
    L.append(f"- 数据源：`{share}`（{len(files)} 只股票）")
    L.append(f"- 交易区间（按买入日）：{span}")
    L.append(f"- 布林带：MB = 收盘价 {args.period} 日 SMA；"
             f"UPPER{args.k:g}/LOWER{args.k:g} = MB ± {args.k:g}×STD；"
             f"UPPER{args.k2:g}/LOWER{args.k2:g} = MB ± {args.k2:g}×STD（ddof={args.ddof}）")
    L.append(f"- 买入形态：K 日最低价跌破 LOWER{args.k:g} 后，"
             f"{args.reentry_window} 个交易日内最低价上穿 LOWER{args.k2:g} → "
             f"次日开盘价买入 {args.buy_units} 笔（{args.buy_units} 个单位）")
    L.append("- 卖出：最高价上穿 UPPER"
             f"{args.k2:g} → 次日开盘卖 1 笔；最高价上穿 UPPER{args.k:g} → 次日开盘卖 1 笔；"
             "同日两者都成立则次日开盘卖 2 笔（清仓）")
    L.append(f"- 卖点放量条件：{'未启用' if args.vol_ma <= 0 else f'K 日成交量 > M{args.vol_ma}（含当日均量线）'}")
    L.append("- 撮合细节：T+1（买入次日起才可卖）；持仓期间不重复开仓；"
             "数据末尾未清仓部分按最后收盘价平仓")
    L.append("- 超时平仓：未启用（主报告口径）；`--max-hold 20 30 40 60` 可扫描")
    if tp_val:
        L.append(f"- 止盈：盘中最高价触及 买入价×(1+{tp_val:.0%}) → 当日成交卖出 1 笔"
                 "（每个仓位仅触发一次，剩余笔继续持有）")
    else:
        L.append("- 止盈：未启用（--take-profit 0.10 可开启）")
    if sl_val:
        L.append(f"- 止损：盘中最低价跌破 买入价×(1-{sl_val:.0%}) → 当日成交清仓"
                 "（卖出全部剩余笔，优先于止盈）")
    else:
        L.append("- 止损：未启用（--stop-loss 0.08 可开启）")
    L.append(f"- 费率：单边 {args.fee:.4%}（买卖各收一次）")
    L.append(f"- 过滤：剔除上市不足 {args.warmup} 个交易日的次新股"
             f"（--warmup 0 可关闭）；剔除成交量为 0 的停牌行与价格缺失行")
    if args.exclude_st:
        L.append("- 剔除 ST/*ST：信号日或买入执行日处于 ST 状态则不开仓")
    else:
        L.append("- 未剔除 ST/*ST（--exclude-st 可开启）")
    if args.exclude_loss:
        L.append("- 剔除亏损股：信号日或买入执行日「滚动市盈率」≤ 0 或缺失则不开仓")
    else:
        L.append("- 未剔除亏损股（--exclude-loss 可开启）")
    L.append("- 胜率口径：按笔 = 单笔含费用收益率 > 0；按批次 = 每次开仓的笔均收益 > 0")
    L.append(f"- 明细：`{csv_path}`")
    L.append("")
    if m.get("n"):
        g = ev.groupby("batch")["ret"].mean()
        L.append(f"**当前策略胜率（按笔）{_pct(m['win_rate'])}"
                 f"（{m['nw']} 胜 / {m['nl']} 负，共 {m['n']} 笔）；"
                 f"胜率（按批次）{_pct((g > 0).mean())}（{int((g > 0).sum())}/{int(g.size)} 次开仓）；"
                 f"单笔平均收益 {_pct(m['avg'])}，盈亏比 {_f(m['payoff'], 2)}，"
                 f"平均持有 {_f(m['days'], 1)} 个交易日。**")
        brd = (ev.groupby("board")["ret"]
               .apply(lambda s: float((s > 0).mean())).sort_values(ascending=False))
        if len(brd):
            detail = "；".join(f"{k} {_pct(v)}" for k, v in brd.items())
            L.append("")
            L.append(f"板块胜率（按笔）：{detail}")
    L.append("")
    L.append("## 一、胜率总览（按笔）")
    L.append("")
    L += overall_table(m)
    L.append("")
    L.append(f"## 二、胜率总览（按开仓批次，每次 {args.buy_units} 笔）")
    L.append("")
    L += batch_table(ev, args.buy_units)
    L.append("")
    L.append("## 三、出场原因分布")
    L.append("")
    L += reason_table(ev)
    L.append("")
    L.append("## 四、单笔收益分布")
    L.append("")
    L += dist_table(ev)
    L.append("")
    L.append("## 五、买点放量倍数与胜率")
    L.append("")
    L += vol_table(ev)
    L.append("")
    L.append("## 六、逐年表现")
    L.append("")
    L += grouped_table(ev, "year")
    L.append("")
    L.append("## 七、分板块胜率（沪深主板 / 科创板 / 创业板 / 北交所）")
    L.append("")
    L += board_table(ev, "board", BOARD_ORDER)
    L.append("")
    L.append("## 八、细分板块胜率（沪市主板 / 深市主板 / 创业板 / 科创板 / 北交所）")
    L.append("")
    L += board_table(ev, "segment", SEGMENT_ORDER)
    L.append("")
    L.append("## 九、按交易所胜率（上交所 / 深交所 / 北交所）")
    L.append("")
    L += board_table(ev, "exchange", EXCHANGE_ORDER)
    L.append("")
    L.append("## 十、板块 × 出场原因（笔数 / 胜率）")
    L.append("")
    L += cross_table(ev, "board", BOARD_ORDER)
    L.append("")

    text = "\n".join(L)
    out_path.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\n已写入：{out_path}\n明细：{csv_path}")

    if len(holds) > 1:
        sweep_path = Path(args.sweep_out)
        sweep_path.parent.mkdir(parents=True, exist_ok=True)
        sweep = hold_sweep_text(ev_all, holds, args)
        sweep_path.write_text(sweep, encoding="utf-8")
        print("\n" + sweep)
        print(f"\n已写入扫描报告：{sweep_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
