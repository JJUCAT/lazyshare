# -*- coding: utf-8 -*-
"""交易记录导出：每只股票一个 *-paper-trading.csv。

输出（见 paper_trading.md「交易记录」）：
    <output>/<模型名>-<开始日期>-<结束日期>/<股票名>-paper-trading.csv

在原行情列之后追加 4 列（**每股每日一行**，便于 GUI 画 K 线与副窗口曲线）：
    交易         当日成交标记："B"（买）/ "S"（卖），同日多笔按出现顺序去重拼接（"BS"）
    成交价       当日成交的股数加权均价
    持仓股票数目  当日收盘后的持仓股数
    利润         该股票当日全部单笔利润之和（含浮盈）
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.paper_trading.config import (
    CLOSE_COL,
    CODE_COL,
    DATE_COL,
    HIGH_COL,
    LOW_COL,
    NAME_COL,
    OPEN_COL,
)
from src.paper_trading.data import build_share_index, normalize_date
from src.preprocess.handle.indicators import sanitize_filename

TRADE_COL = "交易"
FILL_PRICE_COL = "成交价"
HOLDING_COL = "持仓股票数目"
PROFIT_COL = "利润"
EXTRA_COLS = (TRADE_COL, FILL_PRICE_COL, HOLDING_COL, PROFIT_COL)

SUFFIX = "-paper-trading.csv"


def output_dir_name(model_name: str, trade_dates: list[str]) -> str:
    """<模型名>-<开始日期>-<结束日期>（日期形态 YYYYMMDD）。"""
    start = trade_dates[0].replace("-", "") if trade_dates else ""
    end = trade_dates[-1].replace("-", "") if trade_dates else ""
    return f"{model_name}-{start}-{end}"


def _fix_code(df: pd.DataFrame) -> pd.DataFrame:
    """代码列补回前导零（share 原始文件中可能被存成数字，如 19 → 000019）。"""
    if CODE_COL not in df.columns:
        return df
    fixed = []
    for v in df[CODE_COL]:
        text = "" if pd.isna(v) else str(v).strip()
        if text.endswith(".0"):
            text = text[:-2]
        fixed.append(text.zfill(6) if text.isdigit() else text)
    return df.assign(**{CODE_COL: fixed})


def _share_frame(share_index: dict[str, Path], code: str,
                 market: dict, src_name: str) -> pd.DataFrame:
    """取原行情 DataFrame：优先读 share 原始文件，缺失时用 StockData 重建。"""
    path = share_index.get(code)
    if path is not None:
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
            if not df.empty:
                df = _fix_code(df)
                df = df.assign(_date=[normalize_date(v) for v in df[DATE_COL]])
                return df[df["_date"] != ""].reset_index(drop=True)
        except Exception as exc:  # noqa: BLE001
            logging.warning("读取 share 文件失败 %s: %s", path, exc)

    st = market.get(src_name)
    if st is None:
        return pd.DataFrame()
    return pd.DataFrame({
        DATE_COL: st.dates,
        CODE_COL: st.code,
        NAME_COL: st.name,
        OPEN_COL: st.open,
        HIGH_COL: st.high,
        LOW_COL: st.low,
        CLOSE_COL: st.close,
    }).assign(_date=[normalize_date(d) for d in st.dates])


def _daily_fills(fills: list) -> dict[str, tuple[str, float]]:
    """{日期: (交易标记, 成交均价)}；同日多笔按出现顺序去重拼接标记。"""
    out: dict[str, tuple[str, float]] = {}
    for f in fills:
        marks, amount, shares = out.get(f.date, ("", 0.0, 0))
        if f.side not in marks:
            marks += f.side
        out[f.date] = (marks, amount + f.price * f.shares, shares + f.shares)
    return {d: (marks, (amount / shares if shares else float("nan")))
            for d, (marks, amount, shares) in out.items()}


def export_records(result, market: dict, out_root: Path, model_name: str,
                   share_dir: Path, share_item: list[str] | None = None,
                   ) -> tuple[Path, list[Path]]:
    """导出所有有成交股票的 *-paper-trading.csv，返回 (输出目录, 文件列表)。"""
    out_dir = Path(out_root) / output_dir_name(model_name, result.trade_dates)
    out_dir.mkdir(parents=True, exist_ok=True)
    share_index = build_share_index(share_dir)

    by_src: dict[str, list] = {}
    for f in result.fills:
        by_src.setdefault(f.src_name, []).append(f)

    written: list[Path] = []
    used_names: set[str] = set()
    for src_name, fills in by_src.items():
        st = market.get(src_name)
        code = st.code if st is not None else src_name.split("-")[0]
        df = _share_frame(share_index, code, market, src_name)
        if df.empty:
            logging.warning("跳过记录导出（无原行情）：%s", src_name)
            continue

        first = min(f.date for f in fills if f.side == "B")
        last = max(f.date for f in fills)
        df = df[(df["_date"] >= first) & (df["_date"] <= last)].reset_index(drop=True)
        if df.empty:
            logging.warning("跳过记录导出（区间内无行情）：%s", src_name)
            continue

        daily = _daily_fills(fills)
        df[TRADE_COL] = [daily.get(d, ("", float("nan")))[0] for d in df["_date"]]
        df[FILL_PRICE_COL] = [daily.get(d, ("", float("nan")))[1] for d in df["_date"]]
        holdings = result.daily_holdings
        profits = result.daily_profit
        df[HOLDING_COL] = [int(holdings.get(d, {}).get(src_name, 0)) for d in df["_date"]]
        df[PROFIT_COL] = [round(float(profits.get(d, {}).get(src_name, 0.0)), 4)
                          for d in df["_date"]]

        # 输出列：配置的 share.item 优先（存在的列），否则原行情全部列；再追加 4 列
        item = [c for c in (share_item or []) if c in df.columns]
        base_cols = item or [c for c in df.columns if c != "_date"]
        df = df[base_cols + [c for c in EXTRA_COLS if c not in base_cols]]

        name = st.name if st is not None and st.name else (
            src_name.split("-", 1)[1] if "-" in src_name else src_name)
        stem = sanitize_filename(name) or sanitize_filename(code)
        if stem in used_names:
            stem = f"{sanitize_filename(code)}-{stem}"
        used_names.add(stem)
        path = out_dir / f"{stem}{SUFFIX}"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        written.append(path)
        logging.info("记录导出 %s（%d 行，%d 笔成交）", path.name, len(df), len(fills))

    if not written:
        logging.warning("没有任何交易记录可导出")
    return out_dir, written


def summarize(result) -> dict:
    """汇总统计：成交笔数 / 买入笔数 / 已平仓笔数 / 组合利润 / 已实现利润。"""
    trades = list(result.trades)
    closed = [t for t in trades if not t.is_open]
    realized = sum(t.sold_amount - t.cost() for t in closed)
    total = sum(t.profit(float("nan")) for t in trades)
    return {
        "trades": len(trades),
        "closed": len(closed),
        "open": len(trades) - len(closed),
        "fills": len(result.fills),
        "realized_profit": realized,
        "total_profit": total,
    }
