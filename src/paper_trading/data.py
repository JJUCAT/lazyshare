# -*- coding: utf-8 -*-
"""模拟盘数据装载：股票池 / 交易日历 / 逐股连续行情。

数据来源（见 paper_trading.md「数据来源与区间」）：
    record.dataset      : 股票池 = 一级子目录名（如 000001-平安银行），也是日历来源
    record.preprocessed : 逐日连续特征（items / 收盘价 / 是否ST / OLU），文件 <源名>.csv
    record.share        : 开盘价 / 最高价 / 最低价，文件 <代码>-<名称>.csv

注意：
    1. preprocessed 与 share 的文件名可能因全角 / 半角字符不同（如 "万科Ａ" 与 "万科A"），
       因此 share 一律按**代码前缀**匹配，不能用源名拼路径。
    2. load_market 只保留 keep_dates（预热段 + 交易区间）内的行，避免把全市场
       十几年历史全部驻留内存；完整历史首行日期单独保存，供新股判定使用。
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.paper_trading.config import (
    CLOSE_COL,
    DATE_COL,
    HIGH_COL,
    LOW_COL,
    NAME_COL,
    OLU_COL,
    OPEN_COL,
    ST_COL,
)

# preprocessed 中个股每行都必须具备的列（items 由模型清单决定，另行校验）
BASE_COLS = (DATE_COL, CLOSE_COL, ST_COL, OLU_COL)


def normalize_date(value) -> str:
    """日期归一为 YYYY-MM-DD；无法解析时返回去空白的原始字符串（可能是空串）。

    单值版本，仅用于零星调用；批量请用 normalize_dates（逐元素解析字符串极慢）。
    """
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in ("nan", "nat", "none"):
        return ""
    ts = pd.to_datetime(text, errors="coerce")
    if ts is None or pd.isna(ts):
        return text
    return ts.strftime("%Y-%m-%d")


def normalize_dates(series) -> list[str]:
    """向量化日期归一：整列一次解析，无法解析 / 缺失的行返回空串。

    5000+ 只股票 × 数千行时，逐元素 pd.to_datetime 需要几千万次调用
    （数十分钟）；整列解析只需要一次，是装载阶段的主要性能瓶颈。
    """
    values = pd.Series(series)
    if values.empty:
        return []
    ts = pd.to_datetime(values, errors="coerce")
    text = ts.dt.strftime("%Y-%m-%d")
    na = text.isna().to_numpy()
    if na.any():
        raw = values.astype(str).str.strip().to_numpy()
        out = text.to_numpy(dtype=object)
        # 无法解析的值保留原始文本（"nan"/"None" 等归一为空串）
        for i in np.flatnonzero(na):
            keep = str(raw[i]).strip()
            out[i] = "" if keep.lower() in ("nan", "nat", "none") else keep
        return [str(v) for v in out]
    return text.tolist()


def load_pool(dataset_dir: Path, limit: int | None = None) -> list[str]:
    """股票池：dataset 下的一级子目录名（即已切片股票的源文件名），按名字排序。"""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset 目录不存在: {dataset_dir}")
    pool = sorted(p.name for p in dataset_dir.iterdir() if p.is_dir())
    if limit is not None and limit > 0:
        pool = pool[:limit]
    if not pool:
        raise ValueError(f"dataset 目录下没有股票子目录: {dataset_dir}")
    return pool


def build_share_index(share_dir: Path) -> dict[str, Path]:
    """代码 → share 原始行情文件（文件名形如 000001-平安银行.csv，只取代码前缀）。"""
    index: dict[str, Path] = {}
    for p in sorted(Path(share_dir).glob("*.csv")):
        code = p.stem.split("-")[0].strip()
        if code and code not in index:
            index[code] = p
    return index


def _read_dates(path: Path) -> list[str]:
    """只读取一个 csv 的日期列并归一化。"""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", usecols=[DATE_COL])
    except Exception as exc:  # noqa: BLE001
        logging.debug("读取日期失败 %s: %s", path, exc)
        return []
    return [d for d in normalize_dates(df[DATE_COL]) if d]


def load_calendar(pool: list[str], preprocessed_dir: Path,
                  workers: int = 16, cache_path: Path | None = None) -> list[str]:
    """交易日历 = 股票池内所有股票日期的并集（升序）。

    cache_path 存在且记录的股票池规模一致时直接复用（首次构建 5000+ 个 csv
    需要几十秒）；不一致则重建并覆盖缓存。
    """
    preprocessed_dir = Path(preprocessed_dir)
    cache_path = Path(cache_path) if cache_path else None
    if cache_path and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (isinstance(cached, dict) and cached.get("pool_size") == len(pool)
                    and cached.get("dates")):
                return list(cached["dates"])
        except Exception as exc:  # noqa: BLE001
            logging.debug("日历缓存不可用 %s: %s", cache_path, exc)

    dates: set[str] = set()

    def _one(src: str) -> list[str]:
        path = preprocessed_dir / f"{src}.csv"
        return _read_dates(path) if path.exists() else []

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for values in ex.map(_one, pool):
            dates.update(v for v in values if v)
    calendar = sorted(dates)
    if not calendar:
        raise ValueError(f"未能从 {preprocessed_dir} 构建交易日历（股票池 {len(pool)} 只）")

    if cache_path:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({"pool_size": len(pool), "dates": calendar},
                           ensure_ascii=False),
                encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logging.debug("写日历缓存失败 %s: %s", cache_path, exc)
    return calendar


def pick_range(calendar: list[str], days: int, warmup: int = 0,
               seed: int = 42) -> tuple[list[str], list[str]]:
    """在交易日历中随机取连续的 (预热段, 交易区间)。

    开始 / 结束日期对所有股票一致（见 paper_trading.md 数据来源第 2 条）。
    返回 (warmup_dates, trade_dates)，warmup_dates 在 trade_dates 之前且不相交。
    """
    need = int(days) + int(warmup)
    if need <= 0:
        raise ValueError("days + warmup 必须为正")
    if len(calendar) < need:
        raise ValueError(
            f"交易日历只有 {len(calendar)} 天，不足 {need} 天（days={days} + 预热={warmup}）")
    rng = np.random.default_rng(seed)
    max_start = len(calendar) - need
    start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    warm_dates = list(calendar[start:start + warmup])
    trade_dates = list(calendar[start + warmup:start + need])
    return warm_dates, trade_dates


class StockData:
    """单只股票的连续日序列（preprocessed 为主，share 补开高低价）。

    dates / open / high / low / close / olu / is_st 均按 keep_dates 截取后的
    局部序列存储；abs_idx 记录每一行在 preprocessed 完整历史中的行号，
    供新股判定（上市未满 N 个交易日）使用。
    """

    __slots__ = ("src_name", "code", "name", "dates", "pos", "abs_idx",
                 "open", "high", "low", "close", "olu", "is_st", "first_date")

    def __init__(self, src_name: str, code: str, name: str, dates: list[str],
                 abs_idx: list[int], open_: list[float], high: list[float],
                 low: list[float], close: list[float], olu: list[float],
                 is_st: list[bool], first_date: str):
        self.src_name = src_name
        self.code = code
        self.name = name
        self.dates = dates
        self.pos = {d: i for i, d in enumerate(dates)}
        self.abs_idx = abs_idx
        self.open = open_
        self.high = high
        self.low = low
        self.close = close
        self.olu = olu
        self.is_st = is_st
        self.first_date = first_date

    # ------------------------------------------------------------------
    def has(self, date: str) -> bool:
        return date in self.pos

    def index_of(self, date: str) -> int | None:
        return self.pos.get(date)

    def abs_index(self, date: str) -> int | None:
        i = self.pos.get(date)
        return None if i is None else self.abs_idx[i]

    def value(self, series: list[float], date: str) -> float:
        """取某日价格，缺失返回 NaN。"""
        i = self.pos.get(date)
        if i is None:
            return float("nan")
        return series[i]

    def recent(self, series: list[float], date: str, n: int,
               start_date: str | None = None) -> list[float]:
        """截至 date（含当日）的最近 n 个值；start_date 给定时不早于该日。"""
        i = self.pos.get(date)
        if i is None:
            return []
        lo = max(0, i - int(n) + 1)
        if start_date is not None:
            j = self.pos.get(start_date)
            if j is not None:
                lo = max(lo, j)
        return series[lo:i + 1]


def _to_float(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return f if np.isfinite(f) else float("nan")


def load_market(pool: list[str], preprocessed_dir: Path, share_dir: Path,
                items: list[str], keep_dates: list[str] | None = None,
                limit: int | None = None,
                log_every: int = 500) -> dict[str, StockData]:
    """装载股票池内有完整数据的个股行情。

    keep_dates：只保留这些交易日（预热段 + 交易区间）的行；None 表示全部保留。
    items     ：模型特征列（用于校验 preprocessed 是否具备推理所需的列）。
    返回 {源名: StockData}。
    """
    preprocessed_dir = Path(preprocessed_dir)
    keep = set(keep_dates) if keep_dates else None
    share_index = build_share_index(share_dir)
    needed = list(dict.fromkeys(list(BASE_COLS) + list(items)))

    market: dict[str, StockData] = {}
    skipped_missing = 0
    skipped_cols = 0
    sources = pool[:limit] if (limit is not None and limit > 0) else pool

    for n, src in enumerate(sources, 1):
        prep = preprocessed_dir / f"{src}.csv"
        if not prep.exists():
            skipped_missing += 1
            continue
        try:
            header = pd.read_csv(prep, encoding="utf-8-sig", nrows=0).columns
        except Exception as exc:  # noqa: BLE001
            logging.warning("读取预处理文件失败 %s: %s", prep, exc)
            skipped_missing += 1
            continue
        lack = [c for c in needed if c not in header]
        if lack:
            logging.debug("跳过 %s：预处理缺少列 %s", src, lack)
            skipped_cols += 1
            continue
        try:
            # 只读所需列：preprocessed 含 IMV / SIV / W21LNV 等大量用不到的列，
            # 全列读取会让 5000+ 只股票的装载时间放大数倍。
            dfp = pd.read_csv(prep, encoding="utf-8-sig",
                              usecols=[c for c in needed if c in header])
        except Exception as exc:  # noqa: BLE001
            logging.warning("读取预处理文件失败 %s: %s", prep, exc)
            skipped_missing += 1
            continue
        if dfp.empty:
            skipped_missing += 1
            continue

        raw_dates = normalize_dates(dfp[DATE_COL])
        first_date = next((d for d in raw_dates if d), "")
        # 同一天重复时保留最后一条
        dedup: dict[str, int] = {}
        for i, d in enumerate(raw_dates):
            if d and (keep is None or d in keep):
                dedup[d] = i
        if not dedup:
            skipped_missing += 1
            continue
        rows = sorted(((i, d) for d, i in dedup.items()), key=lambda x: x[1])

        abs_arr = np.asarray([i for i, _ in rows], dtype=np.int64)
        abs_idx = abs_arr.tolist()
        dates = [d for _, d in rows]
        close_all = pd.to_numeric(dfp[CLOSE_COL], errors="coerce").to_numpy(dtype=float)
        olu_all = pd.to_numeric(dfp[OLU_COL], errors="coerce").to_numpy(dtype=float)
        st_all = (dfp[ST_COL].astype(str).str.strip() == "是").to_numpy()

        close = close_all[abs_arr].tolist()
        olu = olu_all[abs_arr].tolist()
        is_st = st_all[abs_arr].tolist()
        open_ = [float("nan")] * len(dates)
        high = [float("nan")] * len(dates)
        low = [float("nan")] * len(dates)

        code = src.split("-")[0].strip()
        name = src.split("-", 1)[1].strip() if "-" in src else src

        share_file = share_index.get(code)
        if share_file is not None:
            try:
                s_head = pd.read_csv(share_file, encoding="utf-8-sig",
                                     nrows=0).columns
                use_s = [c for c in (DATE_COL, OPEN_COL, HIGH_COL, LOW_COL,
                                     CLOSE_COL, NAME_COL) if c in s_head]
                dfs = pd.read_csv(share_file, encoding="utf-8-sig", usecols=use_s)
            except Exception as exc:  # noqa: BLE001
                logging.warning("读取 share 文件失败 %s: %s", share_file, exc)
                dfs = None
            if dfs is not None and all(
                    c in dfs.columns for c in (DATE_COL, OPEN_COL, HIGH_COL, LOW_COL)):
                has_share_close = CLOSE_COL in dfs.columns
                s_dates = normalize_dates(dfs[DATE_COL])
                o_arr = pd.to_numeric(dfs[OPEN_COL], errors="coerce").to_numpy(dtype=float)
                h_arr = pd.to_numeric(dfs[HIGH_COL], errors="coerce").to_numpy(dtype=float)
                l_arr = pd.to_numeric(dfs[LOW_COL], errors="coerce").to_numpy(dtype=float)
                c_arr = (pd.to_numeric(dfs[CLOSE_COL], errors="coerce").to_numpy(dtype=float)
                         if has_share_close else None)
                smap: dict[str, tuple[float, float, float, float]] = {}
                for i, key in enumerate(s_dates):
                    if not key:
                        continue
                    smap[key] = (o_arr[i], h_arr[i], l_arr[i],
                                 c_arr[i] if c_arr is not None else float("nan"))
                for i, d in enumerate(dates):
                    hit = smap.get(d)
                    if not hit:
                        continue
                    open_[i], high[i], low[i] = hit[0], hit[1], hit[2]
                    # 价格体系必须统一：preprocessed 是复权价，share 是原始价，
                    # 买卖价 / 收盘价 / 窗口高低价全部取自 share（复权价只用于特征与 OLU）。
                    if np.isfinite(hit[3]):
                        close[i] = hit[3]
                if NAME_COL in dfs.columns:
                    nm = str(dfs[NAME_COL].iloc[-1]).strip()
                    if nm and nm.lower() != "nan":
                        name = nm

        market[src] = StockData(src, code, name, dates, abs_idx, open_, high,
                                low, close, olu, is_st, first_date)
        if log_every and n % log_every == 0:
            logging.info("已装载 %d/%d 只股票行情", n, len(sources))

    if skipped_missing or skipped_cols:
        logging.warning("行情装载跳过：缺文件/无区间数据 %d 只（区间内未上市 / 已退市 / "
                        "长期停牌），缺特征列 %d 只", skipped_missing, skipped_cols)
    if not market:
        raise ValueError("没有可用行情数据（检查 record.preprocessed / record.share）")
    return market
