# -*- coding: utf-8 -*-
"""通用技术指标计算（与具体业务/预处理流程解耦）。

统一提供均线（MA）、MACD、BOLL 三类技术指标，供预处理、后处理、预测等
模块复用。输入以 pandas Series 为主，也可直接传入含 "收盘价" 列的
DataFrame。

计算口径（A 股常用）：
    均线 MA_n(t) = mean(close[t-n+1 : t+1])，窗口不足 n 天时为 NaN。
    MACD(fast=12, slow=26, signal=9)：
        EMA_n      = close 的 n 日指数移动平均（adjust=False）
        DIF        = EMA(close, fast) - EMA(close, slow)   快慢线差
        DEA        = EMA(DIF, signal)                      信号线
        MACD 柱     = 2 * (DIF - DEA)                      柱状图（A 股惯例 ×2）
    BOLL(window=20, num_std=2)：
        MID        = MA_window(close)
        STD        = 窗口内总体标准差（ddof=0，通达信/同花顺口径）
        UPPER      = MID + num_std * STD
        LOWER      = MID - num_std * STD
        WIDTH      = (UPPER - LOWER) / MID                 带宽（MID 为 0 时 NaN）
        PCT_B      = (close - LOWER) / (UPPER - LOWER)     带内位置（带宽为 0 时 NaN）
"""
from __future__ import annotations

import pandas as pd

# 默认参数
CLOSE_COL = "收盘价"
MA_WINDOWS = (5, 21, 60)
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
BOLL_WINDOW = 20
BOLL_NUM_STD = 2.0

# 指标输出列名（便于调用方统一取用）
MACD_COLS = ("DIF", "DEA", "MACD")
BOLL_COLS = ("BOLL_MID", "BOLL_UPPER", "BOLL_LOWER", "BOLL_WIDTH", "BOLL_PCTB")


def _to_close(data, close_col: str = CLOSE_COL) -> pd.Series:
    """把输入统一转成数值型收盘价 Series（DataFrame 取 close_col 列）。"""
    if isinstance(data, pd.DataFrame):
        if close_col not in data.columns:
            raise KeyError(f"缺少收盘价列: {close_col}")
        series = data[close_col]
    elif isinstance(data, pd.Series):
        series = data
    else:
        series = pd.Series(data)
    return pd.to_numeric(series, errors="coerce")


def moving_average(data, window: int) -> pd.Series:
    """单窗口移动平均（窗口含当日，天数不足时为 NaN）。

    data 可为价格 Series，或含 "收盘价" 列的 DataFrame；也适用于成交量等
    任意 Series（传入 Series 即可）。
    """
    if window <= 0:
        raise ValueError("window 必须为正整数")
    close = _to_close(data)
    return close.rolling(window=window, min_periods=window).mean()


def compute_ma(data, windows: tuple[int, ...] = MA_WINDOWS) -> dict[str, pd.Series]:
    """批量计算多条均线，返回 {f"MA{window}": Series}。"""
    close = _to_close(data)
    out: dict[str, pd.Series] = {}
    for w in windows:
        if w <= 0:
            raise ValueError("windows 中的窗口必须为正整数")
        out[f"MA{w}"] = close.rolling(window=w, min_periods=w).mean()
    return out


def compute_macd(data,
                 fast: int = MACD_FAST,
                 slow: int = MACD_SLOW,
                 signal: int = MACD_SIGNAL) -> dict[str, pd.Series]:
    """计算 MACD，返回 {"DIF": ..., "DEA": ..., "MACD": ...}。

    MACD 柱按 A 股惯例取 2 * (DIF - DEA)。
    """
    if fast <= 0 or slow <= 0 or signal <= 0:
        raise ValueError("MACD 参数必须为正整数")
    if fast >= slow:
        raise ValueError("MACD fast 必须小于 slow")
    close = _to_close(data)
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = 2.0 * (dif - dea)
    return {"DIF": dif, "DEA": dea, "MACD": hist}


def compute_boll(data,
                 window: int = BOLL_WINDOW,
                 num_std: float = BOLL_NUM_STD) -> dict[str, pd.Series]:
    """计算布林带，返回中轨/上轨/下轨/带宽/带内位置。

    标准差使用总体标准差（ddof=0）；窗口不足 window 天时为 NaN。
    """
    if window <= 0:
        raise ValueError("BOLL window 必须为正整数")
    if num_std <= 0:
        raise ValueError("BOLL num_std 必须为正数")
    close = _to_close(data)
    mid = close.rolling(window=window, min_periods=window).mean()
    std = close.rolling(window=window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    band = upper - lower
    width = band / mid.where(mid != 0)
    pct_b = (close - lower) / band.where(band != 0)
    return {
        "BOLL_MID": mid,
        "BOLL_UPPER": upper,
        "BOLL_LOWER": lower,
        "BOLL_WIDTH": width,
        "BOLL_PCTB": pct_b,
    }


def compute_technical_indicators(data,
                                 ma_windows: tuple[int, ...] = MA_WINDOWS,
                                 macd_fast: int = MACD_FAST,
                                 macd_slow: int = MACD_SLOW,
                                 macd_signal: int = MACD_SIGNAL,
                                 boll_window: int = BOLL_WINDOW,
                                 boll_num_std: float = BOLL_NUM_STD
                                 ) -> dict[str, pd.Series]:
    """一次计算均线 + MACD + BOLL，返回扁平 dict（键为指标列名）。

    返回键：
        MA{w}           均线（默认 MA5 / MA21 / MA60）
        DIF / DEA / MACD
        BOLL_MID / BOLL_UPPER / BOLL_LOWER / BOLL_WIDTH / BOLL_PCTB
    """
    out: dict[str, pd.Series] = {}
    out.update(compute_ma(data, ma_windows))
    out.update(compute_macd(data, macd_fast, macd_slow, macd_signal))
    out.update(compute_boll(data, boll_window, boll_num_std))
    return out


__all__ = [
    "BOLL_COLS",
    "BOLL_NUM_STD",
    "BOLL_WINDOW",
    "CLOSE_COL",
    "MACD_COLS",
    "MACD_FAST",
    "MACD_SIGNAL",
    "MACD_SLOW",
    "MA_WINDOWS",
    "compute_boll",
    "compute_ma",
    "compute_macd",
    "compute_technical_indicators",
    "moving_average",
]
