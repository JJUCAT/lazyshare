# -*- coding: utf-8 -*-
"""数据缓存层：加载并缓存当前打开的 CSV 文件数据。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# CSV 中的标识列（不作为图表数值列）
IDENTITY_COLUMNS = ("日期", "股票代码", "股票名称", "行业")

# 峰值标签列（T/B/N 字符串，不作为普通数值曲线，用于收盘价上方标注）
PEAK_LABEL_COLUMN = "峰值标签"
# 跳开标签列（I/D 字符串，同样不作为数值曲线；绘制在峰值标签上方，避免同日重叠）
JUMP_LABEL_COLUMN = "跳开标签"
# 包围标签列（R/G 字符串，同样不作为数值曲线；绘制在跳开标签上方）
ENCLOSE_LABEL_COLUMN = "包围标签"
# 一字板标签列（Y 字符串，H=L=O=C；绘制在最上层）
OL_LABEL_COLUMN = "OL"
CLOSE_COLUMN = "收盘价"
# K 线所需的高低开列（模拟盘记录文件由 share 原始行情拷贝而来）
OPEN_COLUMN = "开盘价"
HIGH_COLUMN = "最高价"
LOW_COLUMN = "最低价"
# 模拟盘记录文件（*-paper-trading.csv）追加的列
TRADE_COLUMN = "交易"
HOLDING_COLUMN = "持仓股票数目"
PROFIT_COLUMN = "利润"
PAPER_TRADING_SUFFIX = "-paper-trading"

# 标签列集合：不是数值曲线，而是收盘价上方的标注开关
# （在“添加数据/删除数据”中作为可勾选项出现，勾选即显示、未勾选不画）
LABEL_COLUMNS = (PEAK_LABEL_COLUMN, JUMP_LABEL_COLUMN,
                 ENCLOSE_LABEL_COLUMN, OL_LABEL_COLUMN)


def is_label_column(column: str) -> bool:
    """是否为标签列（峰值 / 跳开 / 包围）。"""
    return column in LABEL_COLUMNS


class DataStore:
    """保存当前打开的 CSV 文件数据，并提供给 UI / 模型使用。

    使用简单的观察者模式：监听方通过 add_listener 注册回调，
    数据加载 / 清空后触发通知。
    """

    def __init__(self) -> None:
        self.file_path: str | None = None
        self._df: pd.DataFrame | None = None
        self._values: dict[str, np.ndarray] = {}
        self._dates: np.ndarray | None = None
        self._peak_labels: np.ndarray | None = None
        self._jump_labels: np.ndarray | None = None
        self._enclose_labels: np.ndarray | None = None
        self._ol_labels: np.ndarray | None = None
        self._listeners: list[callable] = []

    # ------------------------------------------------------------------
    # 观察者
    # ------------------------------------------------------------------
    def add_listener(self, fn: callable) -> None:
        self._listeners.append(fn)

    def _notify(self) -> None:
        for fn in list(self._listeners):
            fn()

    # ------------------------------------------------------------------
    # 加载 / 清空
    # ------------------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        return self._df is not None

    def load_file(self, path: str | Path) -> None:
        """加载 csv 文件，预计算数值列缓存。"""
        path = Path(path)
        df = pd.read_csv(path, encoding="utf-8-sig")
        if df.empty:
            raise ValueError("CSV 文件为空")
        self.file_path = str(path)
        self._df = df
        self._cache_columns()
        self._notify()

    def clear(self) -> None:
        """清理缓存的旧数据。"""
        self.file_path = None
        self._df = None
        self._values = {}
        self._dates = None
        self._peak_labels = None
        self._jump_labels = None
        self._enclose_labels = None
        self._ol_labels = None
        self._notify()

    # ------------------------------------------------------------------
    # 数据访问
    # ------------------------------------------------------------------
    @property
    def row_count(self) -> int:
        return 0 if self._df is None else len(self._df)

    @property
    def df(self) -> pd.DataFrame | None:
        return self._df

    def get_columns(self) -> list[str]:
        return list(self._df.columns) if self._df is not None else []

    def get_plot_columns(self) -> list[str]:
        """可加载到图表的数值列（排除日期/代码/名称/行业等标识列）。"""
        cols = []
        for c in self.get_columns():
            if c in IDENTITY_COLUMNS:
                continue
            if c in self._values:
                cols.append(c)
        return cols

    def get_selectable_columns(self) -> list[str]:
        """“添加数据”可选列：有效数值列 + 当前数据中实际存在的标签列（标注开关）。

        全为空的列（如字符串型的“是否ST”，转数值后全为 NaN）不列出，
        避免用户选中一条画不出来的空曲线。
        """
        cols = []
        for c in self.get_columns():
            if c in IDENTITY_COLUMNS:
                continue
            if is_label_column(c):
                if len(self.get_label_values(c)) > 0:
                    cols.append(c)
                continue
            arr = self._values.get(c)
            if arr is not None and len(arr) > 0 and np.isfinite(arr).any():
                cols.append(c)
        return cols

    def get_dates(self) -> np.ndarray:
        return self._dates if self._dates is not None else np.array([], dtype=object)

    def get_values(self, column: str) -> np.ndarray:
        """返回某列的 float 数组（缺失值为 NaN），列不存在时返回空数组。"""
        return self._values.get(column, np.array([]))

    def get_peak_labels(self) -> np.ndarray:
        """返回峰值标签数组（'' / 'T' / 'B' / 'N'），无此列时返回空数组。

        调用方（sub_win 绘制）应忽视 N（None）标签，仅绘制 T / B。
        """
        return (self._peak_labels if self._peak_labels is not None
                else np.array([], dtype=object))

    def get_jump_labels(self) -> np.ndarray:
        """返回跳开标签数组（'' / 'I' / 'D'），无此列时返回空数组。

        调用方（sub_win 绘制）仅绘制 I（跳涨）/ D（跳跌），并置于峰值标签上方。
        """
        return (self._jump_labels if self._jump_labels is not None
                else np.array([], dtype=object))

    def get_enclose_labels(self) -> np.ndarray:
        """返回包围标签数组（'' / 'R' / 'G'），无此列时返回空数组。

        调用方（sub_win 绘制）仅绘制 R（阳包阴）/ G（阴包阳），并置于跳开标签上方。
        """
        return (self._enclose_labels if self._enclose_labels is not None
                else np.array([], dtype=object))

    def get_ol_labels(self) -> np.ndarray:
        """返回一字板标签数组（'' / 'Y'），无此列时返回空数组。"""
        return (self._ol_labels if self._ol_labels is not None
                else np.array([], dtype=object))

    # ------------------------------------------------------------------
    # 模拟盘记录文件
    # ------------------------------------------------------------------
    @property
    def is_paper_trading(self) -> bool:
        """是否为模拟盘记录文件（*-paper-trading.csv）。"""
        if not self.file_path:
            return False
        return Path(self.file_path).stem.endswith(PAPER_TRADING_SUFFIX)

    @property
    def has_ohlc(self) -> bool:
        """是否具备 K 线所需的开盘 / 最高 / 最低 / 收盘列。"""
        cols = self.get_columns()
        return all(c in cols for c in (OPEN_COLUMN, HIGH_COLUMN,
                                       LOW_COLUMN, CLOSE_COLUMN))

    def get_ohlc(self) -> tuple | None:
        """返回 (open, high, low, close) 数值数组；缺列时返回 None。"""
        if not self.has_ohlc:
            return None
        return (self.get_values(OPEN_COLUMN), self.get_values(HIGH_COLUMN),
                self.get_values(LOW_COLUMN), self.get_values(CLOSE_COLUMN))

    def get_trade_marks(self) -> np.ndarray:
        """交易标记数组（"B" / "S" / "BS" / ""）；无此列时返回空数组。"""
        if self._df is None or TRADE_COLUMN not in self._df.columns:
            return np.array([], dtype=object)
        return np.array([str(x).strip() if pd.notna(x) else ""
                         for x in self._df[TRADE_COLUMN]], dtype=object)

    def get_label_values(self, column: str) -> np.ndarray:
        """按列名返回标签数组（非标签列或无数据时返回空数组）。"""
        if column == PEAK_LABEL_COLUMN:
            return self.get_peak_labels()
        if column == JUMP_LABEL_COLUMN:
            return self.get_jump_labels()
        if column == ENCLOSE_LABEL_COLUMN:
            return self.get_enclose_labels()
        if column == OL_LABEL_COLUMN:
            return self.get_ol_labels()
        return np.array([], dtype=object)

    def get_title_info(self) -> dict:
        """从 CSV 列项读取标题信息（股票名称、代码、行业、日期范围）。"""
        if self._df is None or self._df.empty:
            return {}
        row = self._df.iloc[0]
        info = {
            "name": str(row.get("股票名称", "") or "").strip(),
            "code": str(row.get("股票代码", "") or "").strip(),
            "industry": str(row.get("行业", "") or "").strip(),
        }
        if self._dates is not None and len(self._dates):
            info["date_start"] = str(self._dates[0])
            info["date_end"] = str(self._dates[-1])
        info["rows"] = self.row_count
        info["columns"] = self.get_columns()
        return info

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _cache_columns(self) -> None:
        self._values = {}
        self._peak_labels = np.array([], dtype=object)
        self._jump_labels = np.array([], dtype=object)
        self._enclose_labels = np.array([], dtype=object)
        self._ol_labels = np.array([], dtype=object)
        for col in self._df.columns:
            if col == PEAK_LABEL_COLUMN:
                self._peak_labels = np.array(
                    [str(x) if pd.notna(x) else "" for x in self._df[col]],
                    dtype=object,
                )
                continue
            if col == JUMP_LABEL_COLUMN:
                self._jump_labels = np.array(
                    [str(x) if pd.notna(x) else "" for x in self._df[col]],
                    dtype=object,
                )
                continue
            if col == ENCLOSE_LABEL_COLUMN:
                self._enclose_labels = np.array(
                    [str(x) if pd.notna(x) else "" for x in self._df[col]],
                    dtype=object,
                )
                continue
            if col == OL_LABEL_COLUMN:
                self._ol_labels = np.array(
                    [str(x) if pd.notna(x) else "" for x in self._df[col]],
                    dtype=object,
                )
                continue
            try:
                arr = pd.to_numeric(self._df[col], errors="coerce").to_numpy(
                    dtype=float
                )
            except (TypeError, ValueError):
                arr = np.array([], dtype=float)
            self._values[col] = arr
        dates = self._df.get("日期", pd.Series(dtype=object))
        self._dates = np.array([str(d) for d in dates], dtype=object)
