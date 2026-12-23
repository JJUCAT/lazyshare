# -*- coding: utf-8 -*-
"""每笔交易记录 CSV（record.paper_path 测试 / record.drill_path 演习共用）。

记录模型（见 paper_trading.md「实盘交易记录」）：
    - 单文件汇总所有股票，文件名包含模型名：
        <paper_path>/<模型名>-paper-trading-trades.csv
      每个文件最多 1000 笔买入；超出后新建 <模型名>-paper-trading-trades-2.csv，
      同笔买入的后续卖出始终留在该笔买入所在的同一个文件；
    - 一行 = 一次卖出事件；一笔买入分 N 次卖出就写 N 行（未卖出时保留 1 行买入行）；
      首行携带买入字段，后续卖出行 buy_date / buy_price / buy_shares / buy_reason /
      buy_conf 写 "-"，表示沿用同 trade_id 的买入行；code / share_name 每行都重复；
    - 状态字段（remain_shares / high_price / current_price / hold_days）是每行快照，
      按行事件日期记录；current_price 是最近一次价格标记（未卖出行每日收盘刷新为
      当日收盘价，卖出行填卖出成交价）；
      profit 卖出行是单次卖出已实现盈亏 = (sell_price - buy_price) * sell_shares，
      尚未卖出的行按 current_price 记浮盈 = (current_price - buy_price) * remain_shares；
    - sell_reason 中的最大回落附带档位值，如 ``max_drawdown:-10``；
    - trade_id 为空的手动买入记录在加载 / 保存时自动补全，已有 id 保持不变。
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path

import pandas as pd

from src.paper_trading.data import normalize_date
from src.paper_trading.engine import (
    REASON_AI,
    REASON_EOD,
    REASON_MAX_DD,
    REASON_MAX_SL,
    REASON_MAX_TP,
    REASON_TIMEOUT,
    REASON_WEED_OUT,
)
from src.preprocess.handle.indicators import sanitize_filename

# CSV 列顺序（固定）
PAPER_COLUMNS = (
    "trade_id",
    "code",
    "share_name",
    "buy_date",
    "buy_price",
    "buy_shares",
    "buy_reason",
    "buy_conf",
    "sell_seq",
    "sell_date",
    "sell_price",
    "sell_shares",
    "sell_reason",
    "sell_conf",
    "remain_shares",
    "high_price",
    "current_price",
    "hold_days",
    "profit",
)

# 每个文件最多记录的买入笔数（同笔买入的多次卖出不另起文件）
MAX_BUYS_PER_FILE = 1000

# 后续卖出行继承同 trade_id 买入字段的占位符
INHERIT = "-"

BUY_REASON_AI = "ai"
BUY_REASON_MANUAL = "MANUAL"
SELL_REASON_MANUAL = "MANUAL"

SELL_REASONS = {
    REASON_TIMEOUT,
    REASON_MAX_TP,
    REASON_MAX_SL,
    REASON_MAX_DD,
    REASON_AI,
    REASON_EOD,
    REASON_WEED_OUT,
    SELL_REASON_MANUAL,
}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CODE_RE = re.compile(r"^\d{6}\.(SH|SZ|BJ)$")
_FILE_SUFFIX = "-paper-trading-trades"


# ----------------------------------------------------------------------
# 文本 / 数值格式
# ----------------------------------------------------------------------
def _text(value) -> str:
    """值转去空白字符串；None / NaN / NaT 归为空串。"""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text.lower() in ("nan", "nat", "none"):
        return ""
    return text


def _to_float(value) -> float | None:
    """转有限浮点数；空串 / "-" / 非法值返回 None。"""
    text = _text(value)
    if not text or text == INHERIT:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _to_int(value) -> int | None:
    """转整数（允许 100 / 100.0）；非法或非整数返回 None。"""
    number = _to_float(value)
    if number is None:
        return None
    if abs(number - round(number)) > 1e-9:
        return None
    return int(round(number))


def _fmt_num(value, digits: int = 4) -> str:
    """数值输出为紧凑文本（最多 digits 位小数，去掉尾随 0）；None 输出空串。"""
    if value is None:
        return ""
    text = _text(value)
    if text in (INHERIT,):
        return text
    number = _to_float(text)
    if number is None:
        return text
    out = f"{number:.{digits}f}".rstrip("0").rstrip(".")
    if out in ("", "-0"):
        out = "0"
    return out


def _fmt_int(value) -> str:
    number = _to_int(value)
    if number is None:
        return _text(value)
    return str(number)


def _normalize_date(value) -> str:
    text = _text(value)
    if not text or text == INHERIT:
        return text
    return normalize_date(text) or text


def _is_date(value: str) -> bool:
    return bool(_DATE_RE.match(_text(value)))


# ----------------------------------------------------------------------
# 代码 / 理由
# ----------------------------------------------------------------------
def normalize_code(code) -> str:
    """股票代码归一为 6 位 + 交易所后缀，如 688001.SH / 000001.SZ。"""
    text = _text(code).upper()
    if not text or text == INHERIT:
        return text
    if "." in text:
        left, right = text.split(".", 1)
        if left.isdigit():
            left = left.zfill(6)
        return f"{left}.{right}"
    digits = text.zfill(6) if text.isdigit() else text
    if not digits.isdigit():
        return digits
    first = digits[:3]
    if first in ("688", "689") or digits[0] in ("6", "9"):
        market = "SH"
    elif digits[0] in ("0", "2", "3"):
        market = "SZ"
    elif digits[0] in ("4", "8"):
        market = "BJ"
    else:
        market = ""
    return f"{digits}.{market}" if market else digits


def code_key(code) -> str:
    """取代码前 6 位数字（与 market / share 中的 6 位代码对齐）。"""
    text = _text(code)
    if not text or text == INHERIT:
        return ""
    head = text.split(".", 1)[0].strip()
    if head.isdigit():
        return head.zfill(6)
    return head


def normalize_buy_reason(reason) -> str:
    text = _text(reason)
    if text in ("ai_buy", "AI_BUY"):
        return BUY_REASON_AI
    return text


def format_sell_reason(reason, dd_level=None) -> str:
    """卖出原因归一；最大回落附带档位值，如 max_drawdown:-10。"""
    text = _text(reason)
    if not text or text == INHERIT:
        return text
    if ":" in text:
        return text
    if text == REASON_MAX_DD and dd_level is not None:
        level = _to_float(dd_level)
        if level is not None:
            return f"{text}:{_fmt_num(level)}"
    return text


def split_sell_reason(reason) -> tuple[str, float | None]:
    """拆分 sell_reason 的规则名与档位值（无档位返回 None）。"""
    text = _text(reason)
    if ":" not in text:
        return text, None
    base, value = text.split(":", 1)
    return base, _to_float(value)


# ----------------------------------------------------------------------
# 文件命名 / 读取
# ----------------------------------------------------------------------
def _safe_model_name(model_name: str) -> str:
    safe = sanitize_filename(_text(model_name))
    return safe or "model"


def record_file_path(paper_dir, model_name: str, part: int = 1) -> Path:
    """第 part 个记录文件路径；part=1 无后缀，part>=2 加 -<part>。"""
    name = f"{_safe_model_name(model_name)}{_FILE_SUFFIX}"
    if int(part) > 1:
        name += f"-{int(part)}"
    return Path(paper_dir).expanduser() / f"{name}.csv"


def list_record_files(paper_dir, model_name: str) -> list[tuple[int, Path]]:
    """列出某模型在 paper_path 下的记录文件，返回 [(part, path)] 升序。"""
    directory = Path(paper_dir).expanduser()
    if not directory.is_dir():
        return []
    prefix = f"{_safe_model_name(model_name)}{_FILE_SUFFIX}"
    pattern = re.compile(rf"^{re.escape(prefix)}(?:-(\d+))?\.csv$")
    found: list[tuple[int, Path]] = []
    for path in directory.glob(f"{prefix}*.csv"):
        match = pattern.match(path.name)
        if match:
            found.append((int(match.group(1) or 1), path))
    found.sort(key=lambda item: item[0])
    return found


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False,
                     encoding="utf-8-sig")
    return _records_frame(df)


def _records_frame(records) -> pd.DataFrame:
    """把行列表 / DataFrame 归一为固定列顺序、全字符串、空值留空的 DataFrame。"""
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        rows = list(records or [])
        df = (pd.DataFrame(rows, columns=list(PAPER_COLUMNS)) if rows
              else pd.DataFrame(columns=list(PAPER_COLUMNS)))
    for col in PAPER_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[list(PAPER_COLUMNS)].fillna("")
    for col in PAPER_COLUMNS:
        df[col] = [_text(v) for v in df[col].tolist()]
    return df


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=list(PAPER_COLUMNS))


# ----------------------------------------------------------------------
# trade_id 自动补全 / 归一 / 校验
# ----------------------------------------------------------------------
class _IdGenerator:
    """根据已有 trade_id 生成下一个 id；纯数字沿用纯数字，否则 T000001 形态。"""

    def __init__(self, ids):
        values = [_text(v) for v in ids]
        values = [v for v in values if v and v != INHERIT]
        self._seq = 0
        for value in values:
            match = re.search(r"(\d+)$", value)
            if match:
                self._seq = max(self._seq, int(match.group(1)))
        self._numeric = bool(values) and all(v.isdigit() for v in values)

    def next(self) -> str:
        self._seq += 1
        return str(self._seq) if self._numeric else f"T{self._seq:06d}"


def next_trade_id(ids) -> str:
    """返回在已有 id 基础上下一个可用的 trade_id。"""
    return _IdGenerator(ids).next()


def assign_trade_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """补全缺失的 trade_id，返回 (新 DataFrame, 新分配个数)。

    - 已有非空 trade_id 保持不变；
    - 买入行（buy_date != "-"）trade_id 为空：分配新 id；
    - 后续卖出行（buy_date == "-"）trade_id 为空：沿用上一行 trade_id。
    """
    frame = _records_frame(df)
    rows = frame.to_dict("records")
    generator = _IdGenerator(row["trade_id"] for row in rows)
    assigned = 0
    previous_tid = ""
    for row in rows:
        tid = _text(row.get("trade_id"))
        continuation = _text(row.get("buy_date")) == INHERIT
        if not tid or tid == INHERIT:
            if continuation and previous_tid:
                tid = previous_tid
            else:
                tid = generator.next()
                assigned += 1
        row["trade_id"] = tid
        previous_tid = tid
    return _records_frame(rows), assigned


def normalize_records(df: pd.DataFrame) -> pd.DataFrame:
    """归一代码 / 日期 / 买入理由（不改动 "-" 继承占位）。"""
    frame = _records_frame(df)
    rows = frame.to_dict("records")
    for row in rows:
        if row["code"] and row["code"] != INHERIT:
            row["code"] = normalize_code(row["code"])
        for col in ("buy_date", "sell_date"):
            if row[col] and row[col] != INHERIT:
                row[col] = _normalize_date(row[col])
        if row["buy_reason"] and row["buy_reason"] != INHERIT:
            row["buy_reason"] = normalize_buy_reason(row["buy_reason"])
        # 旧记录缺少 current_price：卖出行回填为卖出成交价
        if row["sell_date"] and not row["current_price"]:
            row["current_price"] = row["sell_price"]
    return _records_frame(rows)


def validate_records(df: pd.DataFrame) -> list[str]:
    """校验记录，返回错误说明列表（空列表表示通过）。"""
    frame = normalize_records(df)
    rows = frame.to_dict("records")
    errors: list[str] = []
    trades: dict[str, dict] = {}

    for line_no, row in enumerate(rows, start=2):
        tid = row["trade_id"]
        if not tid or tid == INHERIT:
            errors.append(f"第 {line_no} 行 trade_id 为空")
        continuation = row["buy_date"] == INHERIT
        if not continuation:
            if not row["code"] or row["code"] == INHERIT:
                errors.append(f"第 {line_no} 行缺少 code")
            elif not _CODE_RE.match(row["code"]):
                errors.append(f"第 {line_no} 行 code 格式应为 688001.SH: {row['code']}")
            if not _is_date(row["buy_date"]):
                errors.append(f"第 {line_no} 行 buy_date 应为 YYYY-MM-DD: {row['buy_date']}")
            buy_price = _to_float(row["buy_price"])
            buy_shares = _to_int(row["buy_shares"])
            if buy_price is None or buy_price <= 0:
                errors.append(f"第 {line_no} 行 buy_price 必须为正数")
            if buy_shares is None or buy_shares <= 0:
                errors.append(f"第 {line_no} 行 buy_shares 必须为正整数")
            if not row["buy_reason"]:
                errors.append(f"第 {line_no} 行缺少 buy_reason")
            if row["buy_conf"] not in ("", INHERIT):
                conf = _to_float(row["buy_conf"])
                if conf is None or not 0.0 <= conf <= 1.0:
                    errors.append(f"第 {line_no} 行 buy_conf 必须在 [0, 1]")
            if tid in trades:
                errors.append(f"第 {line_no} 行 trade_id={tid} 存在重复买入行")
            else:
                trades[tid] = {"buy_shares": buy_shares or 0, "sell_total": 0,
                               "next_seq": 1}
        elif tid not in trades:
            errors.append(
                f"第 {line_no} 行 buy_date=- 但上方没有同 trade_id 的买入行")

        sell_date = row["sell_date"]
        sell_related = ("sell_seq", "sell_price", "sell_shares",
                        "sell_reason", "sell_conf")
        has_sell_value = any(row[c] for c in sell_related)
        if sell_date:
            if not _is_date(sell_date):
                errors.append(f"第 {line_no} 行 sell_date 应为 YYYY-MM-DD: {sell_date}")
            seq = _to_int(row["sell_seq"])
            if seq is None or seq <= 0:
                errors.append(f"第 {line_no} 行 sell_seq 必须为正整数")
            sell_price = _to_float(row["sell_price"])
            sell_shares = _to_int(row["sell_shares"])
            if sell_price is None or sell_price <= 0:
                errors.append(f"第 {line_no} 行 sell_price 必须为正数")
            if sell_shares is None or sell_shares <= 0:
                errors.append(f"第 {line_no} 行 sell_shares 必须为正整数")
            if not row["sell_reason"]:
                errors.append(f"第 {line_no} 行缺少 sell_reason")
            else:
                base, level = split_sell_reason(row["sell_reason"])
                if base not in SELL_REASONS:
                    errors.append(
                        f"第 {line_no} 行 sell_reason 未知: {row['sell_reason']}")
                if base == REASON_MAX_DD and level is None:
                    errors.append(
                        f"第 {line_no} 行最大回落 sell_reason 应带档位值（如 max_drawdown:-10）")
            if row["sell_conf"]:
                conf = _to_float(row["sell_conf"])
                if conf is None or not 0.0 <= conf <= 1.0:
                    errors.append(f"第 {line_no} 行 sell_conf 必须在 [0, 1]")
            if tid in trades:
                if seq is not None and seq != trades[tid]["next_seq"]:
                    errors.append(
                        f"第 {line_no} 行 trade_id={tid} sell_seq 应为 "
                        f"{trades[tid]['next_seq']}，当前 {seq}")
                trades[tid]["next_seq"] = (seq or trades[tid]["next_seq"]) + 1
                trades[tid]["sell_total"] += sell_shares or 0
        elif has_sell_value:
            errors.append(f"第 {line_no} 行有卖出字段但 sell_date 为空")

        for col in ("remain_shares", "high_price", "current_price",
                    "hold_days", "profit"):
            value = row[col]
            if not value or value == INHERIT:
                continue
            number = _to_float(value)
            if number is None:
                errors.append(f"第 {line_no} 行 {col} 不是数字: {value}")
            elif col in ("remain_shares", "hold_days") and number < 0:
                errors.append(f"第 {line_no} 行 {col} 不能为负数")
            elif col == "hold_days" and number < 1:
                errors.append(f"第 {line_no} 行 hold_days 必须 >= 1")

    for tid, info in trades.items():
        if info["sell_total"] > info["buy_shares"]:
            errors.append(
                f"trade_id={tid} 卖出合计 {info['sell_total']} 超过买入 "
                f"{info['buy_shares']}")
    return errors


# ----------------------------------------------------------------------
# 从回测结果生成记录
# ----------------------------------------------------------------------
def _high_between(st, start_date: str, end_date: str) -> float | None:
    """买入日至卖出日（含两端）的 share 最高价最大值；缺数据返回 None。"""
    if st is None:
        return None
    start = st.pos.get(start_date)
    if start is None:
        return None
    end = st.pos.get(end_date)
    if end is None:
        earlier = [i for i, d in enumerate(st.dates) if d <= end_date]
        if not earlier:
            return None
        end = max(earlier)
    if end < start:
        return None
    values = [v for v in st.high[start:end + 1]
              if v is not None and isinstance(v, (int, float))
              and math.isfinite(v)]
    return max(values) if values else None


def _close_on_or_before(st, date: str) -> float | None:
    """date（含）之前最近一个交易日的收盘价；缺数据返回 None。"""
    if st is None:
        return None
    end = st.pos.get(date)
    if end is None:
        earlier = [i for i, d in enumerate(st.dates) if d <= date]
        if not earlier:
            return None
        end = earlier[-1]
    for i in range(end, -1, -1):
        value = st.close[i]
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
    return None


def _apply_float_profit(row: dict) -> None:
    """尚未卖出的行（sell_date 为空）按 current_price 记浮盈。

    卖出行（含部分卖出后仍持仓的行）保持已实现的单次卖出盈亏。
    """
    if _text(row.get("sell_date")):
        return
    buy_price = _to_float(row.get("buy_price"))
    current_price = _to_float(row.get("current_price"))
    remain = _to_int(row.get("remain_shares"))
    if buy_price is None or current_price is None:
        return
    if remain is None or remain <= 0:
        return
    row["profit"] = _fmt_num((current_price - buy_price) * remain)


def _hold_days(date_pos: dict[str, int], buy_date: str,
               end_date: str) -> int | None:
    if buy_date not in date_pos or end_date not in date_pos:
        return None
    return date_pos[end_date] - date_pos[buy_date] + 1


def result_to_records(result, market: dict | None = None) -> list[dict]:
    """把 BacktestResult 转成实盘交易记录行（每笔买入按卖出行展开）。"""
    market = market or {}
    date_pos = {d: i for i, d in enumerate(result.trade_dates or [])}
    buy_fills: dict[int, list] = {}
    sell_fills: dict[int, list] = {}
    for fill in result.fills:
        if fill.side == "B":
            buy_fills.setdefault(fill.trade_id, []).append(fill)
        elif fill.side == "S":
            sell_fills.setdefault(fill.trade_id, []).append(fill)

    rows: list[dict] = []
    last_date = (result.trade_dates[-1] if result.trade_dates
                 else None)
    for index, trade in enumerate(result.trades, start=1):
        try:
            tid = f"T{int(trade.trade_id):06d}"
        except (TypeError, ValueError):
            tid = f"T{index:06d}"
        buy_fill = (buy_fills.get(trade.trade_id) or [None])[0]
        buy_conf = getattr(buy_fill, "conf", None) if buy_fill else None
        code = normalize_code(trade.code)
        st = market.get(trade.src_name)
        sells = sell_fills.get(trade.trade_id, [])
        if not sells:
            high = _high_between(st, trade.buy_date, trade.buy_date)
            current_price = _close_on_or_before(
                st, last_date or trade.buy_date)
            row = {
                "trade_id": tid,
                "code": code,
                "share_name": trade.name,
                "buy_date": _normalize_date(trade.buy_date),
                "buy_price": _fmt_num(trade.buy_price),
                "buy_shares": str(int(trade.shares)),
                "buy_reason": BUY_REASON_AI,
                "buy_conf": _fmt_num(buy_conf),
                "sell_seq": "",
                "sell_date": "",
                "sell_price": "",
                "sell_shares": "",
                "sell_reason": "",
                "sell_conf": "",
                "remain_shares": str(int(trade.shares)),
                "high_price": _fmt_num(high),
                "current_price": _fmt_num(current_price),
                "hold_days": "1" if trade.buy_date in date_pos else "",
                "profit": "",
            }
            _apply_float_profit(row)
            rows.append(row)
            continue

        remaining = int(trade.shares)
        for seq, fill in enumerate(sells, start=1):
            remaining = max(0, remaining - int(fill.shares))
            high = _high_between(st, trade.buy_date, fill.date)
            hold = _hold_days(date_pos, trade.buy_date, fill.date)
            first = seq == 1
            rows.append({
                "trade_id": tid,
                "code": code,
                "share_name": trade.name,
                "buy_date": _normalize_date(trade.buy_date) if first else INHERIT,
                "buy_price": _fmt_num(trade.buy_price) if first else INHERIT,
                "buy_shares": str(int(trade.shares)) if first else INHERIT,
                "buy_reason": BUY_REASON_AI if first else INHERIT,
                "buy_conf": _fmt_num(buy_conf) if first else INHERIT,
                "sell_seq": str(seq),
                "sell_date": _normalize_date(fill.date),
                "sell_price": _fmt_num(fill.price),
                "sell_shares": str(int(fill.shares)),
                "sell_reason": format_sell_reason(
                    fill.reason, getattr(fill, "reason_value", None)),
                "sell_conf": _fmt_num(getattr(fill, "conf", None)),
                "remain_shares": str(remaining),
                "high_price": _fmt_num(high),
                "current_price": _fmt_num(fill.price),
                "hold_days": str(hold) if hold is not None else "",
                "profit": _fmt_num((fill.price - trade.buy_price) * fill.shares),
            })
    return rows


# ----------------------------------------------------------------------
# 分文件写入 / 读取
# ----------------------------------------------------------------------
def _group_rows_by_trade(df: pd.DataFrame) -> list[list[dict]]:
    """按 trade_id 分组（保持首次出现顺序，同 trade 行放一起）。"""
    rows = df.to_dict("records")
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in rows:
        tid = row["trade_id"]
        if tid not in groups:
            groups[tid] = []
            order.append(tid)
        groups[tid].append(row)
    return [groups[tid] for tid in order]


def _partition_groups(groups: list[list[dict]],
                      max_buys: int) -> list[list[dict]]:
    """按买入笔数限制切分文件；同一 trade 的所有行始终在同一份。"""
    parts: list[list[dict]] = []
    current: list[dict] = []
    buys = 0
    for group in groups:
        if current and buys >= max_buys:
            parts.append(current)
            current = []
            buys = 0
        current.extend(group)
        buys += 1
    if current:
        parts.append(current)
    return parts


def save_records(records, paper_dir, model_name: str,
                 max_buys: int = MAX_BUYS_PER_FILE,
                 overwrite: bool = False) -> list[Path]:
    """保存记录到 paper_path，按最多 max_buys 笔买入分文件。

    overwrite=True 时会删除该模型多余的旧分片文件（只影响本模型文件）。
    返回写入的文件路径列表。
    """
    max_buys = int(max_buys)
    if max_buys < 1:
        raise ValueError("max_buys 必须 >= 1")
    frame = normalize_records(_records_frame(records))
    frame, _ = assign_trade_ids(frame)
    groups = _group_rows_by_trade(frame)
    parts = _partition_groups(groups, max_buys)

    directory = Path(paper_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for part_no, rows in enumerate(parts, start=1):
        path = record_file_path(directory, model_name, part_no)
        _records_frame(rows).to_csv(path, index=False, encoding="utf-8-sig")
        written.append(path)

    if overwrite:
        keep = {p.resolve() for p in written}
        for _, path in list_record_files(directory, model_name):
            if path.resolve() not in keep:
                try:
                    path.unlink()
                except OSError as exc:  # noqa: BLE001
                    logging.warning("删除旧分片失败 %s: %s", path, exc)
    return written


def load_records(paper_dir, model_name: str) -> pd.DataFrame:
    """读取某模型的全部记录分片，归一列并自动补全 trade_id（不写回）。"""
    ledger = PaperLedger(paper_dir, model_name)
    return ledger.to_frame()


def export_result_records(result, market: dict | None, paper_dir,
                          model_name: str,
                          max_buys: int = MAX_BUYS_PER_FILE) -> list[Path]:
    """把回测结果按实盘交易记录格式导出（会覆盖该模型已有文件）。"""
    rows = result_to_records(result, market)
    return save_records(rows, paper_dir, model_name, max_buys=max_buys,
                        overwrite=True)


# ----------------------------------------------------------------------
# 实盘台账：追加买入 / 卖出、每日更新快照、保存
# ----------------------------------------------------------------------
class PaperLedger:
    """实盘每笔交易记录台账（按模型维护，内存加载后可追加 / 更新 / 保存）。"""

    def __init__(self, paper_dir, model_name: str,
                 max_buys: int = MAX_BUYS_PER_FILE):
        self.paper_dir = Path(paper_dir).expanduser()
        self.model_name = str(model_name)
        self.max_buys = int(max_buys)
        if self.max_buys < 1:
            raise ValueError("max_buys 必须 >= 1")
        self.parts: dict[int, list[dict]] = {}
        self.assigned_ids = 0
        self.load()

    # ------------------------------------------------------------------
    def load(self) -> None:
        files = list_record_files(self.paper_dir, self.model_name)
        self.parts = {}
        all_rows: list[dict] = []
        counts: dict[int, int] = {}
        for part, path in files:
            rows = _read_csv(path).to_dict("records")
            self.parts[part] = rows
            counts[part] = len(rows)
            all_rows.extend(rows)
        if not all_rows:
            self.assigned_ids = 0
            return
        frame = normalize_records(_records_frame(all_rows))
        frame, assigned = assign_trade_ids(frame)
        self.assigned_ids = assigned
        cursor = 0
        for part in sorted(self.parts):
            count = counts[part]
            self.parts[part] = frame.iloc[cursor:cursor + count].to_dict("records")
            cursor += count

    # ------------------------------------------------------------------
    def all_rows(self) -> list[dict]:
        rows: list[dict] = []
        for part in sorted(self.parts):
            rows.extend(self.parts[part])
        return rows

    def to_frame(self) -> pd.DataFrame:
        return _records_frame(self.all_rows())

    def validate(self) -> list[str]:
        return validate_records(self.to_frame())

    def _new_trade_id(self) -> str:
        return next_trade_id(row["trade_id"] for row in self.all_rows())

    def _count_buys(self, part: int) -> int:
        rows = self.parts.get(part, [])
        return len({row["trade_id"] for row in rows
                    if row["buy_date"] != INHERIT and row["trade_id"]})

    def _target_part_for_new_buy(self) -> int:
        if not self.parts:
            return 1
        last = max(self.parts)
        if self._count_buys(last) < self.max_buys:
            return last
        return last + 1

    # ------------------------------------------------------------------
    def add_buy(self, code, share_name, buy_date, buy_price, buy_shares,
                buy_reason: str = BUY_REASON_AI, buy_conf=None,
                high_price=None, current_price=None, hold_days=1) -> str:
        """新增一笔买入，返回自动生成的 trade_id。

        current_price 为该行最新价格标记；给了就按它记浮盈（尚无卖出）。
        """
        code_text = normalize_code(code)
        if not _CODE_RE.match(code_text):
            raise ValueError(f"code 格式应为 688001.SH: {code!r}")
        date_text = _normalize_date(buy_date)
        if not _is_date(date_text):
            raise ValueError(f"buy_date 应为 YYYY-MM-DD: {buy_date!r}")
        price = _to_float(buy_price)
        if price is None or price <= 0:
            raise ValueError(f"buy_price 必须为正数: {buy_price!r}")
        shares = _to_int(buy_shares)
        if shares is None or shares <= 0:
            raise ValueError(f"buy_shares 必须为正整数: {buy_shares!r}")
        reason = normalize_buy_reason(buy_reason) or BUY_REASON_AI
        if reason not in (BUY_REASON_AI, BUY_REASON_MANUAL):
            # 允许用户填写其它规则名，但保留非空校验
            if not reason:
                raise ValueError("buy_reason 不能为空")
        if buy_conf is not None and _to_float(buy_conf) is not None:
            conf_value = _to_float(buy_conf)
            if not 0.0 <= conf_value <= 1.0:
                raise ValueError(f"buy_conf 必须在 [0, 1]: {buy_conf!r}")

        tid = self._new_trade_id()
        part = self._target_part_for_new_buy()
        row = {col: "" for col in PAPER_COLUMNS}
        row.update({
            "trade_id": tid,
            "code": code_text,
            "share_name": _text(share_name),
            "buy_date": date_text,
            "buy_price": _fmt_num(price),
            "buy_shares": str(shares),
            "buy_reason": reason,
            "buy_conf": _fmt_num(buy_conf),
            "remain_shares": str(shares),
            "high_price": _fmt_num(high_price),
            "current_price": _fmt_num(current_price),
            "hold_days": str(int(hold_days)) if hold_days is not None else "",
        })
        _apply_float_profit(row)
        self.parts.setdefault(part, []).append(row)
        self.assigned_ids += 1
        return tid

    # ------------------------------------------------------------------
    def _find_trade(self, trade_id: str):
        tid = _text(trade_id)
        for part in sorted(self.parts):
            rows = self.parts[part]
            indexes = [i for i, row in enumerate(rows) if row["trade_id"] == tid]
            if indexes:
                return part, rows, indexes
        raise KeyError(f"未找到 trade_id={tid}")

    def add_sell(self, trade_id, sell_date, sell_price, sell_shares,
                 sell_reason: str, sell_conf=None, high_price=None,
                 hold_days=None, dd_level=None) -> dict:
        """追加一笔卖出；首笔卖出填入买入行，后续卖出在同文件下方插入新行。"""
        tid = _text(trade_id)
        part, rows, indexes = self._find_trade(tid)
        buy_index = next((i for i in indexes
                          if rows[i]["buy_date"] != INHERIT), None)
        if buy_index is None:
            raise ValueError(f"trade_id={tid} 缺少买入行")
        buy_row = rows[buy_index]
        buy_price = _to_float(buy_row["buy_price"])
        buy_shares = _to_int(buy_row["buy_shares"])
        if buy_price is None or buy_shares is None:
            raise ValueError(f"trade_id={tid} 买入行字段不完整")

        date_text = _normalize_date(sell_date)
        if not _is_date(date_text):
            raise ValueError(f"sell_date 应为 YYYY-MM-DD: {sell_date!r}")
        price = _to_float(sell_price)
        if price is None or price <= 0:
            raise ValueError(f"sell_price 必须为正数: {sell_price!r}")
        shares = _to_int(sell_shares)
        if shares is None or shares <= 0:
            raise ValueError(f"sell_shares 必须为正整数: {sell_shares!r}")
        if not _text(sell_reason):
            raise ValueError("sell_reason 不能为空")
        reason_text = format_sell_reason(sell_reason, dd_level)

        sell_indexes = [i for i in indexes if rows[i]["sell_date"]]
        sold_total = sum(_to_int(rows[i]["sell_shares"]) or 0
                         for i in sell_indexes)
        remaining_before = buy_shares - sold_total
        if shares > remaining_before:
            raise ValueError(
                f"trade_id={tid} 卖出 {shares} 超过剩余持仓 {remaining_before}")
        remaining_after = remaining_before - shares
        last_row = rows[sell_indexes[-1]] if sell_indexes else buy_row

        previous_high = _to_float(last_row.get("high_price"))
        given_high = _to_float(high_price)
        if given_high is not None:
            new_high = max(previous_high, given_high) if previous_high is not None else given_high
        else:
            new_high = previous_high
        if hold_days is not None:
            hold_text = str(int(hold_days))
        else:
            hold_text = _text(last_row.get("hold_days"))

        sell_seq = len(sell_indexes) + 1
        profit = (price - buy_price) * shares
        sell_fields = {
            "sell_seq": str(sell_seq),
            "sell_date": date_text,
            "sell_price": _fmt_num(price),
            "sell_shares": str(shares),
            "sell_reason": reason_text,
            "sell_conf": _fmt_num(sell_conf),
            "remain_shares": str(remaining_after),
            "high_price": _fmt_num(new_high),
            "current_price": _fmt_num(price),
            "hold_days": hold_text,
            "profit": _fmt_num(profit),
        }

        if not sell_indexes:
            # 还没有卖出行：首次卖出直接填入买入行（3 次卖出共 3 行）
            updated = dict(buy_row)
            updated.update(sell_fields)
            rows[buy_index] = updated
            return updated

        new_row = {col: "" for col in PAPER_COLUMNS}
        new_row.update({
            "trade_id": tid,
            "code": buy_row["code"],
            "share_name": buy_row["share_name"],
            "buy_date": INHERIT,
            "buy_price": INHERIT,
            "buy_shares": INHERIT,
            "buy_reason": INHERIT,
            "buy_conf": INHERIT,
        })
        new_row.update(sell_fields)
        insert_at = max(indexes) + 1
        rows.insert(insert_at, new_row)
        return new_row

    # ------------------------------------------------------------------
    def update_snapshots(self, date: str, quotes: dict,
                         calendar: list[str] | None = None) -> int:
        """每日更新未清仓交易的快照字段（最新一行的 high/current_price/hold_days）。

        quotes: {code 或 688001.SH: high_price 或
                 {"high": 最高价, "close": 收盘价（或 "收盘价" / "current_price"）}}
            标量只更新 high_price；dict 里给了收盘价时同时刷新 current_price，
            未卖出的行（sell_date 为空）据此重算浮盈 profit。
        calendar: 交易日历（升序），用于计算 hold_days（买入日记为第 1 天）。
        返回更新的交易笔数。
        """
        date_text = _normalize_date(date)
        quote_map: dict[str, float] = {}
        close_map: dict[str, float] = {}
        for key, value in (quotes or {}).items():
            if isinstance(value, dict):
                high = _to_float(value.get("high", value.get("最高价")))
                close = _to_float(value.get("close",
                                            value.get("收盘价",
                                                      value.get("current_price"))))
            else:
                high, close = _to_float(value), None
            if high is not None:
                quote_map[code_key(key)] = high
            if close is not None:
                close_map[code_key(key)] = close
        calendar_pos = ({_normalize_date(d): i for i, d in enumerate(calendar)}
                        if calendar else None)

        updated = 0
        for part in sorted(self.parts):
            rows = self.parts[part]
            groups: dict[str, list[dict]] = {}
            order: list[str] = []
            for row in rows:
                tid = row["trade_id"]
                if tid not in groups:
                    groups[tid] = []
                    order.append(tid)
                groups[tid].append(row)
            for tid in order:
                group = groups[tid]
                buy_row = next((r for r in group
                                if r["buy_date"] != INHERIT), None)
                if buy_row is None:
                    continue
                buy_shares = _to_int(buy_row["buy_shares"]) or 0
                sold_total = sum(_to_int(r["sell_shares"]) or 0
                                 for r in group if r["sell_date"])
                remaining = buy_shares - sold_total
                if remaining <= 0:
                    continue
                last = group[-1]
                last["remain_shares"] = str(remaining)
                key = code_key(buy_row["code"])
                if key in quote_map:
                    previous = _to_float(last.get("high_price"))
                    high = quote_map[key]
                    new_high = max(previous, high) if previous is not None else high
                    last["high_price"] = _fmt_num(new_high)
                if key in close_map:
                    last["current_price"] = _fmt_num(close_map[key])
                    _apply_float_profit(last)
                if calendar_pos and date_text in calendar_pos:
                    buy_date = buy_row["buy_date"]
                    if buy_date in calendar_pos:
                        days = calendar_pos[date_text] - calendar_pos[buy_date] + 1
                        if days >= 1:
                            last["hold_days"] = str(days)
                updated += 1
        return updated

    # ------------------------------------------------------------------
    def save(self) -> list[Path]:
        """写回当前模型的全部分片文件。"""
        self.paper_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for part in sorted(self.parts):
            rows = self.parts[part]
            path = record_file_path(self.paper_dir, self.model_name, part)
            _records_frame(rows).to_csv(path, index=False, encoding="utf-8-sig")
            written.append(path)
        return written
