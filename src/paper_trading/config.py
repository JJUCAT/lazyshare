# -*- coding: utf-8 -*-
"""模拟盘交易配置：读取 config/paper_trading.json（独立于训练 / 后处理配置）。

字段说明见 paper_trading.md，数值以 config/paper_trading.json 为准：

    buy.cash_pooling                      总资金池（元）；缺省 / null 表示资金无限，不做现金约束
    buy.budget                            单笔买入金额上限（元，按成交价取整手，至少 1 手）
    buy.AI.label / less_confidence / top   买入标签 / 最低置信度 / 全市场按置信度取前 top
    buy.prohibitions.max_price            信号日收盘价 >= max_price 的股票不买
    buy.prohibitions.ST / new             true 表示禁止（解析后改名为 avoid_st / avoid_new）
    sell.timeout                          单笔持仓最多多少个交易日
    sell.max_take_profit / max_stop_loss  最大止盈 / 止损（%，单笔买入价基准，触发清仓）
    sell.max_drawdown                     最大回落阶梯（%，负数、严格递减的数组）：
                                          从持仓期间最高价回落每档卖出一半，最后一档清仓
    sell.AI.label / less_confidence       卖出标签 / 最低置信度
    sell.AI.mount                         卖出仓位占比（按该笔剩余股数，不足 1 手清仓）
    sell.weed_out.hold_days               资金不足时允许淘汰的持仓最少交易日数；缺省关闭淘汰
    record.models / dataset               模型目录 / 切片目录（股票池 + 交易日历）
    record.preprocessed                   预处理目录（逐日连续特征，推理用）
    record.days                           交易区间长度（交易日）
    record.share.path / share.item        原始行情目录（开高低价）/ 导出列
    record.paper_path                     测试（回测）每笔交易记录 CSV 目录
    record.drill_path                     weekday 演习模拟交易目录（含记录 CSV + state JSON）
    output                                记录输出根目录

已废弃字段：sell.window / sell.win_take_profit / sell.win_stop_loss（滑动窗口止盈止损
已由 max_drawdown 阶梯取代）。配置中出现这些字段会直接报错，避免"写了却没生效"。

字段名兼容说明：prohibitions.ST / new 的 true 表示"禁止"，语义与命名相反，
解析后统一改名为 avoid_st / avoid_new，内部不再使用原始键名。
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "paper_trading.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "test_output" / "paper_trading_record"

# 新股判定：上市未满 N 个交易日视为新股（见 paper_trading.md 数据来源第 5 条）
NEW_STOCK_DAYS = 60

# 涨跌停利用率容差：涨停价按分四舍五入后 OLU 未必严格等于 1
LIMIT_TOL = 0.999

# 浮点比较容差（价格 >= max_price 的边界判定）
PRICE_EPS = 1e-6

# 已废弃的卖出字段（滑动窗口止盈止损 → max_drawdown 阶梯）
DEPRECATED_SELL_KEYS = ("window", "win_take_profit", "win_stop_loss")

# 列名常量（preprocessed / share）
DATE_COL = "日期"
CODE_COL = "代码"
NAME_COL = "名称"
OPEN_COL = "开盘价"
HIGH_COL = "最高价"
LOW_COL = "最低价"
CLOSE_COL = "收盘价"
ST_COL = "是否ST"
OLU_COL = "OLU"
INDUSTRY_COL = "所属行业"

# preprocessed 中推理所需的基础列（items 由模型清单决定，见 infer.py）
PREPROCESSED_BASE_COLS = (DATE_COL, CLOSE_COL, ST_COL, OLU_COL)

# 配置文件中的原始键名（prohibitions.ST / new 的 true = 禁止，解析后改名为 avoid_*）
_ST_KEY = "ST"
_NEW_KEY = "new"


def _num(value, name: str, default=None):
    """把配置值转 float；无法转换时抛 ValueError。"""
    if value is None:
        if default is None:
            raise ValueError(f"paper_trading 配置缺少 {name}")
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"paper_trading.{name} 必须是数字，当前 {value!r}") from exc


def _int(value, name: str, default=None) -> int:
    """把配置值转 int（拒绝非整数）。"""
    v = _num(value, name, default)
    if abs(v - round(v)) > 1e-9:
        raise ValueError(f"paper_trading.{name} 必须是整数，当前 {value!r}")
    return int(round(v))


def _bool(value, name: str, default=False) -> bool:
    """解析布尔开关，兼容 true/false 与字符串。"""
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _parse_max_drawdown(value) -> list[float]:
    """解析最大回落阶梯：负数、严格递减（逐级加深）的百分比数组。

    - 缺省 / null / 空数组：关闭阶梯（只剩超时 / 最大止盈止损 / AI 卖出）；
    - 每个元素必须为负数，且必须比前一项更小（-10, -15, -20）；
    - 数组最后一个元素即清仓档。
    """
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"paper_trading.sell.max_drawdown 必须是数组，当前 {value!r}")
    levels: list[float] = []
    for i, raw in enumerate(value):
        level = _num(raw, f"sell.max_drawdown[{i}]")
        if level >= 0:
            raise ValueError(
                f"paper_trading.sell.max_drawdown[{i}] 必须为负数（%），当前 {level}")
        if levels and level >= levels[-1]:
            raise ValueError(
                f"paper_trading.sell.max_drawdown 必须严格递减（逐级加深），"
                f"当前第 {i} 项 {level} 不小于前一项 {levels[-1]}")
        levels.append(level)
    return levels


def _path(value, name: str, default: Path | None = None) -> Path:
    """解析路径（支持 ~ 展开），相对路径按项目根目录解析。"""
    if value is None:
        if default is None:
            raise ValueError(f"paper_trading 配置缺少 {name}")
        return default
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def load_paper_config(config_path: Path = DEFAULT_CONFIG,
                      check_paths: bool = True) -> dict:
    """读取并校验模拟盘配置。

    check_paths=True 时校验 models / dataset / preprocessed / share 目录存在，
    测试用临时目录时可置 False。

    返回 dict：
        buy     : {short_selling, cash_pooling, budget, label, less_confidence,
                   top, max_price, avoid_st, avoid_new, new_days}
        sell    : {timeout, max_take_profit, max_stop_loss, max_drawdown,
                   label, less_confidence, mount, weed_out}
        record  : {models, dataset, preprocessed, days, share_path, share_item,
                   paper_path, drill_path}
        output  : Path（记录输出根目录）
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"模拟盘配置文件不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    buy_raw = cfg.get("buy") or {}
    sell_raw = cfg.get("sell") or {}
    record_raw = cfg.get("record") or {}
    share_raw = record_raw.get("share") or {}

    short_selling = _bool(buy_raw.get("short_selling"), "buy.short_selling", False)
    if short_selling:
        raise NotImplementedError(
            "buy.short_selling=true（做空）尚未实现，目前只支持做多")

    # 总资金池（元）：缺省 / null 时资金无限，不做现金约束（仍不挂 weed_out）
    cash_raw = buy_raw.get("cash_pooling")
    if cash_raw is None:
        cash_pooling = None
    else:
        cash_pooling = _num(cash_raw, "buy.cash_pooling")
        if cash_pooling <= 0:
            raise ValueError(
                f"paper_trading.buy.cash_pooling 必须 > 0，当前 {cash_pooling}")

    # 单笔买入金额上限（元）：缺省 None 时保持一手；按成交价向下取整手，至少 1 手
    budget_raw = buy_raw.get("budget")
    if budget_raw is None:
        budget = None
    else:
        budget = _num(budget_raw, "buy.budget")
        if budget <= 0:
            raise ValueError(
                f"paper_trading.buy.budget 必须 > 0，当前 {budget}")

    buy_ai = buy_raw.get("AI") or {}
    buy_label = str(buy_ai.get("label") or "B").strip()
    buy_conf = _num(buy_ai.get("less_confidence"), "buy.AI.less_confidence", 1.0)
    if not 0.0 <= buy_conf <= 1.0:
        raise ValueError(
            f"paper_trading.buy.AI.less_confidence 必须在 [0, 1]，当前 {buy_conf}")
    top = _int(buy_ai.get("top"), "buy.AI.top", 1)
    if top < 1:
        raise ValueError(f"paper_trading.buy.AI.top 必须 >= 1，当前 {top}")

    prohibitions = buy_raw.get("prohibitions") or {}
    max_price = _num(prohibitions.get("max_price"),
                     "buy.prohibitions.max_price", float("inf"))
    if max_price <= 0:
        raise ValueError(
            f"paper_trading.buy.prohibitions.max_price 必须 > 0，当前 {max_price}")
    avoid_st = _bool(prohibitions.get(_ST_KEY), "buy.prohibitions.ST", True)
    avoid_new = _bool(prohibitions.get(_NEW_KEY), "buy.prohibitions.new", True)

    timeout = _int(sell_raw.get("timeout"), "sell.timeout", 1)
    if timeout < 1:
        raise ValueError(f"paper_trading.sell.timeout 必须 >= 1，当前 {timeout}")

    # 滑动窗口止盈止损已移除（改为 max_drawdown 阶梯）：旧字段出现即报错，
    # 避免用户以为配置仍生效却没有任何卖出动作
    for key in DEPRECATED_SELL_KEYS:
        if key in sell_raw:
            raise ValueError(
                f"paper_trading.sell.{key} 已废弃（滑动窗口止盈止损已移除），"
                "请改用 paper_trading.sell.max_drawdown（负数、严格递减的数组）")

    max_tp = _num(sell_raw.get("max_take_profit"), "sell.max_take_profit", 100.0)
    if max_tp <= 0:
        raise ValueError(
            f"paper_trading.sell.max_take_profit 必须为正数（%），当前 {max_tp}")
    max_sl = _num(sell_raw.get("max_stop_loss"), "sell.max_stop_loss", -100.0)
    if max_sl >= 0:
        raise ValueError(
            f"paper_trading.sell.max_stop_loss 必须为负数（%），当前 {max_sl}")

    max_drawdown = _parse_max_drawdown(sell_raw.get("max_drawdown"))

    sell_ai = sell_raw.get("AI") or {}
    sell_label = str(sell_ai.get("label") or "T").strip()
    sell_conf = _num(sell_ai.get("less_confidence"), "sell.AI.less_confidence", 1.0)
    if not 0.0 <= sell_conf <= 1.0:
        raise ValueError(
            f"paper_trading.sell.AI.less_confidence 必须在 [0, 1]，当前 {sell_conf}")
    mount = _num(sell_ai.get("mount"), "sell.AI.mount", 1.0)
    if not 0.0 < mount <= 1.0:
        raise ValueError(
            f"paper_trading.sell.AI.mount 必须在 (0, 1]，当前 {mount}")

    # 资金不足淘汰规则：sell.weed_out.hold_days 缺省 / null 表示关闭淘汰
    weed_raw = sell_raw.get("weed_out")
    weed_hold_days = None
    if weed_raw is not None:
        if not isinstance(weed_raw, dict):
            raise ValueError(
                f"paper_trading.sell.weed_out 必须是对象，当前 {weed_raw!r}")
        if weed_raw.get("hold_days") is not None:
            weed_hold_days = _int(weed_raw.get("hold_days"),
                                  "sell.weed_out.hold_days")
            if weed_hold_days < 1:
                raise ValueError(
                    "paper_trading.sell.weed_out.hold_days 必须 >= 1，"
                    f"当前 {weed_hold_days}")

    days = _int(record_raw.get("days"), "record.days", 90)
    if days < 1:
        raise ValueError(f"paper_trading.record.days 必须 >= 1，当前 {days}")

    models = _path(record_raw.get("models"), "record.models", PROJECT_ROOT / "models")
    dataset = _path(record_raw.get("dataset"), "record.dataset")
    preprocessed = _path(record_raw.get("preprocessed"), "record.preprocessed")
    share_path = _path(share_raw.get("path"), "record.share.path")
    share_item = [str(c) for c in (share_raw.get("item") or [])]
    # 测试（回测）每笔交易记录目录：不存在时由记录模块按需创建
    paper_path = _path(record_raw.get("paper_path"), "record.paper_path",
                       PROJECT_ROOT / "paper_path")
    # weekday 演习模拟交易目录：保存交易记录 CSV 与 pending/state JSON
    drill_path = _path(record_raw.get("drill_path"), "record.drill_path",
                       PROJECT_ROOT / "drill_path")

    output = _path(cfg.get("output"), "output", DEFAULT_OUTPUT)

    if check_paths:
        for name, p in (("record.models", models),
                        ("record.dataset", dataset),
                        ("record.preprocessed", preprocessed),
                        ("record.share.path", share_path)):
            if not p.exists():
                raise FileNotFoundError(f"paper_trading.{name} 目录不存在: {p}")

    return {
        "buy": {
            "short_selling": False,
            "cash_pooling": cash_pooling,
            "budget": budget,
            "label": buy_label,
            "less_confidence": buy_conf,
            "top": top,
            "max_price": max_price,
            "avoid_st": avoid_st,
            "avoid_new": avoid_new,
            "new_days": NEW_STOCK_DAYS,
        },
        "sell": {
            "timeout": timeout,
            "max_take_profit": max_tp,
            "max_stop_loss": max_sl,
            "max_drawdown": max_drawdown,
            "label": sell_label,
            "less_confidence": sell_conf,
            "mount": mount,
            "weed_out": {"hold_days": weed_hold_days},
        },
        "record": {
            "models": models,
            "dataset": dataset,
            "preprocessed": preprocessed,
            "days": days,
            "share_path": share_path,
            "share_item": share_item,
            "paper_path": paper_path,
            "drill_path": drill_path,
        },
        "output": output,
    }
