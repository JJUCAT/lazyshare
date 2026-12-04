# -*- coding: utf-8 -*-
"""按「跳涨 + 涨跌幅利用率」筛选股票，并按成交量排名。

两个跳涨口径：
  open（默认）：开盘高开幅度 = 开盘价 / 前收盘价 - 1 > 阈值
  gap        ：区间跳空 = 今日最低价 / 昨日最高价 - 1 > 阈值（两日价格区间无交集）

筛选条件：
  跳涨幅度 > --min-gap（默认 5%）
  且预处理 CSV 中同日 LU（涨跌幅利用率 = 涨跌幅 / 涨跌停幅度）< --lu-max（默认 1.0）

输入：
  --share        原始日线目录（取开盘/最高/最低/收盘/前收，用于计算跳涨幅度）
  --preprocessed 预处理目录（取 LU / OLU / 成交量 / 行业 / 是否ST）

输出（均写入 test_output）：
  screen_gap_up_<日期>.md  报告（主表 + 各口径 + 被 LU 过滤的对照清单）
  screen_gap_up.log        运行日志（每条命中记录一行）

用法：
    python3 scripts/screen_gap_up.py
    python3 scripts/screen_gap_up.py --date 2026-12-02 --min-gap 5 --lu-max 1.0
    python3 scripts/screen_gap_up.py --mode gap
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_SHARE = Path("/Users/jucat/data/ashare/share")
DEFAULT_PRE = Path("/Users/jucat/data/ashare/preprocessed")
DEFAULT_PREPROCESS_CONFIG = PROJECT_ROOT / "config" / "preprocess.json"
DEFAULT_MAIL_CONFIG = PROJECT_ROOT / "config" / "mail.json"
OUT_DIR = PROJECT_ROOT / "test_output"

_FILE_RE = re.compile(r"^\d{6}[-_]")

RAW_COLS = ("日期", "代码", "名称", "开盘价", "最高价", "最低价", "收盘价", "前收盘价",
            "成交量（股）")
PRE_COLS = ("日期", "股票代码", "股票名称", "行业", "LU", "OLU", "成交量", "M5C", "M21C",
            "M21V", "是否ST")


def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("screen_gap_up")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def read_preprocessed(pre_dir: Path, target: str) -> dict[str, dict]:
    """读取预处理目录中目标日期的行（代码 -> 字段字典）。"""
    out: dict[str, dict] = {}
    for f in sorted(pre_dir.glob("*.csv")):
        try:
            with open(f, "r", encoding="utf-8-sig", newline="") as fh:
                rows = csv.reader(fh)
                header = next(rows, None)
                if not header:
                    continue
                # 只关心最后一行（最新交易日），逐行遍历开销很小
                last = None
                di = header.index("日期") if "日期" in header else 0
                for row in rows:
                    if len(row) > di:
                        last = row
                if last is None or str(last[di]).strip() != target:
                    continue
                rec = dict(zip(header, last))
        except (OSError, ValueError):
            continue
        code = str(rec.get("股票代码", "")).strip().zfill(6)
        if code:
            out[code] = rec
    return out


def _num(value) -> float | None:
    try:
        v = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return v if v == v else None  # 过滤 NaN


def read_raw_latest(raw_dir: Path, target: str, logger: logging.Logger) -> list[dict]:
    """读取原始日线中目标日期与其前一交易日的行情，计算两种跳涨幅度。"""
    items: list[dict] = []
    for f in sorted(raw_dir.glob("*.csv")):
        if not _FILE_RE.match(f.name):
            continue
        try:
            with open(f, "r", encoding="utf-8-sig", newline="") as fh:
                rows = csv.reader(fh)
                header = next(rows, None)
                if not header:
                    continue
                idx = {c: i for i, c in enumerate(header)}
                need = ("日期", "代码", "名称", "开盘价", "最高价", "最低价", "收盘价", "前收盘价")
                if any(c not in idx for c in need):
                    continue
                prev = last = None
                for row in rows:
                    if len(row) <= idx["收盘价"]:
                        continue
                    prev, last = last, row
        except OSError:
            logger.warning("读取失败：%s", f.name)
            continue
        if last is None or prev is None:
            continue
        if str(last[idx["日期"]]).strip() != target:
            continue
        o = _num(last[idx["开盘价"]])
        hi = _num(last[idx["最高价"]])
        lo = _num(last[idx["最低价"]])
        c = _num(last[idx["收盘价"]])
        pc = _num(last[idx["前收盘价"]])
        hp = _num(prev[idx["最高价"]])
        if None in (o, hi, lo, c, pc, hp) or pc <= 0 or hp <= 0:
            continue
        items.append({
            "code": str(last[idx["代码"]]).strip().zfill(6),
            "name": str(last[idx["名称"]]).strip(),
            "open": o,
            "high": hi,
            "low": lo,
            "close": c,
            "prev_close": pc,
            "prev_high": hp,
            "gap_open": (o / pc - 1.0) * 100.0,      # 开盘高开幅度
            "gap_quote": (lo / hp - 1.0) * 100.0,    # 区间跳空幅度（今低 vs 昨高）
            "chg": (c / pc - 1.0) * 100.0,           # 当日涨跌幅
        })
    return items


def merge(items: list[dict], pre: dict[str, dict]) -> list[dict]:
    """把预处理字段合并到原始行情记录。"""
    for it in items:
        p = pre.get(it["code"], {})
        it["lu"] = _num(p.get("LU"))
        it["olu"] = _num(p.get("OLU"))
        it["volume"] = _num(p.get("成交量"))
        it["m5c"] = _num(p.get("M5C"))
        it["m21c"] = _num(p.get("M21C"))
        it["m21v"] = _num(p.get("M21V"))
        it["industry"] = str(p.get("行业", "")).strip()
        it["is_st"] = str(p.get("是否ST", "")).strip()
        it["pre_name"] = str(p.get("股票名称", "")).strip()
    return items


def fmt(v, nd: int = 2) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def screen(items: list[dict], key: str, min_gap: float, lu_max: float) -> tuple[list[dict], list[dict]]:
    """返回 (命中, 仅因 LU 被剔除)。"""
    hit: list[dict] = []
    dropped: list[dict] = []
    for it in items:
        gap = it.get(key)
        lu = it.get("lu")
        if gap is None or gap <= min_gap:
            continue
        if lu is None:
            dropped.append(it)          # LU 缺失（新股/数据不足）
            continue
        if lu < lu_max:
            hit.append(it)
        else:
            dropped.append(it)
    hit.sort(key=lambda x: (x.get("volume") or 0.0), reverse=True)
    dropped.sort(key=lambda x: (x.get("volume") or 0.0), reverse=True)
    return hit, dropped


def table(rows: list[dict], gap_key: str, gap_label: str, limit: int | None = None) -> list[str]:
    lines = [
        f"| 排名 | 代码 | 名称 | 行业 | {gap_label}% | 开盘% | 收盘% | LU | OLU | "
        "成交量(万股) | 量比 | M5C | M21C | ST |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows[: limit] if limit else rows, 1):
        vol = r.get("volume")
        m21v = r.get("m21v")
        ratio = (vol / m21v) if (vol is not None and m21v) else None
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                i, r["code"], r.get("pre_name") or r["name"], r.get("industry", ""),
                fmt(r.get(gap_key)), fmt(r.get("gap_open")), fmt(r.get("chg")),
                fmt(r.get("lu"), 3), fmt(r.get("olu"), 3),
                fmt(None if vol is None else vol / 1e4, 1), fmt(ratio, 2),
                fmt(r.get("m5c"), 2), fmt(r.get("m21c"), 2),
                "是" if r.get("is_st") == "是" else "",
            )
        )
    return lines


def top_summary(target: str, label: str, min_gap: float, lu_max: float,
                rows: list[dict], gap_key: str, top: int) -> str:
    """生成 Top-N 纯文本摘要（邮件正文用）。"""
    head = f"【lazyshare】跳涨筛选 Top{top}（{target}）"
    cond = f"条件：{label} > {min_gap:g}% 且 LU < {lu_max:g}，按成交量降序"
    lines = [head, cond, ""]
    for i, r in enumerate(rows[:top], 1):
        vol = r.get("volume")
        vol_txt = f"{vol / 1e4:,.1f}万股" if vol is not None else "-"
        lu = r.get("lu")
        lu_txt = f"{lu:.3f}" if lu is not None else "-"
        lines.append(
            f"{i:>2}. {r['code']} {r.get('pre_name') or r['name']}"
            f"（{r.get('industry') or '-'}）"
            f" {label}{r.get(gap_key, 0.0):.2f}% 收盘{r.get('chg', 0.0):.2f}%"
            f" LU={lu_txt} 成交量{vol_txt}"
        )
    if not rows:
        lines.append("（无符合条件的股票）")
    return "\n".join(lines)


def send_mail_report(mail_config: Path, title: str, body: str,
                     logger: logging.Logger, dry_run: bool = False,
                     retries: int = 3, delay: float = 3.0) -> None:
    """复用 src/mail 发送纯文本报告（失败自动重试，供无人值守定时任务使用）。

    SMTP 偶发 read timeout 会导致当天漏发，因此默认重试 3 次、间隔 3 秒。
    """
    if dry_run:
        logger.info("[dry-run] 邮件标题：%s", title)
        logger.info("[dry-run] 正文：\n%s", body)
        return
    import time

    from src.mail.config import load_config as load_mail_config
    from src.mail.sender import build_body, send_mail

    mail_cfg = load_mail_config(mail_config)
    text, html = build_body(body)
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            send_mail(mail_cfg["smtp"], title, text, html, mail_cfg["mails"])
            logger.info("邮件已发送到 %d 个邮箱：%s（第 %d 次尝试）",
                        len(mail_cfg["mails"]), mail_cfg["mails"], attempt)
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning("邮件发送失败（第 %d/%d 次）：%s", attempt, retries, exc)
            if attempt < retries:
                time.sleep(delay)
    if last_exc is not None:
        raise last_exc


def main() -> int:
    parser = argparse.ArgumentParser(description="跳涨 + LU 筛选（按成交量排名）")
    parser.add_argument("--share", default=str(DEFAULT_SHARE))
    parser.add_argument("--preprocessed", default=str(DEFAULT_PRE))
    parser.add_argument("--config", default=str(DEFAULT_PREPROCESS_CONFIG),
                        help="预处理配置文件（读取 raw_data / preprocessed_data，默认 config/preprocess.json）")
    parser.add_argument("--date", default=None, help="目标交易日（默认原始数据最新交易日）")
    parser.add_argument("--min-gap", type=float, default=5.0, help="跳涨幅度阈值%%（严格大于）")
    parser.add_argument("--lu-max", type=float, default=1.0, help="LU 上限（严格小于）")
    parser.add_argument("--mode", choices=["open", "gap", "both"], default="both",
                        help="主口径：open=开盘高开，gap=区间跳空，both=两者都输出（默认）")
    parser.add_argument("--top", type=int, default=10, help="Top-N 摘要与邮件中的股票数量（默认 10）")
    parser.add_argument("--top-out", default=None,
                        help="Top-N 纯文本摘要输出路径（默认 test_output/screen_gap_up_top<N>.txt）")
    parser.add_argument("--mail", action="store_true",
                        help="把 Top-N 摘要作为邮件正文发送（需配合 --mail-config）")
    parser.add_argument("--mail-config", default=str(DEFAULT_MAIL_CONFIG))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    # 优先使用配置文件中的目录（与 preprocess 步骤保持一致）
    cfg_path = Path(args.config)
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        if cfg.get("raw_data"):
            args.share = str(cfg["raw_data"])
        if cfg.get("preprocessed_data"):
            args.preprocessed = str(cfg["preprocessed_data"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "screen_gap_up.log"
    logger = setup_logging(log_path)

    raw_dir = Path(args.share)
    pre_dir = Path(args.preprocessed)
    if not raw_dir.exists() or not pre_dir.exists():
        logger.error("目录不存在：share=%s preprocessed=%s", raw_dir, pre_dir)
        return 1

    # 目标日期：默认取原始数据中出现次数最多的最大日期
    if args.date:
        target = args.date
    else:
        dates: dict[str, int] = {}
        for p in raw_dir.glob("*.csv"):
            name = p.name
            if not _FILE_RE.match(name):
                continue
            try:
                with open(p, "r", encoding="utf-8-sig", newline="") as fh:
                    rows = csv.reader(fh)
                    next(rows, None)
                    last = None
                    for row in rows:
                        last = row
            except OSError:
                continue
            if last:
                d = str(last[0]).strip()
                if len(d) == 10:
                    dates[d] = dates.get(d, 0) + 1
        if not dates:
            logger.error("未能从原始数据判断交易日")
            return 1
        # 取覆盖股票数最多且最新的日期
        target = max(dates.items(), key=lambda kv: (kv[1], kv[0]))[0]

    logger.info("目标交易日：%s", target)
    logger.info("筛选条件：跳涨 > %.2f%%，LU < %.3f", args.min_gap, args.lu_max)

    pre = read_preprocessed(pre_dir, target)
    logger.info("预处理目录中该交易日记录数：%d", len(pre))

    items = merge(read_raw_latest(raw_dir, target, logger), pre)
    logger.info("原始目录中该交易日行情记录数：%d", len(items))

    report: list[str] = [
        f"# 跳涨 > {args.min_gap:g}% 且 LU < {args.lu_max:g} 的股票（{target}）",
        "",
        f"- 数据源：原始行情 `{raw_dir}`，指标 `{pre_dir}`",
        f"- 跳涨口径：open = 开盘高开（开盘/前收-1）；gap = 区间跳空（今低/昨高-1）",
        f"- LU = (收盘-前收)/(涨跌停幅度×前收)，涨停时约为 1.0",
        f"- 排序：成交量降序；量比 = 当日成交量 / M21V（21 日均量）",
        f"- 日志：`{log_path}`",
        "",
    ]

    modes = ["open", "gap"] if args.mode == "both" else [args.mode]
    gap_labels = {"open": "高开", "gap": "跳空"}
    gap_keys = {"open": "gap_open", "gap": "gap_quote"}

    primary_hit: list[dict] = []
    primary_key = gap_keys[modes[0]]
    primary_label = gap_labels[modes[0]]

    for mode in modes:
        key = gap_keys[mode]
        hit, dropped = screen(items, key, args.min_gap, args.lu_max)
        if not primary_hit and mode == modes[0]:
            primary_hit = hit
        logger.info("[%s] 跳涨命中：%d 只（因 LU 或缺失被剔除 %d 只）",
                    gap_labels[mode], len(hit), len(dropped))
        report.append(f"## {'主表' if mode == modes[0] else '附表'}：{gap_labels[mode]}口径命中 {len(hit)} 只")
        report.append("")
        if hit:
            report += table(hit, key, gap_labels[mode])
        else:
            report.append("_无符合条件的股票_")
        report.append("")
        if dropped:
            report.append(f"### 对照：{gap_labels[mode]} > {args.min_gap:g}% 但 LU ≥ {args.lu_max:g}%（或缺失）")
            report.append("")
            report += table(dropped, key, gap_labels[mode], limit=30)
            report.append("")
        for r in hit:
            logger.info("[%s] %s %s 缺口%.2f%% 开盘%.2f%% 收盘%.2f%% LU=%.3f 量=%d",
                        gap_labels[mode], r["code"], r.get("pre_name") or r["name"],
                        r[key], r["gap_open"], r["chg"],
                        r["lu"], int(r.get("volume") or 0))

    md_path = out_dir / f"screen_gap_up_{target}.md"
    md_path.write_text("\n".join(report), encoding="utf-8")
    logger.info("报告已写入：%s", md_path)

    # Top-N 纯文本摘要（邮件正文）：主口径，按成交量降序取前 N
    summary = top_summary(target, primary_label, args.min_gap, args.lu_max,
                         primary_hit, primary_key, args.top)
    top_path = Path(args.top_out) if args.top_out else (
        out_dir / f"screen_gap_up_top{args.top}.txt")
    top_path.parent.mkdir(parents=True, exist_ok=True)
    top_path.write_text(summary + "\n", encoding="utf-8")
    logger.info("Top%d 摘要已写入：%s", args.top, top_path)
    logger.info("Top%d 摘要（%s口径）:\n%s", args.top, primary_label, summary)

    if args.mail:
        title = f"【lazyshare】跳涨筛选 Top{args.top}（{target}）"
        try:
            send_mail_report(Path(args.mail_config), title, summary, logger,
                             dry_run=False)
        except Exception as exc:  # noqa: BLE001
            logger.error("邮件发送失败：%s", exc)
            logger.info("日志已写入：%s", log_path)
            return 1

    logger.info("日志已写入：%s", log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
