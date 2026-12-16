# -*- coding: utf-8 -*-
"""股票分类预测。

从 data_source（预处理数据）对每只股票取最新 seq_len 天数据，用最新训练模型
预测最新一天的标签（T / B / N），只看 T / B，剔除退市/ST 股后，分别列出
置信度前 10 的 T 标签股票和 B 标签股票（按置信度从高到低）保存结果，
并按配置统计大盘 / 热门行业 / 热门票行情概况一并写入预测日志。

流程（见 prediction_plan.md）：
1. 在 test_output 创建 pred-<date> 目录（date 为当前日期）
2. 读取 config/classify_train.json
3. 遍历 data_source，切片最新 seq_len 天数据保存到 pred-<date>/dataset
   （切片后比对 share 最新交易日：preprocessed 滞后时在报告顶部标注
    "数据状态: 滞后 N 个交易日"，提示先跑 scripts/preprocess.py --update
    再重跑推理，避免用滞后一天的窗口 / 标签锚点做决策）
4. 用最新模型推理，仅分类最新一天的标签
5. 分类结果只看 T / B，剔除退市/ST 股，分别列出置信度前 10 的 T 标签股票
   和 B 标签股票，及其置信度，按置信度从高到低保存到 pred-<date>/prediction.log
6. 按 config/classify_train.json 的 weather 配置统计大盘 / 热门行业 / 热门票
   行情概况，追加到 pred-<date>/prediction.log
7. 读取 config/watch.json，把关注名单内股票的标签 / 置信度追加到同一报告
   （邮件正文即报告原文，故该内容随邮件一并发送）

用法（需在 tsai conda 环境运行）：
    python3 scripts/prediction.py [--config config/classify_train.json]
                                  [--model models/xxx.pkl] [--date YYYYMMDD]
                                  [--watch config/watch.json] [-v]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.prediction.watch import DEFAULT_WATCH, build_watch_lines
from src.prediction.weather import (
    build_weather_lines_from_file,
    get_weather_path,
    load_weather_table,
)
from src.train.data import DATE_COL, DEFAULT_CONFIG, load_config
from src.train.norm import apply_batch_tfms

CODE_COL = "股票代码"
NAME_COL = "股票名称"
# 最新数据早于全局最新交易日 N 天以上，视为已退市 / 长期停牌，予以剔除
STALE_DAYS = 30
# 全量预测信号文件（供 weekday 的 drill 演习读取，prediction.log 只有 top10）
PREDICTIONS_FILE = "predictions.csv"
PREDICTION_COLUMNS = ["src_name", "code", "name", "pred", "conf", "date", "model"]


def load_learner(model_path: Path):
    """加载 tsai 导出模型（需在 tsai conda 环境运行）。"""
    from tsai.inference import load_learner as _load_learner
    return _load_learner(model_path)


def model_forward(learn, windows: np.ndarray, batch_tfms=None) -> np.ndarray:
    """对模型 forward，返回 softmax 概率 (n, n_classes)，列序 = 训练时 classes。

    batch_tfms 必须与训练时一致：TSStandardize 注册在 DataLoader 的 after_batch
    管线里，不在 learn.model 内部，因此这里先用 apply_batch_tfms 复现同一标准化
    再前向，否则训练/推理输入分布不一致（见 src/train/norm.py）。
    """
    import torch
    dev = next(learn.model.parameters()).device
    arr = apply_batch_tfms(windows, batch_tfms)
    x = torch.as_tensor(arr, dtype=torch.float32, device=dev)
    with torch.no_grad():
        logits = learn.model(x)
    return torch.softmax(logits, dim=-1).cpu().numpy()


def save_predictions_csv(out_root: Path, rows: list[dict],
                         model_name: str) -> Path:
    """保存全量股票预测（含 src_name / 标签 / 置信度 / 交易日）供演习读取。"""
    path = Path(out_root) / PREDICTIONS_FILE
    data = [{
        "src_name": str(r.get("stem", "")).strip(),
        "code": str(r.get("code", "")).strip(),
        "name": str(r.get("name", "")).strip(),
        "pred": str(r.get("pred", "")).strip(),
        "conf": round(float(r.get("conf", 0.0)), 6),
        "date": str(r.get("date", "")).strip(),
        "model": str(model_name).strip(),
    } for r in rows]
    pd.DataFrame(data, columns=PREDICTION_COLUMNS).to_csv(
        path, index=False, encoding="utf-8-sig")
    return path


def find_model(models_dir: Path, label: str, arch: str) -> Path:
    """取 models 目录下最新的 <label>_<arch>-*.pkl 模型。"""
    pattern = f"{label}_{arch}-*.pkl"
    candidates = sorted(models_dir.glob(pattern))
    if not candidates:
        raise FileNotFoundError(
            f"models 目录下未找到模型: {models_dir}（匹配 {pattern}）")
    return candidates[-1]


def make_latest_window(raw_file: Path, items: list[str], seq_len: int,
                       dataset_dir: Path) -> tuple[Path | None, str]:
    """切片股票最新 seq_len 天数据并保存到 dataset_dir。

    返回 (输出文件路径, 最新交易日)；数据不足 seq_len 天时返回 (None, "")。
    """
    try:
        # dtype=str：保留股票代码前导零（如 000001），避免被推断为整数
        df = pd.read_csv(raw_file, encoding="utf-8-sig", dtype=str)
    except Exception:  # noqa: BLE001
        return None, ""
    if df.empty:
        return None, ""
    missing = [c for c in items if c not in df.columns]
    if missing:
        return None, ""
    # 按日期升序排序
    df = df.assign(_dt=pd.to_datetime(df[DATE_COL], errors="coerce"))
    df = (df.sort_values("_dt", na_position="last")
            .drop(columns="_dt")
            .reset_index(drop=True))
    # 特征列转数值（dtype=str 读取后）
    for c in items:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # 从特征列完整（全非 NaN）的第一天开始，与训练切片语义一致，避免窗口含 NaN
    valid = df[items].notna().all(axis=1)
    if not valid.any():
        return None, ""
    start0 = int(valid.idxmax())
    df = df.iloc[start0:].reset_index(drop=True)
    if len(df) < seq_len:
        return None, ""
    win = df.tail(seq_len).reset_index(drop=True)
    start_date = str(win[DATE_COL].iloc[0])
    end_date = str(win[DATE_COL].iloc[-1])
    out_path = dataset_dir / f"{raw_file.stem}-{start_date}-{end_date}.csv"
    win.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path, end_date


def is_delisted_or_st(name: str) -> bool:
    """按股票名称判断是否退市或 ST 股（名称含"退"或"ST"，如 退市苏吴 / *ST 某某）。"""
    name = (name or "").strip()
    return "退" in name or "ST" in name.upper()


def load_share_calendar(weather_path: Path | None) -> list[str]:
    """share 的交易日序列（升序）。

    weather.csv 由 scripts/update.py 在更新完 share 后从全部个股重建，
    行 = 交易日，故其日期列可直接当作 share 的交易日历，
    不必扫描数千个股文件。文件缺失 / 不可读时返回空列表。
    """
    table = load_weather_table(weather_path) if weather_path else None
    if table is None:
        return []
    return [str(d).strip() for d in table[DATE_COL].tolist()]


def load_share_calendar_from_config(config_path: Path) -> list[str]:
    """从原始配置文件读 weather.csv 路径并返回 share 交易日历（升序）。

    train.data.load_config 返回的归一化配置会丢弃顶层 "weather" 路径，
    因此这里直接读原始 JSON（与 build_weather_lines_from_file 一致）。
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError) as exc:
        logging.warning("读取配置文件失败，跳过数据新鲜度检查: %s (%s)",
                        config_path, exc)
        return []
    return load_share_calendar(get_weather_path(raw))


def data_status(pre_latest: str | None,
                calendar: list[str]) -> tuple[str | None, int]:
    """返回 (报告顶部的"数据状态"说明行, 滞后交易日数)。

    pre_latest : preprocessed 的最新交易日，即本次推理窗口的尾端日期
                 （模型输出的标签锚点就是这一天的开盘价）
    calendar   : share 的交易日历（升序）
    滞后交易日数 = 日历中严格晚于 pre_latest 的交易日数量。为 0 表示预处理
    已跟上 share 最新交易日；大于 0 说明 data_source 未更新，推理窗口与标签
    锚点都滞后，应先运行 scripts/preprocess.py --update 再重跑。
    """
    if not calendar or not pre_latest:
        return None, 0
    share_latest = calendar[-1]
    if share_latest <= pre_latest:
        return f"数据状态: 已同步（share 最新 {share_latest}）", 0
    stale = sum(1 for d in calendar if d > pre_latest)
    return (f"数据状态: 滞后 {stale} 个交易日"
            f"（share 最新 {share_latest}，预处理好 {pre_latest}）"
            f"—— 请先运行 scripts/preprocess.py --update 后重跑推理"), stale


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="股票分类预测（用最新模型预测每只股票最新一天标签）")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="配置文件路径（默认: config/classify_train.json）")
    parser.add_argument("--model", type=Path, default=None,
                        help="模型 pkl 路径（默认取 models 目录最新 <label>_<arch>-*.pkl）")
    parser.add_argument("--date", type=str, default=None,
                        help="输出目录日期 YYYYMMDD（默认今天）")
    parser.add_argument("--watch", type=Path, default=DEFAULT_WATCH,
                        help="关注名单配置路径（默认: config/watch.json）")
    parser.add_argument("-v", "--verbose", action="store_true", help="输出调试日志")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # 快速检查 tsai 环境，避免切片后才报错（推理依赖 tsai，需在 tsai conda 环境运行）
    try:
        from tsai.inference import load_learner  # noqa: F401
    except ModuleNotFoundError:
        logging.error(
            "未找到 tsai.inference：请在 tsai conda 环境运行（bash scripts/prediction.sh），"
            "或先执行 conda activate tsai 再运行 scripts/prediction.py")
        return 1

    cfg = load_config(args.config)
    date_str = args.date or datetime.now().strftime("%Y%m%d")
    out_root = PROJECT_ROOT / "test_output" / f"pred-{date_str}"
    dataset_dir = out_root / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    logging.info("输出目录: %s", out_root)

    # 最新模型 + 模型清单（items / seq_len / classes / 标签权重）
    model_path = args.model or find_model(cfg["models"], cfg["label"], cfg["arch"])
    logging.info("使用模型: %s", model_path)
    manifest_path = model_path.with_suffix(".valid.json")
    if not manifest_path.exists():
        raise FileNotFoundError(f"模型清单不存在: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    items = m.get("items") or cfg["items"]
    seq_len = int(m.get("seq_len", cfg["seq_len"]))
    classes = m.get("classes") or ["B", "N", "T"]
    weights = m.get("loss_label_weight") or {}
    # 推理决策是否再用 weights 对概率加权（默认 none：训练已加权，避免重复加权）
    decision_weight = str(
        m.get("decision_weight", cfg.get("decision_weight", "none"))).strip().lower()
    # 训练时的 batch_tfms，推理前必须复现（旧模型清单无该字段时回退到当前配置）
    batch_tfms = m.get("batch_tfms", cfg.get("batch_tfms"))
    logging.info("特征列: %s, seq_len: %d, 类别顺序: %s, batch_tfms: %s, "
                 "loss_label_weight: %s, decision_weight: %s",
                 items, seq_len, classes, batch_tfms, weights, decision_weight)

    # 遍历 data_source 切片最新窗口
    raw_files = sorted(cfg["data_source"].glob("*.csv"))
    windows: dict[str, tuple[Path, str]] = {}
    for raw_file in raw_files:
        out_path, end_date = make_latest_window(raw_file, items, seq_len, dataset_dir)
        if out_path:
            windows[raw_file.stem] = (out_path, end_date)
    logging.info("切片窗口 %d 个（数据不足 seq_len=%d 天已跳过）",
                 len(windows), seq_len)

    if not windows:
        logging.warning("没有任何股票可预测，退出")
        return 0

    # 批量推理所有窗口
    learn = load_learner(model_path)
    xs: list[np.ndarray] = []
    metas: list[tuple[str, str, str, str]] = []  # (stem, code, name, date)
    for stem, (out_path, _) in windows.items():
        df = pd.read_csv(out_path, encoding="utf-8-sig", dtype=str)
        for c in items:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        xs.append(df[items].head(seq_len).to_numpy(dtype=np.float32).T)
        last = df.iloc[-1]
        code = str(last[CODE_COL]).strip()
        name = str(last[NAME_COL]).strip()
        metas.append((stem, code, name, str(last[DATE_COL])))
    X_all = np.stack(xs)  # (n, vars, seq_len)
    probas = model_forward(learn, X_all, batch_tfms=batch_tfms)  # (n, n_classes)
    logging.info("推理完成: %d 只股票", len(metas))

    # 决策边界：默认纯 argmax(probas)。
    # 训练已用 loss_label_weight 加权（偏置已学进模型），此处若再乘一次相同权重
    # 会让小类被过度预测（如 B=10 时大量 N/T 被强行判成 B）。
    # 仅在显式配置 decision_weight="loss" 时沿用旧的二次加权行为。
    if decision_weight == "loss" and weights:
        w = np.array([float(weights.get(c, 1.0)) for c in classes], dtype=float)
        pred_idx = np.argmax(probas * w[None, :], axis=-1)
        logging.info("决策边界: probas × loss_label_weight %s", weights)
    else:
        pred_idx = np.argmax(probas, axis=-1)

    # 汇总结果：只看 T / B，剔除退市 / ST 股，按置信度降序
    rows: list[dict] = []
    for (stem, code, name, date), p, pi in zip(metas, probas, pred_idx):
        rows.append({
            "code": code, "name": name,
            "pred": classes[int(pi)], "conf": float(p[int(pi)]),
            "date": date, "stem": stem,
        })
    signals_path = save_predictions_csv(out_root, rows, model_path.stem)
    logging.info("全量预测信号已保存: %s（%d 只）", signals_path, len(rows))

    def _parse_date(s: str):
        try:
            return datetime.strptime(str(s).strip(), "%Y-%m-%d").date()
        except (ValueError, TypeError):
            return None

    # 全局最新交易日（用于识别数据已停止更新的退市/长期停牌股）
    parsed_dates: list = []
    for _m in metas:
        _d = _parse_date(_m[3])
        if _d is not None:
            parsed_dates.append(_d)
    global_latest = max(parsed_dates) if parsed_dates else None

    # 只看 T / B，剔除退市 / ST（名称）与停更（最新数据早于全局最新 30 天以上）股票
    tb_all = [r for r in rows if r["pred"] in ("T", "B")]
    removed_name = 0
    removed_stale = 0
    tb = []
    for r in tb_all:
        if is_delisted_or_st(r["name"]):
            removed_name += 1
            continue
        d = _parse_date(r["date"])
        if d is not None and global_latest is not None \
                and (global_latest - d).days > STALE_DAYS:
            removed_stale += 1
            continue
        tb.append(r)
    tb.sort(key=lambda r: r["conf"], reverse=True)
    removed = len(tb_all) - len(tb)
    removed_desc = (f"剔除退市/ST {removed_name} 条，停更 {removed_stale} 条"
                    if removed_stale else f"剔除退市/ST {removed_name} 条")

    # 数据新鲜度：preprocessed 是否已跟上 share 最新交易日（weather.csv 末行）。
    # data_source 是 preprocessed 而非 share，滞后时窗口尾端与标签锚点都会晚一天
    calendar = load_share_calendar_from_config(args.config)
    pre_latest = global_latest.isoformat() if global_latest else None
    status, stale_days = data_status(pre_latest, calendar)
    if stale_days:
        logging.warning("%s（本次推理窗口尾端 / 标签锚点 = %s）",
                        status, pre_latest)

    # 写 prediction.log：剔除退市/ST/停更后，分别列出置信度前 top_n 的 T / B 标签股票
    log_path = out_root / "prediction.log"
    tb_t = [r for r in tb if r["pred"] == "T"]
    tb_b = [r for r in tb if r["pred"] == "B"]
    top_n = 10
    lines = [
        f"预测日期: {date_str}",
        f"模型: {model_path.name}",
        f"数据源: {cfg['data_source']}",
        f"窗口长度(seq_len): {seq_len}",
        f"预测交易日: {rows[0]['date'] if rows else '-'}",
    ]
    if status:
        lines.append(status)
    lines.extend([
        f"股票总数: {len(rows)}，T/B 命中: {len(tb_all)}（{removed_desc}），"
        f"其中 T {len(tb_t)}、B {len(tb_b)}",
        "",
    ])
    header = (f"{'排名':<6}{'股票代码':<10}{'股票名称':<16}{'预测':<6}"
              f"{'置信度':<10}{'交易日'}")
    for label, group in (("T", tb_t), ("B", tb_b)):
        lines.append(f"{label} 标签置信度前 {top_n} 只股票（按置信度从高到低）:")
        lines.append(header)
        for i, r in enumerate(group[:top_n], 1):
            lines.append(f"{i:<6}{r['code']:<10}{r['name']:<16}{r['pred']:<6}"
                         f"{r['conf']:.4f}    {r['date']}")
        lines.append("")

    # 按配置追加大盘 / 热门行业 / 热门票行情概况
    # （weather 段会被 load_config 归一化丢弃，故直接读原始配置文件）
    lines.extend(build_weather_lines_from_file(args.config, windows))

    # 追加 config/watch.json 关注名单：名单内每只股票的标签 / 置信度
    watch_lines = build_watch_lines(rows, args.watch)
    if watch_lines:
        lines.extend(watch_lines)

    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logging.info("分类结果已保存: %s（T %d / B %d 条，各取置信度前 %d）",
                 log_path, len(tb_t), len(tb_b), top_n)
    if watch_lines:
        logging.info("关注名单已写入: %s（%d 只）",
                     args.watch, len(watch_lines) - 2)  # 减去标题与表头
    logging.info("dataset 目录: %s", dataset_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
