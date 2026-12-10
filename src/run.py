#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键运行：拉取 → 更新 → 预处理 → 预测 → 邮件（尽量调用现有功能接口）。

流程（见 run_plan.md）：
    1. pull      : 使用 pull.json 拉取最新数据
    2. update    : 使用 update.json 更新个股历史数据
    3. preprocess: 使用 preprocess.json 更新预处理数据
       freshness : 校验 preprocessed 最新日期是否已跟上 share 最新交易日；
                   滞后时终止后续步骤（除非 --allow-stale），避免用滞后窗口
                   推理并发出"昨天视角"的预测报告
    4. retrain   : 仅 3/6/9/12 月的首个工作日：更新 dataset 并训练新模型
    5. predict   : 使用 prediction.sh 估计最新股票标签
    6. boll      : 布林带交易筛选（买入信号 → 更新 config/watch.json 的 boll_watch，
                   并把「布林带交易」章节追加到 prediction.log）
    7. mail      : 把预测报告（含布林带交易）发邮件到目标邮箱（config/mail.json）
    8. cleanup   : 清理 test_output 旧预测目录（仅保留最近 KEEP_TEST_OUTPUT_DAYS 天）

跳涨筛选（scripts/screen_gap_up.py）已从定时流程移除，需要时手动执行：
    python3 scripts/screen_gap_up.py --top 10            # 仅生成报告，不发邮件
    python3 scripts/screen_gap_up.py --top 10 --mail     # 生成报告并发送邮件

本脚本只做编排：通过 subprocess 调用现有入口，不重复实现内部逻辑。
    - pull / update / preprocess / mail 使用系统 python3（可用 --python 指定）
    - prediction 使用 scripts/prediction.sh，自动激活 tsai conda 环境

用法：
    python3 scripts/run.py                              # 全流程
    python3 scripts/run.py --steps pull,update          # 仅拉取 + 更新
    python3 scripts/run.py --dry-run                    # 预览将执行的命令，不执行
    python3 scripts/run.py -v                           # 向子命令透传 -v 调试日志
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# test_output 下保留的最近预测目录数量（按 pred-YYYYMMDD 目录名日期计算）
TEST_OUTPUT_DIR = PROJECT_ROOT / "test_output"
KEEP_TEST_OUTPUT_DAYS = 10

# 季度重训月份：这些月份的"首个工作日"更新 dataset 并训练新模型
QUARTER_MONTHS = (3, 6, 9, 12)

DEFAULT_PULL_CONFIG = PROJECT_ROOT / "config" / "pull.json"
DEFAULT_UPDATE_CONFIG = PROJECT_ROOT / "config" / "update.json"
DEFAULT_PREPROCESS_CONFIG = PROJECT_ROOT / "config" / "preprocess.json"
DEFAULT_PREDICT_CONFIG = PROJECT_ROOT / "config" / "classify_train.json"
DEFAULT_WATCH_CONFIG = PROJECT_ROOT / "config" / "watch.json"
DEFAULT_MAIL_CONFIG = PROJECT_ROOT / "config" / "mail.json"

# 固定执行顺序（retrain 为条件步骤，仅季度首月首个工作日实际执行）
# boll 必须在 predict 之后、mail 之前：它把「布林带交易」章节追加到 prediction.log，
# 邮件正文即该文件，顺序颠倒会导致追加内容被 predict 覆盖或邮件缺失该章节。
STEPS = ("pull", "update", "preprocess", "retrain", "predict", "boll", "mail", "cleanup")

# 失败后可跳过继续的步骤（附加信息类，不应阻断主流程）
TOLERANT_STEPS = {"boll"}

# 失败不立即终止的步骤：pull 失败时 update 仍可能从 download 目录补齐数据，
# 是否真的补齐由 preprocess 之后的数据新鲜度校验（check_preprocess_freshness）裁定
SOFT_FAIL_STEPS = {"pull"}

# 数据新鲜度校验失败时的退出码（share 已更新但 preprocessed 未跟上）
STALE_EXIT_CODE = 3

# CSV 首列的日期格式（YYYY-MM-DD）
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

STEP_DESCRIPTION = {
    "pull": "拉取最新数据（src.pull.pull）",
    "update": "更新个股历史数据（scripts/update.py）",
    "preprocess": "更新预处理数据（scripts/preprocess.py --update）",
    "retrain": (f"季度重训：更新 dataset 并训练新模型"
                f"（仅 {'/'.join(str(m) for m in QUARTER_MONTHS)} 月首个工作日）"),
    "predict": "估计最新股票标签（scripts/prediction.sh）",
    "boll": "布林带交易筛选（买入信号 → boll_watch → 追加到预测报告）",
    "mail": "发送预测报告邮件（scripts/mail.py，正文与 prediction.log 一致）",
    "cleanup": f"清理 test_output 旧预测目录（仅保留最近 {KEEP_TEST_OUTPUT_DAYS} 天）",
}


def cleanup_test_output(test_output_dir: Path = TEST_OUTPUT_DIR,
                        keep_days: int = KEEP_TEST_OUTPUT_DAYS,
                        dry_run: bool = False) -> list[Path]:
    """清理 test_output 下旧的 pred-<日期> 目录，仅保留最近 keep_days 天。

    - 只处理形如 pred-YYYYMMDD 的目录，按目录名日期升序，保留最新 keep_days 个，
      其余目录及其内容整体删除（其它文件如日志 / cache 一律不动）；
    - 目录名不符合 pred-YYYYMMDD 的目录不参与清理，避免误删手工产物；
    - dry_run=True 时只计算不删除，便于预览。

    返回将被删除（或已删除）的目录路径列表。
    """
    if keep_days <= 0 or not test_output_dir.is_dir():
        return []
    dated: list[tuple[str, Path]] = []
    for p in test_output_dir.iterdir():
        if not p.is_dir():
            continue
        m = re.fullmatch(r"pred-(\d{8})", p.name)
        if m:
            dated.append((m.group(1), p))  # 目录名日期 YYYYMMDD 可直接按字符串排序
    if len(dated) <= keep_days:
        return []
    dated.sort(key=lambda t: t[0])  # 日期升序，末尾为最新
    expired = [p for _, p in dated[:-keep_days]]
    if not dry_run:
        for p in expired:
            shutil.rmtree(p, ignore_errors=True)
    return expired


def _tail_date(csv_path: Path, block: int = 8192) -> str | None:
    """读取 CSV 末尾数据行的首列日期（YYYY-MM-DD）；读取失败返回 None。

    只读文件尾部 block 字节，避免为取最后一行日期而解析整个文件
    （preprocessed 单个文件约 1MB，全量解析代价过高）。
    """
    try:
        with open(csv_path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - block))
            tail = f.read().decode("utf-8-sig", errors="ignore")
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        line = line.strip()
        if not line:
            continue
        date = line.split(",", 1)[0].strip()
        if _DATE_RE.match(date):
            return date
    return None


def latest_share_date(weather_csv: Path | None) -> str | None:
    """share 目录的最新交易日。

    weather.csv 由 scripts/update.py 在更新完 share 后从全部个股重建
    （行 = 交易日，升序），故末行日期即 share 的最新交易日；
    比逐个扫描 share 下数千个个股文件便宜得多。
    """
    if weather_csv is None:
        return None
    return _tail_date(Path(weather_csv))


def latest_preprocessed_date(out_dir: Path, sample: int = 200) -> str | None:
    """preprocessed 目录的最新预处理日期（抽样文件末尾日期的最大值）。

    抽样 = mtime 最新的一批（刚被重写的文件）+ 目录内均匀抽样（覆盖全目录），
    两类各取 sample/2 个。个股停牌 / 新股数据不足时其末尾日期本就更早，
    取最大值可避免把这类文件误判为"整体滞后"。
    """
    if not out_dir.is_dir():
        return None
    files = sorted(p for p in out_dir.glob("*-*.csv") if p.is_file())
    if not files:
        return None
    half = max(1, int(sample) // 2)

    def _mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    picks = sorted(files, key=_mtime, reverse=True)[:half]
    step = max(1, len(files) // half)
    picks.extend(files[::step][:half])
    dates = [d for d in (_tail_date(p) for p in dict.fromkeys(picks)) if d]
    return max(dates) if dates else None


def check_preprocess_freshness(preprocess_config: Path) -> tuple[bool, str]:
    """校验预处理数据是否已跟上 share 的最新交易日。

    返回 (是否最新, 说明文本)；说明文本在通过时也带双方日期，便于日志排查。

    依据：
        - share 最新交易日   ← 配置 weather 字段指向的 weather.csv 末行日期
        - preprocessed 最新日 ← 抽样个股 CSV 末尾日期的最大值
    preprocessed 更早说明 preprocess 没跟上（典型场景：pull 拉取最新交易日文件
    超时，数据晚于 preprocess 落地，preprocess 按"无新数据"跳过）。此时不应继续
    predict：classify_train.json 的 data_source 是 preprocessed，窗口尾端会滞后
    一天，标签锚点随之错位（详见 prediction.log 的"数据状态"行）。
    """
    try:
        with open(preprocess_config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError) as exc:
        return True, f"无法读取预处理配置（跳过新鲜度校验）: {exc}"
    weather = str(cfg.get("weather") or "").strip()
    out_dir = Path(str(cfg.get("preprocessed_data") or "")).expanduser()
    share_latest = latest_share_date(
        Path(weather).expanduser() if weather else None)
    pre_latest = latest_preprocessed_date(out_dir)
    if share_latest is None or pre_latest is None:
        return True, ("无法确定最新交易日"
                      f"（share={share_latest or '-'}，"
                      f"preprocessed={pre_latest or '-'}），跳过新鲜度校验")
    if pre_latest >= share_latest:
        return True, f"数据已同步（share={share_latest}，preprocessed={pre_latest}）"
    return False, (f"预处理数据滞后（share 最新 {share_latest}，"
                   f"preprocessed 最新 {pre_latest}）")


def is_weekday(dt: datetime | None = None) -> bool:
    """是否工作日（周一至周五）。datetime.weekday(): 0=周一 ... 6=周日。"""
    return (dt or datetime.now()).weekday() < 5


def is_retrain_day(dt: datetime | None = None) -> bool:
    """是否季度重训日：3/6/9/12 月的首个工作日。

    weekday 定时任务仅在周一至周五运行；当季度首月 1 号恰逢周末时无法触发，
    因此以"该月第一个工作日"作为季度首日执行重训，避免因非交易日而错过。
    """
    dt = dt or datetime.now()
    if dt.month not in QUARTER_MONTHS or not is_weekday(dt):
        return False
    # 该月 1 号至今天的更早日期中不存在工作日，则今天即本月首个工作日
    return all(not is_weekday(dt.replace(day=d)) for d in range(1, dt.day))


def build_commands(python: str, args: argparse.Namespace) -> dict[str, list[str]]:
    """构建各步骤命令（复用现有入口）。"""
    v = ["-v"] if args.verbose else []
    return {
        "pull": [
            python, "-m", "src.pull.pull",
            "--config", str(args.pull_config), *v,
        ],
        "update": [
            python, str(SCRIPTS_DIR / "update.py"),
            "--config", str(args.update_config),
        ],
        "preprocess": [
            python, str(SCRIPTS_DIR / "preprocess.py"),
            "--config", str(args.preprocess_config), "--update", *v,
        ],
        "predict": [
            "bash", str(SCRIPTS_DIR / "prediction.sh"),
            "--config", str(args.predict_config), *v,
        ],
        "boll": [
            python, str(SCRIPTS_DIR / "boll_watch.py"),
            "--watch", str(args.watch_config), *v,
        ],
        "mail": [
            python, str(SCRIPTS_DIR / "mail.py"),
            "--config", str(args.mail_config), *v,
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="一键运行：拉取 → 更新 → 预处理 → 预测 → 邮件（调用现有功能接口）")
    parser.add_argument("--pull-config", type=Path, default=DEFAULT_PULL_CONFIG,
                        help=f"pull 配置文件（默认: {DEFAULT_PULL_CONFIG}）")
    parser.add_argument("--update-config", type=Path, default=DEFAULT_UPDATE_CONFIG,
                        help=f"update 配置文件（默认: {DEFAULT_UPDATE_CONFIG}）")
    parser.add_argument("--preprocess-config", type=Path, default=DEFAULT_PREPROCESS_CONFIG,
                        help=f"preprocess 配置文件（默认: {DEFAULT_PREPROCESS_CONFIG}）")
    parser.add_argument("--predict-config", type=Path, default=DEFAULT_PREDICT_CONFIG,
                        help=f"prediction 配置文件（默认: {DEFAULT_PREDICT_CONFIG}）")
    parser.add_argument("--watch-config", type=Path, default=DEFAULT_WATCH_CONFIG,
                        help=f"watch 配置（只读取 boll_watch，名单人工维护；"
                             f"默认: {DEFAULT_WATCH_CONFIG}）")
    parser.add_argument("--mail-config", type=Path, default=DEFAULT_MAIL_CONFIG,
                        help=f"mail 配置文件（默认: {DEFAULT_MAIL_CONFIG}）")
    parser.add_argument(
        "--steps", default=",".join(STEPS),
        help=f"逗号分隔要执行的步骤（默认全部）: {', '.join(STEPS)}")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅打印将执行的命令，不实际运行")
    parser.add_argument("--python", default=sys.executable,
                        help="python 解释器（用于 pull/update/preprocess，默认当前解释器）")
    parser.add_argument("--weekday", action="store_true",
                        help="工作日定时模式：仅周一至周五执行，其余日子直接退出")
    parser.add_argument("--force-retrain", action="store_true",
                        help="强制季度重训步骤（忽略 3/6/9/12 月首个工作日的日期判断）")
    parser.add_argument("--allow-stale", action="store_true",
                        help="预处理数据滞后于 share 最新交易日时仍继续 predict/boll/mail"
                             "（默认终止；报告中会标注滞后交易日数）")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="向子命令透传 -v 输出调试日志")
    args = parser.parse_args(argv)

    # weekday 模式：非工作日直接退出（节假日停市时下游会自动跳过无新数据的步骤）
    if args.weekday and not is_weekday():
        print(f"[weekday] 今天不是工作日（{datetime.now():%Y-%m-%d %A}），跳过。")
        return 0

    # 校验步骤名
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        parser.error(f"未知步骤: {', '.join(unknown)}（可选: {', '.join(STEPS)}）")
    # 按固定顺序执行
    order = [s for s in STEPS if s in steps]
    if not order:
        parser.error("未选择任何步骤（--steps 至少包含一个）")

    cmds = build_commands(args.python, args)
    for step in order:
        print(f"\n[{step}] {STEP_DESCRIPTION[step]}")

        # retrain 为内置条件步骤：季度首月首个工作日 更新 dataset 并训练新模型
        if step == "retrain":
            today = datetime.now()
            if not (args.force_retrain or is_retrain_day(today)):
                months = "/".join(str(m) for m in QUARTER_MONTHS)
                print(f"  非季度重训日（{today:%F}），跳过（仅 {months} 月首个工作日重训）。")
                continue
            v = ["-v"] if args.verbose else []
            retrain_cmds = [
                # 1) 更新 dataset：重切预处理数据为训练窗口样本
                ["bash", str(SCRIPTS_DIR / "tsai" / "slice.sh"),
                 "--config", str(args.predict_config), *v],
                # 2) 训练新模型（仅训练；完成后自动保留最新 KEEP_MODELS 个模型）
                ["bash", str(SCRIPTS_DIR / "tsai" / "train.sh"), "train",
                 "--config", str(args.predict_config), *v],
            ]
            for cmd in retrain_cmds:
                print(f"  $ {' '.join(cmd)}")
                if args.dry_run:
                    continue
                proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
                if proc.returncode != 0:
                    print(f"\n[{step}] 失败（退出码 {proc.returncode}），终止后续步骤。",
                          file=sys.stderr)
                    return proc.returncode
            continue

        # cleanup 为内置步骤（非子进程命令）：清理 test_output 旧预测目录
        if step == "cleanup":
            removed = cleanup_test_output(TEST_OUTPUT_DIR, KEEP_TEST_OUTPUT_DAYS,
                                          dry_run=args.dry_run)
            if removed:
                print(f"  清理旧预测目录 {len(removed)} 个"
                      f"（保留最近 {KEEP_TEST_OUTPUT_DAYS} 天）: "
                      + ", ".join(p.name for p in removed))
            else:
                print(f"  无需清理（pred 目录不超过 {KEEP_TEST_OUTPUT_DAYS} 天）")
            continue

        cmd = cmds[step]
        print(f"  $ {' '.join(cmd)}")
        if args.dry_run:
            continue

        # 复用现有入口，输出直接继承当前终端（进度日志可见）
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
        if proc.returncode != 0:
            # 附加信息类步骤（如布林带）失败时只告警，不阻断主流程（邮件照常发送）
            if step in TOLERANT_STEPS:
                print(f"\n[{step}] 失败（退出码 {proc.returncode}），"
                      f"该步骤为附加信息，跳过并继续后续步骤。", file=sys.stderr)
                continue
            # pull 失败不立即终止：update 仍可能从 download 目录补齐数据，
            # 是否真的补齐交给 preprocess 之后的新鲜度校验裁定
            if step in SOFT_FAIL_STEPS:
                print(f"\n[{step}] 失败（退出码 {proc.returncode}）：数据可能不完整，"
                      f"继续执行，preprocess 之后会校验预处理数据是否已跟上最新交易日。",
                      file=sys.stderr)
                continue
            print(f"\n[{step}] 失败（退出码 {proc.returncode}），终止后续步骤。",
                  file=sys.stderr)
            return proc.returncode

        # preprocess 之后的新鲜度守门：predict 的数据源是 preprocessed 而非 share，
        # 预处理未跟上最新交易日时，窗口尾端与标签锚点都会滞后一天，
        # 发出的报告相当于"昨天视角"，故默认终止后续步骤
        if step == "preprocess":
            fresh, detail = check_preprocess_freshness(args.preprocess_config)
            if fresh:
                print(f"  新鲜度校验: {detail}")
                continue
            print(f"  新鲜度校验失败: {detail}", file=sys.stderr)
            if not args.allow_stale:
                print("  后续 predict/boll/mail 会基于滞后数据生成并发送报告，已终止。\n"
                      "  处理办法: 等数据源可用后重新执行\n"
                      "      python3 scripts/run.py --steps pull,update,preprocess,predict,boll,mail\n"
                      "  若确认可以接受数据滞后，加 --allow-stale 强制继续"
                      "（预测报告顶部会标注滞后交易日数）。", file=sys.stderr)
                return STALE_EXIT_CODE
            print("  --allow-stale 已指定：继续执行，预测报告顶部会标注数据滞后。",
                  file=sys.stderr)

    print("\n全部完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
