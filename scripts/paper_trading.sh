#!/usr/bin/env bash
# 快捷启动模拟盘回测（自动激活 tsai conda 环境）
#
# 用法:
#   bash scripts/paper_trading.sh                        # 全量（record.days 个交易日）
#   bash scripts/paper_trading.sh --limit 50 --days 250  # 快速验证
#   bash scripts/paper_trading.sh --seed 7               # 换随机起点
#   bash scripts/paper_trading.sh --model models/xxx.pkl # 指定模型
#   bash scripts/paper_trading.sh -v                     # 调试日志
#
# 说明:
#   - 功能实现在 src/paper_trading，入口 scripts/paper_trading.py
#   - 推理依赖 tsai 与 torch，必须在 tsai conda 环境运行；本脚本自动激活
#   - 输出: test_output/paper_trading_record/<模型名>-<起>-<止>/<股票名>-paper-trading.csv

set -euo pipefail

ENV_NAME="tsai"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER_PY="${PROJECT_ROOT}/scripts/paper_trading.py"

# conda.sh 候选路径：launchd / cron 等环境不加载 shell profile，PATH 不含 conda
CONDA_SH_CANDIDATES=(
    "${CONDA_EXE:+$(dirname "$(dirname "${CONDA_EXE}")")/etc/profile.d/conda.sh}"
    "/opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh"
    "${HOME}/miniconda3/etc/profile.d/conda.sh"
    "${HOME}/anaconda3/etc/profile.d/conda.sh"
    "${HOME}/miniforge3/etc/profile.d/conda.sh"
    "${HOME}/opt/miniconda3/etc/profile.d/conda.sh"
)

if ! command -v conda >/dev/null 2>&1; then
    for f in "${CONDA_SH_CANDIDATES[@]}"; do
        if [[ -n "${f}" && -f "${f}" ]]; then
            # shellcheck source=/dev/null
            source "${f}"
            break
        fi
    done
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "[ERROR] 未找到 conda，请先安装 Miniconda 或 Anaconda。" >&2
    echo "        已尝试 source: ${CONDA_SH_CANDIDATES[*]}" >&2
    exit 1
fi

CONDA_BASE="$(conda info --base)"
# shellcheck source=/dev/null
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[ERROR] conda 环境 '${ENV_NAME}' 不存在，请先执行:" >&2
    echo "        bash scripts/tsai/create_tsai_env.sh" >&2
    exit 1
fi

# 激活环境并运行模拟盘（透传参数）
conda activate "${ENV_NAME}"
exec python "${PAPER_PY}" "$@"
