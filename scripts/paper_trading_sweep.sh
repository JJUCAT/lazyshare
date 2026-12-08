#!/usr/bin/env bash
# 批量抽样模拟盘（自动激活 tsai conda 环境）
#
# 用法:
#   bash scripts/paper_trading_sweep.sh --seeds 20 --days 200   # 20 个随机区间
#   bash scripts/paper_trading_sweep.sh --seeds 20 --limit 300  # 小股票池快速抽样
#   bash scripts/paper_trading_sweep.sh --seeds 5 --start-seed 100
#
# 说明:
#   - 功能实现在 src/paper_trading/runner.py，入口 scripts/paper_trading_sweep.py
#   - 每个区间重新装载行情并推理，末尾输出逐区间明细与平均收益汇总
#   - 明细: test_output/paper_trading_sweep-<时间>.csv

set -euo pipefail

ENV_NAME="tsai"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SWEEP_PY="${PROJECT_ROOT}/scripts/paper_trading_sweep.py"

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

conda activate "${ENV_NAME}"
exec python "${SWEEP_PY}" "$@"
