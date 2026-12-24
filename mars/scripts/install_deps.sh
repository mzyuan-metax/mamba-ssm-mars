#!/usr/bin/env bash
# mamba-ssm-mars 依赖安装脚本（离线感知）。
#
# 真机（air-gapped）：全部依赖 wheel 需预先带入（wheelhouse 目录），
#   以 --no-index --find-links 全离线安装；本脚本自动探测。
# 有网环境：可直接 pip 在线安装（torch/triton/causal-conv1d 的 mars 栈
#   wheel 除外——它们只随 mars 栈离线 wheelhouse 分发）。
#
# 用法：
#   bash mars/scripts/install_deps.sh [wheelhouse目录]
#   或 WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh
#   PYTHON=/path/to/venv/bin/python 指定目标解释器（默认 python3）
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REQ="$REPO_ROOT/mars/requirements.txt"
PYTHON="${PYTHON:-python3}"
WHEELHOUSE="${1:-${WHEELHOUSE:-}}"

if [[ ! -f "$REQ" ]]; then
  echo "ERROR: dependency file not found: $REQ" >&2
  exit 1
fi

if [[ -n "$WHEELHOUSE" && -d "$WHEELHOUSE" ]]; then
  echo "[install_deps] offline mode: wheelhouse=$WHEELHOUSE"
  "$PYTHON" -m pip install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
else
  echo "[install_deps] no wheelhouse provided; falling back to online pip install"
  echo "[install_deps] note: mars-stack wheels (torch/triton/causal-conv1d) are"
  echo "[install_deps] distributed offline only — provide a wheelhouse on real machines."
  "$PYTHON" -m pip install -r "$REQ"
fi

echo "[install_deps] done. Verify with:"
echo "  HPCC_PATH=/opt/hpcc python -c 'import torch, selective_scan_cuda; print(torch.__version__)'"
