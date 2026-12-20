#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
python_cmd="${KAHUANG_BOOTSTRAP_PYTHON:-python3.11}"
if ! command -v "$python_cmd" >/dev/null 2>&1; then
  echo "Python 3.11 is required; install it through the OS package manager before rerunning." >&2
  exit 2
fi
if [[ ! -x .venv/bin/python ]]; then "$python_cmd" -m venv .venv; fi
.venv/bin/python -m pip install --upgrade pip
if [[ "${KAHUANG_ENABLE_ORT_GPU:-0}" == "1" ]]; then
  .venv/bin/python -m pip install -r requirements-v3-local.txt
  .venv/bin/python -m pip uninstall -y onnxruntime
  .venv/bin/python -m pip install -r requirements-v3-gpu.txt
else
  .venv/bin/python -m pip install -r requirements-v3-local.txt
fi
.venv/bin/python -m pip install -r requirements-v3-test.txt
if [[ "${KAHUANG_INSTALL_ASR:-0}" == "1" ]]; then
  if [[ ! -x .venv-asr/bin/python ]]; then "$python_cmd" -m venv .venv-asr; fi
  .venv-asr/bin/python -m pip install -r requirements-v3-asr.txt
fi
.venv/bin/python scripts/bootstrap_v3_models.py
if [[ "${KAHUANG_ENABLE_ORT_GPU:-0}" == "1" ]]; then
  .venv/bin/python scripts/check_local_gpu.py --require-cuda
else
  .venv/bin/python scripts/check_local_gpu.py
fi
