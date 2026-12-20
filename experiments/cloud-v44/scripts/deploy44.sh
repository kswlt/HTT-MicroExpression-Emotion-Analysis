#!/usr/bin/env bash
# Linux/WSL2 entrypoint. Network only during setup/download, never during run.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ $# == 0 || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: scripts/deploy44.sh COMMAND [opts]
  setup [--profile local-8gb|local-8gb-large|cloud-cpu]
  download [--profile NAME] [--model-dir DIR] [--with-dfer-trial]
  doctor [--profile NAME] [--llama-server PATH] [--gpu-index N]
  plan [--profile NAME]
  run VIDEO NEW_OUTPUT [--profile NAME] [--start SEC --end SEC] [--llama-server PATH]
  smoke SHORT_VIDEO NEW_OUTPUT [run options]         # real inference, skip render
  all VIDEO NEW_OUTPUT [run options]                 # setup, download, preflight, run
For a DFER trial: download --with-dfer-trial, then run with explicit --dfer-upstream
and --dfer-window. Runtime does not download dependencies or model weights.
EOF
  exit 0
fi
ACTION="$1"; shift
profile="local-8gb"; model_dir="$ROOT/models/deployment44"
server="$ROOT/.local44/llama.cpp/build/bin/llama-server"; gpu_index="0"; dfer=0; server_explicit=0
args=("$@")
for ((i=0; i<${#args[@]}; ++i)); do
  case "${args[i]}" in
    --profile) profile="${args[i+1]}";;
    --model-dir) model_dir="${args[i+1]}";;
    --llama-server) server="${args[i+1]}"; server_explicit=1;;
    --gpu-index) gpu_index="${args[i+1]}";;
    --with-dfer-trial|--dfer-window) dfer=1;;
  esac
done
case "$profile" in
  cloud-cpu) suffix=cpu; torchidx=cpu; compute=int8;;
  local-8gb|local-8gb-large) suffix=gpu; torchidx=cu128; compute=int8_float16;;
  *) echo "Unrecognized profile: $profile" >&2; exit 2;;
esac
VENV="${V44_VENV:-$ROOT/.venv44-$suffix}"
PY="$VENV/bin/python"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Discover the installed CUDA runtime libraries without changing user shell setup.
gpu_runtime_env() {
  if [[ "$suffix" != gpu ]]; then return; fi
  local lib
  lib="$("$PY" - <<'PY'
import site
from pathlib import Path
print(":".join(str(p) for d in site.getsitepackages() for p in Path(d).glob("nvidia/*/lib") if p.is_dir()))
PY
)"
  if [[ -n "$lib" ]]; then export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
}
setup() {
  if [[ "$suffix" == gpu ]]; then
    if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
      echo "No reachable NVIDIA GPU. Use cloud-cpu for development; do not install the production CUDA stack on this host." >&2
      exit 2
    fi
  fi
  for pkg in ffmpeg ffprobe python3; do command -v "$pkg" >/dev/null || { echo "Missing $pkg; install it before setup." >&2; exit 2; }; done
  python3 -m venv "$VENV"
  "$PY" -m pip install --index-url "https://download.pytorch.org/whl/$torchidx" torch==2.7.1 torchvision==0.22.1
  "$PY" -m pip install -r requirements.txt opencv-python==4.11.0.86 scipy==1.15.3 PyYAML==6.0.5     pytest ftfy regex timm==1.0.15 faster-whisper==1.2.1 ctranslate2==4.9.4
  "$PY" -m pip install -e . --no-deps
  if [[ "$suffix" == gpu && ! -x "$server" ]]; then
    if [[ "$server_explicit" == 1 ]]; then echo "Not an executable: $server" >&2; exit 2; fi
    for pkg in git cmake nvcc; do command -v "$pkg" >/dev/null || { printf 'Missing %s. Install CUDA toolkit/build tools or pass a verified CUDA llama-server with --llama-server.\n' "$pkg" >&2; exit 2; }; done
    mkdir -p "$ROOT/.local44"
    if [[ ! -d "$ROOT/.local44/llama.cpp" ]]; then
      git clone --depth 1 --branch b13504 https://github.com/ggml-org/llama.cpp.git "$ROOT/.local44/llama.cpp"
    fi
    (
      cd "$ROOT/.local44/llama.cpp"
      [[ "$(git describe --tags --exact-match HEAD)" == b13504 ]]
      [[ -z "$(git status --porcelain --untracked-files=no)" ]]
      cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_CURL=OFF
      cmake --build build --config Release -j "${V44_BUILD_JOBS:-4}" --target llama-server
    )
  fi
}
download() {
  local python=python3
  if [[ -x "$PY" ]]; then python="$PY"; fi
  local options=()
  if [[ "$dfer" == 1 ]]; then options+=(--with-dfer-trial); fi
  "$python" -m behavior_engine.v4.deploy_assets44 download --profile "$profile" --model-dir "$model_dir" "${options[@]}"
  if [[ "$dfer" == 1 ]]; then
    mkdir -p "$ROOT/.local44"
    local dfer_dir="$ROOT/.local44/DFER-CLIP"
    if [[ ! -e "$dfer_dir" ]]; then
      git init "$dfer_dir"
      git -C "$dfer_dir" remote add origin https://github.com/zengqunzhao/DFER-CLIP.git
      git -C "$dfer_dir" fetch --depth=1 origin d10d5a4310a60c477778a086a292b591ee50e2ce
      git -C "$dfer_dir" checkout --detach FETCH_HEAD
    fi
    printf 'DFER trial upstream: %s\n' "$dfer_dir"
  fi
}
require_env() {
  [[ -x "$PY" ]] || { echo "Run scripts/deploy44.sh setup --profile $profile first." >&2; exit 2; }
  gpu_runtime_env
}
case "$ACTION" in
  setup) setup ;;
  download) download ;;
  plan) python3 -m behavior_engine.v4.production44 --plan --profile "$profile" ;;
  doctor)
    require_env
    if [[ "$suffix" == gpu ]]; then
      "$PY" -m behavior_engine.v4.deploy_doctor44 --production --gpu-index "$gpu_index"         --ct2-compute "$compute" --min-free-mib "$([[ "$profile" == local-8gb-large ]] && echo 6000 || echo 5000)"         --llama-server "$server" --json
    else
      "$PY" -m behavior_engine.v4.deploy_doctor44 --profile cpu --ct2-compute "$compute" --json
    fi ;;
  smoke|run|all)
    if [[ "$ACTION" == all ]]; then setup; download; fi
    require_env
    extra=()
    if [[ "$ACTION" == smoke ]]; then extra+=(--no-render); fi
    "$PY" -m behavior_engine.v4.production44 "${args[@]}" "${extra[@]}" ;;
  *) echo "Unknown COMMAND: $ACTION" >&2; exit 2;;
esac
