#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 SOURCE.mp4 OUTPUT_DIR WINDOWS.json [--resume]" >&2
  echo "Set KAHUANG_PYTHON, KAHUANG_MACRO_MODEL, KAHUANG_ASR_PYTHON, KAHUANG_ASR_MODEL as needed." >&2
  exit 2
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_video="$(realpath "$1")"
out_dir="$(realpath -m "$2")"
windows="$(realpath "$3")"
resume="${4:-}"
python_bin="${KAHUANG_PYTHON:-$repo/.venv/bin/python}"
macro_model="${KAHUANG_MACRO_MODEL:-$repo/models/enet_b2_7.onnx}"
asr_python="${KAHUANG_ASR_PYTHON:-$HOME/luyin/.venv/bin/python}"
asr_model="${KAHUANG_ASR_MODEL:-$HOME/luyin/models/large-v3-turbo}"
encoder="${KAHUANG_ENCODER:-libx264}"
ort_provider="${KAHUANG_ORT_PROVIDER:-auto}"

for file in "$source_video" "$windows" "$python_bin" "$macro_model" "$asr_python"; do
  if [[ ! -e "$file" ]]; then echo "Required input not found: $file" >&2; exit 2; fi
done
if [[ ! -d "$asr_model" ]]; then echo "ASR model directory not found: $asr_model" >&2; exit 2; fi
if [[ -e "$out_dir/source.json" && "$resume" != "--resume" ]]; then
  echo "Output already contains a source manifest; choose a new directory or pass --resume explicitly." >&2
  exit 2
fi
mkdir -p "$out_dir"
cd "$repo"
"$python_bin" scripts/check_local_gpu.py | tee "$out_dir/environment.log"
"$python_bin" -m behavior_engine v3 "$source_video" "$out_dir" \
  --windows "$windows" --macro-model "$macro_model" \
  --asr-python "$asr_python" --asr-model "$asr_model" --encoder "$encoder" \
  --ort-provider "$ort_provider" \
  2>&1 | tee "$out_dir/run.log"
