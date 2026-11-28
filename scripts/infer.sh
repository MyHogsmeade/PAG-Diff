#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo "Usage: $0 DATA_ROOT MODEL_DIR [inference options]"
    exit 0
fi
if (( $# < 2 )); then
    echo "Usage: $0 DATA_ROOT MODEL_DIR [inference options]" >&2
    exit 2
fi
data_root=$1
model_dir=$2
shift 2
repo_root=$(cd "$(dirname "$0")/.." && pwd)

exec python "$repo_root/code/infer.py" \
    --model_dir "$model_dir" --data_root_path "$data_root" --output_dir outputs/predictions \
    --use_jca --use_plan_adapter --num_samples 10000 --save-jca-diagnostics \
    --region_dilate_radius 15 --region_blur_sigma 7.0 \
    --image_output_suffix pred --no-save-panel --no-save-stream2 "$@"
