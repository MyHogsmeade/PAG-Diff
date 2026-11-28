#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo "Usage: $0 DATA_ROOT SOURCE_CHECKPOINT [training options]"
    exit 0
fi
if (( $# < 2 )); then
    echo "Usage: $0 DATA_ROOT SOURCE_CHECKPOINT [training options]" >&2
    exit 2
fi
data_root=$1
checkpoint=$2
shift 2
repo_root=$(cd "$(dirname "$0")/.." && pwd)

for file in pipeline/model_index.json extension_config.json \
            jca/diffusion_pytorch_model.safetensors plan_adapter/diffusion_pytorch_model.safetensors; do
    if [[ ! -f "$checkpoint/$file" ]]; then
        echo "Missing checkpoint file: $checkpoint/$file" >&2
        exit 1
    fi
done

exec python "$repo_root/code/train.py" \
    --pretrained_model_name_or_path "$checkpoint/pipeline" \
    --init_extensions_from "$checkpoint" \
    --data_root_path "$data_root" \
    --output_dir outputs/train \
    --use_jca --jca_scale_mode region_query --jca_scale 0.1 --region_query_scale 0.5 \
    --stream_timestep_mode same --use_plan_adapter --freeze_plan_adapter \
    --plan_adapter_vocab_path "$checkpoint/plan_adapter/config.json" \
    --unet_train_mode unet_tail --learning_rate 5e-6 --mixed_precision bf16 \
    --use_contour_loss --contour_loss_weight 0.1 --contour_loss_warmup_steps 10 \
    --lr_scheduler constant_with_warmup --lr_warmup_steps 10 \
    --max_train_steps 5000 --num_train_epochs 500 --dataloader_num_workers 8 \
    --checkpoints_total_limit 1 --eval_every_steps 1000 --eval_num_inference_steps 50 \
    --eval_split test "$@"
