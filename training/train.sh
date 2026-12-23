#!/usr/bin/env bash
# PanoFix training example adapted from the DiffSynth-Studio FLUX.2 launcher.
set -euo pipefail
if [[ $# -lt 4 ]]; then
    echo 'Usage: bash training/train.sh BASE TRAIN.json EVAL.json OUTPUT [training options]' >&2
    exit 2
fi
base=$1
train=$2
evaluation=$3
output=$4
shift 4
export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM=false
model_paths=$(python - "$base" <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1]).resolve()
paths = [[str(base / f"text_encoder/model-{i:05d}-of-00002.safetensors") for i in (1, 2)],
         str(base / "transformer/diffusion_pytorch_model.safetensors"),
         str(base / "vae/diffusion_pytorch_model.safetensors")]
print(json.dumps(paths))
PY
)
targets=to_q,to_k,to_v,to_out.0,add_q_proj,add_k_proj,add_v_proj,to_add_out,linear_in,linear_out,to_qkv_mlp_proj
for block in {0..19}; do
    targets+=",single_transformer_blocks.${block}.attn.to_out"
done
exec python "$(dirname "$0")/train_1218_plucker.py" \
    --dataset_base_path / --dataset_metadata_path "$train" --eval_metadata_path "$evaluation" \
    --data_file_keys image,edit_image --extra_inputs edit_image \
    --width 2048 --height 1024 --max_pixels 2097152 --dataset_repeat 1 --dataset_num_workers 4 \
    --model_paths "$model_paths" --tokenizer_path "$base/tokenizer/" \
    --learning_rate 1e-4 --num_epochs 10 --seed 42 --use_gradient_checkpointing --gradient_accumulation_steps 4 \
    --remove_prefix_in_ckpt pipe.dit. --output_path "$output" --save_steps 500 \
    --lora_base_model dit --lora_target_modules "$targets" --lora_rank 32 \
    --enable_wandb_log --wandb_project PanoFix --viz_interval 200 \
    --eval_num_samples 50 --eval_viz_num 10 --num_inference_steps 50 \
    --use_pixel_loss --pixel_loss_weight 0.1 --lpips_weight 0.1 \
    --use_plucker --plucker_adapter_dim 128 --use_cue_adapter --cue_adapter_dim 256 \
    --cue_adapter_blocks 15 30 45 --degrade_drop_prob 0.0 --reference_drop_prob 0.1 "$@"
