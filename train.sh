# Independent sizes, for example:
# bash train.sh --height 768 --width 768 --content-height 1024 --content-width 1024 --style-height 512 --style-width 512
# Omit the new reference flags to keep the previous preprocessing behavior.
# Single-block head/channel pruning, optionally with the token merging flags below:
# bash train.sh --structured-prune-mask /path/to/mask.safetensors \
#   --lora_checkpoint /path/to/style_lora.safetensors --output_path ./models/style_transfer/structured
# Global content-guided DaTMe on both MLP grids, ToMeSD on text/style attention:
# bash train.sh --kv-mode off --style-kv-mode isolated --lora_checkpoint /path/to/style_lora.safetensors \
#   --token-merge-algorithm datme --token-merge-ratio-mlp 0.5 --token-merge-ratio-attn 0.5 \
#   --output_path ./models/style_transfer/datme_global_m050_a050
# To spread MLP destinations across 2x2 cells with the same budget, use
# --token-merge-algorithm datme_coverage and a separate --output_path.
# For tomesd, datme or datme_coverage, add --token-merge-mlp-destination cycle
# --token-merge-seed 0 to refresh MLP destinations per layer and timestep.
# Use random for independent draws or fixed (default) for previous experiments.
# ToMeSD text/style attention merging, after validating training-free quality/speed:
# bash train.sh --lora_checkpoint /path/to/style_lora.safetensors \
#   --token-merge-algorithm tomesd --token-merge-ratio-mlp 0.0 --token-merge-ratio-attn 0.25 \
#   --output_path ./models/style_transfer/merge_tomesd_attn_text_style025
# Each ratio defaults to 0 (disabled); attention merges text/style with tomesd.
# Optional MLP merging still targets output/content; keep it 0 for this experiment.
# For MLP-only comparisons, toma and tomesd_mlerp remain available.
# Default layers: all; select e.g.
# --token-merge-layers double_0-4,single_5-19. Ratio means REMOVED tokens.
# Static layer skipping (weights/IDs stay intact) + continuation of the SAME LoRA:
# bash train.sh --lora_checkpoint /path/to/style_lora.safetensors \
#   --layer-prune-scores /path/to/layer_score_amber.safetensors --target-params-b 2.0 \
#   --output_path ./models/style_transfer/amber_2b
# For TinyFusion, change the score file and use a separate output_path.
# Dynamic token pruning, based on text_style_kvcache, with the SAME LoRA:
# bash train.sh --lora_checkpoint /path/to/style_lora.safetensors \
#   --token-prune-keep-ratio 0.8 --token-prune-budget-weight 1.0 \
#   --token-prune-temperature 1.0 --gradient_accumulation_steps 4 \
#   --output_path ./models/style_transfer/token_keep08
# Saved step-*.safetensors contain LoRA + routers. Pass that file to infer.py
# with --token-prune --style-kv-mode cached; do not use layer-prune flags together.
# Grouped budgets: replace --token-prune-keep-ratio with BOTH flags below:
#   --token-prune-content-output-keep-ratio 0.8 --token-prune-text-style-keep-ratio 0.95
# Optional independent weights (default: inherit --token-prune-budget-weight):
#   --token-prune-content-output-budget-weight 1.0 --token-prune-text-style-budget-weight 1.0
# Progress shows loss / co_prune / ts_prune (prune = 1 - keep).
# TensorBoard: content_output/{keep_ratio,prune_ratio}, text_style/{keep_ratio,prune_ratio}.
# tensorboard --logdir <output_path>/tensorboard_log

# Structured pruning and token merging select isolated text/style KV in Python.
default_kv_args=(--kv-mode on)
default_content_args=(--content-max-pixels 1048576)
default_style_args=(--style-max-pixels 262144)
for arg in "$@"; do
  # Explicit reference dimensions and max-pixel limits are mutually exclusive.
  option="${arg%%=*}"
  case "${option//_/-}" in
    --structured-prune-mask|--token-merge-*|--style-kv-mode|--kv-mode) default_kv_args=() ;;
    --content-height|--content-width|--content-max-pixels) default_content_args=() ;;
    --style-height|--style-width|--style-max-pixels) default_style_args=() ;;
  esac
done

# DIFFSYNTH_ATTENTION_IMPLEMENTATION=flash_attention_2 \
DIFFSYNTH_SKIP_DOWNLOAD=true \
CUDA_VISIBLE_DEVICES=0,1 \
accelerate launch examples/flux2/model_training/train.py \
  --dataset_base_path /data3/jiangyikun/AIGC/DiffSynth-Studio/datasets/OmniStyle-150k/ \
  --dataset_metadata_path /data3/jiangyikun/AIGC/DiffSynth-Studio/datasets/style_transfer/OmniStyle-150k/metadata.json \
  --data_file_keys "image,edit_image" \
  --dataset_num_workers 16 \
  --extra_inputs "edit_image" \
  --max_pixels 1048576 \
  "${default_content_args[@]}" \
  "${default_style_args[@]}" \
  --dataset_repeat 1 \
  --model_id_with_origin_paths "/data3/jiangyikun/AIGC/models/FLUX.2-klein-4B:text_encoder/*.safetensors,/data3/jiangyikun/AIGC/models/FLUX.2-klein-4B:transformer/*.safetensors,/data3/jiangyikun/AIGC/models/FLUX.2-klein-4B:vae/diffusion_pytorch_model.safetensors" \
  --tokenizer_path "/data3/jiangyikun/AIGC/models/FLUX.2-klein-4B:tokenizer/" \
  --prompt_embedding_path "./models/style_transfer/fixed_prompt_bf16.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 2 \
  --save_steps 2000 \
  --remove_prefix_in_ckpt "pipe.dit." \
  "${default_kv_args[@]}" \
  --output_path "./models/style_transfer/FLUX.2-klein-4B_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "to_q,to_k,to_v,to_out.0,add_q_proj,add_k_proj,add_v_proj,to_add_out,linear_in,linear_out,to_qkv_mlp_proj,single_transformer_blocks.0.attn.to_out,single_transformer_blocks.1.attn.to_out,single_transformer_blocks.2.attn.to_out,single_transformer_blocks.3.attn.to_out,single_transformer_blocks.4.attn.to_out,single_transformer_blocks.5.attn.to_out,single_transformer_blocks.6.attn.to_out,single_transformer_blocks.7.attn.to_out,single_transformer_blocks.8.attn.to_out,single_transformer_blocks.9.attn.to_out,single_transformer_blocks.10.attn.to_out,single_transformer_blocks.11.attn.to_out,single_transformer_blocks.12.attn.to_out,single_transformer_blocks.13.attn.to_out,single_transformer_blocks.14.attn.to_out,single_transformer_blocks.15.attn.to_out,single_transformer_blocks.16.attn.to_out,single_transformer_blocks.17.attn.to_out,single_transformer_blocks.18.attn.to_out,single_transformer_blocks.19.attn.to_out" \
  --lora_rank 32 \
  --enable_tensorboard_log \
  "$@"
#   --use_gradient_checkpointing 			


