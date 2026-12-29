# Klein-4B 单流块结构化剪枝

在项目根目录运行。校准使用已有风格 LoRA、`text_style_kvcache` 和真实的 4 步去噪轨迹。剪枝只改变 20 个单流块内部的宽度，保留 5 个双流块、所有层号、3072 维残差和 128 维单头。训练继续更新一份 LoRA，不做最小二乘补偿。

## 1. 校准并保存 mask

下面使用 Bash。将路径、LoRA rank 和推理加载强度换成服务器当前配置。校准集使用项目的 JSON 数组或 JSONL，每条包含 `edit_image=[内容图, 风格图]`，无需目标图。训练集还需要 `image` 监督目标。使用固定 prompt 时，各条记录的 prompt 可省略或与缓存一致。验证集和测试集单独保留。

```bash
MODEL=/path/to/FLUX.2-klein-4B
LORA=/path/to/current_style_lora.safetensors
RANK=32
ALPHA=0.5
PROMPT_CACHE=./models/style_transfer/fixed_prompt_bf16.safetensors
DATA=/path/to/StyleExpert-40K
CALIB=/path/to/calibration.json
TRAIN=/path/to/train.json
REFS=/path/to/evaluation_refs
MASK=./prune/results/h20_m6912.safetensors
RUN=./models/style_transfer/h20_m6912

SIZES=(--height 768 --width 768
       --content-height 512 --content-width 512
       --style-height 512 --style-width 512)
MERGE=()
# 如需联合实验，把下一行取消注释。校准、训练和推理共用这些参数。
# MERGE=(--token-merge-ratio-attn 0.5 --token-merge-ratio-mlp 0.5 --token-merge-mlp-destination cycle)

python -m prune.structured_prune \
  --model-path "$MODEL" --lora-path "$LORA" --alpha "$ALPHA" \
  --prompt-embedding-path "$PROMPT_CACHE" \
  --dataset-base-path "$DATA" --metadata-path "$CALIB" --limit 128 \
  --steps 4 --seed 0 "${SIZES[@]}" "${MERGE[@]}" \
  --head-prune-ratio 0.1667 --mlp-prune-ratio 0.25 --output "$MASK"
```

两个参数都表示**移除比例**，默认各为 0，范围为 `[0, 1)`。每层分别将原宽度乘对应比例，四舍五入得到删除数，每层每路至少留一个单元。各层独立按分数降序保留，平分时优先保留原索引较小的单元。压紧时恢复原始顺序。示例每层保留 20/24 个头和 6912/9216 个通道。仅按结构计算，共减少 550,502,400 个 DiT 基模参数。实际延迟需实测。

| `.safetensors` 键 | Klein-4B 形状 | 含义 |
| --- | --- | --- |
| `head_mask` | `[20, 24]` | bool，每行对应 `single_0` 到 `single_19` 中的一层。True 保留 |
| `channel_mask` | `[20, 9216]` | bool，每列对应一个 SwiGLU 输出通道及配对的两路输入 |
| `head_score` | `[20, 24]` | FP32，整头输出贡献 |
| `channel_score` | `[20, 9216]` | FP32，单通道输出贡献 |

校准会融合指定强度的 LoRA。每个样本重新建立联合 KV，统计条件预填充和生成/内容动态计算。单元激活为 `X`，对应 `to_out` 的列为 `W`，分数为 `sqrt(E[||X Wᵀ||²])`。整头统计保留头内特征的相关性。MLP 取 SwiGLU 激活值，等价于激活 RMS 乘对应输出列的 L2 范数。该分数衡量单个单元对当前层投影的局部贡献，未包含残差门控、后续层和最终图像的变化。

每步按各分支实际进入投影的 token 求均值，启用合并时按合并后长度计。样本等权，默认时间步也等权，可用 `--step-weights 4 3 2 1` 或 `--timestep-weight-power 1` 调整。校准参数、LoRA 哈希、样本、时间步和合并配置保存在文件元数据 `calibration` 中。

## 2. 用已有分数直接改比例

`remask` 只读取原评分文件，不加载模型或数据。两个比例重新指定，省略的一路恢复全宽。原文件保留，已有输出默认拒绝覆盖。

```bash
python -m prune.structured_prune remask \
  --from-scores "$MASK" --head-prune-ratio 0 --mlp-prune-ratio 0.25 \
  --output ./prune/results/h24_m6912.safetensors

python -m prune.structured_prune remask \
  --from-scores "$MASK" --head-prune-ratio 0.1667 --mlp-prune-ratio 0 \
  --output ./prune/results/h20_m9216.safetensors
```

## 3. 训练、保存和续训

```bash
bash train.sh \
  --dataset_base_path "$DATA" --dataset_metadata_path "$TRAIN" \
  --model_id_with_origin_paths "$MODEL:transformer/*.safetensors,$MODEL:vae/diffusion_pytorch_model.safetensors" \
  --prompt_embedding_path "$PROMPT_CACHE" \
  --kv-mode off --style-kv-mode isolated \
  --structured-prune-mask "$MASK" --lora_checkpoint "$LORA" --lora_rank "$RANK" \
  "${SIZES[@]}" "${MERGE[@]}" --output_path "$RUN"
```

`train.sh` 中的学习率和训练步数沿用调用环境的配置。传 mask 后，脚本自动取消固定时间步 KV 的默认开关。Python 入口会为原始图像 SFT 选择 `isolated`，在创建优化器和 DDP 之前物理裁小基模与 PEFT 因子。校准的 `--alpha` 不会自动缩放训练初始化权重。独立教师 [OPD 入口](../README_OPD.md) 也支持同一参数，仅裁学生。

**保留 mask 和训练好的 LoRA 两个文件。** 标准 `step-*.safetensors` 只保存 LoRA。保存时恢复原始索引，将被剪掉的因子行或列填零，便于继续使用现有加载器。续训把 `--lora_checkpoint` 换成新 checkpoint，继续传同一份 `--structured-prune-mask`。漏传 mask 会运行完整宽度。训练目录的 `structured_prune.json` 记录 mask 路径、SHA-256、各层保留宽度和实际基模参数量。

## 4. 验证剪枝前后效果和速度

`REFS` 使用 `content_00.png` 到 `content_03.png` 和 `style_00.png` 到 `style_03.png`。以下三组固定 4 步、CFG 1、尺寸、seed 和合并设置。先用相同的 alpha 验证结构影响，再用独立验证集分别选择合适的加载强度。

```bash
RECOVERED="$RUN/step-2000.safetensors"  # 改为实际已保存的 checkpoint
BASE=(--model-path "$MODEL" --prompt-embedding-path "$PROMPT_CACHE"
      --references-dir "$REFS" --steps 4 --cfg 1 --seed 0 --warmup-runs 1
      --kv-mode off --style-kv-mode cached "${SIZES[@]}" "${MERGE[@]}")

python infer.py "${BASE[@]}" --lora-path "$LORA" --alpha "$ALPHA" \
  --output-dir ./datasets/outputs/width_baseline
python infer.py "${BASE[@]}" --lora-path "$LORA" --alpha "$ALPHA" \
  --structured-prune-mask "$MASK" --output-dir ./datasets/outputs/width_pruned
python infer.py "${BASE[@]}" --lora-path "$RECOVERED" --alpha "$ALPHA" \
  --structured-prune-mask "$MASK" --output-dir ./datasets/outputs/width_recovered
```

检查人物数量、主体布局、细线和风格材质。正式延迟比较使用 `timing.json` 的 `style_kv_cache.mean_warm_pipeline_seconds`。另换输出目录加 `--profile-components`，分看 `cache_build` 和 `cached_compute`。参见[计时口径](../README_KVCACHE.md#分别测量缓存建立与读取缓存的-dit-计算)。

## 接入规则

推理先加载原模型并融合 LoRA，然后依次执行 `attach_style_kv_cache(pipe, "cached")`、`attach_structured_prune(pipe, mask_path)` 和可选的 `attach_token_merge(pipe, ...)`。训练以同样的顺序接入，保留可训练 LoRA 并使用 `isolated`。切换策略需重新加载原模型。补丁在挂载时清空旧 KV。

- 每个保留头同步选择 Q、K、V 对应行及输出投影列。每个保留通道同步选择 gate、up 两段行及 MLP 输出列。输入投影只裁 LoRA B 的行，输出投影只裁 LoRA A 的列。
- 无合并时保留两次融合投影。合并时沿用[现有 Token Merging 参数](../README_PATCHES.md#统一参数)，包括 MLP 逐层比例。合并层号仍按完整 25 层编号。mask 不会自动开启合并。
- 结构化剪枝不与整层跳过、动态 Token Pruning 或 `--kv-mode on` 组合。支持常规浮点权重和标准 PEFT Linear LoRA。
