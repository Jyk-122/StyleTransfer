# 独立教师的 OPD LoRA 训练

入口：[train_opd_lora_isoteacher.py](examples/flux2/model_training/special/opd/train_opd_lora_isoteacher.py)。原来的 `train_opd_lora.py` 和 `diffsynth/` 源码不变。

- 学生 `self.pipe`：基模 + 一份可训练 LoRA，可启用现有 KV isolation、attention/MLP token merging。
- 教师 `self.teacher_pipe`：重新加载基模，融合已验证的风格 LoRA，冻结并保持 eval；所有教师预测在 `no_grad` 下执行。教师不挂 token merging，也不切换学生的 adapter。
- 默认教师、学生都使用 `text_style_kvcache` 的 `isolated` 模式、CFG 1。训练重算条件分支，学生保留梯度；推理时用 `cached` 模式复用条件 K/V。
- [固定条件时间步的学生](#fixed-kv-opd) 训练和推理都用 `--kv-mode on`。教师仍使用原有的 `isolated` 模式。
- 教师可以用 `--opd_teacher_style_kv_mode off` 做原始全注意力诊断。教师 KV 模式独立于学生。
- 文本 embedding 和两张参考图的 VAE latent 只计算一次，作为冻结的条件输入复用。两边的 DiT、scheduler、KV controller 独立。教师不保留第二份文本编码器/VAE。

## 从现有训练配置启动

在工程根目录运行下面的示例，将路径替换为服务器实际路径。数据仍为现有 metadata 格式：`image` 加 `edit_image=[内容图, 风格图]`；使用固定 prompt cache 时可省略 metadata 中的 prompt。

```bash
MODEL_PATH=/path/to/FLUX.2-klein-4B
DATASET_PATH=/path/to/StyleExpert-40K
METADATA_PATH=/path/to/metadata.json
TEACHER_LORA=/path/to/validated_style_lora.safetensors
PROMPT_CACHE=/path/to/fixed_prompt_bf16.safetensors

DIFFSYNTH_SKIP_DOWNLOAD=true accelerate launch \
  examples/flux2/model_training/special/opd/train_opd_lora_isoteacher.py \
  --dataset_base_path "$DATASET_PATH" \
  --dataset_metadata_path "$METADATA_PATH" \
  --data_file_keys image,edit_image \
  --extra_inputs edit_image \
  --height 768 --width 768 \
  --content-max-pixels 262144 --style-max-pixels 262144 \
  --model_id_with_origin_paths "$MODEL_PATH:transformer/*.safetensors,$MODEL_PATH:vae/diffusion_pytorch_model.safetensors" \
  --prompt_embedding_path "$PROMPT_CACHE" \
  --opd_teacher_model_id_with_origin_paths "$MODEL_PATH:transformer/*.safetensors" \
  --opd_teacher_lora_path "$TEACHER_LORA" \
  --opd_teacher_lora_alpha 0.5 \
  --opd_teacher_style_kv_mode isolated \
  --opd_teacher_steps 4 --opd_student_steps 2 \
  --opd_teacher_cfg 1 --opd_student_cfg 1 \
  --opd_num_distill_steps 1 --opd_min_distill_idx 0 \
  --style-kv-mode isolated \
  --token-merge-algorithm tomesd \
  --token-merge-ratio-attn 0.50 --token-merge-ratio-mlp 0.50 \
  --lora_rank 32 \
  --learning_rate 1e-5 --num_epochs 1 --save_steps 500 \
  --use_gradient_checkpointing \
  --enable_tensorboard_log --enable_csv_log \
  --output_path ./models/style_transfer/opd_isoteacher_4to2
```

示例中的 alpha=0.5、merging ratio=0.25 是实验配置，需要换成已验证的教师强度与待适配的学生结构。默认 `lora_target_modules` 与本工程 `train.sh` 的 Klein-4B 配置一致，rank 默认 32；若初始化 LoRA 使用了其他 rank/targets，必须相应指定。脚本检查 checkpoint 的 LoRA keys 是否完整匹配。

不使用固定 prompt cache 时，在学生模型列表中加入 `text_encoder/*.safetensors` 并指定 `--tokenizer_path`。教师复用学生编码后的条件，因此教师模型覆盖选项仅适用于与学生共享文本/latent 接口的 FLUX.2 DiT；不能用来跨架构切换到 Qwen-Image。

不指定教师模型路径时，默认沿用学生的基模路径。指定只有 transformer 的教师配置可以避免初始化时重复加载 VAE。

<a id="fixed-kv-opd"></a>

## 两步学生使用固定条件时间步

沿用上面的路径变量。下面的教师保持 4 步和原有 text + style 隔离。学生使用 2 步，text、style、content 固定为 `t=0`，content 不读取 output。学生 rollout 和带梯度的前向都会重算条件。学生只传 `--kv-mode on`，省略 `--style-kv-mode` 和 token merging 参数。

```bash
DIFFSYNTH_SKIP_DOWNLOAD=true accelerate launch \
  examples/flux2/model_training/special/opd/train_opd_lora_isoteacher.py \
  --dataset_base_path "$DATASET_PATH" --dataset_metadata_path "$METADATA_PATH" \
  --data_file_keys image,edit_image --extra_inputs edit_image \
  --height 768 --width 768 --content-max-pixels 1048576 --style-max-pixels 262144 \
  --model_id_with_origin_paths "$MODEL_PATH:transformer/*.safetensors,$MODEL_PATH:vae/diffusion_pytorch_model.safetensors" \
  --prompt_embedding_path "$PROMPT_CACHE" \
  --opd_teacher_model_id_with_origin_paths "$MODEL_PATH:transformer/*.safetensors" \
  --opd_teacher_lora_path "$TEACHER_LORA" --opd_teacher_lora_alpha 0.5 \
  --opd_teacher_style_kv_mode isolated --opd_teacher_steps 4 --opd_student_steps 2 \
  --opd_teacher_cfg 1 --opd_student_cfg 1 --opd_num_distill_steps 1 \
  --kv-mode on --lora_rank 32 --use_gradient_checkpointing \
  --learning_rate 1e-5 --num_epochs 1 --save_steps 500 \
  --output_path ./models/style_transfer/opd_kv_fixed_4to2

python infer.py --model-path "$MODEL_PATH" --prompt-embedding-path "$PROMPT_CACHE" \
  --references-dir /path/to/examples --content-count 4 --style-count 4 \
  --height 768 --width 768 --content-max-pixels 1048576 --style-max-pixels 262144 \
  --lora-path ./models/style_transfer/opd_kv_fixed_4to2/step-500.safetensors --alpha 1 \
  --kv-mode on --steps 2 --cfg 1 --seed 0 --warmup-runs 1 \
  --output-dir ./datasets/outputs/opd_kv_fixed_2step
```

若学生已完成新模式 SFT，可用 `--lora_checkpoint` 指定该权重初始化学生。教师路径和加载强度保持独立。`opd.json` 的 `student_kv_mode` 记录新开关，缓存统计见 [README_KVCACHE.md](README_KVCACHE.md#fixed-kv)。

## LoRA 初始化、保存和续训

| 配置 | 学生初始化行为 |
| --- | --- |
| 不传 `--lora_checkpoint` | 从教师 LoRA 独立初始化，默认使用教师 alpha |
| 显式传 `--lora_checkpoint` | 从该 checkpoint 初始化，默认 alpha=1 |
| 传 `--opd_student_lora_alpha` | 覆盖上述默认强度，乘入学生的 B 矩阵 |

教师 alpha 仅用于融合教师 LoRA。学生初始化强度写入权重，不依赖临时 adapter scale。导出的 `.safetensors` **只包含学生 LoRA**，在原始基模上以 alpha=1 加载即可恢复训练时的有效强度；它替换初始化 LoRA，不需要叠加旧 LoRA。教师和基模权重不写入该文件。

例如由 2 步 checkpoint 继续训练到 1 步，保持教师为原来已验证的模型，并设置：

```bash
--lora_checkpoint /path/to/opd_2step.safetensors \
--opd_student_steps 1 \
--output_path ./models/style_transfer/opd_isoteacher_4to1
```

此时学生初始化强度默认 1，避免重复乘教师的 0.5。`--lora_checkpoint` 是权重续训，不恢复优化器/数据进度。

## 时间步与损失

1. 默认使用本仓库 `FlowMatchScheduler("FLUX.2")`，根据实际目标图像的 `height//16 * width//16` 与教师/学生各自步数生成 schedule。相同尺寸和步数的 schedule 固定；2 步 schedule 不一定是 4 步的子集。每种尺寸首次出现时打印实际 sigmas/timesteps。
2. 学生从随机噪声出发，在固定 schedule 上完整 rollout，整个 rollout 不保留计算图。
3. 从 `[opd_min_distill_idx, 学生步数)` 中无放回随机选 `opd_num_distill_steps` 个节点。只有这些节点重新前向并回传梯度；1 步训练只能选第 0 步。
4. 对选中的区间 `[sigma_start, sigma_end]`，教师从学生当前 latent 开始，经过落在区间内的教师节点，**精确走到该区间的 sigma_end**。除最后一个区间外，不直接走到 0。
5. 监督目标是教师在该区间的等效 Euler 速度：`sum((sigma_next - sigma) * teacher_velocity) / (sigma_end - sigma_start)`。用 FP32 累加位移，避免 BF16 下相近端点相减造成精度损失；教师中间 latent 更新保持模型 dtype。学生速度与该目标做 MSE，多个抽样节点的 loss 取平均。

这是 on-policy 区间蒸馏，不使用常规 SFT 的随机连续 timestep 或 `noise - target_latent` 监督。metadata 中 `image` 的尺寸决定生成尺寸；其像素不参与目标图像重建损失，也不做目标图像 VAE 编码。初始化教师的质量决定监督质量。

需要复现实验 schedule 时可传 `--opd_teacher_sigmas/--opd_student_sigmas` 或相应 `timesteps`。显式节点覆盖 steps，要求从 sigma=1 开始、严格递减且大于 0；末端 0 隐式补齐，不是额外的网络调用。只传一项时按 `timestep=1000*sigma` 推导另一项；两项都传则校验一致。显式 schedule 训练后，推理也必须使用相同 schedule。

建议先用 `--opd_student_steps 4` 检查结构改造的适配，再比较 2 步、1 步。评测固定输入、seed、分辨率、KV/merging 参数；同时检查内容保持、风格强度、清晰度。一步模型的质量需要实际训练验证，这个入口不保证一步即可达到教师质量。

## 支持范围与记录

当前入口支持原始图片、单个 DiT LoRA、CFG 1、KV isolation、现有 token merging、固定 prompt cache、独立参考图尺寸、梯度检查点和常规 Accelerate 训练流程。暂不接入缓存 SFT 数据、token/layer pruning、量化、模型/优化器 CPU offload、preset LoRA 或训练模板；传入不兼容配置会明确报错。`--initialize_model_on_cpu` 仍可用，它只影响初始化位置。

输出目录保存 `opd.json`、`training_args.json`，启用 merging 时还保存 `token_merge.json`。推理要加载导出的新 LoRA，并复现对应学生步数和结构参数。

本地开发检查使用小型随机 FLUX.2，无需下载 4B 权重：

```bash
python -m unittest -v dev_tests.test_opd_isoteacher
```

`dev_tests/` 按本工程约定仅保留本地，不是部署依赖；测试不替代正式模型的质量、GPU 显存或延迟验证。
