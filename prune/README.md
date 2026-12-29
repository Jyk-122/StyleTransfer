# 静态整层重要性评分

单流块的 attention head 和 SwiGLU 通道剪枝请参见[结构化剪枝、LoRA 训练与推理](STRUCTURED.md)。

两个入口都基于当前 **FLUX.2-klein-4B + 已有 LoRA + text_style_kvcache**，默认 **4 步、CFG 1**。不使用 HPS、FID 或人工图像评分；不修改 DiffSynth 源码，也不自动删除模型层。

| 入口 | 输出分数 | 排序方向 |
| --- | --- | --- |
| `layer_score_amber.py` | 在原模型轨迹上，单层删除引起的加权 velocity MSE | 越低越优先剪 |
| `layer_score_tinyfusion.py` | 联合训练门控和 LoRA 后的逐层保留概率 | 越低越优先剪 |

两个分数的数值尺度不同，不能跨方法直接比较数值大小。每个文件独立排序。

## 数据和共同参数

使用与现有训练一致的 JSON 数组 / JSONL，每条包含 `edit_image=[内容图, 风格图]`，例如：

```json
[
  {
    "edit_image": ["content/a.png", "style/b.png"],
    "prompt": "Transfer the visual style of image 2 to image 1 while preserving the content, structure, objects and layout of image 1."
  }
]
```

相对图片路径基于 `--dataset-base-path`；未设置时基于 metadata 所在文件夹。现有 metadata 的 `image` 监督目标可以保留，但评分不读取它。请使用独立的校准/训练子集，另外保留验证与测试数据。

- `--model-path`：本地 Klein-4B 模型目录，与 `infer.py` 的目录结构一致。
- `--lora-path`：当前风格迁移 LoRA，必填。支持本项目 DiffSynth/PEFT A/B（含 `.default`）命名；不匹配的层会报错。
- `--alpha`：当前推理的 LoRA 加载强度，默认 0.5。应设置为实际基线使用的值。
- `--limit`：固定抽样的原始图像对数，默认 64；0 为全部。`--selection-seed` 默认 42。
- `--seed`：默认生成 seed，0；`--seeds 0 1 2` 可以给每对图像使用多个 seed。
- `--prompt`：显式覆盖 metadata 的 prompt；缺少 prompt 时使用项目的默认指令。
- `--prompt-embedding-path ./models/style_transfer/fixed_prompt_bf16.safetensors`：可选，复用固定 prompt，跳过文本编码器。prompt 和 dtype 必须匹配缓存。
- `--content-max-pixels` / `--style-max-pixels`，或分别设置 `--content-height --content-width` / `--style-height --style-width`：沿用当前参考图预处理。未设置时沿用 pipeline 的约 1024² 面积规则，可能明显增加训练激活内存。
- `--timestep-weight-power`：默认 1，即按 `(t/1000)` 加权并归一化；0 为均匀权重。也可设置 `--step-weights 4 3 2 1`，顺序与采样时间步一致。这是可配置的工程选择，不声称是 Amber 原文唯一的权重核。
- `--output`：重要性 safetensors，必填；已有输出默认拒绝覆盖，可以显式设置 `--overwrite`。

不提供切回全量双向注意力的选项。下面的参考图尺寸仅为示例，比较方法时应保持与当前推理基线相同。

## Amber：单层消融

在仓库根目录运行：

```bash
python -m prune.layer_score_amber \
  --model-path /path/to/FLUX.2-klein-4B \
  --lora-path /path/to/current_style_lora.safetensors \
  --alpha 0.5 \
  --metadata-path /path/to/calibration.json \
  --dataset-base-path /path/to/dataset \
  --limit 64 --seeds 0 1 \
  --steps 4 --height 768 --width 768 \
  --content-max-pixels 1048576 --style-max-pixels 262144 \
  --output prune/results/amber.safetensors
```

也支持 `python prune/layer_score_amber.py ...`。

处理每个内容/风格/seed 组合时：

1. 融合当前 LoRA 的原模型使用 `cached` 模式，产生实际 4 步轨迹，保存每步输入 latent 和 velocity。
2. 对每个 double / single block，完整跳过该 block；双流 block 同时跳过图像与文本两路。
3. **清空缓存，并在删除该层的模型上重建全部时间步的 text/style KV。** 后续静态分支状态也会随删层变化，不能复用原模型的 KV。
4. 给候选输入同一份原模型 latent，比较生成 token 对应的 velocity MSE。对时间步加权，对样本等权平均。

这是 teacher-state 敏感度，不是删层模型自行 rollout 后的图像指标，也不是恢复训练后的敏感度。所有层都会得到分数，不自动保护第一层或最后一层。附加 metadata 记录每步误差、样本分数标准差及归一化时间权重。

参考：[Amber-Image §2.1.1](https://arxiv.org/html/2602.17047)。这里只实现评分，不包含原文后续权重平均和恢复训练。

## TinyFusion 思路：逐层门控与 LoRA 联合训练

```bash
python -m prune.layer_score_tinyfusion \
  --model-path /path/to/FLUX.2-klein-4B \
  --lora-path /path/to/current_style_lora.safetensors \
  --alpha 0.5 \
  --metadata-path /path/to/search_train.json \
  --dataset-base-path /path/to/dataset \
  --limit 256 --seeds 0 1 \
  --steps 4 --height 768 --width 768 \
  --content-max-pixels 1048576 --style-max-pixels 262144 \
  --target-params-b 2.0 \
  --train-steps 1000 --gate-lr 0.02 --lora-lr 1e-5 \
  --output prune/results/tinyfusion.safetensors \
  --save-lora prune/results/tinyfusion_search_lora.safetensors
```

这是用户提出的**独立逐层权重版本，借鉴 TinyFusion 的可学习剪层与恢复思想**，并非原论文的分组离散 mask 搜索复现。[TinyFusion 原文](https://arxiv.org/html/2412.01199)

- 每层学习一个 logit，重要性输出为 `sigmoid(logit)`。默认使用 Binary Concrete / straight-through 门控：前向为 0/1，反向使用连续近似。双流的文本与图像共享门控，同一次训练更新的所有采样时间步也共享同一组门控。`--soft-gates` 可以改为连续门控。
- 门控作用于整个 block 的残差：`h + gate * (block(h) - h)`。搜索时即使门控为 0，仍计算残差以获得门控梯度；搜索本身不是加速推理。
- Teacher 使用固定的当前 LoRA 和 `cached` 模式。Student 使用相同 patch 的 `isolated` 模式，文本/风格互相可见、但不能读取生成/内容。训练每次重算条件分支并保留梯度，不读取陈旧的推理 KV。
- 已有 LoRA 的 A/B 作为可训练 A/B 的初始化，rank 和目标模块从 checkpoint 自动读取。共享的冻结 backbone 先融合当前 LoRA，student 增量写成 `alpha * (B A - B_initial A_initial)`；因此初始化增量严格为零，不会重复叠加 LoRA。原模型的融合权重始终不更新，teacher 缓存不会受到 student 训练影响。
- 损失为原模型轨迹上的归一化 velocity MSE，加参数预算惩罚：`KD + budget_weight * (expected_param_ratio - target_ratio)^2`。KD 每步除以原模型 velocity 的均方值，再按时间权重平均。
- 参数预算包括不能按 block 删除的共享参数，并按每个 block 的实际参数量计费。它不是层数比例，也不是 FLOPs 或延迟比例。默认目标保留总 DiT 参数量的 50%；`--target-params-b 2.0` 表示绝对 2B，或者使用 `--target-param-ratio 0.5`。
- 默认 200 次更新内逐渐收紧预算，最多不超过总更新数；温度从 1 下降到 0.5。每次优化更新使用一组内容/风格/seed 的全部采样步，逐步 backward 以控制激活内存。默认开启 gradient checkpointing，必要时可加 `--gradient-checkpointing-offload`。
- 默认每 100 次更新写一次分数，metadata 的 `complete` 区分中间结果与完整运行，`completed_updates` 记录实际更新数。这些快照只供查看评分，不是可恢复优化器状态的训练 checkpoint。
- 日志和 metadata 都记录实际期望参数量。软预算惩罚不保证正好达到目标；请检查收敛情况，再根据分数和每层参数量选择离散结构。
- `--save-lora` 可选，保存搜索阶段的 LoRA，后续加载仍使用记录的 `alpha`。固定删层后的恢复训练应另做；此文件不能当作已验证的最终剪枝模型。训练入口现已支持评分文件 + 参数预算，并通过 `--lora_checkpoint` 继续训练同一组 LoRA，见 [固定剪层后的 LoRA 续训](../README_PATCHES.md#固定剪层后的-lora-续训)。公平比较两种排序时，应从同一份原始风格 LoRA 初始化。由于实际推理重新融合权重，BF16 舍入也可能带来细小差异。

这是单进程/单卡入口。无需 `accelerate launch`，不支持 DDP。实际 4B 模型的显存和运行时间需要在训练服务器上测量。

## safetensors 格式和排序

两种输出采用相同格式。张量部分**只有层的重要性**，例如：

```text
transformer_blocks.0             float32 scalar
...
transformer_blocks.4             float32 scalar
single_transformer_blocks.0      float32 scalar
...
single_transformer_blocks.19     float32 scalar
```

层数以实际加载的模型为准。直接排序：

```python
import json
from safetensors import safe_open
from safetensors.torch import load_file

path = "prune/results/amber.safetensors"
scores = load_file(path)
with safe_open(path, framework="pt", device="cpu") as f:
    metadata = json.loads(f.metadata()["layer_importance"])

counts = {layer["name"]: layer["parameters"] for layer in metadata["layers"]}
remaining = metadata["total_dit_parameters"]
for name in sorted(metadata["layer_order"], key=lambda name: scores[name].item()):
    remaining -= counts[name]
    print(name, scores[name].item(), "删到这里剩余", remaining / 1e9, "B")
```

metadata 还包括方法、原始层顺序、每层/共享参数量、LoRA 与数据哈希、输入和预处理设置、KV 模式、采样步数、seed 等。参数量只统计 DiT，不包括 VAE、文本编码器、激活或 KV 存储。

单层排名不能保证多层组合损失可加。这个目录完成的是**评分与排序依据的导出**；根目录的 `patch_layer_prune.py` 根据评分设置静态跳层，完整权重和原始层号保持不变。训练端也复用同一补丁，继续训练活动层的同一组 LoRA，详见 [补丁接口与训练/推理使用说明](../README_PATCHES.md)。

已有评分文件可直接传给推理入口，无需重新评分：

```bash
python infer.py \
  --layer-prune-scores /path/to/layer_score_amber.safetensors \
  --target-params-b 2.0 \
  --style-kv-mode cached \
  --output-dir prune/results/amber_2b_images
```

其余模型、LoRA、参考图、尺寸参数沿用当前推理设置。换成 `layer_score_tinyfusion.safetensors` 即使用该排名。预算包含共享 DiT 参数，活动主干参数量不超过预算；完整权重仍加载。输出目录中的 `layer_prune.json` 记录活动/跳过层及参数量，层号无需重排。

## 本地验证

开发测试位于本项目已忽略的 `dev_tests/test_prune.py`：

```bash
python -m unittest dev_tests.test_prune dev_tests.test_style_kv_cache -v
```

使用小尺寸真实 FLUX blocks，覆盖推理轨迹一致性、消融与物理删除对照、KV 重建、teacher 不受 LoRA 更新影响、门控/LoRA 梯度与 checkpoint 一致性，以及两个入口的 safetensors 导出。测试不需要正式模型权重，不能替代 4B 模型质量与 GPU 显存验证。
