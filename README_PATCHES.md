# DiT 实例补丁

统一使用根目录 `patch_<功能>.py` 和 `attach_<功能>(...)`，保持 `diffsynth/` 源码不变。KV 补丁修改实例的注意力行为；剪层补丁通过 `MethodType` 替换当前 DiT 实例的 forward，在补丁内的两段 block 循环中执行 `continue`。模型类和其他未 attach 的实例不受影响。

| 模块 | attach 函数 | 作用 | 入口参数 |
| --- | --- | --- | --- |
| `patch_style_kv_cache.py` | `attach_style_kv_cache(pipe, mode)` | 文本 + 风格隔离注意力 / KV 缓存 | `--style-kv-mode` |
| `patch_layer_prune.py` | `attach_layer_prune(model, importance_path, target_params_b)` | 按重要性选择参与计算的层，跳过其余层 | `--layer-prune-scores` + `--target-params-b` |

原 `style_kv_cache.py` 已改名；运行时属性仍叫 `pipe.style_kv_cache`，原有 `--style-kv-mode` 参数保持可用。

## 静态跳层的含义

**完整模型和 LoRA 照常加载，层数、层号、参数对象及 `state_dict` 键名都不变。** `attach_layer_prune` 按重要性选出跳过层，设置 `_layer_prune_skip=True` 并绑定 `patch_layer_prune.py` 中的 forward。该 forward 保持原有嵌入、调制、KV 键及输出计算，在调用 block 和 gradient checkpoint 之前执行跳过判断，Attention、MLP、LoRA 均不会计算。

`target_params_b` 是**参与计算的 DiT 主干参数量上限**，单位是十进制 B（1B = 1,000,000,000 参数），包括共享非 block 参数，不含 LoRA A/B、VAE 和文本编码器。2B 预算并不表示实际 FLOPs 恰好减半，或内存中只驻留 2B 权重；当前完整主干仍然保留。理论上物理裁剪后的主干权重大小可用 `active_parameters × 每参数字节数` 估算。

选层规则保持不变：校验评分文件中的层名和主干参数量，按重要性从低到高逐层跳过，直到活动参数量不超过预算；同分按原执行顺序选择。双流和单流层的参数量不同，整层选择是离散的，实际活动参数量可能略低于 2B。预算低于共享参数量时会报错。

KV 预填充和正常去噪使用同一 DiT forward，因此都跳过这些层。缓存键继续使用原始层号，例如 `double_0`、`double_2`，不会重排。若 KV 补丁已启用，设置跳层时会清空旧 banks，后续按新结构重新建立。

## 推理

在原有 `infer.py` 命令中增加：

```bash
--layer-prune-scores /path/to/layer_score_amber.safetensors \
--target-params-b 2.0
```

换成 `layer_score_tinyfusion.safetensors` 即使用另一份排名。其余模型、LoRA、参考图、尺寸、seed 参数沿用原命令；主要验收仍为 `--steps 4 --cfg 1`。

- 两个剪层参数都不传时不启用；启用时必须同时提供。
- 剪层时未显式设置 KV 模式，默认 `cached`；显式 `off` 会报错。可用 `isolated` 做一致性检查。
- 未剪层且未指定 KV 模式时沿用 `off`；正式未剪枝对照应显式使用 `--style-kv-mode cached`。
- `--plan-only` 检查评分和输入，不加载模型。

## 固定剪层后的 LoRA 续训

训练端直接复用 `attach_layer_prune`，顺序为：

1. 加载完整原模型。
2. `switch_pipe_to_training_mode` 创建一组 LoRA，使用原有加载逻辑读入 `--lora_checkpoint`。
3. `attach_layer_prune` 设置跳过标记，并冻结跳过层（包括该层 LoRA）。
4. 启用 `isolated` KV patch，再创建 optimizer。

活动层继续训练同一组 LoRA；跳过层不进入 optimizer，不产生梯度。没有额外的 `canonical_lora` 加载步骤，也没有 LoRA 层号映射。两组排名实验从**同一份原始 LoRA** 初始化，分别使用独立输出目录：

```bash
bash train.sh \
  --lora_checkpoint /path/to/current_style_lora.safetensors \
  --layer-prune-scores /path/to/layer_score_amber.safetensors \
  --target-params-b 2.0 \
  --output_path ./models/style_transfer/amber_2b

bash train.sh \
  --lora_checkpoint /path/to/current_style_lora.safetensors \
  --layer-prune-scores /path/to/layer_score_tinyfusion.safetensors \
  --target-params-b 2.0 \
  --output_path ./models/style_transfer/tinyfusion_2b
```

`train.sh` 会转发末尾附加参数。`--lora_rank` 和 `--lora_target_modules` 应与初始化 checkpoint 一致，目标模块始终使用原始层号。这里不使用 `--preset_lora_path`，不增加第二组 LoRA。`--lora_checkpoint` 初始化权重，不恢复 optimizer 或训练步数。

剪枝训练采用 raw-image `sft`、`--lora_base_model dit` 和 `--extra_inputs edit_image`（内容图、风格图顺序）。未指定 KV 模式时自动选用 `isolated`；每步重算条件分支并保留梯度。未传剪层参数时保留原有训练行为。数据路径和学习率等继续使用实际服务器配置；本地 `train.sh` 仍是旧配置快照。

原有训练保存逻辑只导出可训练参数，因此结果 `.safetensors` 只含**活动层更新后的 LoRA**，名称就是模型中的原始层号，不需要任何转换。推理或继续训练时加载这一个 checkpoint，再指定同一评分文件和预算即可，不需要再加载初始化 LoRA。比较新的跳层集合时，应重新从完整原始 LoRA 开始。

本次沿用原训练的 LoRA 缩放（`lora_alpha = lora_rank`，有效系数为 1）；推理的 `--alpha` 仍单独控制加载强度。验证保存前后的一致性时使用 `--alpha 1`，正式质量比较时再在固定验证集上选取合适的强度。

## Python API

```python
from patch_layer_prune import attach_layer_prune
from patch_style_kv_cache import attach_style_kv_cache

# pipe 已加载完整原模型和 LoRA。
report = attach_layer_prune(
    pipe,  # 也支持 pipe.dit
    importance_path="layer_score_amber.safetensors",
    target_params_b=2.0,
)
attach_style_kv_cache(pipe, mode="cached")  # 训练使用 isolated

print(report.kept_layers)          # 活动层，原执行顺序
print(report.skipped_layers)       # 跳过层，重要性升序
print(report.active_parameters)   # 参与计算的主干参数量
print(report.original_parameters) # 完整主干参数量；权重仍全部加载
```

两个可选参数都省略时返回 `None`。报告保存在 `dit.layer_prune`，传入 pipeline 时也保存在 `pipe.layer_prune`；`report.stats()` 可直接 JSON 序列化。单个实例只设置一次静态跳层；比较另一预算或排名时重新加载模型。训练务必在 LoRA 初始化后、optimizer 创建前调用。

## 结果记录与验证

训练和推理输出目录均保存 `layer_prune.json`，记录 `mode: "skip"`、评分 SHA256、预算、活动/跳过层集合、完整和活动主干参数量。存在未融合 LoRA 时另记录 `original_lora_parameters` / `active_lora_parameters`。没有重编号映射。

推理 `timing.json` 也包含报告；`infer_config.json` 和 `manifest.jsonl` 记录评分哈希及预算。训练 `training_args.json` 继续保存原始训练参数。不同评分/预算使用不同输出目录。

本地小尺寸真实 FLUX block 测试检查：跳过层调用次数为零（包括 KV 预填充、去噪和 checkpoint）、与物理删层的前向结果一致、KV 原层号不变、保留层反向传播，以及标准 LoRA 保存/回载。端到端 GPU 延迟收益需在实际模型上测量，不能直接按参数量比例推算。
