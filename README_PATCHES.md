# DiT 实例补丁

统一使用根目录 `patch_<功能>.py` 和 `attach_<功能>(...)`。补丁只修改传入的实例，保留 DiffSynth 模型实现。

| 模块 | attach 函数 | 作用 | 推理参数 |
| --- | --- | --- | --- |
| `patch_style_kv_cache.py` | `attach_style_kv_cache(pipe, mode)` | 文本 + 风格隔离注意力 / KV 缓存 | `--style-kv-mode` |
| `patch_layer_prune.py` | `attach_layer_prune(model, importance_path, target_params_b)` | 根据重要性和参数预算实际移除整层 | `--layer-prune-scores` + `--target-params-b` |

原 `style_kv_cache.py` 已改名，工程内推理、训练、评分入口均已更新 import。运行时属性仍叫 `pipe.style_kv_cache`，原有 `--style-kv-mode` 参数保持可用。

## 使用已生成的重要性文件推理

在原有 `infer.py` 命令中增加：

```bash
--layer-prune-scores /path/to/layer_score_amber.safetensors \
--target-params-b 2.0
```

换成 `layer_score_tinyfusion.safetensors` 即使用另一份排名。完整示例：

```bash
python infer.py \
  --model-path /path/to/FLUX.2-klein-4B \
  --lora-path /path/to/current_style_lora.safetensors \
  --alpha 0.5 \
  --references-dir /path/to/references \
  --content-count 4 --style-count 4 \
  --layer-prune-scores /path/to/layer_score_amber.safetensors \
  --target-params-b 2.0 \
  --style-kv-mode cached \
  --steps 4 --cfg 1 --height 768 --width 768 \
  --content-max-pixels 1048576 --style-max-pixels 262144 \
  --output-dir prune/results/amber_2b_images
```

参考图文件命名仍使用 `content_00.png` / `style_00.png` 等，可用原有 pattern 参数修改。尺寸、prompt 缓存、LoRA、seed 等参数继续沿用 `infer.py`，比较时应与评分和未剪枝基线保持一致。

- 不传两个剪层参数：不做静态剪层。
- 传评分文件时必须同时传预算。未显式设置 `--style-kv-mode` 时自动使用 `cached`；显式指定 `off` 会报错，保持项目的 text_style_kvcache 剪枝基线。可显式用 `isolated` 做一致性检查。
- 没有剪层参数且未设置 KV 模式时，沿用原推理入口的 `off` 默认行为；未剪枝的正式对照应显式指定 `--style-kv-mode cached`。
- `--plan-only` 会检查评分文件和输入，但不加载模型、不执行结构修改。

## 选择与实际删除

`target_params_b` 是 **DiT 保留参数量上限**，单位为十进制 B，即 1B = 1,000,000,000 参数。VAE、文本编码器、KV 和激活不计入此预算。

1. 读取每层重要性；Amber 的 MSE 和 TinyFusion 的保留概率均为越高越重要。
2. 从实际模型统计各层参数和共享参数。若评分 metadata 提供原结构信息，会校验层名、顺序、逐层参数量和总参数量。
3. 按重要性升序逐层删除，直到剩余总参数量不超过预算；同分时按原执行顺序选择。
4. 删除集合确定后，按原执行顺序保留其余层，重建双流和单流的 `ModuleList`。不会按重要性重新排列网络前向顺序。

双流和单流的参数量不同，共享参数不能通过删 block 消除，因此不采用“删一半层就剩一半参数”的假设。整层删除是离散的，实际参数量可能略低于 2B；预算低于共享参数量时会在修改模型前报错。

被删除的模块及权重不会保存在 patch 的备份列表中，前向、`parameters()` 和 `state_dict()` 都只包含剩余网络。补丁会清理已删除 attention 实例的引用环，并释放未使用的 CUDA allocator 缓存。

**当前流程是先加载原模型，再物理删层。稳定运行时只保留剪后 DiT 权重，但启动加载峰值仍包含原模型。** 直接从磁盘只读取保留层权重的加载器不属于本次 attach；如果保存剪后 `state_dict`，重新加载时也需创建相应的小结构，不能直接交给原 4B 结构加载器。

## Python API 与补丁顺序

```python
from patch_layer_prune import attach_layer_prune
from patch_style_kv_cache import attach_style_kv_cache

# pipe 已加载原模型；先按原始层号加载/融合已有 LoRA。
pipe.load_lora(pipe.dit, "current_style_lora.safetensors", alpha=0.5)

report = attach_layer_prune(
    pipe,  # 也支持 pipe.dit
    importance_path="layer_score_amber.safetensors",
    target_params_b=2.0,
)
attach_style_kv_cache(pipe, mode="cached")

print(report.kept_layers)          # 保留层的原始名称，按执行顺序
print(report.removed_layers)       # 被删除层的原始名称，按删除顺序
print(report.original_to_pruned)   # 例如 transformer_blocks.4 -> transformer_blocks.2
print(report.retained_parameters)  # 实际保留的 DiT 参数量
```

`attach_layer_prune(model)` 两个可选参数都未传时返回 `None`，不修改模型，便于外部配置控制。传入 pipeline 时报告保存在 `pipe.layer_prune` 和 `pipe.dit.layer_prune`；只传 DiT 时保存在 `dit.layer_prune`。`report.stats()` 可以直接 JSON 序列化。

如果已经 attach KV cache，再调用剪层也支持：剪层会清空旧 KV banks，并将保留层的缓存键重排为新的 `double_i` / `single_i`，后续自动重建缓存。推荐顺序仍为 **加载原模型 → 加载原层号 LoRA → 剪层 → KV patch → 推理**。

请在创建 optimizer / 编译模型前剪层。随后可在剪后模型上添加新的可训练 LoRA，并使用 KV patch 的 `isolated` 模式做恢复训练。剪层后参数路径使用新层号，原层号的 LoRA 应在剪层前加载；剪后训练出的 LoRA 则必须配合相同的保留层结构。现有训练 CLI 本次仅更新了 KV 模块 import，未新增固定结构恢复训练的参数流程。

同一实例不支持重复 attach 剪层。比较其他预算或另一种排序时重新加载原模型，避免把已重编号的层当作原模型层。

## 结果记录

推理输出目录新增 `layer_prune.json`，并在 `timing.json` 中记录同样的报告：

- 评分文件路径 / SHA256、方法、目标预算、原始与实际参数量；
- 原始层名对应的保留/删除集合、分数和各层参数量；
- 原始层名到剪后层名的映射。

`manifest.jsonl` / `infer_config.json` 的生成设置包含评分文件哈希和预算，防止复用另一个剪枝配置生成的结果。每组排序/预算使用新的输出目录。
