# DiT 实例补丁

统一使用根目录 `patch_<功能>.py` 和 `attach_<功能>(...)`，保持 `diffsynth/` 源码不变。KV 补丁修改实例的注意力行为；剪层补丁通过 `MethodType` 替换当前 DiT 实例的 forward，在补丁内的两段 block 循环中执行 `continue`。模型类和其他未 attach 的实例不受影响。

| 模块 | attach 函数 | 作用 | 入口参数 |
| --- | --- | --- | --- |
| `patch_style_kv_cache.py` | `attach_style_kv_cache(pipe, mode)` | 文本 + 风格隔离注意力 / KV 缓存 | `--style-kv-mode` |
| `patch_layer_prune.py` | `attach_layer_prune(model, importance_path, target_params_b)` | 按重要性选择参与计算的层，跳过其余层 | `--layer-prune-scores` + `--target-params-b` |
| `patch_token_prune.py` | `attach_token_prune(model, ...)` | 每层路由全部 token，gather 后计算完整 block，再 scatter 回原位置 | 训练 `--token-prune-keep-ratio`，推理 `--token-prune` |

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

## 动态 token 剪枝

训练沿用 `text_style_kvcache` 的 `isolated` 模式，冻结基模，只训练**一组现有 LoRA 和新增 router**。先初始化/加载 LoRA，再 attach KV 补丁和 token 补丁，最后创建 optimizer。当前 token 剪枝与静态剪层分别实验，不同时启用。

每个双流/单流 block 有一个 `LayerNorm（无参数）+ Linear(hidden_dim, 2)` router，各 token 独立打分，不混合序列特征。Klein 4B 的 25 个 block 共新增 **153,650 个 router 参数**。训练使用 hard Gumbel-Softmax；选择索引来自离散 gate，选中 gate 保留 straight-through 梯度：

```python
idx = g.detach().nonzero()  # 示意：实现按各流、原序列位置取索引
u = block(h[idx], selected_kv) * g[idx, None]
h_next = h.index_copy(token_dim, idx, u)
```

Attention 投影和 MLP 都处理 gather 后的序列。未选中 token 保留输入 hidden state，下一层重新路由；RoPE 使用原位置。双流层保留各自的 text/image 投影。允许某个流乃至某层全跳过，不强行补一个 token。采样在 gradient checkpoint 之外进行，反向重算不会再次抽样。

text/style 在每层预填充之前过 router，**K 和 V 使用完全相同的保留索引**；条件分支仍不能读取 content/output。预计算后，其路由结果随 K/V 一起复用。content/output 每层动态路由，只读取本层被保留的条件 K/V 和动态 token K/V。条件 V 也乘以同一个选中 gate（前向为 1），给条件 router 提供生成 loss 的梯度路径，包括最后一层。

gather 的整数索引不可导。任务 loss 通过选中输出的 `g`（以及条件 V 的 `g`）更新 router；未选中 token 的本层决策没有完整的任务梯度，由 Gumbel 探索及保留率约束提供训练信号。这是 straight-through 近似，不等于全量计算的精确梯度。

默认的全局约束统计所有层、全部四类**原始 token** 的 gate，包含被丢弃的零值；对总数求一个全局平均，不分别限制每层：

```text
r = sum(g) / 原始 token-layer 总数
loss = task_loss + budget_weight * (r - keep_ratio)^2
```

DDP 在每次 forward 中对各卡的 gate 总和、token 总数做归约，再计算约束。梯度累积沿用现有入口，对各 microbatch 的 loss 累积；不是先合并整个累积窗口的 gate 再平方。动态路由可能导致部分 LoRA 当步未使用，因此入口自动开启 DDP `find_unused_parameters`。

同时始终分别统计 `content_output` 和 `text_style` 两组的保留率、剪枝率：每组均用**该组在所有层、所有卡上的原始 token 数**作分母，先对组内保留数和原始数 all-reduce，再相除。剪枝率为 `1 - keep_ratio`；不会用两组简单平均代替全局保留率，也不会把各卡不同长度序列的比例简单平均。

可以选用两个独立的预算约束，避免一组过度剪枝、另一组保留过多时互相抵消：

```text
r_co = sum(g_content_output) / 原始 content/output token-layer 总数
r_ts = sum(g_text_style)     / 原始 text/style token-layer 总数
loss = task_loss + lambda_co * (r_co - target_co)^2 + lambda_ts * (r_ts - target_ts)^2
```

这时两项分组损失**替代全局 ratio 损失**，不额外叠加全局约束。组内仍跨所有层统计，不单独约束每一层。分组权重直接乘各自损失，不再按组内 token 数占比加权；因此若两组偏差相同、两组权重都为 1，两项相加的约束强度是原先单个全局平方损失的两倍。

训练示例（保留其他实际服务器配置）：

```bash
bash train.sh \
  --lora_checkpoint /path/to/current_style_lora.safetensors \
  --token-prune-keep-ratio 0.8 \
  --token-prune-budget-weight 1.0 \
  --token-prune-temperature 1.0 \
  --token-prune-initial-keep-probability 0.95 \
  --gradient_accumulation_steps 4 \
  --output_path ./models/style_transfer/token_keep08
```

`keep-ratio` 是目标**保留比例**，0.8 表示期望保留 80% 的 token-layer 计算机会。它不是参数量、精确 FLOPs 或耗时比例。`temperature` 调节训练时的梯度近似；`initial-keep-probability` 只用于新 router 初始化。LoRA rank/目标模块须与初始化 checkpoint 一致。

若先只观察两组统计，沿用上面的全局命令即可。若要分别约束，用以下两个目标替换 `--token-prune-keep-ratio`。下面只演示参数设置，数值不是已验证的最佳配置：

```bash
bash train.sh \
  --lora_checkpoint /path/to/current_style_lora.safetensors \
  --token-prune-content-output-keep-ratio 0.8 \
  --token-prune-text-style-keep-ratio 0.95 \
  --token-prune-content-output-budget-weight 1.0 \
  --token-prune-text-style-budget-weight 1.0 \
  --gradient_accumulation_steps 4 \
  --output_path ./models/style_transfer/token_co08_ts095
```

两个分组目标必须同时设置，不能再同时传全局 `--token-prune-keep-ratio`。分组权重可省略，分别继承 `--token-prune-budget-weight`（默认 1）；传入各组权重时直接使用该值，不再乘一次公共权重。独立损失仍是软约束，不保证每一步严格达到目标。

这两组 token 的运行成本不同：缓存命中时，剪 content/output 会减少当前 block 的投影、查询 attention 和 MLP 计算；剪 text/style 主要缩短缓存 K/V，减少当前 attention 读取的条件序列，冷启动时还会影响条件分支预计算。分组统计与分组损失便于分别控制二者，依然不等同于 FLOPs 或时延估算。

每个 `step-*.safetensors` 同时包含更新后的同一组 LoRA 和 `token_prune_routers.*` 权重；不另加第二组 LoRA。`train.sh` 原有的 `--remove_prefix_in_ckpt pipe.dit.` 保持不变；直接运行训练入口时，token 模式也默认使用这个前缀设置，保证文件可直接加载。继续训练直接把该合并 checkpoint 传入 `--lora_checkpoint`，router 一起恢复。此参数初始化权重，不恢复 optimizer/步数。输出目录另有 `token_prune.json`，记录目标比例、损失权重和 router 配置。

训练入口通过根目录 `training_logging.py` 显示和记录指标，未修改 `diffsynth/`。主进程的进度条会显示例如 `loss=0.1234, co_prune=0.2000, ts_prune=0.0500`，表示 content/output 剪去 20%，text/style 剪去 5%。`loss` 是任务损失加上所选预算约束项后的总损失，多卡时取各卡均值。多卡只显示一个进度条。

TensorBoard 同步记录顶层 `loss`、`keep_ratio`，并保留 `task_loss`、`token_prune/budget_loss`、`token_prune/weighted_budget_loss`、`token_prune/keep_ratio`、`token_prune/argmax_keep_ratio` 和目标比例。`train.sh` 已包含 `--enable_tensorboard_log`；直接运行训练入口时需带上这个开关。日志目录在启动时打印，位于本次 `--output_path` 下：

| 分组 | 保留率 tag | 剪枝率 tag | pbar |
| --- | --- | --- | --- |
| content/output | `content_output/keep_ratio` | `content_output/prune_ratio` | `co_prune` |
| text/style | `text_style/keep_ratio` | `text_style/prune_ratio` | `ts_prune` |

同样的两组指标也保存在 `token_prune/<分组>/` 下，该处还记录各组 `argmax_keep_ratio`。分组约束模式另记录各组的 `target_keep_ratio`、`budget_loss` 和 `weighted_budget_loss`；此时总 `token_prune/budget_loss` 是两项未加权损失之和，总 `weighted_budget_loss` 是各组加权后的和。全局模式保留原损失定义，并仅增加分组观测，不改变训练目标。顶层 `keep_ratio` 始终是按原始 token 数加权的全局保留率。

```bash
tensorboard --logdir ./models/style_transfer/token_keep08/tensorboard_log
```

第一步完成后立即刷新 event 文件，随后在距离上次刷新至少 5 秒的已完成 microbatch 上再次刷新，无需等到保存 checkpoint。进度条、日志 step、`save_steps` 和 checkpoint 命名仍沿用 microbatch 计数，梯度累积不改变这个口径。更新代码后需重新启动训练进程才会使用新的显示逻辑。

**Gumbel 采样的保留率与确定性 argmax 保留率可能不同**；后者在训练 hidden state 上统计，用于诊断，正式推理仍需实测。不能只看训练预算 loss 达标就认定推理已经达到同样比例。

在原推理命令中传入同一个合并 checkpoint，并增加开关：

```bash
python infer.py \
  --lora-path ./models/style_transfer/token_keep08/step-2000.safetensors \
  --token-prune --style-kv-mode cached \
  --alpha 1 --steps 4 --cfg 1 \
  --output-dir ./datasets/outputs/token_keep08
```

推理 router 使用确定性 argmax，不再采样。没有推理 top-k 配额，也不会根据训练目标比例重新挑选 token。`--alpha` 只缩放 LoRA，不缩放 router；保存/回载一致性使用 alpha=1，改变 LoRA 强度后要重新评估路由比例和质量。`infer_state.json` / `timing.json` 记录每张图最后一个 DiT 去噪时间步的各层保留数，并在 `groups.content_output`、`groups.text_style` 中分别记录原始数、保留数、保留率及剪枝率。缓存模式下，text/style 保留数从**当前时间步**的实际 K/V bank 读取，分母仍是该组原始 token 数；冷缓存/热缓存计时继续分开记录。完整基模权重仍驻留，实际延迟还受 router、gather/scatter 开销及注意力后端影响。

Python 接入：

```python
from patch_style_kv_cache import attach_style_kv_cache
from patch_token_prune import attach_token_prune

# 训练：pipe 已初始化同一组 LoRA；checkpoint 可为普通 LoRA 或 LoRA+router。
attach_style_kv_cache(pipe, "isolated")
controller = attach_token_prune(pipe, keep_ratio=0.8, checkpoint=lora_checkpoint, trainable=True)
# 正常 forward 后，由训练入口调用 controller.budget_loss()，
# 再把 controller.weighted_budget_loss 加入任务 loss（兼容全局或分组预算）。

# 分组训练则不传 keep_ratio，改传：
# content_output_keep_ratio=0.8, text_style_keep_ratio=0.95,
# content_output_budget_weight=1.0, text_style_budget_weight=1.0

# 推理：重新加载 pipe，并用原有 pipe.load_lora 加载同一个合并 checkpoint。
# attach_style_kv_cache(pipe, "cached")
# controller = attach_token_prune(pipe, checkpoint=combined_checkpoint, trainable=False)
```

只支持现有的 CFG 1、每卡一个内容/风格对。`controller.load_routers(...)` 会清空旧条件 KV；手动修改 LoRA/模型权重后仍需 `pipe.style_kv_cache.clear()`。本地测试覆盖真实小型 block 的全保留等价、稀疏缓存一致性、空选择、位置恢复、跳过后再参与、任务/预算梯度、checkpoint 重算和合并权重回载；真实 4B 的质量和 GPU 延迟需在服务器验证。
