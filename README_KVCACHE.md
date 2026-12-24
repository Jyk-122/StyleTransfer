# FLUX.2-klein-4B 风格迁移的 KV 缓存

两种模式都使用 batch 1、CFG 1，参考图顺序固定为 `edit_image=[content, style]`。训练和推理使用相同的注意力结构。LoRA 文件只保存权重，推理时需显式选择对应模式。

| 方案 | LoRA 训练 | 推理 | 两步推理时同一风格已命中缓存 |
|---|---|---|---|
| [固定条件时间步](#fixed-kv) | `--kv-mode on` | `--kv-mode on` | 第 0 步算 output + content，第 1 步只算 output |
| [原有 text_style_kvcache](#text-style-kv) | `--style-kv-mode isolated` | `--style-kv-mode cached` | 两步都算 output + content，按时间步读取 text + style |

<a id="fixed-kv"></a>

## 固定条件时间步的 KV 缓存

[patch_kvcache.py](patch_kvcache.py) 通过 `attach_kvcache(pipe, training=False)` 接入。参数 `--kv-mode on` 和 `--kv-mode=on` 等价，默认 `off`。新模式单独使用，和原有 `--style-kv-mode isolated/cached`、剪层、token pruning、token merging 互斥。

完整序列仍是 `[text, output, content, style]`。双流和单流 block 均使用下表，行代表 query。时间步作用于注意力和 MLP 的调制，包括 shift、scale 和 gate。参考图原有的位置编号保持不变。

| Query | 可读取的 K/V | 时间步 |
|---|---|---|
| text | text、style | 0 |
| output | text、output、content、style | 当前去噪时间步 |
| content | text、content、style | 0 |
| style | text、style | 0 |

1. 首次遇到一组文本和风格时，先用 `t=0` 计算一次 text + style，逐层保存 K/V。同一组条件可跨内容图、seed 和去噪步数复用。
2. 第 0 步把 output 和 content 放在同一次 DiT 前向中，逐层保存 content 的 K/V。content 不能读取 output，因此这些 K/V 与生成噪声无关。缓存中的 K 已完成归一化与 RoPE。
3. 从第 1 步开始只计算 output 的投影、注意力和 MLP，注意力仍读取全部条件的 K/V。每次新生成都会重新建立 content 缓存。4 步时第 1、2、3 步都走这条路径。

这里的 `t=0` 是条件分支的时间嵌入输入。**第 0 个去噪步骤的 output 仍用调度器给出的真实时间步。** 训练每次前向都重算全部条件，保留梯度，跨训练步不保存 K/V。相较原有方案，content 的可见范围和三个条件的时间调制都发生了变化，需在真实图片上验证线条清晰度、主体数量和风格强度。

### LoRA 训练

在工程根目录执行。下面从已有风格 LoRA 续训，覆盖本地 `train.sh` 中的示例数据路径和学习率。初始化权重的 rank 和目标模块要与训练配置一致。若从头训练，去掉 `--lora_checkpoint`。独立教师 OPD 的用法见 [README_OPD.md](README_OPD.md#fixed-kv-opd)。

```bash
MODEL=/path/to/FLUX.2-klein-4B
DATA=/path/to/StyleExpert-40K
META=/path/to/metadata.json
PROMPT_CACHE=./models/style_transfer/fixed_prompt_bf16.safetensors
INIT_LORA=/path/to/validated_style_lora.safetensors
RUN=./models/style_transfer/kv_fixed

bash train.sh --kv-mode on \
  --dataset_base_path "$DATA" --dataset_metadata_path "$META" \
  --model_id_with_origin_paths "$MODEL:transformer/*.safetensors,$MODEL:vae/diffusion_pytorch_model.safetensors" \
  --prompt_embedding_path "$PROMPT_CACHE" \
  --height 768 --width 768 --content-max-pixels 1048576 --style-max-pixels 262144 \
  --lora_checkpoint "$INIT_LORA" --lora_rank 32 \
  --learning_rate 1e-5 --use_gradient_checkpointing --save_steps 500 \
  --output_path "$RUN"
```

本地 `train.sh` 默认传入 `--kv-mode on`。指定 KV 模式或传入 `--token-merge-*` 参数时，脚本会撤去这个默认值，启用 [token merging](README_PATCHES.md#datme) 的训练由 Python 入口自动选择 `isolated`。直接使用 `accelerate launch examples/flux2/model_training/train.py` 训练固定 KV 时传 `--kv-mode on`、`--extra_inputs edit_image` 和原有 LoRA 训练参数即可。常规 SFT 随机抽取训练时间步，推理步数在生成时指定。

### 两步推理与对照

沿用上面的 Bash 变量。参考目录示例使用 `content_00.png` 至 `content_03.png`、`style_00.png` 至 `style_03.png`。先用相同 checkpoint 和加载强度比较结构变化，再评估新模式续训的结果。每次修改配置请使用新输出目录。

```bash
REFS=/path/to/examples
common=(
  --model-path "$MODEL" --prompt-embedding-path "$PROMPT_CACHE"
  --references-dir "$REFS" --content-count 4 --style-count 4
  --height 768 --width 768 --content-max-pixels 1048576 --style-max-pixels 262144
  --steps 2 --cfg 1 --seed 0 --dtype bfloat16 --warmup-runs 1
)

python infer.py "${common[@]}" --style-kv-mode cached \
  --lora-path "$INIT_LORA" --alpha 0.5 --output-dir ./datasets/outputs/kv_original_2step

python infer.py "${common[@]}" --kv-mode on \
  --lora-path "$INIT_LORA" --alpha 0.5 --output-dir ./datasets/outputs/kv_fixed_2step

python infer.py "${common[@]}" --kv-mode on \
  --lora-path "$RUN/step-500.safetensors" --alpha 0.5 --output-dir ./datasets/outputs/kv_fixed_sft_2step
```

示例中的 `--alpha 0.5` 用于同强度对照，实际按 checkpoint 验证。可将 `--steps 2` 换成 `--steps 4`。不用固定 prompt 时，推理去掉 `--prompt-embedding-path` 并提供对应的 `--prompt`。

### 缓存与计时

- 新模式在 `timing.json` 的 `kv_cache` 字段报告统计，原模式沿用 `style_kv_cache`。按风格分组推理，`mean_warm_pipeline_seconds` 包含每张图第 0 步建立 content 缓存的时间。旧模式和新模式都仍会编码两张参考图。
- 两步推理时，text + style 冷启动的 `misses/hits` 为 `1/1`，命中时为 `0/2`。每张图的 `content_builds/content_hits` 均为 `1/1`。每层只保留一套 text + style，`bytes` 统计这套缓存的总字节数，`last_content_bytes` 统计最近一张图的临时 content 缓存。
- 需要查看单步耗时时，用新输出目录追加 `--profile-components`。`component_profile.samples[i].dit_breakdown.forward_seconds.cache_build` 记录 text + style 提取，`cached_compute[0]` 包括 content 提取，`cached_compute[1]` 对应仅计算 output 的第 1 步。设 `--warmup-runs 0` 能记录首张图的冷启动。测端到端延迟时去掉分项计时。
- Python 进程只常驻最近一组 text + style。文本嵌入、风格 latent、对应位置 ID、guidance、设备或 dtype 变化会触发重建。手动替换权重、LoRA 或加载强度后调用 `pipe.kv_cache.clear()`。命令行每次启动会重新加载模型。

<a id="text-style-kv"></a>

## 原有 text_style_kvcache

以下各节均描述 `--kv-mode off` 时的原有实现。

当前支持 FLUX.2-klein-4B、batch 1、CFG 1，参考图顺序为 `[content, style]`。
新增逻辑在项目根目录 `patch_style_kv_cache.py`，通过实例级适配接入现有 DiT；没有修改 `diffsynth/` 源文件、模型层数、宽度或参数名。

模块已从 `style_kv_cache.py` 统一改名为 `patch_style_kv_cache.py`；函数名 `attach_style_kv_cache`、运行时属性和 CLI 参数保持不变。与静态剪层的组合使用见 [README_PATCHES.md](README_PATCHES.md)。剪层补丁会自动清空已有 KV 并重排保留层的缓存键。

## 三种模式

为兼容现有命令，参数仍叫 `--style-kv-mode`，但 `isolated` / `cached` 的静态分支现在包含**文本和风格**。配置与计时中的 `scope` 为 `text_style`。

| `--style-kv-mode` | 注意力关系 | 文本 + 风格计算 | 用途 |
|---|---|---|---|
| `off`（默认） | 原来的全量双向注意力 | 每步重算 | 原始质量/速度基线 |
| `isolated` | 文本、风格只读取文本和风格；内容、生成 token 读取所有 token | 每步重算，保留全部梯度 | 适配训练、隔离结构的质量验证 |
| `cached` | 与 `isolated` 相同 | 按时间步预计算各层文本和风格 K/V，跨内容图复用 | 推理速度验证 |

双流和单流 block 都遵守下面的规则。行表示 query，列表示可读取的 key/value：

| Query \ Key/Value | 文本 | 风格 | 生成 | 内容 |
|---|---|---|---|---|
| 文本 | ✓ | ✓ | — | — |
| 风格 | ✓ | ✓ | — | — |
| 生成 | ✓ | ✓ | ✓ | ✓ |
| 内容 | ✓ | ✓ | ✓ | ✓ |

双流 block 仍保留文本/图像各自的投影、调制和 FFN；联合缓存不意味着共享它们的参数。缓存命中时，实时 DiT 分支只计算 `[生成, 内容]` 的 Q/K/V、注意力输出和 FFN，同时读取各层缓存的 `[文本, 风格]` K/V。

**`off` → `isolated` 是模型计算方式的改变，可能改变质量，需要训练验证。**
**`isolated` → `cached` 才是在同一注意力结构下复用等价计算。** GPU 内核和浮点累加顺序可能造成小数值差异，不承诺像素逐位相同。

保留原来的 timestep 调制：4 步各有一套缓存，不把第一步的 K/V 近似用于其他步。固定同一 prompt、风格和时间步后，后续内容图从第一步起就可以命中对应缓存。
prompt embedding cache 省去 text encoder；联合 KV cache 进一步省去命中时文本和风格的 DiT 分支计算。两者可以一起使用。本版本不缓存 VAE，内容和风格仍各编码一次。

## 与官方两个函数的关系

[官方 `model.py`](https://github.com/black-forest-labs/flux2/blob/main/src/flux2/model.py) 的 `forward_kv_extract` / `forward_kv_cached` 配合参考图自注意力隔离、固定参考时间步。
[官方采样器](https://github.com/black-forest-labs/flux2/blob/main/src/flux2/sampling.py) 默认首步提取，后续步读取；这是默认调用方式，不代表缓存只能在一次生成内部使用。

这里借鉴参考分支隔离和逐层 K/V 注入的机制，适配 DiffSynth 的模块与权重命名，并保留各去噪时间步。
本实现把文本和风格组成联合静态分支，内容仍属于动态分支。若把内容也放进能互相读取的静态分支，内容变化就可能使这些 K/V 失效。
当前 4B checkpoint 并不是官方专门适配的 9B-KV 权重，不能由接口存在推断原 4B 质量不变。

## 推理：固定输入比较三个模式

在同一个 Bash 会话运行。模型、LoRA、参考图路径请使用服务器当前实际路径；下面给出工程现有路径示例。

```bash
KV_MODEL_DIR="/data3/jiangyikun/AIGC/models/FLUX.2-klein-4B"
KV_LORA_PATH="./models/style_transfer/FLUX.2-klein-4B_lora_StyleExpert-40k/step-2000.safetensors"
KV_PROMPT_PATH="./models/style_transfer/fixed_prompt_bf16.safetensors"
KV_REFERENCES_DIR="/data3/jiangyikun/AIGC/StyleExpert/assets/examples"

kv_common=(
  --model-path "$KV_MODEL_DIR"
  --lora-path "$KV_LORA_PATH" --alpha 0.5
  --prompt-embedding-path "$KV_PROMPT_PATH"
  --references-dir "$KV_REFERENCES_DIR"
  --content-count 4 --style-count 4
  --height 768 --width 768
  --content-height 1024 --content-width 1024
  --style-height 1024 --style-width 1024
  --steps 4 --cfg 1 --seed 0 --dtype bfloat16
  --warmup-runs 1 --profile-components
)

python infer.py "${kv_common[@]}" --style-kv-mode off \
  --output-dir ./datasets/outputs/joint_kv_baseline

python infer.py "${kv_common[@]}" --style-kv-mode isolated \
  --output-dir ./datasets/outputs/joint_kv_isolated

python infer.py "${kv_common[@]}" --style-kv-mode cached \
  --output-dir ./datasets/outputs/joint_kv_cached
```

- `off` 与 `isolated` 比较文本 + 风格联合隔离的质量代价。先用已有 LoRA 做诊断；正式验收还要使用联合隔离模式训练后的 checkpoint。
- `isolated` 与 `cached` 使用同一 checkpoint、alpha、输入、seed、尺寸，比较执行一致性与速度。
- 去掉 `--prompt-embedding-path` 即可保留原来的文本输入方式。使用 prompt cache 时仍必须匹配缓存内的 prompt。
- 本例指定方形参考图输入；非方形原图会使用已有尺寸参数的缩放/裁剪逻辑。此次没有改变分辨率处理规则。

## 训练

在服务器现用训练命令上追加：

```bash
--style-kv-mode isolated \
--output_path ./models/style_transfer/FLUX.2-klein-4B_lora_text_style_kv
```

如果服务器的 `train.sh` 已经是正确的数据/超参数配置，也可以直接使用它已有的参数透传：

```bash
bash train.sh \
  --style-kv-mode isolated \
  --output_path ./models/style_transfer/FLUX.2-klein-4B_lora_text_style_kv
```

本地 `train.sh` 仍是旧的 OmniStyle 路径和学习率快照，不代表服务器最新 StyleExpert 配置。此改动没有覆盖数据路径或学习率。

如需继续训练现有 LoRA，额外传 `--lora_checkpoint /实际路径/checkpoint.safetensors`，并保持 rank/目标模块兼容。
推理的 `--alpha 0.5` 不会自动转换为续训权重的缩放；它和训练 LoRA 参数不是同一个设置。

训练只支持 raw-image `sft` 的 `isolated` 模式，每个 batch 正常重算文本 + 风格分支并反传，不保存跨 optimizer step 的旧 K/V。
LoRA checkpoint 的参数名保持原样；推理新 checkpoint 时仍需显式指定 `isolated` 或 `cached`，注意力模式没有编码进 LoRA 权重文件。
如果已有按旧版“风格只读自身”规则训练的 checkpoint，其训练结构与现在不同；可以加载作初始化，但不能视为已经适配当前联合隔离规则。比较实验请使用新的输出目录。

## 缓存生命周期与计时

- 当前是**进程内缓存**，没有新增磁盘 KV 导出/加载流程。退出程序后需要重新建立。
- 缓存身份包含实际 prompt embedding、文本位置编号、风格 latent 和风格位置编号；每组条件下再按时间步、guidance、dtype/device 区分缓存。改变文本或风格会使整组缓存失效；保持这些条件和时间步不变时，改变内容或 seed 可以复用。
- 权重和 LoRA 加载强度必须固定。Python 调用中若修改它们，必须调用 `pipe.style_kv_cache.clear()`；CLI 每次重新加载模型会创建新缓存。
- 内存中只保留一组 `(prompt, style)` 的各时间步缓存。`infer.py` 使用固定 prompt，其 `cached` 模式按风格组织生成顺序，依次处理不同内容；文件名、manifest 对应关系和 seed 不变。
- 第一张新条件结果会建立缓存。4 步通常执行 4 次文本 + 风格提取 forward 和 4 次动态 forward；后续同条件图片仅执行 4 次动态 forward。
- `--warmup-runs` 仍只预热第一组输入，不会自动预热所有风格。
- `timing.json` 的 `style_kv_cache` 记录 `scope: text_style`、每张的命中/新建数量、当前缓存大小，以及冷缓存/热缓存样本数、热缓存平均耗时。
- `component_profile.mean_seconds.dit` 包含所有 DiT forward，**包括该样本内的缓存建立**。整体平均值可能混合冷/热缓存；评估重复风格场景时同时查看 `mean_warm_pipeline_seconds`。这里“热”只表示 KV 命中，不代表所有 GPU 内核都已充分预热。
- `style_vae` 和它的理想缓存节省估计仍仅指 VAE 编码，与实际启用的 DiT KV cache 分开统计。

### 分别测量缓存建立与读取缓存的 DiT 计算

在现有推理命令中同时使用 `--style-kv-mode cached --profile-components`，终端会在 `dit` 下显示以下分项；仍使用同一段设备同步后的 wall time，没有为分项增加额外同步：

| 分项 | 测量范围 |
|---|---|
| `cache_build` | 当前时间步的文本 + 风格 DiT forward，包括逐层 K/V 的提取与复制 |
| `cached_compute` | `[生成, 内容]` 读取缓存 K/V 的 DiT forward；包括使用刚建立的缓存，也包括后续图片的缓存命中 |
| `regular` | 没有提取或传入 KV 的 DiT forward，即 `off` / `isolated` 的正常计算 |

三项之和为原来的 `dit`，是它的内部拆分，不会在 `total` 中重复计入。`cache_build` 不包括风格 VAE 或文本编码；缓存身份哈希、缓存查找、DiT 调用前的张量拼接等仍计入 `other`。

未预热的新条件在 4 步下通常有 `cache_build=4` 次、`cached_compute=4` 次；同条件命中时则是 `0` 次与 `4` 次。`off` / `isolated` 的 4 次调用全部归入 `regular`。

`timing.json` 中的字段位置：

- `component_profile.samples[i].dit_breakdown`：每张图片三项各自的 `seconds`（该图片所有步的累计）、`calls` 和 `forward_seconds`（各项按调用顺序排列的逐次耗时）。`infer_state.json` 的对应图片 `components` 内也保存同样的数据。
- `component_profile.dit_breakdown.mean_seconds`：每张生成图片的平均分项耗时，未发生的分项按 0 计入。终端分项显示的就是这个值，占比以 DiT 总时间为分母。
- `component_profile.dit_breakdown.mean_seconds_when_present.cache_build`：只在发生缓存建立的图片上求平均，每张累计其所有时间步的建立耗时。终端也会单独显示它，避免被大量缓存命中图片稀释。
- `component_profile.dit_breakdown.total_calls` 和 `sample_count_with_calls`：各分项的累计调用次数与发生该分项的图片数量。

预热仍被排除：如果只有一种风格且 `--warmup-runs 1`，缓存已在预热时建立，正式样本的 `cache_build` 为 0 是正常结果。要记录首次建立，可使用 `--warmup-runs 0`，但首次调用也可能包含 GPU 内核初始化等冷启动开销。比较不同运行时保持预热设置一致，并使用新的 `--output-dir`。

### 查看 DiT 中 attention 与 MLP 的耗时

仍使用 `--profile-components`，无需增加新开关。终端和 `timing.json` 的 `component_profile.dit_compute` 会列出以下互不重复的分项：

| 分项 | 测量范围 |
|---|---|
| `attention_core_and_layout` | attention 模块扣除下列投影和 MLP 后的时间；包含 attention 运算、QK norm、RoPE、K/V 拼接/提取、类型转换和布局操作，**不是纯 attention kernel 时间** |
| `attention_projections` | 双流 block 中独立的 Q/K/V 和 attention 输出投影，覆盖图像与文本两路 |
| `mlp_unfused` | 双流 block 的完整 MLP，以及单流 block 的 SwiGLU 激活 |
| `fused_input_projection` | 单流 block 的 QKV + MLP 输入融合投影 |
| `fused_output_projection` | 单流 block 的 attention + MLP 输出融合投影 |
| `other` | 其余 DiT 计算，包括输入/输出映射、调制、残差及启用时的 router 等 |

Klein 单流 block 的投影同时服务于 attention 和 MLP，不能把整个名为 `attn` 的模块都计为 attention。计时保留原来的融合矩阵乘法；上表分别给出各个实测区间。

终端的 **`Estimated branch shares: attention …%, MLP …%, other …%`** 用于比较两条分支的总体开销：在独立部分的实测值上，把每个融合投影的耗时按两条分支的矩阵乘法计算量分摊。Klein 4B 中，输入投影分给 attention 的比例是 1/3，输出投影是 1/4，剩余部分归入 MLP。这是**归因估算**，不代表把矩阵乘法实际拆开后的耗时，也不能直接当作某种压缩算法的加速比。

新 JSON 字段：

- `component_profile.dit_compute.mean_seconds` / `percent_of_dit`：实测分项的每张图片均值及占 DiT 时间的比例。
- `estimated_mean_seconds` / `estimated_percent_of_dit`：融合投影分摊后的 attention、MLP、other 估算。
- `by_phase.cache_build` / `by_phase.cached_compute` / `by_phase.regular`：相同结构，分别按阶段统计；每个阶段的占比以该阶段 DiT 时间为分母。不存在的阶段耗时为 0、占比为 null。
- `component_profile.samples[i].dit_compute`：逐图片数据，使用 `seconds` / `estimated_seconds` 字段；`infer_state.json` 中也保存同样的内容。

**当前缓存方案优先看 `by_phase.cached_compute`**，这部分是生成/内容 token 读取条件 K/V 时的计算；缓存建立单独看 `cache_build`。如果要判断只压缩 K/V 或稀疏 attention 是否值得尝试，应重点看 `attention_core_and_layout`，因为它们通常不会节省 QKV 投影和 MLP；该分项仍包含其他操作，不能全部视为可节省时间。

CUDA 下细分计时使用当前 stream 的 events，复用外层已有的同步，不在每个模块之间强制同步；CPU 使用 wall time，MPS 等其他后端逐区间同步。因此新分项的 `total` 与外层 DiT 同步 wall time 使用不同计时边界，不要求完全相等。CUDA event 区间仍包含提交间隙、等待和插桩开销，不能当作纯 GPU kernel 耗时总和。此功能用于定位计算占比；实际端到端延迟另用不带 `--profile-components` 的运行测量。

按 BF16、25 层、隐藏维度 3072、512 个文本 token 估算，文本 + 风格 K/V 的 4 步缓存：风格 512×512 约 **1.76 GiB**，风格 1024×1024 约 **5.27 GiB**；不含权重、激活和临时张量。相比仅缓存风格，512 个文本 token 在 4 步合计增加约 600 MiB。缩短 prompt 的最大序列长度会按实际 token 数减少这部分存储。

本地开发检查放在已忽略的 `dev_tests/`。小型真实 DiT 验证了联合隔离注意力与显式 mask 的输出/梯度、文本与风格双向交互、静态分支不依赖生成/内容、缓存逐步预测、跨内容复用、prompt/文本位置/风格变化时失效、无 text encoder 推理、LoRA 反传、gradient checkpointing 和计时口径。未验证 H20 实际速度或正式模型的风格迁移质量。
