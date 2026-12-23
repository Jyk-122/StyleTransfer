# DiT 实例补丁

统一使用根目录 `patch_<功能>.py` 和 `attach_<功能>(...)`，保持 `diffsynth/` 源码不变。KV 补丁修改实例的注意力行为；剪层补丁通过 `MethodType` 替换当前 DiT 实例的 forward，在补丁内的两段 block 循环中执行 `continue`。模型类和其他未 attach 的实例不受影响。

| 模块 | attach 函数 | 作用 | 入口参数 |
| --- | --- | --- | --- |
| `patch_style_kv_cache.py` | `attach_style_kv_cache(pipe, mode)` | 文本 + 风格隔离注意力 / KV 缓存 | `--style-kv-mode` |
| [`patch_kvcache.py`](README_KVCACHE.md#fixed-kv) | `attach_kvcache(pipe, training=False)` | 文本、风格、内容固定 t=0，第 0 步建立内容缓存，后续只算生成分支 | `--kv-mode on` |
| `patch_layer_prune.py` | `attach_layer_prune(model, importance_path, target_params_b)` | 按重要性选择参与计算的层，跳过其余层 | `--layer-prune-scores` + `--target-params-b` |
| `patch_token_prune.py` | `attach_token_prune(model, ...)` | 每层路由全部 token，gather 后计算完整 block，再 scatter 回原位置 | 训练 `--token-prune-keep-ratio`，推理 `--token-prune` |
| `patch_token_merge.py` | `attach_token_merge(model, algorithm, ratio_mlp, ratio_attn, layers)` | attention 合并 text/style；可选 MLP 合并 output/content | `--token-merge-ratio-mlp` + `--token-merge-ratio-attn`，可选算法/层 |

原 `style_kv_cache.py` 已改名；运行时属性仍叫 `pipe.style_kv_cache`，原有 `--style-kv-mode` 参数保持可用。

## ToMeSD text/style attention merging

当前主线固定为 `tomesd`（局部匹配 + AVG + 广播恢复），**attention 仅合并 text 和 style，二者分别匹配；content/output 均不进行 attention merging**。本轮实验将 MLP 比例固定为 **0**，所有 MLP token 保持完整。默认所有双流/单流层、所有去噪时间步使用同一比例，主要验收保持 **4 步、CFG 1**。推理基于 `text_style_kvcache cached`，LoRA 适配训练使用 `isolated`。

`--token-merge-ratio-attn` 的作用对象已从 output/content 改为 text/style。例如 0.25 表示 text、style 各自减少 25%，不是整个序列减少 25%。两个类型互不匹配；attention 输出恢复到原始长度后再进入完整残差与 MLP，每层重新计算分组。style 支持矩形网格和边界窗口，text 使用一维序列窗口；沿用联合 KV pipeline 的 batch size 1 限制。

`--token-merge-ratio-mlp` 保留原有 output/content MLP 合并能力，供后续独立实验使用；**本轮命令显式设置为 0.0**。

### 统一参数

`infer.py` 和 `bash train.sh ...` 使用相同参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--token-merge-algorithm` | `tomesd` | 本轮固定 ToMeSD；历史 `toma` / `tomesd_mlerp` 仍支持 MLP-only 对照 |
| `--token-merge-ratio-mlp` | `0.0` | output/content 的 MLP token **减少**比例；本轮固定为 0 |
| `--token-merge-ratio-attn` | `0.0` | text/style 在 Q/K/V 投影之前各自的 token **减少**比例；0 关闭 |
| `--token-merge-layers` | `all` | 两路共同使用的层选择；支持 `double`、`single` 或原始层号/范围 |

两个比例都为 0 时不 attach merging 补丁，直接运行原模型路径。只设置一个非零比例时另一分支不合并。旧参数 `--token-merge-ratio` 已替换为 `--token-merge-ratio-mlp`；复现旧实验时设置 `--token-merge-ratio-attn 0`。

ToMeSD 的两路比例均接受 `[0, 0.75]`。实际减少数为每个角色的 `floor(ratio * N)`，受锚点数量限制：图像每个 2×2 单元保留一个锚点，text 序列每 4 个位置保留一个锚点；小图、窄图及边缘 tile 可能达不到请求比例，实际数量分别记录。attention 非零时算法必须为 `tomesd`，其他算法会在加载模型前报错。

层号为原始 **0-based** 编号，范围两端都包含，例如 `double_0-4,single_5-19`。Klein 4B 对应 `double_0`–`double_4`、`single_0`–`single_19`。attach 时按实际模型层数校验，保留参数名和 LoRA checkpoint 键名。

### Training-free 三组对照实验

使用同一份已接受的风格 LoRA，不进行新增训练。固定 **MLP merging=0、4 步、CFG 1、seed 0、bf16、所有层、text_style_kvcache cached**，仅改变 text/style 的 attention 合并比例：

| 输出子目录 | MLP 减少比例 | text/style attention 减少比例 | content/output attention |
| --- | ---: | ---: | --- |
| `baseline` | 0% | 0% | 完整 |
| `attn_text_style025` | 0% | 各 25% | 完整 |
| `attn_text_style050` | 0% | 各 50% | 完整 |

在**项目根目录的 Bash shell** 中执行下面整段，先修改顶部路径。输出尺寸为 **768×768**，content/style 均为 **512×512**；LoRA alpha 示例为 0.5，所有组必须保持相同。参考图文件名为 `content_00.png`–`content_03.png`、`style_00.png`–`style_03.png`。

两轮共启动 **6 次独立推理进程**，串行使用同一张 GPU、同一 attention 后端：`profile` 轮拆分缓存建立与 DiT 计算；`latency` 轮关闭 profiler，作为端到端速度的主要依据。每组都有一次不计时的预热。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0

MERGE_MODEL="/data3/jiangyikun/AIGC/models/FLUX.2-klein-4B"
MERGE_LORA="/path/to/current_style_lora.safetensors"
MERGE_REFS="/data3/jiangyikun/AIGC/StyleExpert/assets/examples"
MERGE_ALPHA=0.5
MERGE_RUN_ROOT="./datasets/outputs/tf_tomesd_condition_attn_repeat01"
MERGE_PROMPT_CACHE=""  # 可填已验证的固定 prompt .safetensors；留空使用文本编码器

merge_common=(
  --model-path "$MERGE_MODEL"
  --lora-path "$MERGE_LORA" --alpha "$MERGE_ALPHA"
  --references-dir "$MERGE_REFS" --content-count 4 --style-count 4
  --height 768 --width 768
  --content-height 512 --content-width 512
  --style-height 512 --style-width 512
  --steps 4 --cfg 1 --seed 0
  --device cuda --dtype bfloat16
  --style-kv-mode cached --warmup-runs 1
  --token-merge-algorithm tomesd --token-merge-layers all
  --token-merge-ratio-mlp 0.0
)
if [[ -n "$MERGE_PROMPT_CACHE" ]]; then
  merge_common+=(--prompt-embedding-path "$MERGE_PROMPT_CACHE")
fi

run_merge_suite() {
  local phase="$1"
  shift
  local attn name
  for attn in 0.00 0.25 0.50; do
    name="attn_text_style${attn/./}"
    if [[ "$attn" == 0.00 ]]; then
      name=baseline
    fi
    python infer.py "${merge_common[@]}" "$@" \
      --token-merge-ratio-attn "$attn" \
      --output-dir "$MERGE_RUN_ROOT/$phase/$name"
  done
}

run_merge_suite profile --profile-components
run_merge_suite latency
```

每次复测更换 `MERGE_RUN_ROOT`；已有成功图片会被跳过，同目录重跑不会重新计时。实现文件哈希和两个比例都参与实验身份，不要沿用旧版本实验目录。若中断后续跑，正式速度对照应另建目录完整重跑。质量比较查看 `latency/<配置>/out_*_triplet.jpg`；评测使用原始 `out_*.png` / `manifest.jsonl`。

### 缓存计时口径与汇总命令

生成按风格组织，同一风格跨内容复用四个时间步的 text/style KV。`--warmup-runs 1` 已为第一种风格建立缓存，预热不计入结果；所以每组 16 张正式输出预计为 **3 张冷缓存图片 + 13 张完全命中图片**。冷缓存图片为 `misses=4, hits=0`，完全命中为 `misses=0, hits=4`。这里的“冷”只指 KV 未命中，模型加载和预热已经完成。

| 指标 | 来源及含义 |
| --- | --- |
| KV 建立耗时 | `profile` 轮的 `component_profile.dit_breakdown.mean_seconds_when_present.cache_build`；只在发生建立的图片中平均，每张含四个时间步的 prefill 之和 |
| 命中后的 DiT 耗时 | `profile` 轮仅取完全命中图片的 `dit_breakdown.seconds.cached_compute`；含四步动态计算，不含 prefill 或 VAE |
| 冷缓存 pipeline 耗时 | `latency` 轮 `style_kv_cache.samples` 中 `misses > 0` 的 `pipeline_seconds` 均值 |
| 命中后的 pipeline 耗时 | `latency` 轮的 `style_kv_cache.mean_warm_pipeline_seconds`，作为主要速度指标 |

pipeline 计时均不含模型加载、预热、文件读取和结果保存。冷缓存图片也会执行 `cached_compute`，因此不能把该阶段的全体均值当成完全命中图片的 DiT 均值；`mean_seconds.cache_build` 会把命中图片的零值平均进去，应使用 `mean_seconds_when_present`。profiler 有插桩开销，正式降时比例使用 `latency` 轮。

两轮完成后，在同一 Bash 会话中运行下面的三组汇总。要求每组完整生成 16 张，且冷/热样本数正确。

```bash
python - "$MERGE_RUN_ROOT" <<'PY'
import json
from pathlib import Path
import statistics
import sys

root = Path(sys.argv[1])
names = ["baseline" if a == 0 else f"attn_text_style{a:03d}" for a in (0, 25, 50)]
rows = []
for name in names:
    reports, warm_ids = {}, {}
    for phase in ("profile", "latency"):
        path = root / phase / name / "timing.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        samples = report["style_kv_cache"]["samples"]
        cold = [s for s in samples if s["misses"] == 4 and s["hits"] == 0]
        warm = [s for s in samples if s["misses"] == 0 and s["hits"] == 4]
        if report["successful_pairs"] != 16 or (len(cold), len(warm)) != (3, 13):
            raise SystemExit(f"{path}: 需要完整的 16 张结果（3 cold / 13 warm）；请检查配置或使用新目录重跑")
        reports[phase] = report
        warm_ids[phase] = {s["id"] for s in warm}
    if warm_ids["profile"] != warm_ids["latency"]:
        raise SystemExit(f"{name}: 两轮的缓存命中样本不一致")
    profile = reports["profile"]["component_profile"]
    build_s = profile["dit_breakdown"]["mean_seconds_when_present"]["cache_build"]
    warm_dit_s = statistics.mean(
        s["dit_breakdown"]["seconds"]["cached_compute"]
        for s in profile["samples"] if s["id"] in warm_ids["profile"]
    )
    latency = reports["latency"]["style_kv_cache"]
    cold_s = statistics.mean(s["pipeline_seconds"] for s in latency["samples"] if s["misses"] > 0)
    warm_s = latency["mean_warm_pipeline_seconds"]
    rows.append((name, build_s, warm_dit_s, cold_s, warm_s))

baseline_s = rows[0][-1]
print("| 配置 | KV建立 s（profile） | 命中DiT s（profile） | 冷pipeline s | 命中pipeline s | 命中pipeline降时 |")
print("| --- | ---: | ---: | ---: | ---: | ---: |")
for name, build_s, warm_dit_s, cold_s, warm_s in rows:
    reduction = 100 * (1 - warm_s / baseline_s)
    print(f"| {name} | {build_s:.4f} | {warm_dit_s:.4f} | {cold_s:.4f} | {warm_s:.4f} | {reduction:+.2f}% |")
PY
```

降时为负表示比未合并的同缓存基线更慢。用 baseline 对照条件压缩的增量影响，确认 MLP 比例始终为 0；重点同时观察主体数量、布局、细节、清晰度及风格强度。

### LoRA 适配训练

训练和推理传入同一组比例。先完成 training-free 选型，再从当前风格 LoRA 初始化，例如：

```bash
bash train.sh \
  --lora_checkpoint /path/to/current_style_lora.safetensors \
  --token-merge-algorithm tomesd \
  --token-merge-ratio-mlp 0.0 --token-merge-ratio-attn 0.25 \
  --style-kv-mode isolated \
  --output_path ./models/style_transfer/merge_tomesd_attn_text_style025
```

数据路径、学习率等沿用服务器当前配置；本地 `train.sh` 仍是早期配置快照。训练要求 raw-image `sft`、`--lora_base_model dit`、`--extra_inputs edit_image`。只更新同一组原有 LoRA，不新增 router、merging 权重或预算 loss。条件分支每步重算并保留梯度，不能 detach 成持久缓存；未指定 KV 模式时自动选用 `isolated`。

离散匹配在 `no_grad` 下计算；merge → attention/MLP → unmerge 保留梯度。固定锚点不消费去噪 RNG，梯度检查点携带本次 forward 的不可变布局，支持不同尺寸的梯度累积。保存的 `.safetensors` 仍为标准 LoRA 参数；推理或续训时再次传入相同 merging 参数，配置另存为 `token_merge.json`。直接 Python 训练入口在 merging 模式下也默认使用 `pipe.dit.` 导出前缀，推理加载不需要转换。推理 `--alpha` 继续独立控制加载强度。

### 匹配、RoPE 与接入位置

**Style 局部匹配**：每个 2×2 单元固定左上 token 为 destination；每个 source 只在其 4×4 tile 的 destinations 中选择余弦相似度最高者。style 内取最相似的 `floor(r*N_style)` 个 source 合并，其余 source 独立保留。组内等权平均，计算后按分组广播恢复。固定锚点和局部约束是工程适配，与作者默认随机锚点及全局匹配不同。[ToMeSD 官方实现](https://github.com/dbolya/tomesd/blob/main/tomesd/merge.py)

**Text 局部匹配**：按原始序列顺序每 16 个 token 分一个一维窗口，每 4 个位置选一个固定锚点，source 只匹配该窗口内的 text 锚点。全 text 范围选择最相似的 `floor(r*N_text)` 个 source 合并，边界窗口按实际锚点容量处理。沿用相同的余弦匹配、AVG 和广播恢复，不将 text 伪装成二维图像，也不与 style 匹配。两种路由都不分配全局 N×N 匹配矩阵。

**Attention / RoPE**：在原 LayerNorm/时间步调制之后、Q/K/V 投影之前合并 text/style；content/output 的特征及 Q/K/V 序列完整保留。合并组使用 destination 的原始 RoPE，未合并 token 保留自身原始位置；通过索引选取原始 cos/sin，不重新编号或平均 cos/sin。缩短后的 text 前缀、style 后缀长度同步传给隔离注意力，text/style 仍只能读取彼此，content/output 仍可读取所有保留的 token。当前不加按组大小的 attention logit 补偿。

**联合 KV**：cached 模式在每层条件 prefill 中执行 text/style merging，保存压缩后、已经应用 RoPE 的 K/V。attention 输出恢复为完整 text/style 序列后再执行 MLP 和下一层，因此不改变原始 image/text IDs。缓存命中后仅计算完整的 content/output，读取较短的条件 K/V，不重复做条件匹配，也不合并 content/output。attach attention merging 时清空已有 KV banks，避免复用改造前的完整缓存。isolated 训练按相同规则每步重算条件，梯度完整保留。

两种 KV 模式计算语义一致，但不承诺逐位相同；矩阵形状和 attention 规约顺序造成的浮点误差可能改变接近并列的匹配结果。正式质量与速度对照统一使用 `cached`。

**MLP 与融合投影**：本轮 MLP=0，所有 MLP 输入保持原长。单流 block 在条件 prefill / isolated 阶段需要分别计算短 attention 和完整 MLP，通过原融合权重的行/列切片实现。缓存命中后没有条件 token 需要合并，MLP=0 时直接使用原融合 Linear。若后续显式开启 output/content MLP 合并，两路目标角色不同，即使比例相同也分别匹配、恢复，不共用一份短序列。

所有修改通过实例 patch 实现，参数对象、层号和 `state_dict` 键名保持原样。融合 Linear 的切片保留标准 PEFT LoRA A/B、scaling 及梯度，输出 affine bias 只加一次。支持常规 dense fp32/fp16/bf16、普通 PEFT LoRA 和 dense AutoWrappedLinear；FP8/量化融合权重、DoRA 等非线性适配变体会明确报错。

历史 MLP 候选仍可通过 `--token-merge-ratio-attn 0` 使用：`tomesd_mlerp` 保留 ToMeSD 路由，将均值范数调整为组内最大 L2 范数，fp32 计算、均值范数 `<= 1e-6` 时保留均值；`toma` 使用局部贪心 facility-location 代表选择及矩阵化合并，`P = softmax(1000*cos)`、`M = diag(sum_i P[i,j])^-1 @ P.T`，merge 为 `M @ X`，unmerge 为 `P @ Y`。这些算法本轮不参与 attention 对照。[MLERP 定义](https://arxiv.org/html/2312.01026v1#S3.SS1)、[ToMA 代表选择](https://github.com/wenboluu/ToMA/blob/flux/toma/facility_location.py)、[ToMA 矩阵合并](https://github.com/wenboluu/ToMA/blob/flux/toma/merge_methods.py)

### 记录与性能口径

- `infer_config.json`、`manifest.jsonl` 记录算法、两个比例及层选择；实现文件哈希参与实验身份。
- `token_merge.json` 记录实际层号、各分支目标角色、图像/text 窗口、RoPE 与条件 KV 压缩策略及算法版本；两个比例都为零时没有 merging 报告。
- `infer_state.json`、`timing.json` 用 `last_forward_attn_tokens` / `last_forward_mlp_tokens` 记录最后一次动态 DiT forward 的原始/实际数量；缓存命中时 attention 中的 output/content 数量应完全相同。`cached_condition_attn_tokens` 保留最近一次 prefill 的 text/style 原始/合并后数量，避免热缓存报告丢失条件压缩信息。KV 报告的 `bytes` 按实际短缓存张量统计。
- profiler 将独立 attention 的匹配、merge/unmerge、RoPE 和核心计算计入 `attention_core_and_layout`，Q/K/V 与输出投影计入 `attention_projections`。独立 MLP 的匹配、merge/unmerge 和投影计入 `mlp_unfused`。
- MLP=0 的热缓存路径保留单流融合投影，耗时计入原 fused 分类；条件 prefill 的拆分投影按对应分支计时。矩阵 FLOPs 分摊的分支估算不等于独立实测延迟。

热缓存收益主要来自更短的条件 K/V 和更小的 KV 存储；content/output 的 Q/K/V、全部 MLP、VAE、归一化和残差仍保持完整，所以条件 token 减少比例不等于端到端降时比例。真实 4B GPU 加速和画质应使用上面的固定配置实测。

开启任一路 merging 且未指定推理 KV 模式时自动选择 `cached`，显式 `off` 会报错；两路都关闭时沿用原入口默认值，因此正式 baseline 必须像脚本一样显式指定 `--style-kv-mode cached`。本轮不与 token/layer pruning 叠加。`--plan-only` 校验参数、图片及实验身份，不加载模型；实际层号越界在 attach 时检查。

```python
from patch_style_kv_cache import attach_style_kv_cache
from patch_token_merge import attach_token_merge

# 先加载原模型和同一组 LoRA；训练在 optimizer 创建前 attach。
attach_style_kv_cache(pipe, mode="cached")  # 训练使用 isolated
controller = attach_token_merge(pipe, algorithm="tomesd", ratio_mlp=0.0, ratio_attn=0.25, layers="all")
print(controller.config())
```

本地检查使用真实小尺寸 FLUX block，不下载正式权重：`python -m unittest -v dev_tests.test_token_merge dev_tests.test_token_merge_attention dev_tests.test_inference_profile`。覆盖零比例旁路、text/style 独立预算、原始位置 RoPE、动态 Q/K/V 完整、条件 KV 缩短、缓存一致性、bf16、梯度检查点及标准 LoRA 保存/回载；这些 CPU 检查不代表真实 GPU 性能结果。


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
