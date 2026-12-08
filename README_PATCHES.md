# DiT 实例补丁

统一使用根目录 `patch_<功能>.py` 和 `attach_<功能>(...)`，保持 `diffsynth/` 源码不变。KV 补丁修改实例的注意力行为；剪层补丁通过 `MethodType` 替换当前 DiT 实例的 forward，在补丁内的两段 block 循环中执行 `continue`。模型类和其他未 attach 的实例不受影响。

| 模块 | attach 函数 | 作用 | 入口参数 |
| --- | --- | --- | --- |
| `patch_style_kv_cache.py` | `attach_style_kv_cache(pipe, mode)` | 文本 + 风格隔离注意力 / KV 缓存 | `--style-kv-mode` |
| `patch_layer_prune.py` | `attach_layer_prune(model, importance_path, target_params_b)` | 按重要性选择参与计算的层，跳过其余层 | `--layer-prune-scores` + `--target-params-b` |
| `patch_token_prune.py` | `attach_token_prune(model, ...)` | 每层路由全部 token，gather 后计算完整 block，再 scatter 回原位置 | 训练 `--token-prune-keep-ratio`，推理 `--token-prune` |
| `patch_token_merge.py` | `attach_token_merge(model, algorithm, ratio, layers)` | 仅对 output/content 的 MLP 做局部合并；attention、text/style 保持完整 | `--token-merge-algorithm` + `--token-merge-ratio`，可选 `--token-merge-layers` |

原 `style_kv_cache.py` 已改名；运行时属性仍叫 `pipe.style_kv_cache`，原有 `--style-kv-mode` 参数保持可用。

## MLP token merging：先免训练评测，再 LoRA 适配

目前支持 `tomesd`（ToMeSD 局部匹配）、`toma`（ToMA 局部矩阵化合并）和 `tomesd_mlerp`（ToMeSD 匹配 + MLERP 聚合）。默认不开启；显式给出算法和减少比例后启用。默认在**所有双流和单流层、所有去噪时间步**使用，主要验收保持 **4 步、CFG 1**。本轮只改变 MLP，attention 的 Q/K/V 长度、RoPE、缓存 K/V 以及完整残差路径保持原有语义。前层 MLP 输出改变后，后层的 attention 输入自然会随之改变；这里的“attention 不变”指其计算规则和序列长度不变。

推理使用已经接受的 `text_style_kvcache cached`；训练使用 `isolated`，每步重算 text/style 条件分支并保留梯度，不能将训练条件分支 detach 成持久缓存。output 和 content 各自在自己的真实二维网格内匹配，不互相合并，text/style 从不参与合并。矩形网格、非 4 整除的边界窗口均受支持，不要求内容图和输出图同尺寸。当前 pipeline 沿用 KV 模式的 batch size 1 限制。

### 统一参数

`infer.py` 和 `bash train.sh ...` 使用相同参数：

| 参数 | 含义 |
| --- | --- |
| `--token-merge-algorithm tomesd` / `toma` / `tomesd_mlerp` | 选择算法；不传表示关闭 |
| `--token-merge-ratio 0.25` | **减少** 25% 的 token，不是保留 25%；output/content 分别分配预算 |
| `--token-merge-layers all` | 默认所有层；也可为 `double`、`single` 或指定层/范围 |

层号为各自流内的原始 **0-based** 编号。例如 `double_0-4,single_5-19`，或 `single_0,single_3,single_8-12`；区间两端都包含。Klein 4B 的层号为 `double_0`–`double_4` 和 `single_0`–`single_19`。attach 时按实际模型层数校验，保持原始参数名与 LoRA checkpoint 键名。

`ratio=0` 精确走原融合计算路径，可用作控制组。ToMeSD 及 ToMeSD+MLERP 接受 `[0, 0.75]`；ToMA 接受 `[0, 1)`。实际删除数按 `floor(ratio * 该角色token数)` 取整，并受局部代表数下限约束：ToMeSD 每个 2×2 单元至少保留一个锚点，ToMA 每个 4×4 tile 至少保留一个代表。小图、窄图及边缘 tile 可能达不到请求比例，实际处理数量会记录到推理结果中。

### Training-free 七组对照实验

七组均使用同一份已训练的风格 LoRA，不进行新增训练。固定 **4 步、CFG 1、seed 0、bf16、text_style_kvcache cached**；六组合并实验均覆盖全部层，仅合并 MLP 中的 output/content token。未合并基线不传 merging 参数。

| 输出子目录 | 算法 | token 减少比例 | 应用层 |
| --- | --- | --- | --- |
| `baseline` | 未合并 | 0% | — |
| `tomesd_025` | ToMeSD 局部匹配 | 25% | 全部 |
| `tomesd_050` | ToMeSD 局部匹配 | 50% | 全部 |
| `toma_025` | ToMA 局部矩阵化 | 25% | 全部 |
| `toma_050` | ToMA 局部矩阵化 | 50% | 全部 |
| `tomesd_mlerp_025` | ToMeSD + MLERP | 25% | 全部 |
| `tomesd_mlerp_050` | ToMeSD + MLERP | 50% | 全部 |

在**项目根目录的 Bash shell** 中执行下面整段。先修改顶部路径；LoRA 和 alpha 使用当前已接受的组合，示例 alpha 为 0.5，七组保持一致。示例输出尺寸为 768×768，content/style 均显式设置为 512×512，与最近一轮实测保持一致；若更换尺寸，统一修改 `merge_common` 后重跑全部对照。参考图文件名为 `content_00.png`–`content_03.png`、`style_00.png`–`style_03.png`。

两轮各有七组，共启动十四次独立推理进程，串行使用同一张 GPU、同一 attention 后端：`profile` 轮拆分缓存建立与 DiT 计算，`latency` 轮关闭 profiler 测端到端耗时。两轮输入和模型设置相同，但使用不同输出目录。每组都有一次不计时的预热。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0

MERGE_MODEL="/data3/jiangyikun/AIGC/models/FLUX.2-klein-4B"
MERGE_LORA="/path/to/current_style_lora.safetensors"  # 改为当前已接受的 LoRA
MERGE_REFS="/data3/jiangyikun/AIGC/StyleExpert/assets/examples"
MERGE_ALPHA=0.5
MERGE_RUN_ROOT="./datasets/outputs/tf_mlp_merging_repeat01"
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
)
if [[ -n "$MERGE_PROMPT_CACHE" ]]; then
  merge_common+=(--prompt-embedding-path "$MERGE_PROMPT_CACHE")
fi

run_merge_suite() {
  local phase="$1"
  shift

  python infer.py "${merge_common[@]}" "$@" \
    --output-dir "$MERGE_RUN_ROOT/$phase/baseline"

  python infer.py "${merge_common[@]}" "$@" \
    --token-merge-algorithm tomesd --token-merge-ratio 0.25 --token-merge-layers all \
    --output-dir "$MERGE_RUN_ROOT/$phase/tomesd_025"

  python infer.py "${merge_common[@]}" "$@" \
    --token-merge-algorithm tomesd --token-merge-ratio 0.50 --token-merge-layers all \
    --output-dir "$MERGE_RUN_ROOT/$phase/tomesd_050"

  python infer.py "${merge_common[@]}" "$@" \
    --token-merge-algorithm toma --token-merge-ratio 0.25 --token-merge-layers all \
    --output-dir "$MERGE_RUN_ROOT/$phase/toma_025"

  python infer.py "${merge_common[@]}" "$@" \
    --token-merge-algorithm toma --token-merge-ratio 0.50 --token-merge-layers all \
    --output-dir "$MERGE_RUN_ROOT/$phase/toma_050"

  python infer.py "${merge_common[@]}" "$@" \
    --token-merge-algorithm tomesd_mlerp --token-merge-ratio 0.25 --token-merge-layers all \
    --output-dir "$MERGE_RUN_ROOT/$phase/tomesd_mlerp_025"

  python infer.py "${merge_common[@]}" "$@" \
    --token-merge-algorithm tomesd_mlerp --token-merge-ratio 0.50 --token-merge-layers all \
    --output-dir "$MERGE_RUN_ROOT/$phase/tomesd_mlerp_050"
}

# 先得到缓存建立、动态 DiT 和 MLP 等分项。
run_merge_suite profile --profile-components

# 再测关闭 profiler 后的端到端耗时，作为主要速度对照。
run_merge_suite latency
```

每次复测更换 `MERGE_RUN_ROOT`，例如 `repeat02`；已有成功图片会被跳过，同一目录重新执行不会重新计时。`timing.json` 只统计本次调用新完成的图片，若运行中断后续跑，正式速度对照应另建目录完整重跑。七组输入、LoRA 强度、尺寸、设备、软件环境和 prompt 缓存开关保持一致。主观质量比较可直接查看 `latency/<配置>/out_*_triplet.jpg`，评测使用原始 `out_*.png` / `manifest.jsonl`。

### 缓存计时口径与汇总命令

`infer.py` 按风格组织生成顺序，同一风格下跨内容复用四个去噪时间步的 text/style KV。`--warmup-runs 1` 已为第一种风格建立缓存，预热不计入结果；所以全新目录下的 16 张正式输出预计为 **3 张冷缓存图片 + 13 张完全命中缓存的图片**。每张冷缓存图片建立四份时间步缓存（`misses=4`）；完全命中的图片为 `misses=0, hits=4`。不要把 `style-count` 改成 1 后仍期待测到缓存建立：这种情况下唯一风格的缓存已经在预热时建立。

这里“冷缓存”仅指 text/style KV 未命中，模型加载和一次预热已经完成。指标单位均为秒：

| 指标 | 来源 | 含义 |
| --- | --- | --- |
| KV 建立耗时 | `profile/.../timing.json` → `component_profile.dit_breakdown.mean_seconds_when_present.cache_build` | 只在发生建立的图片中取平均；每个样本是该风格四个时间步 prefill 的耗时之和，包含 K/V 提取，不再除以 4 |
| 命中后的 DiT 耗时 | `profile/.../timing.json` → `component_profile.samples`，仅取完全命中图片的 `dit_breakdown.seconds.cached_compute` | 四步动态 DiT 计算之和，不含 prefill、VAE 和 DiT 外部流程 |
| 冷缓存 pipeline 耗时 | `latency/.../timing.json` → `style_kv_cache.samples` 中 `misses > 0` 的 `pipeline_seconds` 均值 | 包含缓存建立、四步生成和 VAE 等 pipeline 工作 |
| 命中后的 pipeline 耗时 | `latency/.../timing.json` → `style_kv_cache.mean_warm_pipeline_seconds` | 完全命中时的端到端均值，作为主要速度指标 |

所有 pipeline 耗时均不包含模型加载、预热、输入文件读取和结果保存。`cached_compute` 阶段也会出现在冷缓存图片中，因为建立 bank 后还要执行动态分支；不能把该阶段的全体均值直接当作“完全命中图片”的 DiT 均值。`mean_seconds.cache_build` 会把命中图片的零值一起平均，应使用上表的 `mean_seconds_when_present`。profiler 有插桩开销，分项用于定位，降时比例使用 `latency` 轮同口径的命中后 pipeline 时间。

两轮完成后，在同一 Bash 会话中运行下面命令，打印七组对照表。该汇总要求每组两轮都完整生成 16 张图片，并验证预期冷/热样本数，避免误读续跑后的部分计时。

```bash
python - "$MERGE_RUN_ROOT" <<'PY'
import json
from pathlib import Path
import statistics
import sys

root = Path(sys.argv[1])
names = ("baseline", "tomesd_025", "tomesd_050", "toma_025", "toma_050",
         "tomesd_mlerp_025", "tomesd_mlerp_050")
rows = []
for name in names:
    reports = {}
    warm_ids = {}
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

降时为负表示比基线更慢。先观察免训练输出的对象数量、布局、清晰度和风格强度，再结合命中后耗时决定是否进入 LoRA 适配；不能只按 token 减少比例判断收益。

开启 merging 时未指定 KV 模式会自动选择 `cached`，显式 `off` 会报错。可用 `isolated` 验证与缓存模式的一致性。当前不与动态 token pruning 或静态 layer pruning 叠加，避免混淆实验。`--plan-only` 校验参数、图片和实验身份，不加载模型；实际层号是否越界在加载模型后 attach 时检查。

### LoRA 适配训练

先比较免训练版本是否有实际降时、内容保持及风格质量是否可接受，再从同一份现有风格 LoRA 初始化适配：

```bash
bash train.sh \
  --lora_checkpoint /path/to/current_style_lora.safetensors \
  --token-merge-algorithm tomesd --token-merge-ratio 0.25 \
  --style-kv-mode isolated \
  --output_path ./models/style_transfer/merge_tomesd025
```

换算法时将 `tomesd` 改成 `toma` 或 `tomesd_mlerp`，并使用新输出目录，例如 `./models/style_transfer/merge_tomesd_mlerp025`。数据路径、学习率等使用服务器当前配置；本地 `train.sh` 仍是早期配置快照。训练要求 raw-image `sft`、`--lora_base_model dit`、`--extra_inputs edit_image`，不新增 router、不新增第二组 LoRA、不新增预算 loss。原有 LoRA 参数继续通过任务 loss 更新。训练会自动选择 `isolated`（若未指定模式）。

离散匹配和 ToMA 分配矩阵在 `no_grad` 下由当前特征计算；梯度通过 merge → MLP → unmerge 传播到现有 LoRA，不对选代表/排序决策求导。MLERP 的均值、范数和缩放计算保留梯度。匹配采用确定性锚点和固定空间预算，不消费去噪 RNG；梯度检查点重算依赖该次 forward 自己的不可变网格布局，不读取上一次 forward 的 token 数。不同尺寸的梯度累积可以安全重算。

保存的 `.safetensors` 仍然是普通 LoRA 参数，没有 merging 权重。推理或继续训练时需要再次传入相同 merging 参数，配置另存于 `token_merge.json`。`train.sh` 已有 `--remove_prefix_in_ckpt pipe.dit.`；直接运行 Python 训练入口时，merging 模式也默认使用该前缀，得到可直接推理加载的标准 LoRA 文件。推理 `--alpha` 继续单独控制加载强度。

### 算法与接入细节

**ToMeSD 局部匹配**：每个 2×2 单元固定左上位置作为 destination；每个 source 仅在其 4×4 tile 内的 destinations 中寻找余弦相似度最高者。将该角色内最相似的 `floor(r*N)` 个 source 合并，其他 source 独立。source 可以多对一；组内等权平均，恢复时广播组的 MLP 输出。使用索引 scatter/gather，不分配全局 N×N 相似度矩阵。固定锚点、4×4 局部约束是本工程的适配，区别于作者的默认随机锚点及全局匹配。[ToMeSD 官方实现](https://github.com/dbolya/tomesd/blob/main/tomesd/merge.py)

**ToMeSD + MLERP**：分组、删除预算和输出广播完全复用上面的 ToMeSD，聚合改用 ToFu 提出的 Maximum Norm Linear Interpolation。对同一组的全部成员（包括 destination），先求等权均值 `mu = mean(x_i)`，再计算 `merged = mu / ||mu||_2 * max_i ||x_i||_2`：保留均值方向，将范数调整为组内最大范数。它只借用 MLERP 聚合，不启用 ToFu 的按深度切换 PRUNE/MLERP 策略。[ToFu 论文 §3.1，公式 9–10](https://arxiv.org/html/2312.01026v1#S3.SS1)

实现中均值、L2 范数与最大值归约均使用 fp32，最后转回模型 dtype；当均值范数 `<= 1e-6` 时保留均值，避免将接近抵消的向量放大，零向量和 singleton 均可安全处理。MLP 输出仍直接按原分组广播，不做反向范数缩放。相比 `tomesd`，新增的是 `O(N*D)` 的范数计算、组内最大值归约和缩放，没有新增匹配或全局相似度矩阵；实际延迟和画质需要实测，不能预设优于 AVG。在相同输入特征上两者路由一致，但前层聚合改变特征后，后层重新匹配的结果可以不同。

**ToMA 局部矩阵化**：每个 4×4 tile 用余弦相似度进行贪心 facility-location 代表选择；先选总体相似度和最高者，再逐次选覆盖收益最大者，禁止重复选择。各 tile 分配固定保留数，边界窗口分别批处理；每个角色的总预算取整后按空间顺序分配余数。设 `P[i,j] = softmax_j(1000*cos(x_i,d_j))`，则 `M = diag(sum_i P[i,j])^-1 @ P.T`，merge 为 `M @ X`，unmerge 为 `P @ Y`。选点和权重使用 fp32，模型矩阵乘法使用模型 dtype。每层每步重新计算路由，不做跨层或跨步 pattern reuse；仅缓存尺寸相关的窗口索引和固定恢复排列。注意 unmerge 使用 P，不能直接使用均值矩阵 M 的转置。[ToMA 代表选择](https://github.com/wenboluu/ToMA/blob/flux/toma/facility_location.py)、[矩阵化合并](https://github.com/wenboluu/ToMA/blob/flux/toma/merge_methods.py)

双流 block 在原有 MLP LayerNorm/调制之后 merge，使用原始 `ff` 计算短序列，再 unmerge 后加入完整残差；文本 `ff_context` 不变。单流 block 的 attention 和 MLP 输入/输出投影融合在一个 linear 中，因此通过原权重的行/列切片分别计算：

```text
QKV = linear(z_full, W_qkv)                 # 完整序列
attention = 原 attention(QKV, 原 RoPE/KV)
mlp = linear_out(SwiGLU(linear_in(M(z))))    # 短序列
update = attention_output + U(mlp)          # 完整序列
hidden = residual + gate * update
```

没有新建替代权重、没有永久拆分或重命名原 linear。标准 PEFT LoRA 的 A/B 同步按相应轴切片，并保留梯度及 scaling；输出拆分的 affine bias 只加一次。支持当前常规 dense fp32/fp16/bf16 与普通 PEFT LoRA；FP8/量化融合 linear、DoRA 等非线性适配变体不在本轮支持范围，会明确报错。普通 dense AutoWrappedLinear 使用原有权重准备/搬运接口。

### 记录和性能口径

- `infer_config.json`、`manifest.jsonl` 记录请求算法/比例/层；实现文件哈希参与实验身份，避免混用旧结果。
- `token_merge.json` 记录解析后的实际层号、固定窗口/锚点设置和算法版本；MLERP 另记录最大范数聚合、epsilon 与近零均值回退规则。
- `infer_state.json`、`timing.json` 的 `token_merge` 记录每张图最后一次 DiT forward 中各选中层、各角色的原始/实际 MLP token 数。比率为 0 时走完整旁路，不产生逐层合并统计。
- 沿用现有 cold/warm KV 分别计时，`--profile-components` 可查看缓存建立与命中阶段；最终速度比较还应使用不带 profiler 的端到端耗时。
- profiler 对拆分后的 QKV/attention 输出投影分别计入 `attention_projections`，MLP 的匹配、merge/unmerge 和两次投影计入 `mlp_unfused`，避免误算成 attention。未改造的融合路径仍计入原 fused 分类。

MLP-only 节省的是 MLP 两次投影和激活的 token 计算，attention 核心与 QKV 仍处理全序列。单流拆开融合 GEMM 会增加调用开销，匹配和聚合也有成本，因此减少 25% token 不代表端到端降时 25%。这里没有提供真实 4B GPU 加速或画质结论；必须在固定 4 步、CFG 1、seed、输入、分辨率及 LoRA 强度下实测。

Python 接入顺序：

```python
from patch_style_kv_cache import attach_style_kv_cache
from patch_token_merge import attach_token_merge

# 先加载原模型和同一组 LoRA；训练在 optimizer 创建之前 attach。
attach_style_kv_cache(pipe, mode="cached")  # 训练使用 isolated
controller = attach_token_merge(pipe, algorithm="tomesd", ratio=0.25, layers="all")
print(controller.config())
```

本地检查使用真实小尺寸 FLUX block 验证零比例旁路、局部分组、非方形网格、RoPE/QKV 不变、缓存一致性、bf16、检查点反向传播、普通 LoRA 保存/回载及 infer 参数与性能记录。测试入口为 `python -m unittest -v dev_tests.test_token_merge`，不下载正式权重。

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
