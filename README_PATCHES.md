# DiT 实例补丁

统一使用根目录 `patch_<功能>.py` 和 `attach_<功能>(...)`，保持 `diffsynth/` 源码不变。KV 补丁修改实例的注意力行为；剪层补丁通过 `MethodType` 替换当前 DiT 实例的 forward，在补丁内的两段 block 循环中执行 `continue`。模型类和其他未 attach 的实例不受影响。

| 模块 | attach 函数 | 作用 | 入口参数 |
| --- | --- | --- | --- |
| `patch_style_kv_cache.py` | `attach_style_kv_cache(pipe, mode)` | 文本 + 风格隔离注意力 / KV 缓存 | `--style-kv-mode` |
| [`patch_kvcache.py`](README_KVCACHE.md#fixed-kv) | `attach_kvcache(pipe, training=False)` | 文本、风格、内容固定 t=0，第 0 步建立内容缓存，后续只算生成分支 | `--kv-mode on` |
| `patch_layer_prune.py` | `attach_layer_prune(model, importance_path, target_params_b)` | 按重要性选择参与计算的层，跳过其余层 | `--layer-prune-scores` + `--target-params-b` |
| [`patch_structured_prune.py`](prune/STRUCTURED.md) | `attach_structured_prune(model, mask)` | 仅裁单流块的 attention heads 和 SwiGLU 通道，可叠加 Token Merging | `python -m prune.structured_prune` 生成策略，训练与推理传 `--structured-prune-mask` |
| `patch_token_prune.py` | `attach_token_prune(model, ...)` | 每层路由全部 token，gather 后计算完整 block，再 scatter 回原位置 | 训练 `--token-prune-keep-ratio`，推理 `--token-prune` |
| `patch_token_merge.py` | `attach_token_merge(model, algorithm, ratio_mlp, ratio_attn, layers)` | attention 合并 text/style，MLP 可合并 output/content | `--token-merge-ratio-attn` 搭配 `--token-merge-ratio-mlp` 或 [逐层 MLP 比例](#mlp-schedule) |
| [`patch_mlp_compensation.py`](#mlp-compensation) | `attach_mlp_compensation(pipe, spec)` | 用 D 组拟合的线性映射补回两路 MLP 的组内差异 | `train_mlp_compensation.py` 拟合，`infer.py --mlp-compensation` 推理 |

原 `style_kv_cache.py` 已改名；运行时属性仍叫 `pipe.style_kv_cache`，原有 `--style-kv-mode` 参数保持可用。

<a id="datme"></a>

## DaTMe 原版、空间覆盖版与 ToMeSD

通过 `--token-merge-algorithm` 选择 `tomesd`、`datme` 或 `datme_coverage`。训练和推理对 content、output 两路 MLP 分别选点、匹配和聚合。两版 DaTMe 都保护按 content 空间重要性选出的高分位置，`datme_coverage` 额外优先覆盖 2×2 单元。

attention 仍用 ToMeSD 分别处理 text、style，保留完整的 content/output Q/K/V 和原始 RoPE。实验统一使用 `text_style_kvcache` 和 CFG 1，推理用 `cached`，训练用 `isolated`，与固定三路条件的 `--kv-mode on` 互斥。

<a id="mlp-destinations"></a>

### 逐层选择 MLP Destination

建议先试 `--token-merge-mlp-destination cycle --token-merge-seed 0`，然后在相同算法、比例和选层下对比 `fixed`、`random`。两种逐层模式都按实际执行顺序遍历选中的双流和单流层。每个去噪步重新生成选点序列，单步推理也能在层间换点。

| MLP 算法 | `fixed`（默认，旧策略） | `cycle`（打乱后轮换） | `random`（逐层独立抽样） | Source 匹配 |
| --- | --- | --- | --- | --- |
| `tomesd` | 每个 2×2 固定左上角 | 单元内 k 个有效位置每 k 层各选一次，然后重新打乱 | 每层从每个单元均匀抽一个 | 在 4×4 内按本层特征余弦相似度匹配，再按全图相似度选出要合并的 Source |
| `datme` | 从非保护位置取全局最高分 | 全局打乱非保护位置，每层取 D 个，循环前进 D 个位置，起点回到原位时重新打乱 | 每层从非保护位置均匀抽取 D 个不同位置 | 在本角色全部 Destination 中找空间最近邻 |
| `datme_coverage` | 每个单元提名非保护位置中的最高分 | 每个单元只在 k 个非保护位置间轮换提名 | 每个单元逐层随机提名一个非保护位置 | 同 `datme`，允许跨 2×2 单元 |

例如在 50% 减少比例下，完整的 ToMeSD 单元每 4 层轮完一遍，`datme` 在 32×32 和 48×48 网格上每 3 层轮完一遍。新一轮的第一个位置可能和上一轮最后一个相同。`datme_coverage` 跳过全保护单元，只有一个非保护位置的单元只能提名该位置。提名过多或不足时，按本层全局优先级截取或补齐到 D 个，优先级沿用所选策略。

动态模式使用独立的随机数生成器，由 `--token-merge-seed` 和当前模型时间步确定，生图噪声仍由 `--seed` 控制。相同运行环境、时间步、网格、选层和种子下，冷缓存和热缓存使用相同的选点规则。SFT 直接使用训练采样的时间步。梯度检查点重算复用本次前向的选点，条件 prefill 不参与 MLP 轮换。Attention 的 text/style 匹配、RoPE 和 KV 缓存策略均保持原样。

### DaTMe 的空间分数、分组与复用

这里采用 [DaTMe 论文 §3.2–3.3](https://arxiv.org/html/2610.22370v1#S3) 的空间残差、保护集合和空间最近邻思想，针对少步风格迁移做了适配。省略时间差分和双轴交集，直接用 content 的空间结构指导两路 MLP。分组不读取训练目标、带噪 output 或上一步预测的干净 latent。

1. 在第一次动态 DiT 前向中，将投影前的 content latent 还原为二维网格。以 fp32 计算 `||X - Up(Down(X))||₂`，高、宽各用面积插值缩小到约 1/4，双线性上采样回原尺寸，最后沿通道取 L2 范数。
2. content 直接使用原分数图。output 将这张**分数图**双线性缩放到自身网格后独立排名。两路各自按网格内全部 N 个 token 从低分到高分排序，同分保持原网格行优先顺序。
3. 每路减少 `R = floor(r * N)` 个 token，进入 MLP 的数量为 `K = N - R`。最高分的 `floor(K/2)` 个 token 独立保护，既不合入邻居也不接收邻居。两版从其余位置中选 `D = ceil(K/2)` 个 Destination，剩下 R 个位置为 Source。
4. 按上表选取 Destination。每个 Source 按原网格坐标的二维欧氏距离选择最近邻，等距时取原升序排名靠前者。动态模式把同一步各层的索引放在一起计算。常用网格按行、列两次求最小值，计算量较小或临时内存不足时分批两两比较，两条路径遵守相同的距离和等距规则。
5. 每层用当前特征对组内成员求均值，MLP 后按原索引广播恢复，再走残差。两路紧凑索引区间互不重叠，可以一起执行一次 scatter 和一次 gather。

以 `--token-merge-ratio-mlp 0.5`、512² content 和 768² output 为例，两路均使用整张网格的预算。

| 角色 | 网格 | 原始 token | Source | Destination | 独立保护 | 进入 MLP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| content | 32×32 | 1024 | 512 | 256 | 256 | 512 |
| output | 48×48 | 2304 | 1152 | 576 | 576 | 1152 |

上述两张网格的 Destination 预算都等于 2×2 单元总数。因此 `datme_coverage` 下每个 Source 在所在单元内必有一个候选，实际最近距离最多为 `√2` 个 token 间距。一个 Destination 只能接收周围八邻域的 Source，含自身最多 9 个成员。更高压缩率或奇数边长下，若预算不足以覆盖全部含非保护 token 的单元，这两个上界就不再保证。可用[诊断脚本](#datme-visualization)查看实际覆盖数。

每张图只计算 **1 张 content 分数图**。`fixed` 为每个角色构建 1 份分组并跨层、跨步复用。`cycle` 和 `random` 为每个角色的每层、每步独立分配一份分组。换图后即使命中相同的 text/style KV 也重新计算。cached 推理仅在条件缓存建立时逐层执行 text/style 的 ToMeSD 匹配。联合 KV 仍要求 batch size 1。

逐层选点时 DaTMe 的重要性图和保护位置仍然固定。检查画质时请重点对照头发、衣物轮廓和原图平坦区域中新生成的描边与纹理。

### 统一参数

`infer.py` 和 `bash train.sh ...` 使用相同的 merging 参数。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--token-merge-algorithm` | `tomesd` | MLP 选 `datme`、`datme_coverage` 或 `tomesd` 时均可搭配 ToMeSD attention。`toma` / `tomesd_mlerp` 仅支持 MLP |
| `--token-merge-ratio-mlp` | `0.0` | output/content 各自的 MLP token **减少**比例。DaTMe 支持 `[0, 1)`，0 关闭 |
| [`--token-merge-mlp-schedule`](#mlp-schedule) | 未设置 | 训练和推理按执行顺序逐层指定 MLP 减少比例，与 `--token-merge-ratio-mlp` 互斥 |
| `--token-merge-mlp-destination` | `fixed` | `fixed`、`cycle` 或 `random`。仅影响 MLP。`tomesd_mlerp` 也支持逐层选点，`toma` 只支持 `fixed` |
| `--token-merge-seed` | `0` | 逐层选点的随机种子，保持生图 seed 不变可单独复测选点的影响 |
| `--token-merge-ratio-attn` | `0.0` | text/style 在 Q/K/V 投影前各自的 token **减少**比例，0 关闭 |
| `--token-merge-layers` | `all` | 两路共同的层选择，支持 `double`、`single` 或原始层号/范围 |

仅推理支持 [style attention 逐层选点和比例](#style-attn-schedule)、[双代表插值 `--token-merge-mlp-unmerge local_linear`](#mlp-unmerge)、[误差诊断 `--token-merge-mlp-diagnostic`](#mlp-diagnostic) 和 [DaTMe 可视化 `--visualize-datme`](#datme-visualization)，默认均关闭。

两个比例都为 0 时不 attach merging 补丁，直接运行原模型路径。只设置一个非零比例时另一分支不合并。旧参数 `--token-merge-ratio` 已替换为 `--token-merge-ratio-mlp`；复现旧实验时设置 `--token-merge-ratio-attn 0`。

所有 ToMeSD 分支均接受 `[0, 0.75]`。每个角色期望减少 `floor(ratio * N)` 个 token。图像每个 2×2 单元保留一个锚点，text 每 4 个位置保留一个锚点，边界可能限制实际减少数。两版 DaTMe 搭配 MLP 比例 0 和非零 attention 比例时，均等价于原 ToMeSD attention-only。

层号为原始 **0-based** 编号，范围两端都包含，例如 `double_0-4,single_5-19`。Klein 4B 对应 `double_0`–`double_4`、`single_0`–`single_19`。attach 时按实际模型层数校验，保留参数名和 LoRA checkpoint 键名。

### Training-free 推理与对照

在项目根目录的 Bash 中先执行公共配置。固定同一 LoRA、加载强度、输入、seed、所有层和 attention 后端。主验收用 **4 步、CFG 1**，复测两步时改 `MERGE_STEPS=2` 再执行整段。输入文件名为 `content_00.png`–`content_03.png` 和 `style_00.png`–`style_03.png`。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0

MERGE_MODEL="/data3/jiangyikun/AIGC/models/FLUX.2-klein-4B"
MERGE_LORA="/path/to/current_style_lora.safetensors"
MERGE_REFS="/data3/jiangyikun/AIGC/StyleExpert/assets/examples"
MERGE_ALPHA=0.5
MERGE_STEPS=4
MERGE_SEED=0
MERGE_RUN_ROOT="./datasets/outputs/tf_mlp_dst_s${MERGE_STEPS}_dstseed${MERGE_SEED}_repeat01"
MERGE_PROMPT_CACHE=""  # 可填已验证的固定 prompt .safetensors；留空使用文本编码器

merge_common=(
  --model-path "$MERGE_MODEL"
  --lora-path "$MERGE_LORA" --alpha "$MERGE_ALPHA"
  --references-dir "$MERGE_REFS" --content-count 4 --style-count 4
  --height 768 --width 768
  --content-height 512 --content-width 512
  --style-height 512 --style-width 512
  --steps "$MERGE_STEPS" --cfg 1 --seed 0
  --device cuda --dtype bfloat16
  --kv-mode off --style-kv-mode cached --warmup-runs 1
  --token-merge-layers all --token-merge-seed "$MERGE_SEED"
)
if [[ -n "$MERGE_PROMPT_CACHE" ]]; then
  merge_common+=(--prompt-embedding-path "$MERGE_PROMPT_CACHE")
fi
```

**先对比选点策略**。执行上面的公共配置后，下面的脚本只跑 `content_00.png`、`content_01.png` 与 `style_00.png` 两对，包括之前检查的 `out_1_0`。固定 MLP 50% 和 text/style attention 50%。若要补测空间覆盖版，在算法列表中追加 `datme_coverage`。

```bash
for algorithm in tomesd datme; do
  for policy in fixed cycle random; do
    python infer.py "${merge_common[@]}" --content-count 2 --style-count 1 \
      --token-merge-algorithm "$algorithm" --token-merge-mlp-destination "$policy" \
      --token-merge-ratio-mlp 0.5 --token-merge-ratio-attn 0.5 \
      --output-dir "$MERGE_RUN_ROOT/quick/${algorithm}_${policy}"
  done
done
```

**批量对照**。每行依次给出目录、MLP 算法、MLP 减少比例、attention 减少比例和可选的 Destination 策略。省略最后一项沿用 `fixed`。聚焦此次改动时可只保留 `baseline`、`attn_text_style050` 和要比较的 `m050_a050` 组。汇总时保持 baseline 在首行。

```bash
merge_cases=(
  "baseline                  tomesd         0     0"
  "attn_text_style025        tomesd         0     0.25"
  "attn_text_style050        tomesd         0     0.50"
  "tomesd_m025_a050          tomesd         0.25  0.50"
  "datme_m025_a050           datme          0.25  0.50"
  "datme_coverage_m025_a050  datme_coverage 0.25  0.50"
  "tomesd_m050_a050          tomesd         0.50  0.50"
  "datme_m050_a050           datme          0.50  0.50"
  "datme_coverage_m050_a050  datme_coverage 0.50  0.50"
  "tomesd_cycle_m050_a050          tomesd         0.50 0.50 cycle"
  "tomesd_random_m050_a050         tomesd         0.50 0.50 random"
  "datme_cycle_m050_a050           datme          0.50 0.50 cycle"
  "datme_random_m050_a050          datme          0.50 0.50 random"
  "datme_coverage_cycle_m050_a050  datme_coverage 0.50 0.50 cycle"
  "datme_coverage_random_m050_a050 datme_coverage 0.50 0.50 random"
  "datme_m0625_a050          datme          0.625 0.50"
  "datme_coverage_m0625_a050 datme_coverage 0.625 0.50"
)
for phase in profile latency; do
  phase_args=("${merge_common[@]}")
  if [[ "$phase" == profile ]]; then
    phase_args+=(--profile-components)
  fi
  for spec in "${merge_cases[@]}"; do
    read -r name algorithm mlp attn policy <<< "$spec"
    python infer.py "${phase_args[@]}" \
      --token-merge-algorithm "$algorithm" \
      --token-merge-mlp-destination "${policy:-fixed}" \
      --token-merge-ratio-mlp "$mlp" --token-merge-ratio-attn "$attn" \
      --output-dir "$MERGE_RUN_ROOT/$phase/$name"
  done
done
```

每组分别启动 `profile` 和 `latency` 两次独立进程。每次复测更换 `MERGE_RUN_ROOT`，已成功的图片会被跳过。质量比较查看 `latency/<配置>/out_*_triplet.jpg`，放大检查细线、边界、材质和主体数量时用原始 `out_*.png`。量化评测使用 `manifest.jsonl`。

<a id="merge-timing"></a>

### 缓存计时口径与汇总命令

生成按风格组织，同一风格跨内容复用各时间步的 text/style KV。`--warmup-runs 1` 已为第一种风格建立缓存，预热不计入结果。每组 16 张正式输出预计为 **3 张冷缓存图片 + 13 张完全命中图片**。冷缓存图片为 `misses=步数, hits=0`，完全命中为 `misses=0, hits=步数`。

| 指标 | 来源及含义 |
| --- | --- |
| KV 建立耗时 | `profile` 轮的 `component_profile.dit_breakdown.mean_seconds_when_present.cache_build`，只在发生建立的图片中平均，每张含所有步的 prefill 之和 |
| 命中后的 DiT 耗时 | `profile` 轮仅取完全命中图片的 `dit_breakdown.seconds.cached_compute`，含所有步动态计算和 DaTMe 分组，不含 prefill 或 VAE |
| 冷缓存 pipeline 耗时 | `latency` 轮 `style_kv_cache.samples` 中 `misses > 0` 的 `pipeline_seconds` 均值 |
| 命中后的 pipeline 耗时 | `latency` 轮的 `style_kv_cache.mean_warm_pipeline_seconds`，作为主要速度指标 |

pipeline 计时均不含模型加载、预热、文件读取和结果保存。冷缓存图片也会执行 `cached_compute`，因此不能把该阶段的全体均值当成完全命中图片的 DiT 均值；`mean_seconds.cache_build` 会把命中图片的零值平均进去，应使用 `mean_seconds_when_present`。profiler 有插桩开销，正式降时比例使用 `latency` 轮。

两轮完成后，在同一 Bash 会话中运行汇总。要求每组完整生成 16 张，且冷/热样本数正确。

```bash
python - "$MERGE_RUN_ROOT" "$MERGE_STEPS" "${merge_cases[@]}" <<'PY'
import json
from pathlib import Path
import statistics
import sys

root, steps = Path(sys.argv[1]), int(sys.argv[2])
names = [spec.split()[0] for spec in sys.argv[3:]]
rows = []
for name in names:
    reports, warm_ids = {}, {}
    for phase in ("profile", "latency"):
        path = root / phase / name / "timing.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        samples = report["style_kv_cache"]["samples"]
        cold = [s for s in samples if s["misses"] == steps and s["hits"] == 0]
        warm = [s for s in samples if s["misses"] == 0 and s["hits"] == steps]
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

降时为负表示比未合并的同缓存基线更慢。用 `attn_text_style050` 衡量加入 MLP 合并后的净收益。同一算法内先比较 `fixed`、`cycle` 和 `random` 的画质、命中 DiT 和命中 pipeline 耗时。保持 `--seed` 不变，改 `MERGE_SEED` 并重跑公共配置可以检查结果对选点随机性的敏感程度。

检查 DaTMe 组 `timing.json` 中的 `token_merge.samples[].datme`。`content_builds` 和 `output_builds` 统计每个角色的分组份数。`fixed` 各为 1，`reused_forwards` 为步数减 1。`cycle` 和 `random` 各为选中层数乘步数，全 25 层、2 步时各为 50，4 步时各为 100，`reused_forwards` 为 0。条件 prefill 不计入分组。`last_output_source` 仍为 `content`。MLP 减少 50% 时 `last_forward_mlp_tokens` 应显示 output 2304 → 1152、content 1024 → 512。

<a id="mlp-schedule"></a>

### ToMeSD + cycle 逐层 MLP 合并比例

固定全部层的 text/style attention 各减少 50%，保持 content/output 的 Q/K/V 和 RoPE 完整。仅调整 MLP 的 token 数量。content 和 output 各自匹配，共用同一层的减少比例。[LoRA 训练](#mlp-schedule-training)和推理在每个时间步使用同一张比例表，cycle 仍按原始层序逐层换点，按当前特征重新匹配。

`--token-merge-mlp-schedule` 接受用空格分隔的逐层比例，范围为 `[0, 0.75]`。Klein 4B 依次传入 `double_0`–`double_4`、`single_0`–`single_19` 共 25 个数。填 0 让该层执行完整 MLP，后续层的 cycle 序号保持不变。此参数与 `--token-merge-ratio-mlp`、A/B/C/D 诊断和差分补偿互斥。旧的统一比例用法保持不变。

下面每列覆盖连续 5 层，表中的百分比表示**减少**比例。保护某层意味着让更多 token 进入该层 MLP。

| 实验目录 | 0–4 双流 | 5–9 单流 | 10–14 单流 | 15–19 单流 | 20–24 单流 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uniform` 统一 | 50% | 50% | 50% | 50% | 50% |
| `protect_early` 保护浅层 | 37.5% | 37.5% | 50% | 62.5% | 62.5% |
| `protect_late` 保护深层 | 62.5% | 62.5% | 50% | 37.5% | 37.5% |
| `protect_ends` 保护首尾 | 37.5% | 56.25% | 62.5% | 56.25% | 37.5% |
| `protect_middle` 保护中间 | 62.5% | 43.75% | 37.5% | 43.75% | 62.5% |
| `protect_double` 保护双流 | 25% | 56.25% | 56.25% | 56.25% | 56.25% |

以下 Bash 脚本可在项目根目录单独运行。修改模型、LoRA 和参考图路径。参考图为 `content_00.png`–`content_03.png`、`style_00.png`–`style_03.png`。复现当前两步实验时设 `MERGE_STEPS=2`，主验收用 4 步、CFG 1。正式复测换新目录，避免跳过已生成的图片。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
MERGE_MODEL=/path/to/FLUX.2-klein-4B
MERGE_LORA=/path/to/current_style_lora.safetensors
MERGE_REFS=/path/to/validation_references
MERGE_PROMPT_CACHE=""  # 有固定 prompt 缓存时填写 .safetensors 路径
MERGE_STEPS=4
MERGE_RUN_ROOT="./datasets/outputs/tomesd_cycle_layerwise_s${MERGE_STEPS}_run01"
phases=(latency)  # 需要同时拆分 KV 建立与 DiT 耗时时改为 (latency profile)

merge_common=(
  --model-path "$MERGE_MODEL" --lora-path "$MERGE_LORA" --alpha 0.5
  --references-dir "$MERGE_REFS" --content-count 4 --style-count 4
  --height 768 --width 768
  --content-height 512 --content-width 512 --style-height 512 --style-width 512
  --device cuda --dtype bfloat16 --steps "$MERGE_STEPS" --cfg 1 --seed 0
  --kv-mode off --style-kv-mode cached --warmup-runs 1
  --token-merge-algorithm tomesd --token-merge-layers all
  --token-merge-mlp-destination cycle --token-merge-seed 0 --token-merge-ratio-attn 0.5
)
if [[ -n "$MERGE_PROMPT_CACHE" ]]; then
  merge_common+=(--prompt-embedding-path "$MERGE_PROMPT_CACHE")
fi

merge_cases=(
  "uniform          0.5   0.5    0.5   0.5    0.5"
  "protect_early    0.375 0.375  0.5   0.625  0.625"
  "protect_late     0.625 0.625  0.5   0.375  0.375"
  "protect_ends     0.375 0.5625 0.625 0.5625 0.375"
  "protect_middle   0.625 0.4375 0.375 0.4375 0.625"
  "protect_double   0.25  0.5625 0.5625 0.5625 0.5625"
)
for phase in "${phases[@]}"; do
  phase_args=("${merge_common[@]}")
  if [[ "$phase" == profile ]]; then
    phase_args+=(--profile-components)
  fi
  for spec in "${merge_cases[@]}"; do
    read -r name r0 r1 r2 r3 r4 <<< "$spec"
    ratios=()
    for r in "$r0" "$r1" "$r2" "$r3" "$r4"; do
      ratios+=("$r" "$r" "$r" "$r" "$r")
    done
    python infer.py "${phase_args[@]}" --token-merge-mlp-schedule "${ratios[@]}" \
      --output-dir "$MERGE_RUN_ROOT/$phase/$name"
  done
done
```

也可以直接编辑 `ratios` 数组中的任意一项，例如 `ratios[5]=0` 会关闭 `single_0` 的 MLP 合并。自定义比例时按需调整其他层以保持总预算。

- **画质**　对照 `latency/uniform/out_1_0.png` 和其他目录下同名的原尺寸图片，重点检查轮廓、五官、衣物细线和人物数量。统一 50% 组等价于旧版 ToMeSD + cycle 的 B 组。
- **预算**　六组均值都是 50%。按上述分辨率，每个去噪步跨 25 层累计处理 output 28,800 和 content 12,800，共 **41,600** 个 MLP token，不含条件预填充。`token_merge.json` 的 `ratio_mlp_by_layer` 记录各层设置，`ratio_mlp` 为算术平均值。`timing.json` 的 `token_merge.samples[].last_forward_mlp_tokens` 记录最后一步每层每路的实际数量。
- **速度**　相同 token 总数也可能有不同耗时。先看 `latency` 轮的 `style_kv_cache.mean_warm_pipeline_seconds`。启用两轮时可直接在同一 Bash 会话中运行[缓存计时汇总命令](#merge-timing)，以第一行 `uniform` 为基准，分别比较 KV 建立、命中 DiT、冷缓存和命中 pipeline 耗时。

<a id="style-attn-schedule"></a>

### Style attention 的四组 ToMeSD 推理实验

使用[已训练的 LoRA](#mlp-schedule-training)。四组的 content/output MLP 都使用 ToMeSD、`cycle`、`descending_linear` 和广播恢复。Attention 保留全部 content/output，text 每 4 个位置固定选第一个锚点，每层减少 50%。只改变 style 的选点和减少比例。

| 实验目录 | Style 选点 | double 0–4 | single 0–4 | single 5–9 | single 10–14 | single 15–19 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A_fixed_50（训练时配置） | fixed | 50% | 50% | 50% | 50% | 50% |
| B_cycle_50 | cycle | 50% | 50% | 50% | 50% | 50% |
| **C_cycle_descending_linear** | **cycle** | **75%** | **62.5%** | **50%** | **37.5%** | **25%** |
| D_cycle_ascending_linear | cycle | 25% | 37.5% | 50% | 62.5% | 75% |

以下三个参数仅在 `infer.py` 中提供。启用 style 轮换或逐层比例时，保留 `--token-merge-ratio-attn 0.50` 控制 text。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--token-merge-attn-destination` | `fixed` | `fixed` 在每个 2×2 单元取左上角。`cycle` 在单元内打乱有效位置并逐层轮换，完整单元每 4 层轮完一遍 |
| `--token-merge-attn-schedule` | 未设置 | 只覆盖 style 的减少比例。按选中层执行顺序传入 `[0, 0.75]` 内的数，Klein 4B 全层共 25 个。0 保留该层全部 style token。省略时 style 沿用 `--token-merge-ratio-attn` |
| `--token-merge-attn-seed` | `0` | style 轮换使用独立随机数生成器，按模型时间步生成候选序列。MLP 选点和生图噪声仍分别由 `--token-merge-seed` 和 `--seed` 控制 |

在项目根目录用 Bash 运行。将 `MERGE_REFS` 改为验证图目录，包含 `content_00.png`–`content_03.png` 和 `style_00.png`–`style_03.png`。按实际 checkpoint 设置 `CKPT_STEP`。默认运行 4 步、CFG 1，复测两步时改为 `MERGE_STEPS=2`。只跑 C 组时仅保留 `merge_cases` 中的 C 行。

```bash
set -euo pipefail
export DIFFSYNTH_SKIP_DOWNLOAD=true
export CUDA_VISIBLE_DEVICES=6
MERGE_MODEL=/data1/jiangyikun/aigc/models/FLUX.2-klein-4B
LORA_DIR=./models/style_transfer/FLUX.2-klein-4B_lora_StyleExpert40k_kvcache512_tomesd_cycle_descending_linear_attn50_r128
MERGE_REFS=/path/to/validation_references
CKPT_STEP=10000
ALPHA=0.5
MERGE_STEPS=4
MERGE_RUN_ROOT="./datasets/outputs/style_attn_step${CKPT_STEP}_a${ALPHA}_s${MERGE_STEPS}_run01"
phases=(latency)  # 另测 KV 建立和命中 DiT 时改为 (latency profile)

descending_linear=(
  0.75  0.75  0.75  0.75  0.75
  0.625 0.625 0.625 0.625 0.625
  0.5   0.5   0.5   0.5   0.5
  0.375 0.375 0.375 0.375 0.375
  0.25  0.25  0.25  0.25  0.25
)
merge_common=(
  --model-path "$MERGE_MODEL" --lora-path "$LORA_DIR/step-${CKPT_STEP}.safetensors" --alpha "$ALPHA"
  --prompt-embedding-path ./models/style_transfer/fixed_prompt_bf16.safetensors
  --references-dir "$MERGE_REFS" --content-count 4 --style-count 4
  --height 768 --width 768
  --content-height 512 --content-width 512 --style-height 512 --style-width 512
  --device cuda --dtype bfloat16 --steps "$MERGE_STEPS" --cfg 1 --seed 0
  --kv-mode off --style-kv-mode cached --warmup-runs 1
  --token-merge-algorithm tomesd --token-merge-layers all
  --token-merge-mlp-destination cycle --token-merge-seed 0
  --token-merge-mlp-schedule "${descending_linear[@]}" --token-merge-mlp-unmerge broadcast
  --token-merge-ratio-attn 0.50 --token-merge-attn-seed 0
)
# 每行依次为目录名、style 选点、可选的五段 style 减少比例。每段覆盖五层。
merge_cases=(
  "A_fixed_50                 fixed"
  "B_cycle_50                 cycle"
  "C_cycle_descending_linear  cycle  0.75 0.625 0.5 0.375 0.25"
  "D_cycle_ascending_linear   cycle  0.25 0.375 0.5 0.625 0.75"
)
for phase in "${phases[@]}"; do
  phase_args=("${merge_common[@]}")
  if [[ "$phase" == profile ]]; then
    phase_args+=(--profile-components)
  fi
  for spec in "${merge_cases[@]}"; do
    read -r name dest r0 r1 r2 r3 r4 <<< "$spec"
    attn_args=(--token-merge-attn-destination "$dest")
    if [[ -n "$r0" ]]; then
      attn_args+=(--token-merge-attn-schedule)
      for r in "$r0" "$r1" "$r2" "$r3" "$r4"; do
        attn_args+=("$r" "$r" "$r" "$r" "$r")
      done
    fi
    python infer.py "${phase_args[@]}" "${attn_args[@]}" --output-dir "$MERGE_RUN_ROOT/$phase/$name"
  done
done
```

- **画质**　对比 `latency/<实验目录>/out_*.png` 的同名原图。A 与 B 比较选点，B 与 C、D 比较合并比例的分配。A 沿用训练时的 attention，B–D 共用同一个 LoRA，无需重新训练。
- **预算**　512² style 有 1024 个 token，固定 prompt 有 512 个。各组每层保留 256 个 text。C 组每五层的 style 保留数依次为 256、384、512、640、768，D 组顺序相反。四组每步跨 25 层的条件 K/V 长度之和均为 19,200。B–D 的 `token_merge.json` 中 `ratio_attn_by_layer` 记录 style 配置，`timing.json` 中 `token_merge.samples[].cached_condition_attn_tokens` 记录最近一次预填充各层的实际数量。
- **耗时**　每个时间步建立缓存时为 style 选点，按本层特征匹配，并沿用代表位置的原始 RoPE。命中时直接使用对应层的 K/V。看 `latency` 轮的 `style_kv_cache.mean_warm_pipeline_seconds`。启用两轮时可在同一 Bash 会话中运行[缓存计时汇总命令](#merge-timing)，以 A 组为基准分开统计 KV 建立与命中后的耗时。复测时换新的 `MERGE_RUN_ROOT`。

<a id="mlp-unmerge"></a>

### 双代表局部线性插值与广播对照（仅推理）

固定 ToMeSD + cycle、text/style attention 各减少 50% 和 MLP `descending_linear`。按原始执行顺序，每 5 层的 MLP 减少比例依次为 **75%、62.5%、50%、37.5%、25%**。content 和 output 分开匹配、选代表和恢复。两组沿用相同的均值合并、MLP、gate 和残差路径。KV 建立、attention 和 RoPE 逻辑保持不变。

| `--token-merge-mlp-unmerge` | 每个原始位置收到的 MLP 更新 |
| --- | --- |
| `broadcast`（默认） | 同组位置都收到本组代表的输出 `y_A` |
| `local_linear` | 在同一个 4×4 窗口内选第二个代表 B，每个位置收到 `y_A + α_i (y_B - y_A)` |

对照脚本可在项目根目录的 Bash 中单独运行。修改模型、LoRA 和参考图路径。参考图为 `content_00.png`–`content_03.png` 和 `style_00.png`–`style_03.png`。复现两步实验时改为 `MERGE_STEPS=2`，主验收用 4 步、CFG 1。跑已有配比时也可在原命令上加 `--token-merge-mlp-unmerge local_linear` 并更换输出目录。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
MERGE_MODEL=/path/to/FLUX.2-klein-4B
MERGE_LORA=/path/to/current_style_lora.safetensors
MERGE_REFS=/path/to/validation_references
MERGE_PROMPT_CACHE=""  # 可填固定提示词缓存 .safetensors
MERGE_STEPS=4
MERGE_RUN_ROOT="./datasets/outputs/tomesd_cycle_descending_linear_unmerge_s${MERGE_STEPS}_run01"
phases=(latency)  # 同时测量 KV 建立和命中 DiT 时改为 (latency profile)
merge_cases=(broadcast local_linear)
descending_linear=(
  0.75  0.75  0.75  0.75  0.75
  0.625 0.625 0.625 0.625 0.625
  0.5   0.5   0.5   0.5   0.5
  0.375 0.375 0.375 0.375 0.375
  0.25  0.25  0.25  0.25  0.25
)
merge_common=(
  --model-path "$MERGE_MODEL" --lora-path "$MERGE_LORA" --alpha 0.5
  --references-dir "$MERGE_REFS" --content-count 4 --style-count 4
  --height 768 --width 768
  --content-height 512 --content-width 512 --style-height 512 --style-width 512
  --device cuda --dtype bfloat16 --steps "$MERGE_STEPS" --cfg 1 --seed 0
  --kv-mode off --style-kv-mode cached --warmup-runs 1
  --token-merge-algorithm tomesd --token-merge-layers all --token-merge-seed 0
  --token-merge-mlp-destination cycle --token-merge-ratio-attn 0.5
  --token-merge-mlp-schedule "${descending_linear[@]}"
)
if [[ -n "$MERGE_PROMPT_CACHE" ]]; then
  merge_common+=(--prompt-embedding-path "$MERGE_PROMPT_CACHE")
fi
for phase in "${phases[@]}"; do
  phase_args=("${merge_common[@]}")
  if [[ "$phase" == profile ]]; then
    phase_args+=(--profile-components)
  fi
  for mode in "${merge_cases[@]}"; do
    python infer.py "${phase_args[@]}" --token-merge-mlp-unmerge "$mode" \
      --output-dir "$MERGE_RUN_ROOT/$phase/$mode"
  done
done
```

对照 `latency/broadcast/` 和 `latency/local_linear/` 下同名的原尺寸 `out_*.png`，重点检查眼睛、发丝、衣物纹理及描边是否清晰，有无重影。两组每个去噪步各处理 41,600 个 MLP token。插值额外计算局部内积、选取第二代表并读取其输出。查看 `timing.json` 的 `style_kv_cache.mean_warm_pipeline_seconds` 比较命中时延。启用两轮时，在同一 Bash 会话执行[缓存计时汇总命令](#merge-timing)，首行基准为 `broadcast`。

#### 插值系数如何确定

1. 对当前层的 MLP 输入 `x_i`，记组均值为 `μ_A`，压缩后的 MLP 输出为 `y_A = F(μ_A)`。同一角色、同一窗口中其他已保留的组均可作为候选 B，包括只含一个 token 的组。
2. 对每个候选计算 `d = μ_B - μ_A` 和 `p_i = (x_i - μ_A) · d`。选择使 `mean_A(p_i²) / ‖d‖²` 最大的 B，整组共用它。计算只用窗口内的 FP32 内积矩阵，最大为 16×16。
3. 取 `α_i = p_i / ‖d‖²`，允许负值。先减去组内系数均值以消除数值偏差，再统一除以 `max(1, max_A |α_i|)`，限制外推并在舍入前保持组内平均更新为 `y_A`。若 A 只有一个 token，或所有候选方向都过短，则沿用广播。

`local_linear` 要求使用[逐层比例](#mlp-schedule)，至少一层比例非零。MLP 比例为 0 的层保持完整计算。无需补偿权重，不与 A/B/C/D 诊断或 `--mlp-compensation` 同用。可在 `token_merge.json` 核对 `mlp_unmerge` 和 `ratio_mlp_by_layer`。

<a id="mlp-diagnostic"></a>

### ToMeSD + cycle 的 MLP 合并误差诊断

用 `infer.py --token-merge-mlp-diagnostic` 选择一组。四组都传 `tomesd`、`cycle`、MLP 0.5、attention 0.5，参数不匹配时会在加载模型前报错。仅改变 content/output 的 MLP 更新。text/style 的 attention 仍各自减少 50%，content/output 的 Q/K/V、原始残差、gate 和 RoPE 保持不变。**A 是仅合并 attention 的对照**，可用来单独观察增加 MLP 合并带来的画质变化。

记 `x` 为当前层归一化和时间调制后的 MLP 输入，`F` 包含 MLP 的输出投影，`M` 按组平均，`U` 把结果复制回组内各位置。双流和单流都在加回残差前执行下表操作。

| 组别 | MLP 更新 | 每层实际送入 MLP 的 token 数（output + content） | 检查目的 |
| --- | --- | ---: | --- |
| A | `F(x)` | 3328 | 跳过 MLP 分组，保留逐 token 更新 |
| B | `U(F(M(x)))` | 1664 | 复现原有 ToMeSD + cycle |
| C | `U(M(F(x)))` | 3328 | 先算完整 MLP 再取组均值，单独保留组内差异丢失 |
| D | `B + (A - C)` | 3328 + 1664 | 保留合并分支的组均值，补回每个 token 相对组均值的真实偏差 |

B、C、D 分别按当前层的 **输入** 匹配，content 与 output 独立分组。D 在一次前向中共用同一份分组，均值和差分用 FP32 计算后转回模型精度。公式中的 A、B、C 都取自 D 当层的同一个输入。跨实验固定选点种子可复现候选锚点，后续特征的变化仍会影响 source 匹配。不能直接对四张最终图片做加减来得到以上分解。

#### 一次跑完四组

在项目根目录的 Bash 里替换路径。默认 4 步、CFG 1，复测 2 步时改 `STEPS=2` 并重跑整段。先看 `out_1_0` 时可设 `N_CONTENT=2`、`N_STYLE=1`。每组使用独立目录，重新选权重、强度或种子时更换 `OUT`。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
MODEL=/path/to/FLUX.2-klein-4B
LORA=/path/to/current_style_lora.safetensors
REFS=/path/to/references
PROMPT_CACHE=""  # 可填固定 prompt 的 .safetensors 路径，留空则加载文本编码器
STEPS=4
N_CONTENT=4
N_STYLE=4
OUT="./datasets/outputs/tomesd_cycle_abcd_s${STEPS}_c${N_CONTENT}_s${N_STYLE}_run01"

common=(
  --model-path "$MODEL" --lora-path "$LORA" --alpha 0.5
  --references-dir "$REFS" --content-count "$N_CONTENT" --style-count "$N_STYLE"
  --height 768 --width 768
  --content-height 512 --content-width 512 --style-height 512 --style-width 512
  --device cuda --dtype bfloat16 --steps "$STEPS" --cfg 1 --seed 0
  --kv-mode off --style-kv-mode cached --warmup-runs 0 --profile-components
  --token-merge-algorithm tomesd --token-merge-layers all
  --token-merge-mlp-destination cycle --token-merge-seed 0
  --token-merge-ratio-mlp 0.5 --token-merge-ratio-attn 0.5
)
if [[ -n "$PROMPT_CACHE" ]]; then
  common+=(--prompt-embedding-path "$PROMPT_CACHE")
fi
for mode in A B C D; do
  python infer.py "${common[@]}" --token-merge-mlp-diagnostic "$mode" --output-dir "$OUT/$mode"
done
```

#### 并排检查线条与局部误差

在同一终端继续执行。脚本按样本 ID 拼接原始 PNG，保留每个像素，左上 A、右上 B、左下 C、右下 D。打开 `$OUT/compare/out_1_0.png` 检查人物轮廓、发丝和衣物褶皱。原图和风格参考可查看 `$OUT/A/out_1_0_triplet.jpg`。

```bash
python - "$OUT" <<'PY'
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(sys.argv[1])
dest = root / "compare"
dest.mkdir(exist_ok=True)
labels = ["A   Full MLP", "B   ToMeSD + cycle", "C   Mean of full outputs", "D   Within-group differences restored"]
state = json.loads((root / "D" / "infer_state.json").read_text())
for key, row in sorted(state.items()):
    assert row["status"] == "ok", key
    for i, label in enumerate(labels):
        with Image.open(root / label[0] / f"{key}.png") as im:
            if i == 0:
                w, h = im.size
                grid = Image.new("RGB", (2*w, 2*(h+30)), "white")
                draw = ImageDraw.Draw(grid)
            assert im.size == (w, h), key
            x, y = (i % 2)*w, (i // 2)*(h+30)
            draw.text((x+8, y+8), label, fill="black")
            grid.paste(im, (x, y+30))
    grid.save(dest / f"{key}.png")
    for role, m in row["token_merge"]["mlp_error"].items():
        frac, rel = m["within_group_fraction"], m["relative_l2"]
        share = f"{frac:.1%}" if frac is not None else "n/a"
        error = f"{rel:.4f}" if rel is not None else "n/a"
        print(f"{key} {role:7s}  within-group share={share:>6s}  relative L2={error}  layer-steps={m['layer_steps']}")
PY
```

- **D 比 B 明显更接近 A，C 仍模糊**，优先验证低成本的组内差分补偿。**C 明显改善，D 仍模糊**，优先检查输入平均导致的组均值偏差。若 A 已经模糊，先与相同 KV 配置、两路都不合并的基线对照。
- D 在 `infer_state.json` 和 `timing.json` 的每个样本 `token_merge` 统计中提供 `mlp_error`（后者位于 `token_merge.samples[]`）。按角色累计各层各步 gate 前的平方误差，`within_group_sse` 为 `||A-C||²`，`mean_bias_sse` 为 `||C-B||²`，`full_output_sse` 为 `||A||²`。两项误差在组内正交，`within_group_fraction` 为第一项占两项之和的比例，`relative_l2` 为两项之和除以完整输出平方和后开方。分母为零时记为 `null`。这些数值反映 D 轨迹上的局部特征误差，不能直接解释为最终画质损失比例。
- `layer_steps` 在 25 层、4 步时每个角色应为 100，2 步时为 50。统计排除条件预填充，每张图单独清零。`last_forward_mlp_tokens` 中的 `mlp_pass_tokens` 列出每次实际计算的长度，`processed` 为它们的总和。C、D 用于质量诊断，D 还包含统计开销。正式测速沿用上面的常规推理脚本，分开报告缓存建立与命中耗时。

<a id="mlp-compensation"></a>

### 用 D 组训练和验证 MLP 差分补偿

固定 **ToMeSD + cycle、MLP 50%、text/style attention 50%**。双流和单流均在 gate 与残差相加前补偿。content、output 始终同时启用，各自分组、独立求差，同一层共用一套参数。text/style 和 KV 预填充不参与拟合。

沿用上节的 `M`（组内平均）、`U`（按组广播）和 `F`（MLP）。训练输入为 `Δx = x - U(M(x))`，监督目标为 D 组实际补回的 `Δy = F(x) - U(M(F(x)))`。推理输出为 `U(F(M(x))) + G(Δx)`，只对压缩后的 token 调用一次 MLP。

| 方法 | 补偿项 | 拟合方式 |
| --- | --- | --- |
| `fixed` | `λ Δx` | 一个全局系数。默认按全部训练 token 做最小二乘，可用 `--fixed-coefficient 0.1` 固定为手填值 |
| `channel` | `w ⊙ Δx` | 每层每通道单独拟合斜率。输入差分恒为零的通道系数取零 |
| `lowrank` | `up(down(Δx))` | 每层独立做带岭正则的降秩回归。推理先降维，再按原分组在低维空间求差，最后升维 |

#### 1. 训练并在同一批 D 组特征上验证

在项目根目录用 Bash 运行。修改模型、LoRA、训练数据、验证参考图的路径。默认 4 步、CFG 1。复测两步可改 `STEPS=2` 后重跑。验证图按 `content_00.png` 至 `content_03.png`、`style_00.png` 至 `style_03.png` 命名。训练数据使用 StyleExpert 的 `metadata.json` 或 JSONL，只需要 `edit_image=[内容图路径, 风格图路径]`。统一使用推理提示词，无须目标图。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
MODEL=/path/to/FLUX.2-klein-4B
LORA=/path/to/current_style_lora.safetensors
DATA=/path/to/StyleExpert-40K
META="$DATA/metadata.json"
REFS=/path/to/validation_references
PROMPT_CACHE=""  # 有固定提示词缓存时填写 .safetensors 路径
STEPS=4
ROOT="./datasets/outputs/comp_tomesd_cycle_s${STEPS}_run01"
FIT="$ROOT/fit"
WEIGHTS="$FIT/compensation.safetensors"
RANKS=(8 16 32)

common=(
  --model-path "$MODEL" --lora-path "$LORA" --alpha 0.5
  --height 768 --width 768
  --content-height 512 --content-width 512 --style-height 512 --style-width 512
  --device cuda --dtype bfloat16 --steps "$STEPS" --cfg 1 --seed 0
  --style-kv-mode cached --token-merge-layers all --token-merge-seed 0
)
if [[ -n "$PROMPT_CACHE" ]]; then
  common+=(--prompt-embedding-path "$PROMPT_CACHE")
fi
evaluate=(
  "${common[@]}" --kv-mode off --references-dir "$REFS" --content-count 4 --style-count 4
  --token-merge-algorithm tomesd --token-merge-mlp-destination cycle
  --token-merge-ratio-mlp 0.5 --token-merge-ratio-attn 0.5
  --warmup-runs 0 --profile-components
)

# 先生成验证清单，不加载模型。训练与下面的生图对照使用同一批验证图片。
python infer.py "${evaluate[@]}" --token-merge-mlp-diagnostic D --output-dir "$ROOT/D" --plan-only

python train_mlp_compensation.py "${common[@]}" \
  --dataset-base-path "$DATA" --metadata-path "$META" \
  --train-count 64 --selection-seed 42 --validation-manifest "$ROOT/D/manifest.jsonl" \
  --ranks "${RANKS[@]}" --ridge 0.001 --output-dir "$FIT"
```

训练入口使用冻结的 DiT 和已加载的风格 LoRA 做 D 组推理，在模型外闭式求解补偿权重，无需启动 LoRA 训练或反向传播。旧 D 组的统计文件只有误差汇总，拟合时会重新运行 D，取得真实的输入和输出差分。训练和验证各遍历一次，所有候选共享同一条验证轨迹，预测值不会写回 D 组。

- 默认训练依次使用 `seed + 样本序号`，所有验证样本使用固定 `seed`。程序按文件 SHA-256 排除与验证集内容图或风格图重复的训练引用，含跨角色重复。没有独立验证清单时可把 `--validation-manifest ...` 换成 `--validation-count 16`，从元数据中先留出验证对。选型结束后再用独立测试集确认。
- 每层只累计 FP32 的 `XᵀX`、`XᵀY` 和目标平方和，`X`、`Y` 分别为输入、输出差分。25 层、宽度 3072 时两组矩阵共约 1.76 GiB，另需模型、激活及求解空间。逐层用 FP64 求解，`--ridge` 乘以该层 `XᵀX` 对角线均值作为低秩正则强度。最大 rank 的方向按贡献排序，同一文件可加载任意更小正整数 rank。
- `$FIT/pairs.json` 记录实际划分和噪声种子。`$FIT/compensation.safetensors` 保存拟合结果，独立于 LoRA。`$FIT/fit_report.json` 包含训练、验证总分，以及 `validation.roles`、`validation.layers` 分角色和逐层指标。重新拟合时换一个 `ROOT`。

#### 2. 判断拟合能力

先读终端表格的 `validation gain`、`content gain`、`output gain`。`gain = 1 - Σ‖Δy - G(Δx)‖² / Σ‖Δy‖²`。零补偿 `zero` 对应 B，得分为 0。1 表示恢复了全部组内差异，负值表示比零补偿更差，目标能量为零时记为 `null`。总分按实际误差能量汇总，某一路改善时仍需检查另一路是否退化。训练分数由拟合统计量计算，验证分数使用推理精度和实际补偿算子。

这个指标衡量的是 D 轨迹上 gate 前的组内差异拟合程度。真实推理时，前几层的补偿会改变后续输入和匹配，因此还需对照以下生成结果。

#### 3. 推理、画质与耗时对照

在同一终端继续运行。A、B、D 分别对应仅 attention 合并、常规合并、真实差分恢复。补偿组无需传 `--token-merge-mlp-diagnostic`。`--lora-path` 仍指向原风格 LoRA。

```bash
for group in A B D; do
  python infer.py "${evaluate[@]}" --token-merge-mlp-diagnostic "$group" --output-dir "$ROOT/$group"
done
for method in fixed channel; do
  python infer.py "${evaluate[@]}" --mlp-compensation "$method" \
    --mlp-compensation-path "$WEIGHTS" --output-dir "$ROOT/$method"
done
for rank in "${RANKS[@]}"; do
  python infer.py "${evaluate[@]}" --mlp-compensation lowrank \
    --mlp-compensation-path "$WEIGHTS" --mlp-compensation-rank "$rank" \
    --output-dir "$ROOT/lowrank_$rank"
done
```

也可以直接试一个固定系数，省去拟合和权重加载。下面的命令只依赖第 1 节中的变量和数组定义。

```bash
python infer.py "${evaluate[@]}" --mlp-compensation fixed \
  --mlp-compensation-coefficient 0.1 --output-dir "$ROOT/fixed_0.1"
```

在各目录中对比同名的 `out_1_0.png` 等原始预测。以 B 为参照检查线条恢复程度，以 A 判断 MLP 合并的净收益。D 需要额外执行完整 MLP，只作为画质参考。`timing.json` 分开记录 KV 建立与命中耗时。正式复测延迟时去掉 `--profile-components`，改用新目录并保持各组预热次数一致。

<a id="datme-visualization"></a>

### DaTMe 可视化诊断

给原来的 `python infer.py` 命令加上 `--visualize-datme` 并换一个输出目录即可。下面的独立脚本按 **2 步、CFG 1、MLP 50%、attention 50%** 复测 `out_1_0`。它会生成 `content_00.png`、`content_01.png` 各自搭配 `style_00.png` 的结果。只测 MLP 可改 `ATTN=0.0`。主验收时改为 `STEPS=4`，完整 4×4 评测时把两个 count 都改为 4 并更换 `OUT`。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
MODEL=/path/to/FLUX.2-klein-4B
LORA=/path/to/current_style_lora.safetensors
REFS=/path/to/references
STEPS=2
ATTN=0.5
POLICY=cycle
DST_SEED=0
OUT="./datasets/outputs/datme_maps_${POLICY}_dstseed${DST_SEED}_s${STEPS}_attn${ATTN}_repeat01"

for algorithm in datme datme_coverage; do
  python infer.py \
    --model-path "$MODEL" --lora-path "$LORA" --alpha 0.5 \
    --prompt-embedding-path ./models/style_transfer/fixed_prompt_bf16.safetensors \
    --references-dir "$REFS" --content-count 2 --style-count 1 \
    --height 768 --width 768 \
    --content-height 512 --content-width 512 --style-height 512 --style-width 512 \
    --steps "$STEPS" --cfg 1 --seed 0 --device cuda --dtype bfloat16 \
    --kv-mode off --style-kv-mode cached \
    --token-merge-algorithm "$algorithm" --token-merge-layers all \
    --token-merge-mlp-destination "$POLICY" --token-merge-seed "$DST_SEED" \
    --token-merge-ratio-mlp 0.5 --token-merge-ratio-attn "$ATTN" \
    --visualize-datme --output-dir "$OUT/$algorithm"
done

python - "$OUT" out_1_0 <<'PY'
import json
from pathlib import Path
import sys

root, pair = Path(sys.argv[1]), sys.argv[2]
for algorithm in ("datme", "datme_coverage"):
    folder = root / algorithm / "datme" / pair
    stats = json.loads((folder / "stats.json").read_text())
    print(folder / "overview.png")
    for role in ("content", "output"):
        s = stats[role]
        print(f"  {role:7}  2x2 {s['covered_cells_2x2']}/{s['eligible_cells_2x2']}  "
              f"max group {s['max_group_size']}  group>=8 {s['fraction_tokens_in_groups_ge_8']:.1%}  "
              f"distance P95 {s['source_distance_p95']:.2f}  max {s['source_distance_max']:.2f}")
        if "selection" in stats:
            change = stats["selection"][role]
            if change['mean_destination_replaced'] is None:
                continue
            print(f"  {change['assignments']} plans, destination replacement "
                  f"{change['mean_destination_replaced']:.1%}, group membership change "
                  f"{change['mean_group_membership_changed']:.1%}")
PY
```

固定 prompt 缓存路径请按实际情况修改。使用文本编码器时删掉 `--prompt-embedding-path` 整行。

改 `POLICY=random` 或 `POLICY=fixed` 即可复测。逐层模式下，热图和原有统计展示**第 1 个去噪步、第 1 个选中层**，图标题会标注策略和层号。`stats.json` 的 `selection` 另按实际执行顺序统计相邻两次分组的平均变化率，包含跨步交界。`mean_destination_replaced` 是本次 Destination 中上次未被选中的比例。`mean_group_membership_changed` 是所属组成员集合发生变化的 token 占全部 token 的比例。仅变更组代表、组成员不变时，均值聚合结果也不变。只有一次分组时没有可比较的相邻项，变化率为 `null`。

打开脚本打印的两张 `overview.png`。上排为模型看到的 content 中心裁剪图及其四张图，下排为生成结果及 output 的四张图。两排共用色标。output 的重要性来自缩放后的 content 分数图，角色、组大小和距离由 output 自身的实际分组决定。对照两版时，重要性图和绿色保护位置应一致。放大两版 `out_1_0.png`，重点检查连片橙色区域内的发丝、衣服轮廓和背景污点。

每对图片在 `datme/out_<content序号>_<style序号>/` 下另存 8 张独立 PNG。下面的文件名前缀分别为 `content_` 和 `output_`。每个网格位置对应 16×16 像素，按最近邻放大，保留 token 边界。

| 文件后缀 | 含义 |
| --- | --- |
| `importance.png` | 空间高频残差，深紫为低分，黄为高分。每对图片按两路共同的最小值、最大值线性映射 |
| `roles.png` | 橙色为 Source，蓝色为 Destination，绿色为独立保护的 token。蓝色位置也可能没有接收到 Source |
| `group_size.png` | 每个位置所在组的总 token 数，包含 Destination 自身。灰色为 1，越红组越大，32 及以上用最深色 |
| `distance.png` | Source 到实际匹配 Destination 的二维欧氏距离，单位为各自网格的 token 间距。非 Source 灰色，越紫越远，16 及以上用最深色 |

图中的 `Dst used` 表示实际接收过 Source 的 Destination 数量占比。`2x2 covered` 表示至少有一个 Destination 的单元数与含非保护 token 的单元数之比，对应 `stats.json` 的 `covered_cells_2x2` 和 `eligible_cells_2x2`。上述 50% 实验中，空间覆盖版的两路分子都应等于分母。

组大小和距离使用对数色标。先对照模糊区域与深红、深紫区域是否重合，再查看 `stats.json` 中的最大组大小、处在至少 8 个成员的组中的 token 占比，以及仅按 Source 统计的距离 P95 和最大值。统计值不受色标上限截断。固定算法、content、尺寸和 MLP 比例，仅改变 attention 比例时，两组分组图应一致。

诊断读取推理实际使用的分组，不额外执行 DiT 或重新匹配。热图转到 CPU、绘制和保存均在 pipeline 计时结束后执行。正式测速建议关闭诊断。原始预测、三联图和评测清单保持原路径。诊断文件缺失时，同参数重跑会重新生成缺失文件对应的样本。

### LoRA 适配训练

<a id="mlp-schedule-training"></a>

#### ToMeSD + cycle + descending_linear 双卡训练

在项目根目录用 Bash 运行。以下命令在 GPU 6、7 上用 StyleExpert-40k 训练一套新的 rank 128 LoRA。目标图像素上限为 1048576，content 和 style 各为 262144，保留宽高比。训练时用 `isolated` 保留条件分支的梯度，MLP 使用广播恢复。

```bash
set -euo pipefail

model=/data1/jiangyikun/aigc/models/FLUX.2-klein-4B
datasets=/data1/jiangyikun/aigc/StyleTransfer/datasets
output=./models/style_transfer/FLUX.2-klein-4B_lora_StyleExpert40k_kvcache512_tomesd_cycle_descending_linear_attn50_r128

# 依次为 double_0–4 和 single_0–19 的 MLP token 减少比例
descending_linear=(
  0.75  0.75  0.75  0.75  0.75
  0.625 0.625 0.625 0.625 0.625
  0.5   0.5   0.5   0.5   0.5
  0.375 0.375 0.375 0.375 0.375
  0.25  0.25  0.25  0.25  0.25
)

lora_targets=to_q,to_k,to_v,to_out.0,add_q_proj,add_k_proj,add_v_proj,to_add_out,linear_in,linear_out,to_qkv_mlp_proj
for i in {0..19}; do
  lora_targets+=",single_transformer_blocks.$i.attn.to_out"
done

DIFFSYNTH_SKIP_DOWNLOAD=true \
CUDA_VISIBLE_DEVICES=6,7 \
accelerate launch --multi_gpu --num_processes 2 --num_machines 1 examples/flux2/model_training/train.py \
  --dataset_base_path "$datasets/StyleExpert-40k/" \
  --dataset_metadata_path "$datasets/style_transfer/StyleExpert-40k/metadata.json" \
  --data_file_keys "image,edit_image" \
  --dataset_num_workers 16 \
  --extra_inputs "edit_image" \
  --max_pixels 1048576 \
  --content-max-pixels 262144 \
  --style-max-pixels 262144 \
  --dataset_repeat 1 \
  --model_id_with_origin_paths "$model:text_encoder/*.safetensors,$model:transformer/*.safetensors,$model:vae/diffusion_pytorch_model.safetensors" \
  --tokenizer_path "$model:tokenizer/" \
  --prompt_embedding_path "./models/style_transfer/fixed_prompt_bf16.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 2 \
  --save_steps 10000 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --kv-mode off --style-kv-mode isolated \
  --token-merge-algorithm tomesd --token-merge-layers all \
  --token-merge-mlp-destination cycle --token-merge-seed 0 \
  --token-merge-mlp-schedule "${descending_linear[@]}" \
  --token-merge-ratio-attn 0.50 \
  --output_path "$output" \
  --lora_base_model "dit" \
  --lora_target_modules "$lora_targets" \
  --lora_rank 128 \
  --enable_tensorboard_log
```

逐层比例与 `--token-merge-ratio-mlp` 互斥。启动后可以检查 `$output/token_merge.json`，其中 `ratio_mlp` 是平均值 0.5，`ratio_mlp_by_layer` 按每 5 层一组依次为 75%、62.5%、50%、37.5%、25%。

若要从已有 LoRA 权重开始，给训练命令加上 `--lora_checkpoint /path/to/step-XXXXX.safetensors`，确保 rank 和目标模块一致，并更换 `output` 目录。需要节省显存时可加 `--use_gradient_checkpointing`。

<a id="mlp-schedule-inference"></a>

#### ToMeSD + cycle + descending_linear 推理（style 固定 50%）

下面的 Bash 命令可在项目根目录独立运行。将 `refs` 改为存放 `content_00.png`–`content_03.png` 和 `style_00.png`–`style_03.png` 的验证图目录，按实际保存的 checkpoint 设置 `ckpt_step`。LoRA 文件只保存权重，推理时需再次传入训练使用的逐层比例和选点参数。下面对应[四组 style attention 实验](#style-attn-schedule)中的 A 组。单独跑 C 组时，在命令中保留 `--token-merge-ratio-attn 0.50`，追加 `--token-merge-attn-destination cycle --token-merge-attn-schedule "${descending_linear[@]}"` 并更换输出目录。

```bash
set -euo pipefail

model=/data1/jiangyikun/aigc/models/FLUX.2-klein-4B
lora_dir=./models/style_transfer/FLUX.2-klein-4B_lora_StyleExpert40k_kvcache512_tomesd_cycle_descending_linear_attn50_r128
refs=/path/to/validation_references
ckpt_step=10000
alpha=0.5
steps=4
output="./datasets/outputs/tomesd_cycle_descending_linear_r128_step${ckpt_step}_a${alpha}_s${steps}_run01"

descending_linear=(
  0.75  0.75  0.75  0.75  0.75
  0.625 0.625 0.625 0.625 0.625
  0.5   0.5   0.5   0.5   0.5
  0.375 0.375 0.375 0.375 0.375
  0.25  0.25  0.25  0.25  0.25
)

DIFFSYNTH_SKIP_DOWNLOAD=true CUDA_VISIBLE_DEVICES=6 \
python infer.py \
  --model-path "$model" \
  --lora-path "$lora_dir/step-${ckpt_step}.safetensors" --alpha "$alpha" \
  --prompt-embedding-path ./models/style_transfer/fixed_prompt_bf16.safetensors \
  --references-dir "$refs" --content-count 4 --style-count 4 \
  --height 768 --width 768 \
  --content-height 512 --content-width 512 --style-height 512 --style-width 512 \
  --device cuda --dtype bfloat16 --steps "$steps" --cfg 1 --seed 0 \
  --kv-mode off --style-kv-mode cached --warmup-runs 1 \
  --token-merge-algorithm tomesd --token-merge-layers all \
  --token-merge-mlp-destination cycle --token-merge-seed 0 \
  --token-merge-mlp-schedule "${descending_linear[@]}" \
  --token-merge-ratio-attn 0.50 --token-merge-mlp-unmerge broadcast \
  --output-dir "$output"
```

默认用 4 步、CFG 1 生成 16 组结果。复测两步时改为 `steps=2`。`alpha` 控制推理时的 LoRA 加载强度。检查 `$output/out_*.png` 的原尺寸结果，缓存命中后的平均耗时见 `$output/timing.json` 中的 `style_kv_cache.mean_warm_pipeline_seconds`。若要分开统计 KV 建立和命中后的 DiT 耗时，在推理命令中加入 `--profile-components`，并换一个新的 `output` 目录。

#### 统一比例续训

先完成 training-free 选型，再用相同算法、选点策略、选点种子、比例和层选择续训。下面是可独立执行的 DaTMe 轮换选点示例，MLP 和 ToMeSD attention 均减少 50%。可改为 `ALGORITHM=tomesd` 或 `ALGORITHM=datme_coverage`。修改模型、数据、固定 prompt 缓存和 LoRA 路径，rank 和目标模块应与初始化 LoRA 一致。学习率为示例值。

```bash
MODEL=/path/to/FLUX.2-klein-4B
DATA=/path/to/StyleExpert-40K
META=/path/to/metadata.json
PROMPT_CACHE=./models/style_transfer/fixed_prompt_bf16.safetensors
INIT_LORA=/path/to/current_style_lora.safetensors
ALGORITHM=datme
POLICY=cycle
DST_SEED=0

bash train.sh --kv-mode off --style-kv-mode isolated \
  --dataset_base_path "$DATA" --dataset_metadata_path "$META" \
  --model_id_with_origin_paths "$MODEL:transformer/*.safetensors,$MODEL:vae/diffusion_pytorch_model.safetensors" \
  --prompt_embedding_path "$PROMPT_CACHE" \
  --height 768 --width 768 \
  --content-height 512 --content-width 512 --style-height 512 --style-width 512 \
  --lora_checkpoint "$INIT_LORA" --lora_rank 32 \
  --token-merge-algorithm "$ALGORITHM" --token-merge-layers all \
  --token-merge-mlp-destination "$POLICY" --token-merge-seed "$DST_SEED" \
  --token-merge-ratio-mlp 0.5 --token-merge-ratio-attn 0.5 \
  --learning_rate 1e-5 --use_gradient_checkpointing --save_steps 500 \
  --output_path "./models/style_transfer/${ALGORITHM}_${POLICY}_dstseed${DST_SEED}_m050_a050"
```

本地 `train.sh` 的数据路径和学习率是早期配置快照。传入 merging 参数时，脚本会撤去默认的 `--kv-mode on`。启用 merging 且未指定 KV 模式时，Python 训练入口自动选择 `isolated`，条件分支每步重算并保留梯度。训练要求 raw-image `sft`、`--lora_base_model dit` 和 `--extra_inputs edit_image`。显式传入某一路参考图宽高会覆盖该路默认的像素上限。

离散匹配在 `no_grad` 下计算；merge → attention/MLP → unmerge 保留梯度。固定锚点不消费去噪 RNG，梯度检查点携带本次 forward 的不可变布局，支持不同尺寸的梯度累积。保存的 `.safetensors` 仍为标准 LoRA 参数；推理或续训时再次传入相同 merging 参数，配置另存为 `token_merge.json`。直接 Python 训练入口在 merging 模式下也默认使用 `pipe.dit.` 导出前缀，推理加载不需要转换。推理 `--alpha` 继续独立控制加载强度。

### 匹配、RoPE 与接入位置

**Style 局部匹配**　每个 2×2 单元默认用左上 token 为 destination，推理可改用[逐层轮换](#style-attn-schedule)。每个 source 在所在 4×4 窗口内选择余弦相似度最高的 destination。style 内取最相似的 `floor(r*N_style)` 个 source 合并，其余 source 独立保留。组内等权平均，计算后按分组广播恢复。选点和局部约束是本项目对 [ToMeSD 官方实现](https://github.com/dbolya/tomesd/blob/main/tomesd/merge.py) 的适配。

**Text 局部匹配**：按原始序列顺序每 16 个 token 分一个一维窗口，每 4 个位置选一个固定锚点，source 只匹配该窗口内的 text 锚点。全 text 范围选择最相似的 `floor(r*N_text)` 个 source 合并，边界窗口按实际锚点容量处理。沿用相同的余弦匹配、AVG 和广播恢复，不将 text 伪装成二维图像，也不与 style 匹配。两种路由都不分配全局 N×N 匹配矩阵。

**Attention / RoPE**：在原 LayerNorm/时间步调制之后、Q/K/V 投影之前合并 text/style；content/output 的特征及 Q/K/V 序列完整保留。合并组使用 destination 的原始 RoPE，未合并 token 保留自身原始位置；通过索引选取原始 cos/sin，不重新编号或平均 cos/sin。缩短后的 text 前缀、style 后缀长度同步传给隔离注意力，text/style 仍只能读取彼此，content/output 仍可读取所有保留的 token。当前不加按组大小的 attention logit 补偿。

cached 模式在每层条件 prefill 中执行 text/style merging，保存压缩后、已经应用 RoPE 的 K/V。attention 输出恢复为完整 text/style 序列后再执行 MLP 和下一层，因此不改变原始 image/text IDs。缓存命中后，attention 使用完整的 content/output 和较短的条件 K/V，不重复做条件匹配。attach attention merging 时清空已有 KV banks。isolated 训练按相同规则每步重算条件，梯度完整保留。

两种 KV 模式计算语义一致，但不承诺逐位相同；矩阵形状和 attention 规约顺序造成的浮点误差可能改变接近并列的匹配结果。正式质量与速度对照统一使用 `cached`。

单流 block 通过原融合权重的行列切片，分别计算 attention 和 MLP。缓存命中且 MLP 比例为 0 时直接使用原融合 Linear。开启 output/content MLP 合并后，两路目标角色不同，即使比例相同也分别匹配、恢复。

所有修改通过实例 patch 实现，参数对象、层号和 `state_dict` 键名保持原样。融合 Linear 的切片保留标准 PEFT LoRA A/B、scaling 及梯度，输出 affine bias 只加一次。支持常规 dense fp32/fp16/bf16、普通 PEFT LoRA 和 dense AutoWrappedLinear；FP8/量化融合权重、DoRA 等非线性适配变体会明确报错。

历史 MLP 候选仍可通过 `--token-merge-ratio-attn 0` 使用：`tomesd_mlerp` 保留 ToMeSD 路由，将均值范数调整为组内最大 L2 范数，fp32 计算、均值范数 `<= 1e-6` 时保留均值；`toma` 使用局部贪心 facility-location 代表选择及矩阵化合并，`P = softmax(1000*cos)`、`M = diag(sum_i P[i,j])^-1 @ P.T`，merge 为 `M @ X`，unmerge 为 `P @ Y`。这些算法本轮不参与 attention 对照。[MLERP 定义](https://arxiv.org/html/2312.01026v1#S3.SS1)、[ToMA 代表选择](https://github.com/wenboluu/ToMA/blob/flux/toma/facility_location.py)、[ToMA 矩阵合并](https://github.com/wenboluu/ToMA/blob/flux/toma/merge_methods.py)

### 记录与性能口径

- `infer_config.json`、`manifest.jsonl` 记录算法、两个比例及层选择；实现文件哈希参与实验身份。
- `token_merge.json` 记录实际层号、分支角色、匹配方式、RoPE 与条件 KV 压缩策略。`fixed` 沿用原配置格式。逐层选点记录 `mlp_destination`、`destination_seed` 和 `pattern_reuse=false`。逐层比例下，广播使用 `version=8`，双代表插值使用 `version=9` 并在 `local_linear` 中记录第二代表的选择规则、距离阈值和系数上限。两版 DaTMe 都使用 `datme_ranking=global_per_role`、`datme_matching=global_spatial_nearest` 和 `window_size=null`。空间覆盖版额外记录 `datme_destination_cell_size=2`。同时开启 attention 时，`attn_window_size=4` 仅用于 style 的 ToMeSD。不同算法的实验和续训目录请单独保留。两个比例都为零时没有 merging 报告。
- `infer_state.json`、`timing.json` 用 `last_forward_attn_tokens` / `last_forward_mlp_tokens` 记录最后一次动态 DiT forward 的原始/实际数量；缓存命中时 attention 中的 output/content 数量应完全相同。`cached_condition_attn_tokens` 保留最近一次 prefill 的 text/style 原始/合并后数量，避免热缓存报告丢失条件压缩信息。KV 报告的 `bytes` 按实际短缓存张量统计。
- profiler 将 style 轮换选点的准备、独立 attention 的匹配、merge/unmerge、RoPE 和核心计算计入 `attention_core_and_layout`，Q/K/V 与输出投影计入 `attention_projections`。独立 MLP 的匹配、merge/unmerge 和投影计入 `mlp_unfused`。
- MLP=0 的热缓存路径保留单流融合投影，耗时计入原 fused 分类；条件 prefill 的拆分投影按对应分支计时。矩阵 FLOPs 分摊的分支估算不等于独立实测延迟。

DaTMe 的空间分数计算和每次 MLP 选点准备耗时计入 `mlp_unfused`。逐层模式在每个去噪步开始时批量准备本步选点，ToMeSD 仍在各层计算特征相似度。单流融合投影会拆开。content/output 的 Q/K/V、VAE、归一化和残差保持完整。真实 4B GPU 加速和画质应使用上面的固定配置实测。

开启任一路 merging 且未指定推理 KV 模式时自动选择 `cached`，显式 `off` 会报错；两路都关闭时沿用原入口默认值，因此正式 baseline 必须像脚本一样显式指定 `--style-kv-mode cached`。本轮不与 token/layer pruning 叠加。`--plan-only` 校验参数、图片及实验身份，不加载模型；实际层号越界在 attach 时检查。

```python
from patch_style_kv_cache import attach_style_kv_cache
from patch_token_merge import attach_token_merge

# 先加载原模型和同一组 LoRA；训练在 optimizer 创建前 attach。
attach_style_kv_cache(pipe, mode="cached")  # 训练使用 isolated
controller = attach_token_merge(pipe, algorithm="datme", ratio_mlp=0.5, ratio_attn=0.5,
                                layers="all", mlp_destination="cycle", seed=0)
print(controller.config())
```

本地有 `dev_tests/` 时可运行 `python -m unittest -v dev_tests.test_mlp_destinations dev_tests.test_datme.SpatialDaTMe dev_tests.test_datme_visualization dev_tests.test_token_merge dev_tests.test_token_merge_attention dev_tests.test_inference_profile`。小尺寸 FLUX block 测试覆盖空间分组、逐层选点、缓存命中、bf16、梯度检查点与 LoRA，无法据此估算完整 4B 的 GPU 时延。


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
