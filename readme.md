# DriveVLA-W0 Stage 2 Flow Matching 复现实验报告

日期：2026-06-16 至 2026-06-18

> [!IMPORTANT]
> **导师速读：当前复现指标未对齐的最可能原因**
>
> 本次完整复现链路本身已经跑通：作者 checkpoint 和本机自训练 checkpoint 都完成了完整 navtest `12146 / 12146` 场景评测，失败数均为 `0`。但旧 `strict 10000 bs48 accum2` 训练的完整 navtest PDMS 只有 `0.666822`，显著低于作者发布 checkpoint 的 `0.868284`。
>
> 复盘后，最可能主因是旧 strict10000 训练时 `MODEL_CONFIG_PATH` 误用了 `Emu3_NuPlan_Pretrain_Cktps/config.json`，没有使用作者 Flow Matching Action Expert 对应的 `Emu3Pi0` 架构配置。换言之，旧 strict10000 更像是“训练链路完整跑通但模型配置未对齐”的基线，不应作为最终对齐复现结果。
>
> 支撑证据：使用作者 Flow Matching checkpoint 的 HuggingFace `config.json` 生成本地 `configs/pi0_fast_video.json` 后，只训练 `500 steps` 的 aligned validation 模型就在 smoke100 / smoke500 上超过旧 strict10000：smoke100 从 `0.761497` 提升到 `0.806242`，smoke500 从 `0.732830` 提升到 `0.781862`。因此，后续应优先沿用 `pi0_fast_video.json` 继续做 `1000-2000 steps` 低成本验证，再决定是否投入完整复训。

## 1. 核心结论

本次已经完成 DriveVLA-W0 Stage 2 Flow Matching Action Expert 的端到端复现闭环，并完成一次针对配置修正的低成本验证：

- 从作者发布的 `Emu3_NuPlan_Pretrain_Cktps` 初始化；
- 使用本机可用的近完整 trainval VQ 数据训练；
- 按官方 Stage 2 口径完成 `10000 steps` 训练；
- 单卡有效 batch 通过 `48 * 2 = 96` 对齐官方 8 卡脚本有效 batch `8 * 12 = 96`；
- 保存并重新加载自训练 checkpoint；
- 完成完整 NAVSIM navtest 推理；
- 完成完整 PDMS evaluation；
- 自训练 checkpoint 和作者发布 Flow Matching checkpoint 均完成 `12146 / 12146` 场景评测，失败数均为 0。

最重要的完整 navtest 对比结果如下：

| 模型 | 数据范围 | Scenes | PDMS | 百分制 PDMS | 与作者发布 checkpoint 差距 |
|---|---|---:|---:|---:|---:|
| 作者发布 Flow Matching checkpoint | 完整 navtest | 12146 | 0.868284 | 86.8284 | - |
| 本机 strict 10000 bs48 accum2 | 完整 navtest | 12146 | 0.666822 | 66.6822 | -20.1462 |

结论判断：

- 复现链路已经跑通，不再只是 smoke 子集验证。
- 本机自训练模型完整 navtest PDMS 为 `0.666822`，明显低于作者发布 checkpoint 的 `0.868284`。
- 作者发布 checkpoint 在本机完整 navtest 上为 `0.868284`，低于 README / 论文中的 `90.2 / 93.0`，但仍显著高于自训练模型，说明本机数据读取、token 对齐、推理输出和 PDMS 评测链路基本可靠。
- 复盘后，最可能的主因不是评测链路，而是 strict 10000 训练时 `MODEL_CONFIG_PATH` 误用 `Emu3_NuPlan_Pretrain_Cktps/config.json`，没有使用作者 Flow Matching Action Expert 的 `Emu3Pi0` 架构配置。
- 使用作者发布 Flow Matching checkpoint 的 HuggingFace `config.json` 生成本地 `configs/pi0_fast_video.json` 后，仅训练 `500 steps` 的 aligned validation checkpoint 已在 smoke100 / smoke500 上明显优于旧 strict10000 对应子集，说明配置修正方向有效。

因此，旧 `strict 10000 bs48 accum2` 应视为“完整链路已跑通、但训练配置未完全对齐”的基线；后续若继续追作者指标，应以 `pi0_fast_video.json` 修正配置重新训练更长步数，而不是沿用旧 strict10000 结论。

### 1.1 修正配置短训验证

修正项：

- 新增本地模型配置：
  `/root/autodl-tmp/drivevla_repro/repo/DriveVLA-W0/configs/pi0_fast_video.json`
- 配置来源：
  作者 HuggingFace checkpoint `Emu3_Flow_Matching_Action_Expert_PDMS_87.2/config.json`
- 关键校验：
  `model_type=Emu3Pi0`、`action_dim=3`、`action_frames=8`、`pre_action_frames=3`、`action_config.hidden_size=1024`、`action_config.intermediate_size=512`、`max_position_embeddings=2400`
- 训练目标：
  验证修正配置能否拉近指标，不再承担 4 天级完整复训成本

aligned validation 训练：

- checkpoint：
  `/root/autodl-tmp/drivevla_repro/checkpoints/flow_matching_stage2_aligned_validation_500_bs32_accum3`
- 训练步数：`500 steps`
- 有效 batch：`32 * 3 = 96`
- 运行时间：约 `4h 42m`
- `train_loss`：`0.414075`
- 保存方式：只保存 final model，避免巨大 optimizer checkpoint

修正配置短训结果：

| 模型 | 数据范围 | Scenes | PDMS |
|---|---|---:|---:|
| strict 10000 bs48 accum2 | smoke100 | 100 | 0.761497 |
| aligned validation 500 bs32 accum3 | smoke100 | 100 | 0.806242 |
| strict 10000 bs48 accum2 | smoke500 | 499 | 0.732830 |
| aligned validation 500 bs32 accum3 | smoke500 | 499 | 0.781862 |

短训只跑了 500 steps，却在更大子集 smoke500 上比旧 strict10000 高约 `+0.049032`，这是目前最强证据：指标差距的首要原因很可能是旧训练配置未对齐，而不是数据盘、推理脚本或 PDMS 评测本身。

## 2. 完整复现对比

### 2.1 完整 navtest PDMS

完整 navtest 使用官方 `navtest.yaml`，共 `12146` 个 token。自训练 checkpoint 与作者 checkpoint 均完成完整推理和 PDMS 评测。

| 模型 | Scenes | PDMS score | NC | DAC | EP | TTC | Comfort | DDC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 作者 Flow Matching checkpoint | 12146 | 0.868284 | 0.982999 | 0.951424 | 0.804972 | 0.950519 | 1.000000 | 0.982628 |
| strict 10000 bs48 accum2 | 12146 | 0.666822 | 0.917257 | 0.805450 | 0.625729 | 0.834019 | 0.999835 | 0.913799 |

主要差距集中在：

| 指标 | 作者 checkpoint | 自训练 checkpoint | 差距 |
|---|---:|---:|---:|
| PDMS | 0.868284 | 0.666822 | -0.201462 |
| NC | 0.982999 | 0.917257 | -0.065742 |
| DAC | 0.951424 | 0.805450 | -0.145974 |
| EP | 0.804972 | 0.625729 | -0.179243 |
| TTC | 0.950519 | 0.834019 | -0.116500 |
| Comfort | 1.000000 | 0.999835 | -0.000165 |
| DDC | 0.982628 | 0.913799 | -0.068829 |

其中 `EP`、`DAC`、`TTC` 是主要短板；`Comfort` 基本不构成差距。

### 2.2 与 README / 论文指标对比

README / 论文完整 NAVSIM test 指标：

| 来源 | 数据范围 | 百分制 PDMS |
|---|---|---:|
| DriveVLA-W0* | 完整 NAVSIM test | 90.2 |
| DriveVLA-W0† | 完整 NAVSIM test | 93.0 |
| 作者发布 checkpoint，本机评测 | 完整 navtest | 86.8284 |
| 本机 strict 10000 bs48 accum2 | 完整 navtest | 66.6822 |

需要注意：

- 本机作者 checkpoint 的完整 navtest 指标 `86.8284` 低于 README / 论文 `90.2 / 93.0`，说明本地环境、数据版本、评测配置或发布 checkpoint 本身与论文表格可能并非完全一致。
- 但作者 checkpoint 与自训练 checkpoint 在同一机器、同一 test pkl、同一 metric cache、同一评测链路下对比，仍有约 `20.15` 个百分点差距；这是当前复现最关键的差距。

### 2.3 完整 navtest 产物

完整 navtest 配置与产物：

- scene filter：
  `/root/autodl-tmp/drivevla_repro/repo/DriveVLA-W0/inference/navsim/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml`
- test pkl：
  `/root/autodl-tmp/drivevla_repro/data/navsim_emu_vla_256_144_test_pre_1s.pkl`
- metric cache：
  `/root/autodl-tmp/drivevla_repro/data/navsim/metric_cache_navtest_full`
- metric cache 结果：`12146 / 12146 scenarios cached successfully`

自训练 checkpoint：

- checkpoint：
  `/root/autodl-tmp/drivevla_repro/checkpoints/flow_matching_stage2_strict_10000_bs48_accum2/checkpoint-10000`
- 推理输出：
  `/root/autodl-tmp/drivevla_repro/logs/flow_matching_stage2_strict_10000_bs48_accum2_navtest_full_steps10_strict_token_named`
- 推理结果：`12146 / 12146` JSON 输出完成
- PDMS CSV：
  `/root/autodl-tmp/drivevla_repro/reports/pdms_navtest_full_strict_10000_bs48_accum2_parallel32/2026.06.18.01.43.29.csv`
- PDMS 结果：成功 `12146`，失败 `0`

作者发布 checkpoint：

- checkpoint：
  `/root/autodl-tmp/drivevla_repro/checkpoints/Emu3_Flow_Matching_Action_Expert_PDMS_87.2`
- 推理输出：
  `/root/autodl-tmp/drivevla_repro/logs/flow_matching_pdms_87_2_navtest_full_steps10_strict_token_named`
- 推理结果：`12146 / 12146` JSON 输出完成
- PDMS CSV：
  `/root/autodl-tmp/drivevla_repro/reports/pdms_navtest_full_official_pdms_87_2_parallel32/2026.06.18.06.12.25.csv`
- PDMS 结果：成功 `12146`，失败 `0`
- 断点恢复说明：服务器欠费强制关机后，从 9076 个已有 JSON 断点续跑；新增 `--skip_existing` / `VLA_SKIP_EXISTING=1` 跳过已存在且可解析的输出，最终校验 `12146` 个 JSON 均可解析且包含 `action` 字段。

## 3. 标准 10000 Step 训练复现

注意：本节记录的是已经完成完整训练、完整推理和完整 navtest 评测的旧 strict10000 实验。后续排查发现，该实验的 `MODEL_CONFIG_PATH` 使用了 NuPlan pretrain config，而不是作者 Flow Matching Action Expert 的 Pi0 config，因此它可以证明链路完整可运行，但不应再作为配置完全对齐的最终复现结果。

### 3.1 官方训练口径

仓库官方 Stage 2 Flow Matching 训练脚本：

`/root/autodl-tmp/drivevla_repro/repo/DriveVLA-W0/scripts/scripts_train/train_navsim_flow_matching.sh`

关键设置：

- `--max_steps 10000`
- `--per_device_train_batch_size 12`
- `NGPUS=8`
- `--gradient_accumulation_steps 1`
- 官方有效 batch：`8 * 12 = 96`
- `--save_steps 5000`

因此，本次将 `10000 steps` 作为 Stage 2 标准训练步数。

### 3.2 本机 strict 10000 配置

训练配置：

- 初始化权重：
  `/root/autodl-tmp/drivevla_repro/checkpoints/Emu3_NuPlan_Pretrain_Cktps`
- 输出目录：
  `/root/autodl-tmp/drivevla_repro/checkpoints/flow_matching_stage2_strict_10000_bs48_accum2`
- 训练数据：
  `/root/autodl-tmp/drivevla_repro/data/navsim_emu_vla_256_144_trainval_existing_vq.pkl`
- `MAX_STEPS=10000`
- `PER_DEVICE_TRAIN_BATCH_SIZE=48`
- `GRADIENT_ACCUMULATION_STEPS=2`
- 单卡有效 batch：`96`
- Attention：`sdpa`
- 保存策略：`SAVE_STRATEGY=steps`, `SAVE_STEPS=5000`, `SAVE_TOTAL_LIMIT=1`, `SAVE_FINAL_MODEL=1`

训练统计：

- `train_runtime`: 22190.9444 seconds
- 总耗时：约 6 小时 9 分钟
- `train_samples_per_second`: 43.261
- `train_steps_per_second`: 0.451
- `train_loss`: 0.32230712611079215
- 最后一步 loss：0.1212
- 最终 epoch：9.82
- 最终 checkpoint：
  `/root/autodl-tmp/drivevla_repro/checkpoints/flow_matching_stage2_strict_10000_bs48_accum2/checkpoint-10000`
- 模型目录大小：约 46G

## 4. 数据覆盖与评测范围

训练 pkl：

`/root/autodl-tmp/drivevla_repro/data/navsim_emu_vla_256_144_trainval_existing_vq.pkl`

当前可用 trainval VQ 覆盖：

- 原始 full trainval pkl scenes：103288
- 当前保留 scenes：102887
- 丢弃 scenes：401
- 保留比例：0.9961
- `trainval_vq_codes_256_144` 文件数：264057
- 缺失 VQ 引用：0

说明：

- 当前训练数据已经接近 full trainval，但仍不是严格 100% full trainval。
- 这部分缺口仍可能影响最终 PDMS，尤其是在完整 navtest 上会比 smoke 子集更明显。

评测数据：

- Test pkl：
  `/root/autodl-tmp/drivevla_repro/data/navsim_emu_vla_256_144_test_pre_1s.pkl`
- Test VQ：
  `/root/autodl-tmp/drivevla_repro/data/navsim/processed_data/test_vq_codes_256_144`
- 完整 navtest metric cache：
  `/root/autodl-tmp/drivevla_repro/data/navsim/metric_cache_navtest_full`
- metric cache 大小：约 3.0G
- metric cache 结果：`12146 / 12146 scenarios cached successfully`

## 5. 子集评估趋势

完整 navtest 是最终判断依据；smoke 子集主要用于调试链路和观察训练趋势。

| 模型 | 数据范围 | Scenes | PDMS |
|---|---|---:|---:|
| partial100 | smoke20 | 20 | 0.093576 |
| partial500 | smoke20 | 20 | 0.177331 |
| full-VQ 500 bs64 | smoke20 | 20 | 0.534551 |
| full-VQ 2000 bs64 | smoke20 | 20 | 0.747318 |
| strict 10000 bs48 accum2 | smoke20 | 20 | 0.811338 |
| strict 10000 bs48 accum2 | smoke100 | 100 | 0.761497 |
| strict 10000 bs48 accum2 | smoke500 | 499 | 0.732830 |
| strict 10000 bs48 accum2 | 完整 navtest | 12146 | 0.666822 |
| aligned validation 500 bs32 accum3 | smoke20 | 20 | 0.774122 |
| aligned validation 500 bs32 accum3 | smoke100 | 100 | 0.806242 |
| aligned validation 500 bs32 accum3 | smoke500 | 499 | 0.781862 |

同一 smoke500 子集上的作者对比：

| 模型 | Scenes | PDMS score | NC | DAC | EP | TTC | Comfort | DDC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 作者 Flow Matching checkpoint | 499 | 0.926909 | 1.000000 | 0.971944 | 0.885904 | 0.975952 | 1.000000 | 0.994990 |
| strict 10000 bs48 accum2 | 499 | 0.732830 | 0.953908 | 0.819639 | 0.702278 | 0.873747 | 0.997996 | 0.949900 |

趋势判断：

- 训练步数和数据覆盖提升后，smoke20 PDMS 从 `0.093576 / 0.177331` 提升到 `0.811338`，说明训练链路确实在学习。
- 子集越大，分数越接近完整 navtest：`smoke20 0.811338`、`smoke100 0.761497`、`smoke500 0.732830`、完整 navtest `0.666822`。
- smoke20 明显偏乐观；后续比较应优先看 smoke500 或完整 navtest。
- 修正配置后，aligned validation 只训练 `500 steps` 就在 smoke100 / smoke500 上超过旧 strict10000，说明旧 strict10000 的主要问题更可能是模型配置未对齐，而不是训练步数本身。

## 6. Checkpoint 说明

作者权重：

1. `Emu3_NuPlan_Pretrain_Cktps`
   - Stage 2 Flow Matching Action Expert 训练初始化权重；
   - 不是最终 Action Expert。

2. `Emu3_Flow_Matching_Action_Expert_PDMS_87.2`
   - 作者已经训练好的 Stage 2 Flow Matching Action Expert；
   - 本机用它直接推理，用于验证完整推理和 PDMS 评测链路。

本机自训练 checkpoint：

- 早期短训练：
  `/root/autodl-tmp/drivevla_repro/checkpoints/flow_matching_stage2_partial100`
- 早期短训练：
  `/root/autodl-tmp/drivevla_repro/checkpoints/flow_matching_stage2_partial500`
- 标准 10000 step：
  `/root/autodl-tmp/drivevla_repro/checkpoints/flow_matching_stage2_strict_10000_bs48_accum2/checkpoint-10000`

## 7. 关键代码修复与配置新增

本次为完成训练、推理、断点续跑和 PDMS evaluation，做过以下关键修复。

1. `inference/vla/inference_action_navsim_flow_matching_vava.py`
   - 模型迁移到 GPU 时显式加入 `dtype=torch_dtype`；
   - 解决自训练 checkpoint 推理时部分权重 dtype 不一致的问题；
   - 新增 `--skip_existing` / `VLA_SKIP_EXISTING=1` 支持断点续跑。

2. `reference/Emu3/emu3/mllm/modeling_emu3.py`
   - `sample_actions` 中 shared layer 循环改为使用 `len(self.shared_layers)`；
   - 解决 VLM 层数与 action expert/shared layer 层数不一致的问题。

3. `scripts/scripts_train/train_navsim_flow_matching_local_1gpu.sh`
   - 增加 `SAVE_FINAL_MODEL`、`SAVE_STRATEGY`、`SAVE_STEPS`、`SAVE_TOTAL_LIMIT`；
   - 支持更接近官方口径的单卡 strict 10000 训练和 checkpoint 保存。

4. `inference/navsim/navsim/navsim/agents/abstract_agent.py`
   - 增加 `pytorch_lightning` 缺失时的轻量 fallback；
   - 让 NAVSIM PDMS evaluation 环境可以不安装完整 Lightning 训练依赖。

新增子集配置：

- `navtest_smoke20.yaml`
- `navtest_smoke100.yaml`
- `navtest_smoke500.yaml`

这些配置用于让推理输出 JSON 文件名与 NAVSIM scene token 对齐，避免用占位 token 造成 PDMS 无法匹配。

## 8. 当前状态与下一步

当前状态：

- strict 10000 step 训练已完成；
- strict smoke20 / smoke100 / smoke500 推理与 PDMS 已完成；
- strict 完整 navtest 推理、metric cache 和 PDMS 已完成；
- 作者 checkpoint 完整 navtest 推理与 PDMS 已完成；
- aligned validation 500 step 训练、smoke20 / smoke100 / smoke500 推理与 PDMS 已完成；
- 自训练 strict 10000 完整 navtest PDMS：`0.666822`；
- 作者 checkpoint 完整 navtest PDMS：`0.868284`；
- aligned validation 500 smoke500 PDMS：`0.781862`；
- 旧 strict 10000 checkpoint：
  `/root/autodl-tmp/drivevla_repro/checkpoints/flow_matching_stage2_strict_10000_bs48_accum2/checkpoint-10000`
- 修正配置 500-step checkpoint：
  `/root/autodl-tmp/drivevla_repro/checkpoints/flow_matching_stage2_aligned_validation_500_bs32_accum3`

下一步优先排查方向：

1. 若继续复训，优先沿用 `configs/pi0_fast_video.json` 和当前 preflight 校验，不再使用 pretrain config 作为 `MODEL_CONFIG_PATH`。
2. 在成本可控前提下，可先跑 `1000-2000 steps` aligned 训练并评估 smoke500；如果 smoke500 继续接近作者 checkpoint，再决定是否扩大步数。
3. 对比作者 checkpoint 与 aligned checkpoint 的 action 分布、轨迹误差、失败场景类型，优先定位 `EP`、`DAC`、`TTC` 三个差距最大的指标。
4. 核查 trainval VQ 覆盖率、token 顺序和数据过滤逻辑，确认 0.39% 缺失是否集中在关键场景或导致分布偏移。
