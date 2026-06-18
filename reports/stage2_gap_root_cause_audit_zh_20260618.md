# DriveVLA-W0 Stage 2 指标差距根因排查

日期：2026-06-18

## 结论

当前自训练 strict 10000 checkpoint 与作者发布 Flow Matching checkpoint 的完整 navtest 差距，最可能不是评测链路问题，而是 **Stage 2 模型配置没有对齐作者训练配置**。

最关键证据是：

- 官方训练脚本使用 `MODEL_CONFIG_PATH=/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/configs/pi0_fast_video.json`。
- 本机 local 脚本默认使用 `MODEL_CONFIG_PATH=${MODEL_NAME_OR_PATH}`，即直接用 `Emu3_NuPlan_Pretrain_Cktps/config.json` 构造 Stage 2 Pi0。
- 当前仓库内没有 `configs/pi0_fast_video.json`。
- 因此本机 strict 10000 并不是在作者 Stage 2 Pi0 配置下训练，而是在 NuPlan pretrain config 派生出的另一套 action expert 结构下训练。

这足以解释作者 checkpoint `0.868284` 与自训练 checkpoint `0.666822` 的主要差距。

## 1. 最大嫌疑：Action Expert 结构不一致

作者发布 checkpoint 与本机自训练 checkpoint 的实际权重 shape 明显不同。

| 项目 | 作者 Flow Matching checkpoint | 本机 strict 10000 checkpoint |
|---|---:|---:|
| action expert 层数 | 约 32 层 | 2 层 |
| action hidden size | 1024 | 4096 |
| action MLP intermediate size | 512 | 2048 |
| `action_projector.W1.weight` | `(1024, 3)` | `(4096, 3)` |
| `action_decoder.linear.weight` | `(3, 1024)` | `(3, 4096)` |
| action 相关权重数量 | 约 301 keys | 约 31 keys |
| checkpoint 大小 | 17G | 20G |

代表性权重 shape：

```text
作者 checkpoint:
action_expert.layers.0.mlp.down_proj.weight (1024, 512)
action_expert.layers.0.self_attn.q_proj.weight (4096, 1024)
action_projector.W1.weight (1024, 3)
action_decoder.linear.weight (3, 1024)

本机 checkpoint:
action_expert.layers.0.mlp.down_proj.weight (4096, 2048)
action_expert.layers.0.self_attn.q_proj.weight (4096, 4096)
action_projector.W1.weight (4096, 3)
action_decoder.linear.weight (3, 4096)
```

这不是小超参差异，而是模型结构差异。即使训练步数、有效 batch、数据和评测都跑通，也不能认为这是作者 Stage 2 Flow Matching 的同构复现。

## 2. 次要但明确的差异：warmup 不一致

作者训练参数：

- `warmup_steps=50`
- `learning_rate=5e-5`
- `max_steps=10000`
- `lr_scheduler_type=cosine_with_min_lr`
- `min_lr=1e-6`

本机 strict 10000 参数：

- `warmup_steps=1`
- 其余主要优化器参数基本一致。

训练日志中前几步出现明显尖峰：

```text
step 1: loss 11.0279, grad_norm 980.0
step 2: loss 11.3362, grad_norm 994.8
step 3: loss 260.2321, grad_norm 3560.6
step 4: loss 80.3928, grad_norm 1766.1
step 5: loss 1.9914, grad_norm 116.8
```

这说明 `warmup_steps=1` 的确让训练早期更激进。它可能影响结果，但优先级低于模型结构不一致。

## 3. 数据覆盖是第三优先级

当前训练数据：

- full trainval pkl：103288 scenes
- 当前保留：102887 scenes
- 丢弃：401 scenes
- 保留比例：0.9961
- 缺失 VQ 引用：0

这不是严格 100% full trainval，但缺口只有 0.39%。它可能造成少量差异，但不太可能单独解释完整 navtest 上约 20.15 个百分点的 PDMS 差距。

## 4. 评测链路不是主要嫌疑

作者 checkpoint 与自训练 checkpoint 使用同一套完整 navtest 链路：

- 同一个 test pkl；
- 同一个 token yaml；
- 同一个 metric cache；
- 同一个 inference 脚本；
- 同一个 norm stats；
- 两边普通 token JSON 均为 `12146 / 12146`，无缺失；
- 两边 PDMS 成功场景均为 `12146`，失败为 `0`。

作者 checkpoint 在本机完整 navtest 上得到 `0.868284`，说明本地推理和 PDMS 评测整体可用。

多出来的 JSON 是 `*_agent_human_traj_diff.json` 诊断文件，普通 token JSON 没有缺失，不影响 PDMS token 匹配。

## 5. 失败模式

完整 navtest 聚合结果：

| 模型 | PDMS | NC | DAC | EP | TTC | Comfort | DDC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 作者 checkpoint | 0.868284 | 0.982999 | 0.951424 | 0.804972 | 0.950519 | 1.000000 | 0.982628 |
| 本机 strict 10000 | 0.666822 | 0.917257 | 0.805450 | 0.625729 | 0.834019 | 0.999835 | 0.913799 |

自训练模型的 0 分场景更多：

| 模型 | score=0 场景数 |
|---|---:|
| 作者 checkpoint | 775 |
| 本机 strict 10000 | 3112 |

主要短板是 `EP`、`DAC`、`TTC`，更像动作策略质量不足，而不是舒适性或输出格式错误。

## 6. 建议复训配置

下一次复训应优先做到：

1. 恢复或重建作者的 `pi0_fast_video.json`。
2. 让 `MODEL_CONFIG_PATH` 指向该 Pi0 配置，而不是 `Emu3_NuPlan_Pretrain_Cktps/config.json`。
3. 确保新建模型的 action expert shape 与作者 checkpoint 对齐：
   - hidden size：1024；
   - MLP intermediate size：512；
   - action expert 层数：与作者 checkpoint 一致，约 32 层；
   - `action_projector.W1.weight` 应为 `(1024, 3)`；
   - `action_decoder.linear.weight` 应为 `(3, 1024)`。
4. 将 `warmup_steps` 改回 50。
5. 保持当前已验证的推理和 PDMS 链路不变。

复训前先做一个 1 step dry run，保存 checkpoint 后检查 `config.json` 和 safetensors shape；只有 shape 对齐作者 checkpoint 后，再启动 10000 step。

## 7. 已完成的本地配置修正

已新增本地 Pi0 配置：

`/root/autodl-tmp/drivevla_repro/repo/DriveVLA-W0/configs/pi0_fast_video.json`

该文件来自作者发布的 Flow Matching checkpoint：

`/root/autodl-tmp/drivevla_repro/checkpoints/Emu3_Flow_Matching_Action_Expert_PDMS_87.2/config.json`

去掉 `_name_or_path` 后，两者内容一致。关键配置为：

- `model_type`: `Emu3Pi0`
- `action_dim`: 3
- `action_frames`: 8
- `max_position_embeddings`: 1400
- `action_config.hidden_size`: 1024
- `action_config.intermediate_size`: 512
- `action_config.max_position_embeddings`: 2400
- `action_config.pre_action_frames`: 3

已修改本地单卡训练脚本：

`/root/autodl-tmp/drivevla_repro/repo/DriveVLA-W0/scripts/scripts_train/train_navsim_flow_matching_local_1gpu.sh`

修改内容：

- `MODEL_CONFIG_PATH` 默认改为 `${REPO_ROOT}/configs/pi0_fast_video.json`；
- `WARMUP_STEPS` 默认改为 50；
- `LOGGING_STEPS` 默认改为 10；
- 增加配置预检，若 `MODEL_CONFIG_PATH` 误指向 `MODEL_NAME_OR_PATH` 则直接退出；
- 预检会确认 action expert 配置为 `hidden_size=1024`、`intermediate_size=512`、`max_position_embeddings=2400`。

静态校验结果：

- `bash -n train_navsim_flow_matching_local_1gpu.sh` 通过；
- `configs/pi0_fast_video.json` 可正常解析；
- 新配置与作者 checkpoint config 去掉 `_name_or_path` 后完全一致。
