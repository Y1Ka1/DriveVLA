# DriveVLA-W0 完整复现数据集准备清单

日期：2026-06-16

## 1. 当前磁盘状态

- 数据盘：`/root/autodl-tmp`
- 总容量：约 1.1T
- 已用：约 865G
- 可用：约 186G
- DriveVLA 数据目录：`/root/autodl-tmp/drivevla_repro/data`
- NAVSIM 数据目录：`/root/autodl-tmp/drivevla_repro/data/navsim`

当前 186G 空余空间足够继续做完整 navtest 推理/评测缓存生成，但不够补齐完整 trainval camera，更不够补齐 OpenScene/NAVSIM 全量 lidar。

## 2. 本机已有数据

### 2.1 原始 NAVSIM/OpenScene 数据

| 数据项 | 本机状态 | 当前大小 | 备注 |
|---|---:|---:|---|
| maps | 已有 | 1.4G | `nuplan-maps-v1.0` |
| test metadata/logs | 已有 | 983M | 147 个 log 文件 |
| test camera | 已有 | 121G | `test_camera_0..31` 全部完成 |
| test lidar | 缺失 | 0 | `test_lidar_0..31` 均缺失 |
| trainval metadata/logs | 已有 | 14G | 1310 个 log 文件 |
| trainval camera | 部分已有 | 641G | 完成 `trainval_camera_0..107`，缺 `108..199` |
| trainval lidar | 缺失 | 0 | `trainval_lidar_0..199` 均缺失 |

补充说明：

- raw 总大小约 777G。
- `openscene_sensor_trainval_camera_108.tgz` 残留 564M，且没有 `.done` 标记，说明第 108 个 camera 分片未完成解压/确认。
- 当前 trainval sensor scene 目录数为 757；test sensor scene 目录数为 147。

### 2.2 DriveVLA 预处理数据

| 数据项 | 本机状态 | 当前大小/数量 | 备注 |
|---|---:|---:|---|
| `navsim_emu_vla_256_144_test_pre_1s.pkl` | 已有 | 34M / 12146 samples | 完整 test 推理输入 |
| `test_vq_codes_256_144` | 已有 | 591M / 75122 files | test VQ codes |
| `navsim_emu_vla_256_144_trainval_pre_1s.pkl` | 已有 | 321M / 103288 samples | 完整 trainval pkl |
| `trainval_vq_codes_256_144` | 部分可用 | 1.7G / 213550 files | 不能覆盖完整 trainval pkl |
| `navsim_emu_vla_256_144_trainval_existing_vq.pkl` | 已生成 | 207M / 66398 samples | 当前 partial 训练实际使用的数据 |
| full test metric cache | 未生成 | 当前仅 296K 空目录 | 需要本地生成 |
| smoke20 metric cache | 已有 | 7.1M | 只覆盖 20 条 smoke 评测 |

训练数据覆盖情况：

- 完整 trainval pkl：103288 条。
- 当前可直接训练的 existing-vq 子集：66398 条。
- 缺少 VQ 覆盖的样本：约 36890 条，占 35.7%。
- 完整 trainval pkl 中引用的 VQ 路径约 264057 个，当前 existing-vq 子集引用约 176294 个。

## 3. 按复现目标划分的缺失项

### 3.1 目标 A：完整 navtest 上复现作者权重推理 + PDMS 评测

这是当前最优先、最省空间的完整链路验证。

已具备：

- 作者权重：`Emu3_Flow_Matching_Action_Expert_PDMS_87.2`
- test pkl：`navsim_emu_vla_256_144_test_pre_1s.pkl`
- test VQ codes：`test_vq_codes_256_144`
- test metadata/logs
- maps
- test camera

仍需准备：

| 缺失项 | 类型 | 估算空间 | 是否需要下载 |
|---|---|---:|---|
| full navtest metric cache | 本地生成产物 | 约 4G-8G | 否 |
| full test 推理 JSON 输出 | 本地生成产物 | 通常 <1G | 否 |

结论：

- 当前磁盘空间够做目标 A。
- test lidar 对 DriveVLA-W0 的 1x Cam 推理和 JSON-based PDMS 评测不是当前必须项。
- 需要 GPU 时再启动完整推理；metric cache 可以优先生成或随评测流程生成。

### 3.2 目标 B：完整 Stage 2 Flow Matching Action Expert 训练复现

这是“从 `Emu3_NuPlan_Pretrain_Cktps` 启动，训练完整 trainval Stage 2”的目标。

已具备：

- 初始化权重：`Emu3_NuPlan_Pretrain_Cktps`
- trainval pkl：`navsim_emu_vla_256_144_trainval_pre_1s.pkl`
- 部分 trainval VQ：`trainval_vq_codes_256_144`
- 部分可训练 pkl：`navsim_emu_vla_256_144_trainval_existing_vq.pkl`

仍缺：

| 缺失项 | 类型 | 估算空间 | 说明 |
|---|---|---:|---|
| 完整 trainval VQ 覆盖 | 预处理特征 | 约 1G-3G 额外特征空间 | 若能直接补齐官方 VQ codes，这是最省空间路线 |
| trainval camera `108..199` | 原始 camera 数据 | 约 540G-560G 解压后 | 如果需要从 raw 重新生成缺失 VQ，则需要补 |
| 下载/解压临时空间 | 临时空间 | 建议额外 50G-100G | 取决于下载脚本是否边解压边删除 archive |

结论：

- 如果目标只是训练 DriveVLA Stage 2，优先尝试补齐/校验官方 `train_vq_codes.zip` 或重新生成缺失 VQ，不应先下载全量 lidar。
- 如果必须从 raw camera 重新生成完整 trainval VQ，当前 186G 空余不够，需要至少再扩 400G-500G；更稳妥是让数据盘可用空间达到 650G 以上。

### 3.3 目标 C：从原始 OpenScene/NAVSIM 全量数据重新预处理

这是最重的口径，包含完整 trainval/test 的 camera + lidar 原始传感器数据。

根据 NAVSIM 文档：

- trainval logs：14G
- trainval sensors：>2000G
- test logs：1G
- test sensors：217G
- navtrain sensors：445G，若无 history 约 300G

本机缺失估算：

| 缺失项 | 当前状态 | 估算额外空间 |
|---|---:|---:|
| trainval camera `108..199` | 缺 92/200 个分片 | 约 540G-560G |
| trainval lidar `0..199` | 全缺 | 约 800G-1000G |
| test lidar `0..31` | 全缺 | 约 90G-100G |
| 合计缺失原始 sensors | 不含临时 archive | 至少约 1.45T |

结论：

- 如果严格补齐 OpenScene/NAVSIM 全量原始数据，当前数据盘至少需要扩到 2.5T 左右；考虑下载 archive、解压临时空间和训练输出，更稳妥是 2.7T-3.0T。
- 这不是当前 DriveVLA-W0 Flow Matching 复现的优先路线，因为模型训练主要消费 VQ codes 和 pkl，不直接消费 lidar。

## 4. 建议执行顺序

1. 不要立刻补全 OpenScene 全量 lidar。
2. 先在完整 navtest 上跑作者权重推理，并生成 full PDMS 结果；当前磁盘足够。
3. 对 Stage 2 完整训练，优先修复/补齐 trainval VQ 覆盖，让 103288 条 trainval pkl 都可用。
4. 如果无法直接补齐 VQ，再下载 trainval camera `108..199`，预计需要新增 540G-560G 解压空间。
5. 只有当目标变成“从原始 NAVSIM/OpenScene 全量重新预处理”时，才考虑扩到 2.7T-3.0T 并下载 trainval/test lidar。

## 5. 当前判断

对“完整复现 DriveVLA-W0 Flow Matching Action Expert”而言，当前最缺的不是 test 数据，也不是 lidar，而是完整 trainval VQ 覆盖。

最合理的下一步是：

- 短期：直接用作者权重跑 full navtest 推理和 PDMS，完成代码链路验证。
- 中期：补齐 trainval VQ 覆盖后，再做完整 Stage 2 训练。
- 长期：如需从零复现预处理，再补完整 raw camera/lidar。
