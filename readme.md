# DriveVLA-W0 阶段二复现代码交接说明

日期：2026-06-09

目标：只复现 `BraveGroup/DriveVLA-W0` 的阶段二 **Flow Matching Action Expert**，不复现阶段一 AR world model / diffusion world model。

## 1. 当前代码状态

当前代码已经完成到“可进行 GPU 验证和阶段二 smoke test”的状态，但还没有完成论文级别完整复现。

已完成：

- 项目已本地化到 `/root/autodl-tmp/drivevla_repro/repo/DriveVLA-W0`。
- Python 环境使用独立环境 `drivevla`，Python 3.10。
- 保留 `torch==2.7.0+cu128`，没有回退到官方旧环境的 `torch 2.4/cu124`。
- 官方阶段二 checkpoint 已能加载。
- 官方 flow matching checkpoint 做过 1 条样本推理，成功输出 JSON。
- 阶段二训练做过 1 step smoke test，模型加载、数据读取、forward/backward 已跑通。

未完成：

- 尚未跑完整 NAVSIM test set 推理。
- 尚未跑 NAVSIM PDMS 官方评测。
- 尚未完成完整阶段二训练。
- 当前本机 trainval VQ 数据不完整，只能用过滤后的子集做调试。
- 单卡 `torchrun` 在最后 distributed/barrier 收尾阶段会卡住，核心 step 已完成，但进程不会自动干净退出。

## 2. 当前验证结果

之前开启 GPU 时验证过：

- GPU：`NVIDIA RTX PRO 6000 Blackwell Server Edition`
- `torch==2.7.0+cu128`
- `torch.version.cuda==12.8`
- `torch.cuda.is_available()==True`

阶段二相关 smoke test：

- 官方 flow matching checkpoint 最小推理已跑通：
  - 输出：`/root/autodl-tmp/drivevla_repro/logs/flow_matching_pdms_87_2_smoke1/smoke_0.json`
- 阶段二训练 1 step smoke test 已跑到 `100%`。
- 注意：训练和推理均在最后 torch distributed 收尾阶段卡住，已手动 `SIGTERM` 清理。建议导师优先修复单卡分布式收尾问题，或改成非 `torchrun` 单卡入口。

## 3. 数据状态

当前本机数据不是完整 NAVSIM：

- test VQ code 完整：
  - `total=30585`
  - `exists=30585`
  - `missing=0`
- trainval VQ code 不完整：
  - `total=264057`
  - `exists=213550`
  - `missing=50507`

为避免训练时随机读到缺失 `.npy`，当前生成了一个过滤子集：

```text
/root/autodl-tmp/drivevla_repro/data/navsim_emu_vla_256_144_trainval_existing_vq.pkl
```

该子集：

- 原始 trainval scene：`103288`
- 保留 VQ 完整 scene：`66398`
- 丢弃 scene：`36890`

如果导师有完整数据集，建议不要使用这个过滤子集，而是使用完整 pkl 和完整 VQ code 目录。

## 4. 需要上传到 GitHub 的内容

建议上传：

- `repo/DriveVLA-W0` 中的代码改动。
- `/root/autodl-tmp/drivevla_repro/scripts` 中与阶段二相关的辅助脚本。
- 本说明文档。
- `setup_env.sh` 可作为路径模板上传，但导师需要按自己的机器修改路径。

不要上传：

- `checkpoints/`
- `data/`
- `hf_cache/`
- `pip_cache/`
- `conda_pkgs/`
- `envs/`
- `logs/`
- 原始 NAVSIM / OpenScene 数据
- `.pkl` 大文件和 `.npy` VQ code

建议 `.gitignore` 至少包含：

```gitignore
checkpoints/
data/
hf_cache/
pip_cache/
conda_pkgs/
envs/
logs/
tmp/
*.safetensors
*.bin
*.pt
*.pth
*.pkl
*.npy
*.zip
*.tgz
*.tar
*.tar.gz
```

## 5. 关键本地改动

### 5.1 训练脚本

文件：

```text
repo/DriveVLA-W0/scripts/scripts_train/train_navsim_flow_matching_local_1gpu.sh
```

作用：

- 单卡阶段二训练 smoke test 入口。
- 显式激活 `drivevla` 环境。
- 默认使用过滤后的 trainval 子集：

```bash
DATAPATH=/root/autodl-tmp/drivevla_repro/data/navsim_emu_vla_256_144_trainval_existing_vq.pkl
```

- 默认使用：

```bash
ATTN_TYPE=sdpa
```

原因：当前没有安装 `flash-attn`，先用 PyTorch SDPA 跑通链路。

如果导师有完整数据集，应改成：

```bash
DATAPATH=/path/to/navsim_emu_vla_256_144_trainval_pre_1s.pkl
```

同时设置完整 VQ code 的路径映射：

```bash
export VLA_PATH_REPLACEMENTS="作者原始processed_data前缀:/导师机器上的processed_data目录/"
```

### 5.2 推理脚本

文件：

```text
repo/DriveVLA-W0/inference/vla/infer_navsim_flow_matching_local.sh
```

作用：

- 单卡官方 flow matching checkpoint 推理入口。
- 已本地化 checkpoint、test pkl、output/log 路径。
- 显式激活 `drivevla` 环境。

导师需要修改：

```bash
EMU_HUB=/path/to/Emu3_Flow_Matching_Action_Expert_PDMS_87.2
VLA_VLM_MODEL=/path/to/Emu3_NuPlan_Pretrain_Cktps
TEST_DATA_PKL=/path/to/navsim_emu_vla_256_144_test_pre_1s.pkl
OUTPUT_DIR=/path/to/output_json_dir
VLA_PATH_REPLACEMENTS=...
```

### 5.3 训练入口修复

文件：

```text
repo/DriveVLA-W0/utils/train_pi0.py
```

关键改动：

- 将 `action_dim`、`pre_action_frames` 写入 Pi0/action config。
- 按 `--attn_type` 设置：
  - `sdpa`
  - 或 `flash_attention_2`

原因：

- 官方 NuPlan pretrain checkpoint 的 action config 默认曾出现 `action_dim=7`，但 NAVSIM 阶段二数据动作是 3 维。
- 如果不修，训练会报：

```text
RuntimeError: mat1 and mat2 shapes cannot be multiplied (8x3 and 7x4096)
```

### 5.4 Pi0 layer loop 修复

文件：

```text
repo/DriveVLA-W0/reference/Emu3/emu3/mllm/modeling_emu3.py
```

关键改动：

- Pi0 forward 中层循环改为使用实际 `shared_layers` 数量。

原因：

- VLM 是 32 层，action expert 可能只有 2 层。
- 原逻辑按 VLM 32 层循环会导致：

```text
IndexError: list index out of range
```

### 5.5 过滤可用 trainval 子集脚本

文件：

```text
/root/autodl-tmp/drivevla_repro/scripts/create_existing_vq_trainval_subset.py
```

作用：

- 在 VQ code 不完整时，生成只包含现有 `.npy` 的 trainval 子集。

导师如果有完整数据集，通常不需要使用该脚本。

## 6. 导师机器上建议执行流程

### 6.1 准备环境

建议 Python 3.10。

如果继续使用当前兼容路线：

```bash
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==4.44.0 tokenizers==0.19.1 tiktoken==0.6.0
pip install accelerate deepspeed peft diffusers safetensors einops scipy pillow opencv-python tqdm pyyaml datasets tensorboard
```

如果导师机器 CUDA / GPU 架构不同，可按实际 CUDA wheel 调整 PyTorch，但不要随意升级 `transformers` 到 5.x；项目内 Emu3 代码和 `transformers==4.44.0` 更匹配。

### 6.2 准备权重

需要：

```text
Emu3_Flow_Matching_Action_Expert_PDMS_87.2
Emu3_NuPlan_Pretrain_Cktps
```

如果需要重新生成 VQ code，还需要：

```text
Emu3-VisionTokenizer
```

### 6.3 准备数据

导师有完整数据集时，目录需要至少包含：

```text
navsim_emu_vla_256_144_test_pre_1s.pkl
navsim_emu_vla_256_144_trainval_pre_1s.pkl
processed_data/test_vq_codes_256_144/**/*.npy
processed_data/trainval_vq_codes_256_144/**/*.npy
```

关键是 pkl 内部保存的是作者机器绝对路径，所以必须设置路径替换：

```bash
export VLA_PATH_REPLACEMENTS="旧前缀1:新前缀1;旧前缀2:新前缀2"
```

当前已知旧前缀包括：

```text
/mnt/vdb1/yingyan.li/repo/VLA/data/navsim/processed_data/
/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/
```

新前缀应指向导师机器上的：

```text
/path/to/navsim/processed_data/
```

### 6.4 先做路径检查

建议先跑项目中的路径检查脚本，确认 test/trainval 的 `.npy` 都存在。

当前脚本位置：

```text
/root/autodl-tmp/drivevla_repro/scripts/check_vq_code_paths.sh
```

导师需要按自己机器路径修改脚本内根目录，或直接改成自己的数据路径。

理想结果：

```text
test missing=0
trainval missing=0
```

如果 trainval 仍缺失，不建议直接长训。

## 7. 建议验证顺序

### 第一步：修复/绕开单卡 torchrun 收尾卡住

当前问题：

- 推理和训练核心流程能跑完。
- 但最后 `dist.barrier()` / torch distributed 清理阶段会卡住。

建议：

- 单卡推理时去掉不必要的 distributed barrier。
- 或在代码中显式：

```python
dist.destroy_process_group()
```

- 或写一个非 `torchrun` 的单卡入口。

### 第二步：跑官方 checkpoint 小规模推理

先用 1 条或少量样本验证：

```bash
bash inference/vla/infer_navsim_flow_matching_local.sh
```

确认 output JSON 正常生成。

### 第三步：跑完整 test 推理

使用完整：

```text
navsim_emu_vla_256_144_test_pre_1s.pkl
```

生成完整 JSON 输出。

### 第四步：跑 NAVSIM PDMS evaluation

README 中说明需要使用 NAVSIM v1.1 repo 和生成的 JSON 计算 PDMS。

只有完成这一步，才能和论文/README 数值比较。

### 第五步：训练 smoke test

先跑：

```bash
MAX_STEPS=5 \
GRADIENT_ACCUMULATION_STEPS=1 \
DATALOADER_NUM_WORKERS=0 \
PER_DEVICE_TRAIN_BATCH_SIZE=1 \
ATTN_TYPE=sdpa \
bash scripts/scripts_train/train_navsim_flow_matching_local_1gpu.sh
```

如果导师已安装兼容 `flash-attn`，可改：

```bash
ATTN_TYPE=fa2
```

### 第六步：正式阶段二训练

确认：

- trainval VQ 完整。
- `flash-attn` 可用或确认 SDPA 显存/速度能接受。
- output/checkpoint 保存策略不会占满磁盘。

再启动长训。

## 8. 与论文结果的关系

README 给出的 NAVSIM test benchmark：

| Method | Sensors | NC | DAC | TTC | C. | EP | PDMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| DriveVLA-W0* | 1x Cam | 98.7 | 99.1 | 95.3 | 99.3 | 83.3 | 90.2 |
| DriveVLA-W0† | 1x Cam | 99.3 | 97.4 | 97.0 | 99.9 | 88.3 | 93.0 |

当前本机只完成了 smoke test，不能与论文结果直接比较。

导师若要验证复现质量，需要：

1. 用官方 `Emu3_Flow_Matching_Action_Expert_PDMS_87.2` 跑完整 test 推理。
2. 用 NAVSIM 官方评测计算 PDMS。
3. 将得到的 PDMS 与 checkpoint 名称中的 `87.2` 以及 README 表格中的 `90.2 / 93.0` 区分比较。

注意：当前 checkpoint 名称包含 `PDMS_87.2`，不一定对应 README 最高表格的 `90.2` 或 `93.0`。

## 9. 给导师的重点提醒

1. 这份代码目前不是“论文结果已复现”，而是“阶段二链路已打通，等待完整数据和稳定 GPU 验证”。
2. 如果导师有完整 NAVSIM/VQ 数据，应优先用完整 trainval pkl，不要用我本机过滤出的 `existing_vq` 子集做最终结论。
3. `transformers` 建议固定 `4.44.0`。
4. `flash-attn` 不是当前 smoke test 的硬要求，但正式训练建议安装并验证。
5. 路径替换 `VLA_PATH_REPLACEMENTS` 是最容易出错的地方。
6. 论文对比必须通过 NAVSIM PDMS evaluation 计算，不能只看 1 条样本 JSON 或训练 loss。
