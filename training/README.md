# 从训练数据到 Joint 20K

本项目训练两部分。第一阶段从随机权重训练一个 4,804,165 参数的 Bridge，学习把 LIA 动作转换成 LivePortrait 动作。第二阶段载入 Bridge 2600 和官方 LivePortrait W/G，联合更新这三个模块到第 20,000 步。上游 DyStream、LIA 编码器、LivePortrait F/M 使用已有权重，全程冻结。两阶段训练仅用画面，无需语音或文本标注。

## 环境与上游模型

命令在本包的 `git/` 目录运行。使用 Linux、Python 3.12、带 libx264 和 AAC 的 FFmpeg。已有可运行的 Openva-Dialogue-GPT-Live 环境可沿用。新环境先安装适配 GPU 的 PyTorch 和 torchvision 配套版本，例如 PyTorch 2.10 与 torchvision 0.25。选择支持设备架构的 CUDA 构建。以下为离线推理所需的宿主代码和依赖，全双工服务另用原项目的启动环境。

```bash
# 已有指定版本的源码时跳过 clone 和 checkout，直接设置 DYSTREAM_ROOT
git clone https://github.com/Aent-8/Openva-Dialogue-GPT-Live.git ../Openva-Dialogue-GPT-Live
export DYSTREAM_ROOT="$(realpath ../Openva-Dialogue-GPT-Live)"
git -C "$DYSTREAM_ROOT" checkout --detach 519d81edbe88bb1a2e53c13ec9413c11ddbd7186
# 新环境安装下行的宿主依赖，现有可用环境可跳过
python -m pip install -r requirements-host.txt
python -m pip install -e .
python "$DYSTREAM_ROOT/scripts/setup_weights.py" --model dystream-motion \
  --model dystream-lia-renderer --model wav2vec2-base-960h download
```

如仓库受限，请使用交付方授权提供的同版本源码。仅做训练时宿主权重只需 `--model dystream-lia-renderer`。首次载入 LIA 或 LPIPS 可能下载 torchvision 的 VGG16，离线环境预先把 `vgg16-397923af.pth` 放入 `$TORCH_HOME/hub/checkpoints/`。可在联网环境先执行 `python -c "import lpips; lpips.LPIPS(net='vgg')"`。

训练另需 PyAV、FaceNet、四份 LP 权重、MediaPipe 关键点和 VGGFace2。已安装 torch、torchvision、numpy、Pillow、requests、tqdm 后单独装 FaceNet，以保留现有 PyTorch 版本。仅做默认 20K 推理时返回[主说明](../README.md)，跳过后续步骤。

```bash
python -m pip install 'av>=14' lpips==0.1.4 mediapipe==0.10.21
python -m pip install --no-deps facenet-pytorch==2.6.0
export LP_WEIGHTS="$(realpath ../hf)/liveportrait"
python -m bridge_lp.weights --training --download
```

`--training` 使用六个上游文件的 SHA256 校验，允许从零训练时没有本包提供的两个 checkpoint。上游权重来自 LivePortrait、Google MediaPipe 和 facenet-pytorch，具体 URL 和校验值在 `bridge_lp/weights.py`。请遵循各来源的使用条件。

## 1. 准备数据

提供已裁好、单人、面部稳定对齐的 512×512、25 FPS MP4，每条至少 96 帧。脚本递归搜索 MP4，按文件 SHA256 去重，保留相对路径，无需改文件名。原始 HQ 画面直接使用。其他分辨率、未裁脸视频和压缩包需先自行整理为这种格式。把缓存目录设在有充足空间和 inode 的快速磁盘上。

```bash
export DATA_ROOT=/path/to/aligned_videos
export TRAIN_DIR=/path/to/run_20k
export N=8
python -m training.prepare index
```

上面的默认命令按 `training/hq_order.tsv.gz` 匹配原始 HQ 视频。该清单只有文件摘要、帧数和划分，按原顺序保存，不包含视频。共 150,079 条，训练 149,823 条、验证和测试各 128 条，按文件划分，未按人物去重。文件重编码会改变摘要。多余文件忽略，缺失文件会报错。

**使用自有数据时**，把上面的 index 命令换成下行。每个留出集取 128 条，剩余用于训练。小样本测试可把 128 改成 1，至少准备 3 段，设置 `N=1`。分组种子固定为 2600。

```bash
python -m training.prepare index --custom --holdout 128
```

接着执行特征提取。单机多卡时每个进程负责不同文件。显存不足可降低 `--chunk`。GPU 默认使用加速 LIA 并在首批对照原编码器，`--reference` 可使用原编码器。CPU 自动走原编码器。

```bash
torchrun --standalone --nproc-per-node="$N" -m training.prepare extract --chunk 96
```

- `plan.json` 保存划分和顺序。提取时逐条校验文件摘要、实际解码帧数和尺寸。
- `pairs/` 按文件存储 FP16 的 `[帧数,581]`。前 512 维是 LIA，后 69 维依次是表情 63、pitch/yaw/roll、平移 xy 和缩放。LP 输入从原图做 2×2 平均池化并取整至 256×256。
- `boxes/` 存储人脸、嘴、双眼区域和有效标志。漏检帧会关闭相应的局部损失。原规模两类缓存约 39 GB，另需训练权重、视频和系统空间。
- 中断后可重跑提取，已有缓存会检查形状、类型和有限值。更换数据、上游模型或提取方式时请用新的 `TRAIN_DIR`。

## 2. 从零训练 Bridge

已经拿到随包 Bridge 2600 的团队可以跳过本节，直接走下一节的第二条路径。两条路径都需要数据预处理。

```bash
torchrun --standalone --nproc-per-node="$N" -m training.pretrain --batch 64 --steps 2600
```

默认 8 卡，每卡 64 个窗口，每个窗口最多 32 个目标帧，额外取 4 帧历史。训练集有 1,040,661 个窗口。每卡独立打乱，少量重复补齐，各卡共同执行每轮 2,039 步。归一化均值和标准差只从训练窗口中点估计。优化目标为标准化动作 Smooth L1（beta 0.1）加 0.35 倍相邻动作差分 L1。AdamW 初始学习率 3e-4，余弦调度周期固定为 12 轮，最低 2e-5，第 2,600 步取模型，约 1.28 轮。

每 200 步及结束时评估验证集并写 `bridge/aNNNN.pt` 和 `bridge/last.pt`。全部配对特征按进程分片常驻显存，原数据 8 卡约 4.6 GB/卡，另需网络和激活空间。小数据需把步数设在 12 轮以内。

## 3. 联合训练

**路径 A** 使用上一步训练的 `$TRAIN_DIR/bridge/a2600.pt`。

```bash
torchrun --standalone --nproc-per-node="$N" -m training.joint --batch 32 --steps 20000
```

**路径 B** 使用随包 Bridge 2600。两条路径任选其一。对比两个起点时使用不同的工作目录，避免自动恢复到同一断点。

```bash
(cd ../hf && sha256sum -c SHA256SUMS)
torchrun --standalone --nproc-per-node="$N" -m training.joint --batch 32 --steps 20000 \
  --bridge ../hf/bridge_4.8m_step2600.pt
```

- 原配置 8 卡，每卡 32 帧。每个视频用首帧作参考，训练集按种子 2600 打乱，沿用原训练的分块帧序。20K 对应 512 万目标帧。完整训练集为 31,530,783 帧，一整轮 123,168 步。默认止于 20K 或一轮结束，先到为准。需要复现后续训练时调高 `--steps`，最多一轮。
- Bridge、W、G 学习率分别为 1e-5、2e-5、5e-5。W/G 保持 eval 模式以固定运行统计量，参数参与求导。三路判别器从零训练，学习率 1e-4。
- 每 500 步、20 步和结束时更新 `joint/last.pt`，含优化器和判别器。重复原命令会自动续训，保持数据计划、卡数、每卡批量和初始化权重一致。运行日志见 `joint/metrics.jsonl`。
- 每 5,000 步及末步导出 `joint/stepNNNNNN.pt`，在每条验证视频均匀取 8 帧进行真实动作重建，保存 `valNNNNNN.json`，含动作 MAE、速度 MAE、PSNR 和 LPIPS。测试集不参与选模。
- 小规模检查可在新目录建好缓存，先以单卡 `--steps 1 --batch 1` 运行两个阶段，阶段二显式传 `--bridge "$TRAIN_DIR/bridge/a0001.pt"`。也可以选择随包 2600。样本太少时动作统计量不稳定，仅用于检查流程。

### 训练目标

| 项目 | 权重和实现 |
|---|---|
| 全图 | L1 和 VGG LPIPS 各 1 |
| 人脸与身份 | 人脸 LPIPS 0.5，FaceNet 与参考人脸的余弦距离 0.1 |
| 嘴部 | 0.5 × (LPIPS + 0.5 × L1)，大开口或疑似露齿帧加权 1.5，闭嘴帧 1.3 |
| 双眼 | 0.2 × (LPIPS + 0.5 × L1)，左右眼平均，眨眼帧加权 1.3 |
| 动作 | 标准化动作 Smooth L1 加 0.35 × 速度 L1 |
| 对抗 | 全图、人脸、嘴部三个 PatchGAN 的平均，生成器权重在前 1,000 步从零升至 0.01 |

具体阈值和损失实现见 `training/networks.py`。露齿通过嘴部中心高亮、低色差像素比例估计。这些系数来自本项目训练实验。

## 4. 测试自训权重

```bash
python -m bridge_lp.infer --image portrait.jpg --audio speech.wav \
  --trained "$TRAIN_DIR/joint/step020000.pt" --output my_joint.mp4
```

使用 `--trained` 加载本地导出的联合权重。省略时使用随包的 20K。原实验部分动作来自已有缓存，交付脚本会重新提取，按视频缓存。视频解码、算子精度、硬件、批量和训练顺序均可能影响数值，无法保证重新训练逐位相同。需要直接使用定版效果时请加载随包权重。
