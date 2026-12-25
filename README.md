# OpenDialogue Bridge + LivePortrait

**Joint 20K + RGLA 1500** 支持说话和倾听。用户说话时，适配器减少数字人跟着张嘴的情况。数字人回复或空闲时关闭适配器。保留原有 GPT、音频生成、DyStream 基座和 WebRTC。

```text
原版  Audio → DyStream → 512 维动作 → LIA → 视频
新版  Audio → DyStream → 512 维动作 → Bridge → 69 维动作 → LivePortrait → 视频
```

## 第一次使用

将代码和 [Hugging Face 权重](https://huggingface.co/yangxiaoda/OpenDialogue-bridge-lp) 分别放在同级的 `git/` 和 `hf/` 目录。准备可运行的 Openva-Dialogue-GPT-Live 环境和 FFmpeg。没有现成环境可按[环境说明](training/README.md#环境与上游模型)安装。下面的命令都在 `git/` 目录执行。

```bash
export DYSTREAM_ROOT=/path/to/Openva-Dialogue-GPT-Live
export RGLA_CKPT="$(realpath ../hf)/step_001500.pt"
export LP_WEIGHTS="$(realpath ../hf)/liveportrait"
export BRIDGE_CKPT="$(realpath ../hf)/bridge_lp_joint_step20000.pt"
python -m pip install -e .
(cd ../hf && sha256sum -c SHA256SUMS)
python -m bridge_lp.weights --download --listener
```

## 音频和参考图生成视频

```bash
# 数字人说话
python -m bridge_lp.infer --image portrait.jpg --audio speech.wav --output result.mp4
# 数字人听对方说话，需 CUDA。加 --no-rgla 可生成基线对照
python -m bridge_lp.infer --image portrait.jpg --audio speech.wav --listen --output listen.mp4
```

默认自动裁脸，输出 512×512、25 FPS 的 H.264/AAC 视频。已有对齐的 512×512 人脸图时加 `--cropped`。输出文件名需要是新文件。无需启动对话服务或提供 GPT 密钥。

## 接入实时对话

在指定版本的 GPT-Live 中应用补丁。**已经接入 Joint 20K 的用户只需执行第二组**，再将下面的环境变量写入宿主实际加载的 `.env`，重启服务。

```bash
# 1. 新安装时接入 Joint 20K 渲染器
git -C "$DYSTREAM_ROOT" apply --check "$PWD/integration/gptlive.patch"
git -C "$DYSTREAM_ROOT" apply "$PWD/integration/gptlive.patch"

# 2. 按角色切换倾听适配器
git -C "$DYSTREAM_ROOT" apply --check "$PWD/integration/listener.patch"
git -C "$DYSTREAM_ROOT" apply "$PWD/integration/listener.patch"

export OPENVA_BRIDGE_LP=1 PIPE_FRAME_STRIDE=1 DYSTREAM_LISTENING_FACE_CONTROL=0
export OPENVA_RGLA=1 ENGINE_LISTENER_AUDIO=1 DYSTREAM_FOLD_EMA=1
export HOP_MS=200 FEATURE_LAG_FRAMES=1 DENOISING_STEPS=1
export ENGINE_LISTENER_MIC_TARGET_RMS=0.05 DYSTREAM_LISTENING_CONTROLLER=0
```

启动日志应有 `[Bridge LP] step 20000 ready` 和 `[Bridge LP] RGLA 1500 ready`。只关闭倾听优化可设置 `OPENVA_RGLA=0`。同时设 `OPENVA_BRIDGE_LP=0` 可切回原渲染器。设置后重启。仅有旧版两份权重时可省略 `--listener`，只用说话和渲染功能。

已有 512 维动作流时可直接渲染。倾听优化要在生成动作时启用。

```python
from bridge_lp import BridgeLPRenderer

renderer = BridgeLPRenderer(crop_512, anchor=anchor_512)
frames = renderer.render(motion_512)
renderer.reset()  # 对话被打断时清空动作历史
```

## 训练与实验结果

- [倾听对照](metrics/README.md#rgla-1500-倾听对照) 在 16 条回放中，较大开口帧从 859 减少到 254，头部移动也有减少。此包使用已有的 RGLA 1500 权重，训练脚本负责 Bridge 和 Joint。
- [训练指南](training/README.md) 提供数据处理、从零训练 Bridge、接着联合训练到 20K 的命令。也可用随包的 Bridge 2600 跳过第一阶段。
- [联合训练总表](panel_all.csv) 含 23 条视频、25 行结果，覆盖真实原片、DyStream、Bridge 2600 和 Joint 5K 至 110K。
- [早期 Bridge 对比表](comparison.csv) 含 7 条视频、71 行结果，覆盖 4.8M、137M 等方案。两张表的样本范围不同，请在各自表内比较。[分组表和指标说明](metrics/README.md)

## For AI Read

### 倾听适配

- `integration/gptlive.patch` 接入渲染进程。`integration/listener.patch` 单独修改宿主入口选择和原始动作进程。`OPENVA_RGLA=1` 启用角色门控，`0` 强制用无适配器基线，未设置时沿用宿主行为。不要同时启用旧的 `OPENVA_LISTENER_STEP1500` 常开入口。
- 先折叠 EMA，再用宿主 `research/listener/step1500/openva1500` 的加载器校验基座与 `step_001500.pt`，最后捕获 CUDA Graph。rank 8 旁路只修改 `audio_other_proj`。用 `RGLA_CKPT` 指定权重路径。不得把适配器合并到原权重。
- `ENGINE_LISTENER_AUDIO=1` 允许宿主把用户音频送到 `samples_other`。检查用户讲话时日志是否出现 `mode=USER_SPEAKING` 且 `other_rms` 非零。RoleGate 按采样数排队，每个输出帧消费 640 个采样点，按帧首采样对应的角色选择旁路。切换到回复时保留原有动作历史。打断时清除未消费的角色，保留的滞后帧按空闲处理。
- 相同输入、相同历史和相同噪声下，回复可绕过适配器。连续对话中两组此前的倾听历史不同，回复动作可能不同。离线 `--listen` 采用实验的 50 帧预热和 20 帧开场锚定，原声保留在 MP4 中。线上沿用宿主的麦克风稳压和开场流程。
- 试验数据见 [listener.csv](metrics/listener.csv) 与 [listener_checks.csv](metrics/listener_checks.csv)。已在 GPU 上测试打补丁后的动作进程、打断和 Joint 渲染。完整 GPT 与 WebRTC 会话仍需在部署环境联调。

### 上游与权重

- 宿主版本为 `519d81edbe88bb1a2e53c13ec9413c11ddbd7186`。推理脚本从 `DYSTREAM_ROOT` 载入其 `app.py`，在 CPU 上折叠 EMA。外部团队需要有该源码和上游模型的访问权限。
- 默认 `hf/bridge_lp_joint_step20000.pt` 的 SHA256 为 `df9395830bdb06752a2c1f6f20b853b790f24b10a72c330b661854700ee18472`。文件内的 `model` 包含 `bridge.*`、`wg.W.*`、`wg.G.*`、`mean` 和 `std`。官方 LivePortrait 提供 F 和 M。
- `hf/bridge_4.8m_step2600.pt` 只用于联合训练初始化。复现结果通过 `--trained` 指定，默认发布权重仍做 SHA256 校验。更换正式版本时同步更新 `bridge_lp/weights.py`、校验清单和本文档。
- `bridge_lp/infer.py` 使用第一路音轨，16 kHz 单声道驱动，另一说话人置零。说话默认 10 步，倾听默认 1 步，`--chunk 5` 控制渲染分块。输出按每 640 个采样点一帧向上取整，末尾补静音。离线脚本会对整段音频提取特征，实时通话走 worker。

### 流式约定

`motion_worker` 继续输出形状为 `[1,T,512]` 的 LIA 动作。参考图为干净的 512×512 RGB PIL 图片或路径，anchor 来自该图的 LIA 编码。输出为 `[T,512,512,3]` RGB uint8。每个会话独立创建 renderer，换人时重建。

`bridge_lp.worker.render_worker` 的输入帧区间左闭右开。每帧都推进四帧历史，`PIPE_FRAME_STRIDE` 仅控制 LP 解码频率。reset 或更大的 generation 会清空历史，旧 generation 的消息丢弃。保留宿主的队列字段与 WebRTC 时钟。

### 验证

在安装训练依赖并准备好权重后运行测试，检查输出里是否有跳过项。以下最后一条是已缓存 512 维动作的无声回放。

```bash
python -m bridge_lp.weights --listener
python -m unittest discover -s tests -v
python -m bridge_lp.replay crop.png motion.npy replay.mp4 --anchor anchor.npy --chunk 5
```

接入补丁已通过指定版本的 `git apply --check`。部署前在目标环境联调说话、倾听、切人、连续打断及重置后首帧。
