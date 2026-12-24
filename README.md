# OpenDialogue Bridge + LivePortrait

交付版本为 **Joint 20K**。给一张人物照片和一段语音就能生成带声音的视频。接入现有 GPT-Live 时，只改 `render_worker`，保留 GPT、音频生成、DyStream Backbone 和 WebRTC。

```text
原版  Audio → DyStream → 512 维动作 → LIA → 视频
新版  Audio → DyStream → 512 维动作 → Bridge → 69 维动作 → LivePortrait → 视频
```

## 第一次使用

保留 `git/` 和 `hf/` 两个同级目录。准备可运行的 Openva-Dialogue-GPT-Live 环境和 FFmpeg。没有现成环境可按[环境说明](training/README.md#环境与上游模型)安装。下面的命令都在 `git/` 目录执行。

```bash
export DYSTREAM_ROOT=/path/to/Openva-Dialogue-GPT-Live
export LP_WEIGHTS="$(realpath ../hf)/liveportrait"
export BRIDGE_CKPT="$(realpath ../hf)/bridge_lp_joint_step20000.pt"
python -m pip install -e .
(cd ../hf && sha256sum -c SHA256SUMS)
python -m bridge_lp.weights --download
```

## 音频和参考图生成视频

```bash
python -m bridge_lp.infer --image portrait.jpg --audio speech.wav --output result.mp4
```

默认自动裁脸，输出 512×512、25 FPS 的 H.264/AAC 视频。已有对齐的 512×512 人脸图时加 `--cropped`。输出文件名需要是新文件。无需启动对话服务或提供 GPT 密钥。

## 接入实时对话

在同一环境中应用一次补丁，按原方式启动 GPT-Live。

```bash
git -C "$DYSTREAM_ROOT" apply --check "$PWD/integration/gptlive.patch"
git -C "$DYSTREAM_ROOT" apply "$PWD/integration/gptlive.patch"
export OPENVA_BRIDGE_LP=1 PIPE_FRAME_STRIDE=1 DYSTREAM_LISTENING_FACE_CONTROL=0
```

日志出现 `[Bridge LP] step 20000 ready` 即表示新渲染器已加载。切回原版时设置 `OPENVA_BRIDGE_LP=0` 并重启。已有动作流的团队也可直接调用渲染器。

```python
from bridge_lp import BridgeLPRenderer

renderer = BridgeLPRenderer(crop_512, anchor=anchor_512)
frames = renderer.render(motion_512)
renderer.reset()  # 对话被打断时清空动作历史
```

## 训练与实验结果

- [训练指南](training/README.md) 提供数据处理、从零训练 Bridge、接着联合训练到 20K 的命令。也可用随包的 Bridge 2600 跳过第一阶段。
- [联合训练总表](panel_all.csv) 含 23 条视频、25 行结果，覆盖真实原片、DyStream、Bridge 2600 和 Joint 5K 至 110K。
- [早期 Bridge 对比表](comparison.csv) 含 7 条视频、71 行结果，覆盖 4.8M、137M 等方案。两张表的样本范围不同，请在各自表内比较。[分组表和指标说明](metrics/README.md)

## For AI Read

### 上游与权重

- 宿主版本为 `519d81edbe88bb1a2e53c13ec9413c11ddbd7186`。推理脚本从 `DYSTREAM_ROOT` 载入其 `app.py`，在 CPU 上折叠 EMA。外部团队需要有该源码和上游模型的访问权限。
- 默认 `hf/bridge_lp_joint_step20000.pt` 的 SHA256 为 `df9395830bdb06752a2c1f6f20b853b790f24b10a72c330b661854700ee18472`。文件内的 `model` 包含 `bridge.*`、`wg.W.*`、`wg.G.*`、`mean` 和 `std`。官方 LivePortrait 提供 F 和 M。
- `hf/bridge_4.8m_step2600.pt` 只用于联合训练初始化。复现结果通过 `--trained` 指定，默认发布权重仍做 SHA256 校验。更换正式版本时同步更新 `bridge_lp/weights.py`、校验清单和本文档。
- `bridge_lp/infer.py` 使用第一路音轨，16 kHz 单声道驱动，另一说话人置零。默认 10 步采样，`--chunk 5` 控制渲染分块。输出按每 640 个采样点一帧向上取整，末尾补静音。离线脚本会对整段音频提取特征，实时通话走 worker。

### 流式约定

`motion_worker` 继续输出形状为 `[1,T,512]` 的 LIA 动作。参考图为干净的 512×512 RGB PIL 图片或路径，anchor 来自该图的 LIA 编码。输出为 `[T,512,512,3]` RGB uint8。每个会话独立创建 renderer，换人时重建。

`bridge_lp.worker.render_worker` 的输入帧区间左闭右开。每帧都推进四帧历史，`PIPE_FRAME_STRIDE` 仅控制 LP 解码频率。reset 或更大的 generation 会清空历史，旧 generation 的消息丢弃。保留宿主的队列字段与 WebRTC 时钟。

### 验证

在安装训练依赖并准备好权重后运行测试，检查输出里是否有跳过项。以下最后一条是已缓存 512 维动作的无声回放。

```bash
python -m bridge_lp.weights
python -m unittest discover -s tests -v
python -m bridge_lp.replay crop.png motion.npy replay.mp4 --anchor anchor.npy --chunk 5
```

接入补丁已通过指定版本的 `git apply --check`。部署前在目标环境联调说话、倾听、切人、连续打断及重置后首帧。
