# OpenDialogue · 实时数字人对话

用一张参考图和麦克风，与数字人进行语音对话。网页支持边听边说、插话和手动打断。推荐使用模式 2。

| 启动参数 | 对话与视频生成 | 状态 |
|---|---|---|
| `--mode 1` | GPT-Live → DyStream → LIA | 原版渲染，默认关闭倾听增强 |
| `--mode 2` | GPT-Live → DyStream → Bridge → LivePortrait | Joint 20K，默认开启 RGLA 1500 倾听增强 |
| `--mode 3` | Paraformer + Silero VAD → LLM → VoxCPM2 → DyStream + LIA | 已接入，默认开启 RGLA 1500，可选 HD-LIA |

```text
原版  Audio → DyStream → 512 维动作 → LIA → 视频
新版  Audio → DyStream → 512 维动作 → Bridge → 69 维动作 → LivePortrait → 视频
```

前两版共用 GPT-Live、音频生成、DyStream 主干和 WebRTC。第二版在你说话时减少数字人跟着张嘴的情况，数字人回复或空闲时关闭倾听适配器。

三版共用网页、麦克风和打断控制。模式 3 使用独立的文本模型和本地语音合成，无需 GPT-Live 权限。

## 安装

使用 Linux、Python 3.12、NVIDIA GPU 和 FFmpeg，先安装与 GPU 匹配的 CUDA 版 PyTorch 和 torchvision。对话代码已内置，无需另下 OpenVA 源码或打补丁。以下命令在本仓库根目录运行。仅使用前两版按下方安装。要运行模式 3 或全部三版，请直接按 [级联安装指南](CASCADE.md) 安装。

```bash
python -m pip install -r requirements-realtime.txt
python -m pip install -e .
python dialogue/scripts/setup_weights.py download
```

模式 2 还需要 [Joint 20K 和倾听权重](https://huggingface.co/yangxiaoda/OpenDialogue-bridge-lp)，默认放在仓库旁边的 `hf/` 目录。已下载时跳过第一条命令。首次加载 LIA 还会下载 VGG16。

```bash
hf download yangxiaoda/OpenDialogue-bridge-lp bridge_lp_joint_step20000.pt step_001500.pt --local-dir ../hf
python -m bridge_lp.weights --download --listener
```

## 开始对话

复制 `.env.example` 为 `.env`。模式 1 和 2 填写 `GPT_LIVE_API_KEY` 和服务地址 `GPT_LIVE_BASE_URL`。需要支持 `gpt-live-1.1` 和 `/v1/live/sessions` 协议的服务权限。只有普通聊天 API 权限可能无法连接。

```bash
# 先检查本地环境，可不填密钥
python realtime.py --mode 2 --image portrait.jpg --check

# 按已安装的模式选一条运行
python realtime.py --mode 1 --image portrait.jpg
python realtime.py --mode 2 --image portrait.jpg
python realtime.py --mode 3 --image portrait.jpg
```

模式 3 在 `.env` 中设置 `PIPECAT_LLM_BASE_URL`、`PIPECAT_LLM_MODEL`、`PIPECAT_LLM_API_KEY` 和已授权的音色参考文件 `VOXCPM2_PROMPT_WAV`。

打开 [本机对话页](http://127.0.0.1:7862)，等待模型就绪，点击“开始对话”并允许麦克风。每个服务同时支持一个会话。切换版本时重启服务。用 `--no-listener` 可关闭倾听增强，用 `--port` 可改端口。

远程部署需 HTTPS、访问控制和可达的 WebRTC UDP 端口。只转发网页的 TCP 端口无法保证音视频连通。模式 1 和 2 将麦克风音频发送到 GPT-Live。模式 3 在本地识别语音，向配置的 LLM 发送文本和对话历史。密钥只填在服务端。

## 离线生成视频

无需对话密钥。输出为 512×512、25 FPS 的 H.264/AAC 视频。已有裁好的头像时加 `--cropped`。

```bash
python -m bridge_lp.infer --image portrait.jpg --audio speech.wav --output result.mp4
python -m bridge_lp.infer --image portrait.jpg --audio speech.wav --listen --output listen.mp4
```

## 训练与实验结果

- [倾听对照](metrics/README.md#rgla-1500-倾听对照) 在 16 条回放中，较大开口帧从 859 减少到 254，头部移动也有减少。此包使用已有的 RGLA 1500 权重，训练脚本负责 Bridge 和 Joint。
- [训练指南](training/README.md) 提供数据处理、从零训练 Bridge、接着联合训练到 20K 的命令。也可用随包的 Bridge 2600 跳过第一阶段。
- [联合训练总表](panel_all.csv) 含 23 条视频、25 行结果，覆盖真实原片、DyStream、Bridge 2600 和 Joint 5K 至 110K。
- [早期 Bridge 对比表](comparison.csv) 含 7 条视频、71 行结果，覆盖 4.8M、137M 等方案。两张表的样本范围不同，请在各自表内比较。[分组表和指标说明](metrics/README.md)

## For AI Read

### 对话入口和部署

- 在源码目录安装并运行。入口 `realtime.py` 读取仓库根目录的 `.env`，已有进程环境变量优先。启动后工作目录为 `dialogue/`。原版与 Joint 分别选择 `dual_gpu_mic_realtime_ui_v8_playbuffer.render_worker` 与 `bridge_lp.worker.render_worker`。模式 3 通过 `cascade_runtime.py` 启动本地 TTS 并加载 ASR，以 `PipecatMSESession` 管理每次通话，复用 DyStream 队列与 WebRTC。参见 [级联实现与验证](CASCADE.md)。
- 三版默认单卡。用 `CUDA_VISIBLE_DEVICES=0,1 MOTION_GPU=0 RENDER_GPU=1` 将动作和渲染分到两张卡。实时默认 `DENOISING_STEPS=1`、`HOP_MS=200`、`FEATURE_LAG_FRAMES=1`、`PIPE_FRAME_STRIDE=1`、`WEBRTC_AUDIO_SYNC_DELAY_MS=80`。模式 1 加 `--listener` 也可启用倾听适配器，需要 `step_001500.pt`。
- 服务入口在 `dialogue/gptlive_webrtc_server.py`。网页请求 `POST /api/offer`，通过 WebRTC 上传麦克风并接收 H.264 和 Opus，支持数据通道或 `POST /api/interrupt` 打断。新会话会关闭旧会话。用 `GET /health` 检查 `status`、`frame_ready`、`workers`、`renderer`、`rgla` 及连通后的 `dialog_session.ready`。预热时返回 503。默认关闭会话日志文件和截图。
- 服务器默认仅监听 127.0.0.1。远程部署时在受保护的 HTTPS 反代后使用 `--host`。默认直连保留网卡地址。需要中继时检查 `dialogue/tools/webrtc_udp_relay.py`，设置 `WEBRTC_LOCAL_IP` 为 GPU 机可用网卡地址、`WEBRTC_PUBLIC_IP` 为浏览器可达的地址、`WEBRTC_UDP_RELAY_URL` 为内部中继控制地址。中继控制端口仅供内网访问。部署方需配置网络和访问控制。
- GPT-Live 使用 24 kHz PCM16 收发，动作由 16 kHz 音频驱动。保留可选 MeanVC2 接口，默认关闭，启用需另备 MeanVC2 代码、权重、torchaudio 和已授权的音色特征。常规运行无需这些文件。

### 倾听适配

- 内置版本由 `realtime.py` 设置 `OPENVA_BRIDGE_LP` 和 `OPENVA_RGLA`。仅在迁移外部旧宿主时才需要用 `git apply --check` 检查并依次应用 `integration/gptlive.patch` 和 `integration/listener.patch`。已应用第一份的旧用户只应用第二份。勿与旧常开入口 `OPENVA_LISTENER_STEP1500` 混用。
- 先折叠 EMA，再用宿主 `research/listener/step1500/openva1500` 的加载器校验基座与 `step_001500.pt`，最后捕获 CUDA Graph。rank 8 旁路只修改 `audio_other_proj`。用 `RGLA_CKPT` 指定权重路径。不得把适配器合并到原权重。
- `ENGINE_LISTENER_AUDIO=1` 允许宿主把用户音频送到 `samples_other`。检查用户讲话时日志是否出现 `mode=USER_SPEAKING` 且 `other_rms` 非零。RoleGate 按采样数排队，每个输出帧消费 640 个采样点，按帧首采样对应的角色选择旁路。切换到回复时保留原有动作历史。打断时清除未消费的角色，保留的滞后帧按空闲处理。
- 相同输入、相同历史和相同噪声下，回复可绕过适配器。连续对话中两组此前的倾听历史不同，回复动作可能不同。离线 `--listen` 采用实验的 50 帧预热和 20 帧开场锚定，原声保留在 MP4 中。线上沿用宿主的麦克风稳压和开场流程。
- 试验数据见 [listener.csv](metrics/listener.csv) 与 [listener_checks.csv](metrics/listener_checks.csv)。两版均已在 B300 上使用本地模拟 GPT-Live 服务和真实 WebRTC 客户端测试两轮声音与画面、打断和继续回复。Chromium 已在本机回环测试。真实云端授权和公网 UDP 仍须在目标环境联调。

### 上游与权重

- 内置运行代码基于 Openva-Dialogue-GPT-Live `519d81edbe88bb1a2e53c13ec9413c11ddbd7186`。离线推理和训练默认读取 `dialogue/app.py`，可用 `DYSTREAM_ROOT` 指向兼容的外部代码。实时入口始终使用内置代码。请查阅 [第三方说明](THIRD_PARTY.md)。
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
(cd dialogue && python -m unittest discover -s tests -v)
python -m bridge_lp.replay crop.png motion.npy replay.mp4 --anchor anchor.npy --chunk 5
```

本地双轮测试用两个终端。先指定专用的模拟地址和测试密钥，等网页显示就绪后，在第二个终端传入一段至少两秒、开头有人说话的音频。测试会占用该服务的会话。两个模式分别启动验证。

```bash
# 终端 1，测试用独立环境，禁用真实云端和代理
GPT_LIVE_BASE_URL=http://127.0.0.1:18171/v1 GPT_LIVE_API_KEY=loopback-test \
HTTPS_PROXY= https_proxy= GPT_LIVE_PROXY_URL= NO_PROXY=127.0.0.1 \
python realtime.py --env /dev/null --mode 2 --image portrait.jpg

# 终端 2，验证双方声音、画面变化、打断和下一轮
python scripts/loopback.py speech.wav
```
