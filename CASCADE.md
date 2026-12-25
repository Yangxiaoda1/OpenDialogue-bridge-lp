# 模式 3 · 级联语音对话

CPU Paraformer 流式识别和 Silero VAD 共同处理麦克风输入，文字进入兼容 OpenAI Chat Completions 的 LLM。VoxCPM2 在本地按句合成语音，DyStream 用合成语音驱动数字人。浏览器通过 WebRTC 接收音视频，支持插话和手动打断。

## 安装三版共用的环境

在 Linux、Python 3.12 和 NVIDIA GPU 上运行。先安装带 H.264 和 AAC 的 FFmpeg、系统图形库及相互匹配的 CUDA 版 PyTorch、torchvision、torchaudio。精简版 Ubuntu 镜像还需检查 `libegl1`、`libgles2` 和 `libgl1`。从仓库根目录执行。

```bash
python -m pip install -r requirements-cascade.txt
python -m pip install -e .
python dialogue/scripts/setup_weights.py download
python dialogue/scripts/setup_cascade.py
hf download yangxiaoda/OpenDialogue-bridge-lp step_001500.pt --local-dir ../hf
```

仅运行模式 3 时无需 Joint 20K 和 LivePortrait。也要运行模式 2 时，按 [主说明](README.md#安装) 另下对应权重。模式 3 使用 MediaPipe 0.10.35 和 protobuf 5。已安装模式 1、2 的旧环境时，建议新建环境，避免与旧版 MediaPipe 的 protobuf 依赖冲突。

建议单独为 VoxCPM2 准备 Python 环境，先安装对应的 CUDA PyTorch 和 torchaudio，再执行以下命令。将示例路径换成实际路径。

```bash
/path/to/tts-venv/bin/python -m pip install -r requirements-voxcpm.txt
```

## 配置与运行

复制 `.env.example` 为 `.env`，已有配置时只补充缺项。LLM 需要流式 Chat Completions。首次建立通话时服务会发出一次极短的 LLM 预热请求，使用收费端点可能产生费用。配置自己的本地模型服务即可在内网运行。即使本地端点不校验密钥，也要给客户端设置一个非空占位值。

```dotenv
PIPECAT_LLM_BASE_URL=http://127.0.0.1:8000/v1
PIPECAT_LLM_MODEL=your-served-model
PIPECAT_LLM_API_KEY=local-only
VOXCPM2_PROMPT_WAV=/absolute/path/to/authorized.wav
VOXCPM_PYTHON=/path/to/tts-venv/bin/python
```

使用同一 Python 环境时省略 `VOXCPM_PYTHON`。请使用有授权的清晰人声 WAV。启动器会在本机 8770 端口启动官方 VoxCPM2，退出时一并关闭。已有兼容的本机语音服务可直接设置 `PIPECAT_TTS_BRIDGE_URI=ws://127.0.0.1:8770`，此时无需在本机再次安装 TTS 和下载其权重，可以使用 `setup_cascade.py --asr-only`。

```bash
python realtime.py --mode 3 --image portrait.jpg --check
python realtime.py --mode 3 --image portrait.jpg
```

`--check` 检查文件和导入，不请求 LLM。打开 [本机对话页](http://127.0.0.1:7862)，等模型就绪后点击开始。服务只接待一个会话。通过 `/health` 核验 `dialog_backend=custom_cascade`、`rgla=true` 和 `frame_ready=true`。建立会话后再检查 `dialog_session.ready`。只做内网部署时不要向外开放 TTS 端口。

## 倾听和渲染

- 默认启用 `step_001500.pt`。只在用户说话期间调整对方音频分支，空闲和回复时旁路。使用 `--no-listener` 对照。
- 默认使用官方 LIA。如有已获授权的 HD-LIA，可在 `.env` 中设置 `OPENVA_HD_LIA_CKPT=/absolute/path/to/step_120200.pt`。仅模式 3 读取此开关。加载器在缓存谱归一化权重前严格校验并覆盖 227 个生成器张量，错误时终止加载。未附带 HD-LIA。
- 动作与渲染共用前两版的工作进程。模式 3 启用选择性放置动作模型、参考编码器卸载、谱归一化缓存及中间张量释放。上游的显存和延迟数字不能直接用于本仓库。
- 同一实例复用 ASR 模型和 TTS 服务。每次新通话重新创建 Pipecat 会话，独立维护识别缓存、LLM 上下文及 TTS 请求。自定义语音服务需支持上游的 health、synthesize、cancel 和释放上下文协议。

## 复核

```bash
python -m unittest discover -s tests -v
(cd dialogue && python -m unittest discover -s tests -v)
(cd dialogue && python -m unittest discover -s cascade_tests -v)
```

B300 内部试验使用官方 Paraformer 示例音频模拟麦克风、本地 Qwen2.5-0.5B-Instruct、合成参考音色、官方 VoxCPM2 和原版 LIA。Chromium 完成三轮，第一轮手动打断，后两轮收到有声回复。约 42.45 秒解码 1,053 帧，包含重复帧。该结果用于核实连通性，未评价对话质量、真实云端、HD-LIA、公网延迟或消费卡显存。测试使用现有 GPU 环境加隔离依赖，未从空环境安装整套依赖。

[集成参考](https://github.com/XinchengSun/closed-avatar-eval-kit/blob/main/docs/OPENVA_CASCADE_RGLA_HDLIA_INTEGRATION_README.md) · [上游固定版本](https://github.com/XinchengSun/OpenVA-Dialogue/tree/6c6d96629ec2081c0d7ceb3de25ffa8d4fd825cf) · [第三方说明](THIRD_PARTY.md)
