# Third-party components

The inference modules and camera utilities under `bridge_lp/liveportrait/` come from
[KlingTeam/LivePortrait](https://github.com/KlingTeam/LivePortrait/tree/9b294b3d0536135442ea73cb01e6cb3ca7029dd3)
at commit `9b294b3d0536135442ea73cb01e6cb3ca7029dd3`.
Copyright 2024 Kuaishou Visual Generation and Interaction Center.
The [MIT license](bridge_lp/liveportrait/LICENSE) is included.

The official appearance and motion extractor weights are obtained from
[KlingTeam/LivePortrait on Hugging Face](https://huggingface.co/KlingTeam/LivePortrait/tree/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/base_models).
The release checkpoint in the sibling `hf/` directory contains the internal Joint 20K Bridge, Warping Network, and SPADE Generator weights.
The host provides DyStream and its reference encoder. Their respective terms apply.

Training also uses the upstream LivePortrait warping and generator checkpoints,
[MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker),
[facenet-pytorch VGGFace2](https://github.com/timesler/facenet-pytorch),
[LPIPS](https://github.com/richzhang/PerceptualSimilarity) and torchvision VGG16.
These pretrained assets are fetched separately. The offline CLI and real-time modes use an embedded subset of
[Openva-Dialogue-GPT-Live](https://github.com/Aent-8/Openva-Dialogue-GPT-Live)
at revision `519d81edbe88bb1a2e53c13ec9413c11ddbd7186`, modified for renderer selection,
role-gated listening and direct WebRTC. See the [inherited notices](dialogue/THIRD_PARTY_NOTICES.md)
and [license status](dialogue/LICENSE_STATUS.md). DyStream and Wav2Vec2 weights are
downloaded from their original sources. No reference photos or recordings are included.
The real-time modes also use [aiortc](https://github.com/aiortc/aiortc)
and [Silero VAD](https://github.com/snakers4/silero-vad). Voice conversion via
[MeanVC2](https://github.com/ASLP-lab/MeanVC2) is optional and requires separate assets.

## Listener adaptation

The optional RGLA integration uses the loader in the pinned host's
[research/listener/step1500](https://github.com/Aent-8/Openva-Dialogue-GPT-Live/tree/519d81edbe88bb1a2e53c13ec9413c11ddbd7186/research/listener/step1500).
The original [step_001500.pt](https://github.com/XinchengSun/closed-avatar-eval-kit/tree/main/ours_listener_lora1500)
is attributed to the OpenVA listener project. Its SHA256 is
`c6e9d2e7cc82ff84a419d78d0c7ae85d56adb2540f147de24e5ec44209afc466`.
See [training data](https://huggingface.co/datasets/xinxin713/openva-listener-494)
and the [host license status](https://github.com/Aent-8/Openva-Dialogue-GPT-Live/blob/519d81edbe88bb1a2e53c13ec9413c11ddbd7186/LICENSE_STATUS.md).
This integration does not grant additional rights to upstream code, models or media.

## OpenVA cascade

Mode 3 adapts the custom cascade files under `dialogue/pipecat_dystream/`,
the official VoxCPM2 backend in `dialogue/voice_service/`, inference memory
helpers, tracing, the 20786 preset and selected tests from
[XinchengSun/OpenVA-Dialogue](https://github.com/XinchengSun/OpenVA-Dialogue/tree/6c6d96629ec2081c0d7ceb3de25ffa8d4fd825cf).
The shared WebRTC transport, role gate, optional HD-LIA loader and launch
lifecycle are integrated here. See the upstream
[license status](https://github.com/XinchengSun/OpenVA-Dialogue/blob/6c6d96629ec2081c0d7ceb3de25ffa8d4fd825cf/LICENSE_STATUS.md).
Mode 3 uses [Pipecat](https://github.com/pipecat-ai/pipecat),
[FunASR](https://github.com/modelscope/FunASR),
[Paraformer](https://huggingface.co/funasr/paraformer-zh-streaming/tree/609a2e83fe06c4db306c117e908b7bccbfade6f6)
and [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2/tree/32279effe8c19989596f05d353d1447f51d9e915).
These upstream speech models are downloaded separately. Users supply their own
authorized voice reference and LLM access. HD-LIA is optional and not distributed.
