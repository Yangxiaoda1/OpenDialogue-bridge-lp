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
These pretrained assets are fetched separately. The audio CLI uses an existing
[Openva-Dialogue-GPT-Live](https://github.com/Aent-8/Openva-Dialogue-GPT-Live)
checkout with DyStream and Wav2Vec2 weights. No source videos are included.
