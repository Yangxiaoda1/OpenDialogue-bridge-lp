# 如何读实验表

[联合训练总表](../panel_all.csv) 按版本汇总 23 条音频驱动视频，真实原片排第一，DyStream 排第二。每个版本共计 5,567 帧。Joint 20000 是交付权重。表中的 20K 表示联合训练步数，在 Bridge 2600 基础上重新计步。

| 文件 | 范围 |
|---|---|
| [panel_replay.csv](panel_replay.csv) | 原有 7 条回放 |
| [panel_hq.csv](panel_hq.csv) | HQ 验证集里 16 条 245 帧视频，按种子 2600 抽取 |
| [panel_rec.csv](panel_rec.csv) | 7 条真实动作重建，输入来自视频，单独评估 |
| [comparison.csv](../comparison.csv) | 较早的 Bridge 扫描，7 条回放，沿用当时的对齐与统计方式 |

同一组的音频驱动对比复用 DyStream 预测动作。HQ 组用 10 步采样。早期表与联合表对截帧、统计范围的处理有差异，不宜跨表对分数做差。

- 高低方向按列头箭头。开口和眼睛百分比对照原片 100%，开口只统计幅度有效的视频。闭唇误张用帧数统计。
- 综合分只用 PSNR 和 SSIM。逐条计算 `50 × (clip(PSNR / 40, 0, 1) + clip(SSIM, 0, 1))`，再取视频平均。FineVQ、LPIPS 和 SyncNet 各自独立。
- SyncNet 的 C 为置信度，D 为距离，偏移取绝对值。早期表对应 `lse_c`、`lse_d`、`abs_offset_ms`。
- 读唇 WER 使用 Whisper small 转写原声作为参考，Auto-AVSR 英文模型只看嘴部，按总词错误数除以总参考词数。原片也有识别误差。它反映自动读唇差距，不能单独判断音画同步。
- CSV 是已完成实验的汇总快照。随包训练验证计算动作、速度、PSNR 和 LPIPS。重跑整个历史表还需要原评测片段、所有历史权重和独立的第三方评测环境。
