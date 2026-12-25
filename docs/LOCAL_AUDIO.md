# 在素材库中拆分或降噪

选中一个含原声的本地片段，打开音频面板中的「拆分或降噪…」。处理的是该片段的源区间，跟随片段速度，在增益、混音和音效之前读取容器的**首条音频流**。即使容器把其他语言标为默认，也仍然读取第一条。暂时没有手动选流器。单次上限 10 分钟。

结果以 48 kHz 双声道浮点 WAV 加入素材库。原片段和时间线保持不变。双轨同时加入，撤销一次会移除本次加入的工程引用，重做可恢复。不要删除工程仍引用的缓存。换电脑前请用工程归档收集素材。

| 选项 | 听到的内容 | 注意事项 |
|---|---|---|
| 中置频段与剩余声音 | 依据左右相似性和频率估算中置信号，再以输入减去估算值 | 不识别说话人。居中的非人声也会进入第一轨 |
| Mid / Side | 左右声道的半和，以及反相配对的半差 | 两轨按原电平叠加可还原输入。单声道内容的差轨可能静音 |
| FFT 降噪 | 高通、频谱降噪和动态处理 | 会改变音色及电平。处理前自动校验滤镜时延 |
| Demucs | 由指定模型估算人声与其他声音 | 需明确选定可信的本地程序及匹配的单文件权重，并确认运行 |
| RNNoise | 用指定语音模型降低噪声 | 需要本机 FFmpeg 支持相应滤镜及可信模型 |

分离出的单轨峰值可能超过 0 dBFS。先看电平表，再决定增益，避免直接导出过载。两轨同时混入前请留意时间线上的原声，避免重复叠加。程序不会自动下载安装这些语音模型。校验和只能帮助检查完整性，不能证明提供者可信。外部程序可能读取所选音频，程序的离线选项也不能代替操作系统沙箱。

缓存文件复用前核验完整 SHA-256 和文件身份。若出现冲突、可用空间不足或源文件发生变化，先确认原件及工程引用，再检查缓存目录。处理取消或失败时，只清理本次能确认所有权的文件。遇到中途改写或外部程序留下的未知文件，临时目录可能会保留，请勿盲目删除。

## Split or denoise audio

Select a clip with local source audio. **Split or denoise…** reads the first audio stream at clip speed before gain and effects. It adds 48 kHz stereo float WAVs to the library in one undoable edit, leaving the timeline alone. Check individual peaks before mixing. The center-band estimate can include any centered sound. Mid/Side splits stereo sum and difference. Neither method identifies a voice. FFT reduces noise. Demucs and RNNoise require trusted, explicitly selected local files. Inspect third-party programs and weights before use.

## 操作参考

[Premiere 的声道映射](https://helpx.adobe.com/premiere/desktop/add-audio-effects/advanced-audio-techniques/audio-channel-mapping.html)介绍了如何把源声道映射到剪辑。这里仅固定读取首条音频流。[DaVinci Resolve Studio](https://www.blackmagicdesign.com/products/davinciresolve/studio)将基于 AI 的人声隔离作为单独能力。剪辑猫的无模型估算没有这项识别能力。
