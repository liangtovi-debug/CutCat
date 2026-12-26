"""Audio channel strips and submixes."""
ZH_CN = {
    'Split or denoise…': '拆分或降噪…',
    'Split or denoise audio': '音频拆分与降噪',
    'Split the center band or stereo channels, reduce noise or choose a local model. Add WAVs to the library without changing the timeline.':
        '提取中置频段、拆分立体声、降噪或选用本地模型。生成 WAV 加入素材库，保留原时间线。',
    'Center band + residual · spectral estimate, no model': '中置频段与剩余声音 · 频谱估算，无需模型',
    'FFT noise reduction · no model': 'FFT 频谱降噪 · 无需模型',
    'Mid / Side · stereo sum and difference, no model': 'Mid / Side · 立体声和差拆分，无需模型',
    'Demucs · estimate vocals and backing with a local model':
        'Demucs · 本地模型估算人声与伴奏',
    'RNNoise · reduce speech noise with a local model': 'RNNoise · 本地模型语音降噪',
    'Use the first audio stream at clip speed, before gain and effects.\nUp to 10 minutes. Add stereo 48 kHz WAVs to the library only.\n\nCenter band and Mid / Side do not isolate vocals.\nThey also pick up other sounds in the center.\nStems can exceed 0 dBFS. Check gain before mixing.\n\nDemucs and RNNoise require trusted local files.':
        '按片段速度读取首条音频流，不含增益和效果。\n最长 10 分钟，仅将 48 kHz 立体声 WAV 加入素材库。\n\n中置频段和 Mid / Side 无法分辨人声，\n位于声场中央的其他声音也会被提取。\n分轨峰值可能超过 0 dBFS，混音前请检查增益。\n\nDemucs 和 RNNoise 需要可信的本地文件。',
    'Run Demucs with this model and extracted audio? Only use a trusted program and trusted weights. Both can run code. CutCat cannot prevent a third-party program from using the network.':
        '要用所选模型和提取的音频运行 Demucs 吗？请只使用可信的程序和权重，两者均可能执行代码。剪辑猫无法阻止第三方程序联网。',
    'Load the selected RNNoise model in FFmpeg? Only use a trusted model. CutCat has not verified its origin.':
        '要在 FFmpeg 中加载所选的 RNNoise 模型吗？请只使用可信的模型。剪辑猫尚未验证其来源。',
    'Center band (estimate)': '中置频段（估算）',
    'Residual': '剩余声音',
    'Demucs vocal estimate': 'Demucs 人声（估算）',
    'Demucs backing estimate': 'Demucs 伴奏（估算）',
    'RNNoise denoised audio': 'RNNoise 降噪音频',
    'FFT denoised audio': 'FFT 降噪音频',
    'Selected audio, model or executable changed. Select it again.':
        '选定的音频、模型或程序已更改，请重新选择。',
    'Local audio processing returned invalid samples or timing.':
        '本地处理结果的采样或时长不正确。',
    'Not enough disk space for local audio processing.': '磁盘空间不足，无法在本地处理音频。',
    'Audio cache conflict. Existing files were left untouched.':
        '音频缓存存在冲突，已有文件未改动。',
    'Audio source or cache changed. Please try again.': '音频源文件或缓存已更改，请重试。',
    'Choose a local folder without links for the audio cache.':
        '请选择路径中不含链接的本地文件夹作为音频缓存目录。',
    'Not enough free space for the audio files.': '可用空间不足，无法保存音频文件。',
    'Could not store the audio files. Check storage and permissions.':
        '无法保存音频文件，请检查存储设备和写入权限。',
    'Choose a trusted local Demucs executable': '选择可信的本地 Demucs 可执行程序',
    'Choose a trusted Demucs checkpoint': '选择可信的 Demucs 模型文件',
    'Choose a local RNNoise model': '选择本地 RNNoise 降噪模型',
    'Mid channel': 'Mid 和声道',
    'Side channel': 'Side 差声道',
    'Select a trusted local file.': '请选择可信的本地文件。',
    'Local audio processing failed. Check the backend, model and file format.':
        '本地音频处理失败，请检查处理程序、模型和文件格式。',
    'Choose a Demucs checkpoint with its original filename.': '请选择保留原文件名的 Demucs 权重。',
    'Choose a valid Demucs checkpoint up to 512 MiB.': '请选择有效的 Demucs 权重，最大 512 MiB。',
    'Model checksum mismatch. Choose an intact checkpoint.': '模型校验失败，请选择完整的原始权重。',
    'Unknown audio processing mode.': '未知音频处理模式。',
    'Choose a clip with local source audio.': '请选择包含本地原声的片段。',
    'Choose an audible clip up to ten minutes long.': '请选择包含声音、时长不超过十分钟的片段。',
    'Choose a valid local RNNoise model up to 16 MiB.': '请选择有效的本地 RNNoise 模型，最大 16 MiB。',
    'Local audio processing returned incomplete stems.': '本地音频处理未生成完整的分轨文件。',
    'Mixer channel': '轨道或总线',
    'Video {track} · embedded audio': '视频 {track} · 原声',
    'Master bus': '主输出',
    'Dialogue bus': '对白总线',
    'Music bus': '配乐总线',
    'Effects bus': '音效总线',
    'Output bus': '输出到',
    'Input trim': '通道输入增益',
    'Stereo pan · L / R': '左右声像 · 左负右正',
    'Bass · 100 Hz': '低频 · 100 Hz',
    'Mid · 1 kHz': '中频 · 1 kHz',
    'Treble · 8 kHz': '高频 · 8 kHz',
    'Compressor threshold': '压缩阈值',
    'Ratio · 1 bypasses': '压缩比 · 1 为关闭',
    'Enable peak limiter': '启用峰值限幅器',
    'Peak ceiling': '峰值上限',
    'Reset this channel': '重置当前通道',
}
