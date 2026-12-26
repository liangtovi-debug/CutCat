"""Simplified Chinese for the optional, session-only local beat analyzer."""
ERRORS = {
    'An audio source no longer matches its recorded stream types.': '音频源的音视频流类型与工程记录不符，请重新链接原始素材。',
    'Enhanced beat analysis requires one selected local audio file.': '增强节拍分析需要先选中一份本地音频。',
    'The selected track changed. Select it again and regenerate the draft.': '所选音轨已变化，请重新选择并生成草稿。',
    'Enhanced analysis failed. Check the licensed folder and audio, or select the built-in detector.': '增强分析失败，请检查获许可的模块目录和音频，或改用内置检测。',
    'No reliable measured impacts. Select another soundtrack or choose the built-in detector.': '没有检测到可靠的节拍起音，请更换配乐或改用内置检测。',
    'The measured cuts cannot fill the requested length. Choose a shorter duration or different shots.': '按实测节拍切镜无法达到指定时长，请缩短时长或更换镜头。',
    'The selected track is too large for verified local analysis (512 MiB).': '所选音轨超出本地校验分析的大小上限（512 MiB）。',
}
ZH_CN = {
    **ERRORS,
    'One-click movie beat detection…': '一键成片节拍检测…',
    'Using built-in beat detection.': '正在使用内置节拍检测。',
    'The audio file must be at most 512 MiB. Only the first 120 seconds are analyzed.':
        '音频文件不能超过 512 MiB，只分析前 120 秒。',
    'Rhythm evidence could not be verified. No pictures were sent.':
        '节奏数据无法验证，未发送图片。',
    'Enhanced beat detection selected for this window.': '当前窗口已选用增强节拍检测。',
    'Cannot verify this folder. Select the licensed release folder containing controllers.':
        '无法验证该文件夹，请选择含有 controllers 的授权版本目录。',
    'The local image server will also receive calculated beat, section and sampled image difference values. No audio or filenames are sent.':
        '本地图像服务还会收到计算出的节拍、乐段及取样画面差异数值。不会发送音频或文件名。',
    'Enhanced beats for Quick assembly and Local vision. Right-click to change detection.':
        '快速拼接和本地视觉已启用增强节拍检测。右键可更改检测方式。',
    'Right-click to choose beat detection.': '右键可选择节拍检测方式。',
    'Choose the licensed local Kadian V9 folder containing controllers. Enabling it allows CutCat to run the verified beat modules locally.':
        '请选择已获许可且含有 controllers 的本地 Kadian V9 文件夹。启用后，剪辑猫可在本机运行通过校验的节拍模块。',
    'Quick assembly and Local vision use the first audio stream of one selected audio file. The video sound is muted. This analyzes rhythm, not emotions.':
        '快速拼接和本地视觉会使用所选单个音频文件的第一条音频流，并静音视频原声。此功能只分析节奏，不能识别情绪。',
    'If analysis fails or confidence is low, no draft is created. You can switch back to built-in detection.':
        '分析失败或置信度不足时不会生成草稿。你可以手动切回内置检测。',
    'This window only. API, text model, standard Agent and MCP keep their existing behavior.':
        '只对当前窗口生效。API、文字模型、常规智能体和 MCP 沿用原来的处理方式。',
    'Licensed beat module folder': '已获许可的节拍模块文件夹',
    'Use built-in detection': '改用内置检测',
    'Enable enhanced beats': '启用增强节拍检测',
    'Enable to verify the folder. Your current setting has not changed.': '点击启用时将验证文件夹，当前设置尚未更改。',
}
