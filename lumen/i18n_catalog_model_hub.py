"""Local model library. Never interpret a path or a vendor filename as markup."""
ZH_CN = {
    'Unknown': '未知',
    'Choose a safe local model folder.': '请选择安全的本地模型文件夹。',
    'The model folder changed or disconnected.': '模型文件夹已更改或磁盘已断开连接。',
    'Choose a regular model file of a supported size and type.': '请选择类型和大小符合要求的普通模型文件。',
    'The model file changed during transfer.': '传输过程中模型文件发生了变化。',
    'This model did not match the pinned release.': '文件与选定的官方版本不符，请核对型号和文件完整性。',
    'The destination already exists. Nothing was replaced.': '目标已存在，未替换任何文件。',
    'Not enough free space on the selected volume.': '所选磁盘可用空间不足，请改用其他磁盘。',
    'Could not store the model. Check storage and permissions.': '模型保存失败，请检查空间和文件夹权限。',
    'The model download failed or was blocked.': '模型下载失败或被拦截，请检查连接与文件来源。',
    'Model library': '模型库',
    'Choose folder…': '选择文件夹…',
    'Default folder': '默认目录',
    'Model destination': '模型保存位置',
    'Download model…': '下载模型…',
    'Import file…': '导入文件…',
    'Verify again': '重新校验',
    'Use for subtitles…': '用于自动字幕…',
    'Cancel task': '取消任务',
    'Choose a model library on a local or external disk': '在本机或外置磁盘上选择模型库',
    '{cpu} · {cores} cores · {ram} RAM · {free} free': '{cpu} · {cores} 核 · 内存 {ram} · 磁盘可用 {free}',
    'Folder unavailable or unsafe. Select a local folder.': '文件夹不可用或存在安全风险，请选择本地文件夹。',
    'Suggested file: {model}. External storage is supported.': '建议下载 {model}。可选择外置磁盘存放模型。',
    'Multilingual subtitles · {tier} · {size} MB · MIT\n'
    'ggerganov/whisper.cpp @ {revision} · Files only. No app or media is uploaded.':
        '多语言自动字幕 · {tier} · {size} MB · MIT\n'
        'ggerganov/whisper.cpp @ {revision} · 仅获取模型文件，不上传应用或素材。',
    'Verified at last check': '上次校验通过',
    'Present · verify before use': '已有文件，需先校验',
    'No verified copy here': '此处暂无已校验文件',
    'No subtitle model path selected': '尚未选择字幕模型路径',
    'Selected for subtitles · checked again before use': '已选作字幕模型，使用前将重新校验',
    'Another verified selection is configured': '已选择其他受校验保护的模型',
    'Manual subtitle path · unverified': '已手动指定字幕模型，未经校验',
    'Other files here: {count} · not checked': '同目录下还有 {count} 个未校验文件',
    'For a Windows x64 runtime and model, use the one-click installer in Settings.':
        '在 Windows x64 上，请通过设置中的一键下载入口获取配套运行库和模型。',
    'Manual whisper-cli path · not authenticated. Confirm trust separately before transcription.':
        '已手动指定 whisper-cli，程序身份未经认证。转写前需另行确认信任。',
    'No verified Mac runtime. To transcribe, select a trusted whisper-cli in Component Diagnostics.':
        '缺少已认证的 Mac 运行库。请在组件诊断中指定可信的 whisper-cli 后再转写。',
    'Import only · {size} · {types}\nIntended use: {purpose}': '仅支持导入 · {size} · {types}\n预期用途：{purpose}',
    'Unverified local files: {count}. License and compatibility unknown.':
        '本地未经校验的文件共 {count} 个，许可及兼容性未知。',
    'Storage only. No automatic configuration, execution or download.':
        '仅存放文件，不会自动配置、运行或下载此类模型。',
    'Choose a folder first. Only confirmed transfers remember it. Existing files are never replaced.':
        '请先选择文件夹。确认并成功传输后才会记住位置，不覆盖已有文件。',
    'Checking model files…': '正在检查模型文件…',
    'Managing local models…': '正在处理本地模型…',
    'Task canceled. Preferences unchanged.': '任务已取消，偏好设置未更改。',
    'Import this file?': '要导入此文件吗？',
    'Download this file from Hugging Face?': '要从 Hugging Face 下载此文件吗？',
    'Verify against the fixed MIT release. No runtime is installed.':
        '将与指定的 MIT 许可版本核验，不会安装运行库。',
    'Unverified file. Its license is unknown. Store only, without running it.':
        '文件未经校验，许可未知。仅存放文件，不执行。',
    '{action}\n{origin}\n\nSave {size} bytes to\n{path}\n\n{notice}\nRemember this library after success. Subtitle settings stay unchanged.':
        '{action}\n{origin}\n\n将 {size} 字节保存到\n{path}\n\n{notice}\n保存成功后记住模型库位置，保留原字幕设置。',
    'Saved and verified · {name}. Select “Use for subtitles” to configure.':
        '已保存并校验 {name}。如需配置，请选择“用于自动字幕”。',
    'Stored unverified · {name}. SHA-256: {sha}': '已存放 {name}，未经校验。SHA-256：{sha}',
    'File saved. The library location could not be remembered.': '文件已保存，但未能记住模型库位置。',
    'Size and SHA-256 matched. Runtime not tested.': '大小与 SHA-256 均匹配，未测试运行库。',
    'Change the automatic subtitle model?\n\nCurrent: {old}\nNew: {new}\n\n'
    'Only the model preference will change. No runtime will be trusted or started.':
        '要更改自动字幕模型吗？\n\n当前：{old}\n新模型：{new}\n\n'
        '仅更改模型设置，不会授信或运行任何程序。',
    'Subtitle model selected. A trusted runtime is still required.': '已选择字幕模型，仍需可信的运行库。',
}
