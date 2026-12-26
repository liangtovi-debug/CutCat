"""FFmpeg setup. Keep unexpected backend diagnostics and paths out of labels."""

CHECK_ERRORS = {
    'Choose two different tools from the same installation.':
        '请选择同一套安装中的两个不同程序。',
    'Choose local executables for this computer and architecture.':
        '请选择适合本机系统和处理器架构的本地可执行文件。',
    'The tools or their folder have unsafe permissions or links.':
        '程序或所在目录的权限或链接不安全。请检查文件来源和访问权限。',
    'The tools or settings changed. Check them again.':
        '程序或设置已变更，请重新检测。',
    'Confirm that you trust both programs before running them.':
        '运行前，请确认这两个程序都来自可信来源。',
    'Cannot update FFmpeg settings. Check file ownership and permissions.':
        '无法更新 FFmpeg 设置，请检查文件所有者及访问权限。',
    'A complete local FFmpeg pair was not found.':
        '未找到配套的本地 ffmpeg 和 ffprobe。',
    'External FFmpeg environment overrides are active. Remove both overrides and restart before switching tools.':
        '外部环境变量已指定 FFmpeg。切换工具前，请先移除这两个变量并重启应用。',
    'Choose matching ffmpeg and ffprobe releases (6 through 9).':
        '请选择版本一致的 ffmpeg 和 ffprobe，支持第 6 至第 9 版。',
    'Required FFmpeg components are missing.':
        'FFmpeg 缺少必要组件。',
    'The local H.264 encode, probe or decode check failed.':
        '本地 H.264 编码、探测或解码测试失败。',
    'The media tool check timed out.':
        '媒体工具检测超时。',
    'Could not read the local FFmpeg capability inventory.':
        '无法读取本机 FFmpeg 的组件列表。',
}

ZH_CN = {
    **CHECK_ERRORS,
    'Finding local programs…': '正在查找本地程序…',
    'Check and save': '检测并保存',
    'Restore automatic detection': '恢复自动查找',
    'Trust and run both programs': '信任并运行这两个程序',
    'Program paths and SHA-256': '程序路径和 SHA-256',
    'No checks have run yet.': '尚未运行检测。',
    'Re-check tests the current configuration. To use edited paths, choose Check and save.':
        '「重新检测」测试当前配置。如需使用修改后的路径，请选择「检测并保存」。',
    'Select both programs from one installation, or use automatic detection for existing CutCat or Homebrew tools.':
        '请选择同一套安装中的两个程序，或自动查找已有的剪辑猫或 Homebrew 工具。',
    'Choose ffmpeg.exe and ffprobe.exe from the same installation.':
        '请选择同一套安装中的 ffmpeg.exe 和 ffprobe.exe。',
    'Programs edited. Settings unchanged.': '路径已编辑，设置尚未更改。',
    'Checking paths and file identities…': '正在检查路径及文件身份…',
    'Pause playback and wait for tasks in all tabs to finish.': '请暂停播放，等待所有标签页的任务结束。',
    'The project or active task changed. Settings unchanged.':
        '工程或运行中的任务已变更，设置保持不变。',
    'Run a local encode and decode test?': '运行本地编解码测试吗？',
    'These programs can access your files and the network. Run them only if you trust their source. SHA-256 identifies the files but cannot prove their origin.':
        '这两个程序可以访问文件和网络。仅在信任其来源时运行。SHA-256 可核对文件内容，无法证明来源可信。',
    'If the check passes, save these custom paths.': '检测通过后会保存这两个自定义路径。',
    'If the check passes, replace the custom selection with this automatically detected pair.':
        '检测通过后，会用自动找到的这对程序替换自定义选择。',
    'This check will not change your settings.': '本次检测不会修改设置。',
    'Resolved path': '实际路径',
    'Running both programs on a short, silent test clip…': '正在运行这两个程序，测试一段无声短片…',
    'Check canceled. Settings unchanged.': '已取消检测，设置保持不变。',
    'Could not verify both programs. Check the paths and permissions.':
        '无法验证这两个程序。请检查路径和访问权限。',
    'Settings unchanged.': '设置保持不变。',
    'Missing required components': '缺少的必要组件',
    'Optional components reported by FFmpeg': 'FFmpeg 报告的可选组件',
    'The H.264 test passed. Choose Check and save to use these programs.':
        'H.264 检测通过。请选择「检测并保存」以启用这两个程序。',
    'H.264 test passed. Automatic detection restored.': 'H.264 检测通过，已恢复自动查找。',
    'H.264 test passed. Custom paths saved.': 'H.264 检测通过，已保存自定义路径。',
    'Current tools passed the H.264 test.': '当前工具通过了 H.264 检测。',
}
