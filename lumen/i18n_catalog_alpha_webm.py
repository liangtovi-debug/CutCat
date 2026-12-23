"""Single-clip VP9 portrait asset export."""
ERROR_ZH_CN = {
    'Select a video clip from a local file first.': '请先选中一个来自本地文件的视频片段。',
    'Transparent WebM requires even frame dimensions.': '透明 WebM 的画面宽高必须是偶数。',
    'Choose a .webm filename for the transparent portrait.': '请为透明人像选择以 .webm 结尾的文件名。',
    'Transparent WebM requires FFmpeg with the libvpx-vp9 encoder and decoder.': '导出透明 WebM 需要支持 libvpx-vp9 编解码的 FFmpeg。',
    'VP9 transparency verification failed. No file was saved.': 'VP9 透明度校验失败，未生成输出文件。',
}
ZH_CN = {
    **ERROR_ZH_CN,
    'Export selected portrait (transparent WebM)…': '导出所选人像（透明 WebM）…',
    'Finish or cancel the current task before exporting a portrait.': '请先完成或取消当前任务，再导出人像。',
    'Export portrait with automatic cutout · no audio, background or timeline effects': '自动抠像导出人像 · 不含声音、背景和时间线特效',
    'Transparent VP9 video (*.webm)': '透明 VP9 视频 (*.webm)',
    'Exported transparent portrait to {path}': '透明人像已导出至 {path}',
    'Exporting transparent portrait…': '正在导出透明人像…',
}
