"""Preview meter, audio presets and precise controls."""
from .audio_presets import AUDIO_PRESETS

ZH_CN = {
    'Export LUT': '导出 LUT',
    'Decoded preview sample peaks · dBFS · before device volume': '预览左右声道采样峰值 · dBFS · 不受设备音量影响',
    'Original audio · no preset': '原音 · 不使用预设',
    'The mix changed. Reopen the mixer to edit the current tracks.': '混音设置或轨道已变化，请重新打开混音台。',
    'Drag color bias. Hold Shift for fine control. Use the master ring for luminance. Double-click to reset.':
        '拖动调整偏色，按住 Shift 精调。用主控环调整亮度，双击重置。',
    'Input 0–1 · Output {lo:g}–{hi:g}': '输入 0–1 · 输出 {lo:g}–{hi:g}',
    'Drag points. Double-click adds; right-click or Delete removes interior points. Endpoints stay at x=0/1. The 0–1 tonal range is enlarged for precision; out-of-range points expand the view.':
        '可拖动控制点，双击添加，右键或 Delete 删除内部点。端点横坐标固定。0–1 范围放大显示，松开后自动扩展视图。',
    **{label: zh for label, zh, filters in AUDIO_PRESETS.values()},
}
