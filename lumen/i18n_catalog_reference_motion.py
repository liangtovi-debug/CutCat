"""Reference motion controls and bounded motion extraction diagnostics."""
ZH_CN = {
    'Reference motion': '参考运动',
    'Reference motion…': '提取或编辑参考运动…',
    'Motion keys': '运动关键帧',
    'Clear motion': '清除运动',
    'Apply imported motion to this target clip': '确认将导入的运动应用到这条目标片段',
    'Review the imported motion and confirm this is a different target clip.': '请检查导入的运动，确认当前目标片段与参考片不同后再勾选应用。',
    'Choose another local video. Read {count} frames at the project rate. Use 4–90 frames, up to five seconds, without cuts or rotation.':
        '请选择另一个本地视频，按工程帧率读取 {count} 帧。请选择 4–90 帧、最长 5 秒、无切镜或旋转的分镜。',
    'Reference start frame': '参考起始帧',
    'Extract from video…': '从视频提取…',
    'Select a separate reference video': '选择独立的参考视频',
    'Shot frame': '分镜内帧号',
    'X (%)': '水平偏移 (%)',
    'Y (%)': '垂直偏移 (%)',
    'Zoom (%)': '缩放 (%)',
    'Edit offsets as percentages of the target canvas (−50 to 50). Zoom ranges from 50 to 200%. Movement can expose frame edges.':
        '水平和垂直偏移按目标画布宽高的百分比填写，范围为 −50% 至 50%。缩放范围为 50% 至 200%。移动或缩小时可能露出画布边缘。',
    'Use motion': '采用运动',
    'Measuring reference motion…': '正在分析参考运动…',
    'No new motion was applied.': '未应用新的运动。',
    'Check shot frames, position and zoom values.': '请检查分镜帧号、偏移和缩放数值。',
    '{count} keys · at least {points} matched points · worst 90th percentile error {error:.2f} px':
        '{count} 个关键帧 · 每帧至少匹配 {points} 个点 · 各帧误差第 90 百分位的最大值 {error:.2f} 像素',
    'Use a target clip without existing motion, stabilization, opacity or transforms.':
        '请选择没有运动关键帧、防抖、不透明度调整或画面变换的目标片段。',
    'Choose a shot of 4–90 frames, up to five seconds, and start within the first minute.':
        '请选择 4–90 帧且不超过 5 秒的分镜，参考起点须在视频的第一分钟内。',
    'Choose a different reference video. The target already contains its own motion.':
        '目标素材已包含自身的运动，请使用不同的参考视频。',
    'Use a local video with square pixels, no rotation tag and enough frames.':
        '请选择帧数足够、像素为正方形且无旋转标记的本地视频。',
    'Reference or target changed. Please extract again.': '参考片或目标片已变化，请重新提取运动。',
    'No reliable global motion at reference frame {frame}. Try a shorter, textured shot without cuts or rotation.':
        '参考片第 {frame} 帧无法可靠估算全局运动。请缩短范围，选择纹理清晰且无切镜或旋转的镜头。',
    'No clear pan or zoom detected. No keyframes were added.': '未检测到明显的平移或缩放，没有添加关键帧。',
    'Reference analysis timed out. Choose a shorter segment or an earlier start.':
        '参考运动分析超时，请缩短范围或将参考起点提前。',
}
