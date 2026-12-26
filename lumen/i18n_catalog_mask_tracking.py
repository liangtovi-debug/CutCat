"""Video mask translation keys and tracking diagnostics."""
ERROR_ZH_CN = {
    'Track an unrotated mask on a clip without transforms, motion keys or split screen.':
        '仅可跟踪未旋转的蒙版。请先停用片段变换、运动关键帧和分屏。',
    'This mask has position keys. Clear the path explicitly before tracking.':
        '蒙版已有位置关键帧。若需重新跟踪，请先手动清空路径。',
    'Invalid mask center keyframes.': '蒙版中心关键帧无效。最多可存 128 个关键帧。',
    'Place a larger mask inside the visible source picture.': '请把蒙版放在原片可见区域内，适当扩大选区。',
    'Choose a textured target with a distinct edge.': '请框选纹理明显、边缘清晰的物体。',
    'Target lost or ambiguous. Shorten the clip or select a more distinctive area.': '目标已丢失或有多个相似物体。请缩短片段或重新框选特征明显的区域。',
    'Select an active mask on a local unstabilized clip with at least two frames remaining.': '请选择本地视频的有效蒙版，关闭防抖，并确保播放头到片尾至少还剩两帧。',
    'The source changed during tracking. Try again.': '跟踪期间素材已改变，请重新跟踪。',
    'Clear some mask keys before tracking.': '请先移除部分蒙版关键帧，再跟踪目标。',
}
ZH_CN = {
    **ERROR_ZH_CN,
    'Track object': '跟踪物体',
    'Add key': '加关键帧',
    'Remove key': '删关键帧',
    'Clear path': '清空路径',
    'Tracking mask position…': '正在跟踪蒙版位置…',
    'Position keys · {count}': '位置关键帧 · {count}',
    'Track the position of a static mask. Size stays fixed. Review every frame. This does not guarantee redaction.': '跟踪静态蒙版的位置，大小保持不变。请逐帧检查，无法保证完整遮挡。',
    'Previous mask key': '前一个蒙版关键帧',
    'Next mask key': '后一个蒙版关键帧',
    'Tracked {count} mask position keys. Size stays fixed. Review every frame.': '已生成 {count} 个蒙版位置关键帧。大小固定，请逐帧检查。',
}
