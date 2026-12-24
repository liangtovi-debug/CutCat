"""Labels for selecting, reviewing and binding an isolated object track."""

ZH_CN = {
    'Selected clip only · frames {first}–{last}. Drag around a distinct, textured object.':
        '仅显示所选片段在画布上的画面 · 第 {first}–{last} 帧。请拖框选中纹理清晰、容易辨认的物体。',
    'Video mask · fixed size': '视频蒙版 · 固定大小',
    'Caption {number}': '字幕 {number}',
    'Sticker {number}': '贴纸 {number}',
    '{name} · {first}–{last} · {title}': '{name} · 第 {first}–{last} 帧 · {title}',
    'Review every frame. Tracking cannot guarantee coverage or protect identities.':
        '请逐帧检查。追踪无法保证完整遮挡，请勿依赖此功能对人像或敏感信息做匿名化处理。',
    'For a mask, move the playhead to the clip start and reopen the tracker.':
        '要绑定蒙版，请将播放头移到片段首帧，然后重新打开追踪器。',
    'The mask moves with the object and keeps its largest tracked width and height.':
        '蒙版跟随目标移动，宽高固定为追踪期间各自的最大值。',
    'Move the caption only. Layout limits may shift the text near edges.':
        '字幕仅跟随目标移动。靠近边缘时，排版限制可能使文字偏离目标。',
    'Move and resize the sticker. Keep its initial scale and opacity.':
        '贴纸跟随目标移动并等比缩放，保留初始缩放比例和不透明度。',
    'Tracking discarded. The project, selection or playhead changed. Reopen the tracker.':
        '工程、选择或播放头已变化，追踪结果已丢弃。请重新打开追踪器。',
    'Tracking canceled. No changes were made.': '已取消追踪，未作更改。',
    'Loading selected clip…': '正在载入所选片段…',
    'Ready to track. Drag again to replace the box.': '已选定目标。重新拖框可更改选区。',
    'Uncertain frames · {count} of {total}. No changes were made.':
        '共 {total} 帧，其中 {count} 帧无法可靠识别目标，未作更改。',
    'The existing settings already match the tracked path.': '现有设置已与追踪轨迹一致。',
    'Frames tracked · {count}. Undo once to revert. Review every frame.':
        '已追踪 {count} 帧，可单步撤销。请逐帧检查。',
    'Move the playhead inside the selected clip and try again.': '请将播放头移到所选片段内重试。',
}
