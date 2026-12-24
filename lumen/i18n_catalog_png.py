"""Studio GIF and RGB sequence delivery."""
ZH_CN = {
    'Animated GIF': '动态 GIF',
    'PNG image sequence': 'PNG 序列帧',
    '8-bit': '8 位',
    '16-bit': '16 位',
    '{bits}-bit': '{bits} 位',
    'Bits per channel': '每通道位深',
    'First file': '首张文件名',
    'Choose destination and export…': '选择位置并导出…',
    'GIF uses an H.264 intermediate and a two-pass palette. '
    'Compression and the limited palette can change colors and fine detail.':
        'GIF 会先渲染为 H.264，再分两遍生成并应用调色板。压缩和色数限制可能改变颜色和细节。',
    'PNG saves each composited frame with lossless RGB compression. '
    'Color conversion and edits can change source pixels. '
    'Rec.709 SDR only, without audio, alpha, HDR or Log. '
    'Unsupported effects stop the export.':
        '合成后每帧保存为一张无损压缩的 RGB 图像。色彩转换和编辑可能改变原始像素。'
        '仅输出 Rec.709 SDR，不含音频或透明通道，不输出 HDR 或 Log。遇到不支持的效果会停止导出。',
    'Filename prefix': '文件名前缀',
    'Export marked frame only (I → O: f{frame})': '仅导出标记帧（I → O：第 {frame} 帧）',
    '1 PNG file': '1 张 PNG',
    '{count} PNG files': '{count} 张 PNG',
    '{width} × {height} · RGB {depth} · {files}': '{width} × {height} · RGB {depth} · 共 {files}',
    'Saved one {bits}-bit RGB PNG file to\n{path}': '已导出 1 张 {bits} 位 RGB PNG 图像，保存位置为\n{path}',
    'Saved {count} PNG files in {bits}-bit RGB to\n{path}':
        '已导出 {count} 张 {bits} 位 RGB PNG 图像，保存位置为\n{path}',
}
