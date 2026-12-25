"""Narrow, explicit experimental Apple Log 1 input; never camera autodetection."""
ZH_CN = {
    'Both LUT orders follow input conversion. Use a Rec.709 to Rec.709 look only.': '两种顺序都会先转换素材输入。这里只能使用 Rec.709 到 Rec.709 的风格 LUT。',
    'LUT input or output is unverified. Confirm Rec.709 to Rec.709 with the provider. Do not use a camera conversion here.': 'LUT 的输入或输出未确认。请向提供方核实是否为 Rec.709 到 Rec.709 的风格版本。这里不能使用相机转换 LUT。',
    'Check project LUTs before preview. Replace camera conversions or unverified looks with Rec.709 to Rec.709 versions.': '预览前请检查工程 LUT。相机转换或输入输出不明的 LUT，请替换为 Rec.709 到 Rec.709 的风格版本。',
    'Added {added} LUTs. Skipped {conversions} conversions and {invalid} invalid files. Verify Rec.709 input and output for {unknown} unmarked LUTs.': '新增 {added} 个 LUT，跳过 {conversions} 个转换和 {invalid} 个无效文件。请确认 {unknown} 个标注不全的 LUT 输入输出均为 Rec.709。',
    'Download {name} from {host} for reference only? Camera LUTs cannot be applied in the Rec.709 look slot. Check manufacturer terms before use.': '是否从 {host} 下载 {name} 供参考？相机转换 LUT 无法用于 Rec.709 风格槽。请先查看厂商使用条款。',
    'Camera LUT downloaded for reference only. Use a Rec.709 creative LUT in this editor.': '相机 LUT 已下载，仅供参考。请在剪辑猫中使用 Rec.709 风格 LUT。',
    'Import Apple Log 1': '导入 Apple Log 1',
    'BT.2020 · experimental': 'BT.2020 · 实验性',
    'Import Apple Log 1 / BT.2020 (experimental)': '导入 Apple Log 1 / BT.2020（实验性）',
    'Apple Log 1 / BT.2020 (experimental)': 'Apple Log 1 / BT.2020（实验性）',
    'Media (*.mp4 *.mov *.mkv);;All files (*)': '媒体 (*.mp4 *.mov *.mkv);;所有文件 (*)',
    'Explicit assignment, not camera detection. Tested synthetic inputs only; no Apple Log 2 or manufacturer LUT matching claim.': '手动指定，不会自动识别相机。仅以合成素材验证；不支持 Apple Log 2，不声称与厂商官方 LUT 一致。',
    'Select the source encoding. For tagged PQ or HLG, keep Rec.709 for SDR tone mapping. Apple Log 1 requires explicit experimental import.': '请选择源编码。带有 PQ 或 HLG 标记的素材请保留 Rec.709，以便映射到 SDR。Apple Log 1 需要通过实验性专用入口导入。',
    '{transfer} HDR is tone-mapped to SDR Rec.709 for preview and standard export. Use a separate HDR export for compatible cuts.': '预览和常规导出会将 {transfer} HDR 映射到 SDR Rec.709。如需保留 HDR，请对符合条件的剪辑单独使用 HDR 导出。',
    'Select Rec.709 for SDR tone mapping of {transfer} HDR.': '请选择 Rec.709，将 {transfer} HDR 映射到 SDR。',
    'BT.2020 RGB16 has no transfer tag. Verify the transfer before import. Use Import Apple Log 1 only for confirmed Apple Log 1 footage.': 'BT.2020 RGB16 缺少传递函数标记。请先核实传递函数，只有确认属于 Apple Log 1 的素材才可使用「导入 Apple Log 1」。',
    'Apple Log 1 / BT.2020 is experimental and tested with synthetic inputs only. No Apple Log 2, camera compatibility or manufacturer LUT matching claim. Output remains clipped SDR Rec.709; no HDR mastering.': 'Apple Log 1 / BT.2020 为实验性功能，仅用合成素材验证。不支持 Apple Log 2，不保证相机兼容性，不声称与厂商官方 LUT 一致。输出仍为截断到范围内的 SDR Rec.709，不支持 HDR 母版。',
    'Requires BT.2020 primaries and unknown transfer tags. Only full-range RGB16, or verified 10-bit YUV with BT.2020 non-constant matrix and explicit range.': '要求 BT.2020 原色标签和未知传递函数标签。仅限全范围 RGB16，或已验证的 10 位 YUV（BT.2020 非恒定亮度矩阵及明确范围标签）。',
    'Unsupported input encoding': '不支持此输入编码',
    'Unsupported media input encoding': '不支持此媒体输入编码',
    'Apple Log 1 metadata detected. Use Import Apple Log 1 (experimental) in the media bin.': '检测到 Apple Log 1 标记。请在素材区点击「Apple Log 1」按钮导入（实验性）。',
    'Apple Log 2 metadata detected. Convert the video to SDR Rec.709 before importing.': '检测到 Apple Log 2 标记。请先将视频转换为 SDR Rec.709，再导入。',
    'Apple Log input requires video': 'Apple Log 输入必须包含视频',
    'Legacy projects cannot contain Apple Log input encoding': '旧版项目不能包含 Apple Log 输入编码',
    'Input encoding must be rec709, srgb, linear_rec709 or apple_log_bt2020': '输入编码必须为 rec709、srgb、linear_rec709 或 apple_log_bt2020',
}
ZH_CN.update({
    'Input color': '输入色彩',
    'Experimental Apple Log 1 requires unknown transfer and explicit BT.2020 primaries; conflicting SDR/HDR tags are not overridden.': '实验性 Apple Log 1 要求未知传递函数标签和明确的 BT.2020 原色标签；不会覆盖冲突的 SDR/HDR 标签。',
    'Experimental Apple Log RGB requires full-range RGB16 and RGB matrix metadata.': '实验性 Apple Log RGB 要求全范围 RGB16 和 RGB 矩阵元数据。',
    'Experimental Apple Log YUV requires 10-bit BT.2020 non-constant-luminance matrix and explicit full/limited range.': '实验性 Apple Log YUV 要求 10 位、BT.2020 非恒定亮度矩阵及明确的全范围或有限范围标签。',
    'Experimental Apple Log supports only full-range RGB16 or explicitly tagged 10-bit YUV; this pixel format is unsupported.': '实验性 Apple Log 仅支持全范围 RGB16 或明确标记的 10 位 YUV；不支持此像素格式。',
    'Import this source explicitly as Apple Log 1 / BT.2020 before assigning experimental Log normalization.': '请先使用 Apple Log 1 / BT.2020 专用导入，再指定实验性 Log 标准化。',
    'This source was explicitly imported as Apple Log 1 / BT.2020; keep its Apple Log input interpretation.': '此素材已明确按 Apple Log 1 / BT.2020 导入；请保留其 Apple Log 输入解释。',
    'Experimental Apple Log 1 / BT.2020 → CutCat SDR shoulder v1 → Rec.709. Synthetic decoder validation only; not Apple Log 2 or manufacturer LUT matching.': '实验性 Apple Log 1 / BT.2020 → 剪辑猫 SDR 高光肩部映射 v1 → Rec.709。仅以合成素材验证解码；不支持 Apple Log 2，不声称与厂商官方 LUT 一致。',
    'Experimental Apple Log 1 cannot read a source tagged as Apple Log 2.': '素材标记为 Apple Log 2，不能按实验性 Apple Log 1 读取。',
    'Experimental Apple Log input does not support active stabilization.': '实验性 Apple Log 输入不支持启用防抖。',
    'Apple Log stabilization requires tagged Apple Log 1 ProRes 422, 10-bit limited BT.2020, square pixels, matching canvas and frame rate, normal speed and no additional effects.': '防抖要求带 Apple Log 1 标记的 ProRes 422、10 位有限范围 BT.2020 和方形像素。请匹配源画幅及帧率，使用原速并关闭额外效果。',
    'Unsupported Apple Log display matrix.': '不支持该 Apple Log 显示矩阵。仅支持无旋转或纯 90°、270° 显示旋转。',
    'Apple Log stabilization requires tagged Apple Log 1 ProRes 422 or HQ MOV, 10-bit limited BT.2020, square pixels and no rotation or a pure 90°/270° display rotation. Match the frame rate and use normal speed without extra effects. Neither canvas dimension may exceed the displayed source. The fitted image and motion proxy must each be at least 64 px on each side.': '防抖要求带 Apple Log 1 标记的 ProRes 422 或 HQ MOV、10 位有限范围 BT.2020、方形像素。仅支持无旋转或纯 90°、270° 显示旋转。请匹配源帧率，使用原速并关闭额外效果。画布宽、高均不能超过按显示方向计算的原片尺寸，适配后的画面与运动分析代理的短边均须至少为 64 像素。',
    'Apple Log 1 stabilization · experimental. Use tagged ProRes 422 or HQ MOV, 10-bit limited BT.2020, square pixels, no rotation or a pure 90°/270° display rotation. Keep the original constant frame rate, 1× speed and no extra effects. The canvas can be smaller than the displayed source or the same size. Fit keeps the aspect ratio and adds black bars as needed. The fitted image and motion proxy must each be at least 64 px on each side. Source limits are 3840 × 2160 in either orientation, 60 seconds, 1,800 frames and 1 GiB.': 'Apple Log 1 防抖为实验性功能。仅限带标记的 ProRes 422 或 HQ MOV、10 位有限范围 BT.2020、方形像素，支持无旋转或纯 90°、270° 显示旋转。请匹配原片的固定帧率，使用原速并关闭额外效果。画布宽、高均不能超过按显示方向计算的原片尺寸。等比适配，必要时补黑边。适配后的画面与运动分析代理的短边均须至少为 64 像素。单个源文件上限为 3840 × 2160（横竖均可）、60 秒、1,800 帧、1 GiB。',
    'Apple Log 1 · Apply checks the source. Use Build and play to analyze motion and render an SDR Rec.709 preview.': 'Apple Log 1 · 点击「应用画面稳定」检查源文件，再点「渲染并播放」分析运动并生成 SDR Rec.709 预览。',
    'Smoothing radius in source frames. Apple Log 1 requires normal speed.': '平滑半径以原片帧数计。Apple Log 1 防抖要求原速。',
    'Checking Apple Log 1 for stabilization…': '正在检查 Apple Log 1 素材能否防抖…',
    'Not enough temporary disk space for Apple Log stabilization.': '临时磁盘空间不足，无法为 Apple Log 素材防抖。',
    'Stabilization was not applied. The source, selection or project changed.': '未应用防抖。源文件、选择或工程已更改。',
    'Original SDR canvas up to 1920 × 1080 or 1080 × 1920. Stabilization here requires a compatible Apple Log 1 clip. For other stabilization or cross dissolves, build the full timeline preview.': '原尺寸 SDR 画布，最高 1920 × 1080 或 1080 × 1920。此处防抖仅适用于符合条件的 Apple Log 1 片段。其他防抖或交叉溶解请构建完整时间线预览。',
})

# Include exact import wrappers without translating arbitrary diagnostic text.
ZH_CN.update({'Cannot inspect media: ' + source: '无法检查媒体：' + translation
              for source, translation in list(ZH_CN.items())
              if source.startswith(('Experimental Apple Log', 'Apple Log input', 'Unsupported media input', 'BT.2020 RGB16'))
              or source == 'Unsupported Apple Log display matrix.'})
ZH_CN.update({'Cannot interpret source color metadata: ' + source: '无法解读源色彩元数据：' + translation
              for source, translation in list(ZH_CN.items())
              if source.startswith('BT.2020 RGB16') or source == 'Unsupported Apple Log display matrix.'})
ZH_CN['Cannot interpret source color metadata: Experimental Apple Log 1 cannot read a source tagged as Apple Log 2.'] = (
    '无法解读源色彩元数据：素材标记为 Apple Log 2，不能按实验性 Apple Log 1 读取。')
EN = {source: source for source in ZH_CN}
ERROR_MESSAGES = ZH_CN
