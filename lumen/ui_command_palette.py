"""Bilingual Pro Command Palette for instant access to all CutCat workflows."""
from __future__ import annotations

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QStyle, QStyledItemDelegate, QVBoxLayout,
)

from .i18n import tr

_CATEGORY_ROLE = Qt.ItemDataRole.UserRole + 1

_CATEGORY_PALETTE = {
    'AI': ('#2c224d', '#8b6df0', '#dfd6ff'),
    '剪辑': ('#252338', '#5e568a', '#d7d2f2'),
    '调色': ('#2d213d', '#9b63c7', '#eed9ff'),
    '音频': ('#192d38', '#3898b8', '#c8eefc'),
    '导出': ('#1e2f2b', '#3fa382', '#c8f5e5'),
    '轨道': ('#262436', '#67618c', '#d7d4eb'),
    '设置': ('#242430', '#5b5973', '#d0cee0'),
}


def _category_for(keywords: str) -> str:
    kw = keywords.lower()
    if any(k in kw for k in ('ai ', 'beat', 'scene', 'silence', 'lufs', 'duck')):
        return 'AI'
    if any(k in kw for k in ('color', 'lut')):
        return '调色'
    if any(k in kw for k in ('formant', 'autotune', 'vinyl scratch')):
        return '音频'
    if any(k in kw for k in ('export', 'fcpxml', 'png')):
        return '导出'
    if any(k in kw for k in ('track', 'fit zoom', 'unused')):
        return '轨道'
    if any(k in kw for k in ('api ',)):
        return '设置'
    return '剪辑'


class _PaletteItemDelegate(QStyledItemDelegate):
    """Paints crisp obsidian-lavender command rows with right-aligned category badges."""

    def sizeHint(self, option, index):
        base = super().sizeHint(option, index)
        return QSize(base.width(), max(34, base.height() + 10))

    def paint(self, painter: QPainter, option, index):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = option.rect.adjusted(2, 2, -2, -2)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        if selected:
            painter.setBrush(QColor('#5e43b8'))
            painter.setPen(QPen(QColor('#9a7bff'), 1))
            painter.drawRoundedRect(rect, 7, 7)
        elif hovered:
            painter.setBrush(QColor('#232234'))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(rect, 7, 7)

        category = str(index.data(_CATEGORY_ROLE) or '')
        badge_w = 0
        if category:
            badge_font = QFont(option.font)
            badge_font.setPointSizeF(max(8.0, badge_font.pointSizeF() - 1.5))
            badge_font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(badge_font)
            fm = painter.fontMetrics()
            badge_w = fm.horizontalAdvance(category) + 16
            badge_h = min(20, rect.height() - 8)
            badge_rect = QRect(
                rect.right() - badge_w - 10,
                rect.center().y() - badge_h // 2,
                badge_w,
                badge_h,
            )
            bg, border, fg = _CATEGORY_PALETTE.get(category, ('#252436', '#565278', '#dcd8f0'))
            if selected:
                bg, border, fg = '#785ad9', '#b9a3ff', '#ffffff'
            painter.setBrush(QColor(bg))
            painter.setPen(QPen(QColor(border), 1))
            painter.drawRoundedRect(badge_rect, 5, 5)
            painter.setPen(QColor(fg))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, category)

        label_font = QFont(option.font)
        label_font.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Normal)
        painter.setFont(label_font)
        painter.setPen(QColor('#ffffff' if selected else '#e6e4f4'))
        text_rect = rect.adjusted(12, 0, -(badge_w + 22), 0)
        text = painter.fontMetrics().elidedText(
            str(index.data(Qt.ItemDataRole.DisplayRole) or ''),
            Qt.TextElideMode.ElideRight,
            max(40, text_rect.width()),
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        painter.restore()


def collect_palette_actions(window) -> list[tuple[str, str, object]]:
    """Return list of (display_label, search_keywords, callback) for CutCat pro tools."""
    return [
        (tr('One-sentence AI movie…'), 'ai sentence prompt movie draft 一句话剪片 成片 草稿', window.open_sentence_movie),
        (tr('One-click AI movie draft…'), 'ai movie draft quick beat cut 一键成片 草稿', window.make_one_click_movie),
        (tr('Custom model API…'), 'api key model openai gemini deepseek ollama 自定义模型 接口', window.show_api_settings),
        (tr('Detect music beats…'), 'beat tempo bpm 踩点 节拍 音乐', window.detect_beats_for_selected_clip),
        (tr('Beat-Sync AMV Studio…'), 'amv beat sync punch whip bezier 漫剪 卡点 动效 推镜 甩镜', window.open_beat_amv_studio),
        (tr('PiP & Split-Screen Studio…'), 'pip split screen corner layout 画中画 分屏 排版', window.open_pip_layout),
        (tr('Toggle on-canvas transform box'), 'transform gizmo box drag scale rotate canvas 画布 变换框 拖拽 缩放 旋转', window.toggle_canvas_gizmo),
        (tr('Speed Ramp Curve…'), 'speed ramp curve bullet time hero moment slow fast 曲线变速 英雄时刻 子弹时间 变速', window.open_speed_ramp_dialog),
        (tr('Copy clip attributes'), 'copy attributes grade effects motion 复制 属性 调色 特效', window.copy_selected_clip_attributes),
        (tr('Paste clip attributes…'), 'paste attributes selective batch 粘贴 属性 批量 复用', window.open_paste_attributes_dialog),
        (tr('Split at timeline markers'), 'split beat marker 分割 踩点 标记', window.split_selected_at_markers),
        (tr('Detect scene cuts (auto-split)…'), 'scene cut shot detect 镜头 切点 拆条', window.detect_scene_cuts_selected_clip),
        (tr('Remove silent pauses…'), 'silence dead air cut 静音 气口 去除', window.remove_silence_selected_clip),
        (tr('Normalize audio (−14 LUFS)…'), 'lufs loudness normalize 响度 标准化 音量', window.normalize_selected_clip_loudness),
        (tr('Auto-duck music under voice (−8 dB)'), 'duck music voice 闪避 人声 压低', window.auto_duck_selected_music),
        (tr('Auto Balance'), 'color auto balance white 自动调色 白平衡', window.auto_balance_selected_clip),
        (tr('Shot Match'), 'color shot match reference 色彩匹配 参考帧', window.shot_match_to_reference),
        (tr('Sync grade to track'), 'color grade batch track adjustment 批量调色 同步 整轨 调节图层', lambda: window.apply_grade_batch('track')),
        (tr('Sync grade to all video clips'), 'color grade batch all timeline adjustment 全局调色 同步 全片 调节图层', lambda: window.apply_grade_batch('all_video')),
        (tr('Export grade as .cube LUT…'), 'export lut cube 3d 导出 调色', window.export_grade_cube_lut),
        (tr('Insert 2s freeze frame at playhead…'), 'freeze frame hold 定格 静止', window.insert_freeze_frame_at_playhead),
        (tr('Reverse clip (video + audio)…'), 'reverse backward 倒放 反转', window.reverse_selected_clip),
        (tr('Export current frame (PNG)…'), 'png still thumbnail 封面 静帧', window.export_current_frame_png),
        (tr('Export mixed audio (WAV / MP3)…'), 'export audio wav mp3 混音 音频', window.export_mixed_audio_ui),
        (tr('Export timeline (FCPXML / EDL)…'), 'fcpxml edl xml 工程 互通', window.export_timeline_interchange_ui),
        (tr('Import Timeline (FCPXML / EDL / OTIO)…'), 'import fcpxml edl otio xml timeline 导入 工程 剪辑表', window.open_import_timeline_ui),
        (tr('Export OpenTimelineIO (.otio)…'), 'export otio timeline interchange 导出 开源 时间线', window.open_export_otio_ui),
        (tr('HDR10 / HLG 10-bit Master & Nit Scope…'), 'hdr10 hlg bt2020 pq 10bit nit scope master 调色 宽色域 导出 示波器', window.open_hdr_master_dialog),
        (tr('Multi-Node Color Graph (Serial / Parallel / Layer / Outside)…'), 'color node graph serial parallel layer outside window lut 节点 调色 串联 并联 图层 外部', window.open_color_node_graph_dialog),
        (tr('Freeform Bezier Pen Mask…'), 'bezier pen mask rotoscope spline 钢笔 蒙版 贝塞尔 抠像 关键帧', window.open_bezier_mask_dialog),
        (tr('Planar 4-Corner-Pin Tracker…'), 'planar tracker corner pin homography 平面 追踪 四点 贴图 替换 屏幕', window.open_planar_tracker_dialog),
        (tr('Pro Audio DSP Rack (Parametric FFT EQ / De-Esser / Reverb)…'), 'audio dsp eq fft deesser gate reverb voice vst3 均衡器 频谱 齿音 混响 变声', window.open_audio_fx_rack_dialog),
        (tr('Rich Text & Vector Motion Graphics…'), 'rich text gradient 3d curved vector arrow callout progress bar 艺术字 富文本 矢量 箭头 标注 进度条', window.open_motion_graphics_dialog),
        (tr('Offline AI Creative Suite (Object Removal / Super-Res / Speakers / Auto-SFX)…'), 'ai inpaint remove object upscale super resolution diarize speaker filler auto sfx 智能 去水印 擦除 超分 说话人 语气词 自动配音效', window.open_ai_suite_dialog),
        (tr('Toggle Dual Source / Program Monitors'), 'dual monitor source program 3-point f9 f10 双监视器 源监视器 三点剪辑', window.toggle_dual_monitors),
        (tr('Toggle Timeline Audio Scrubbing'), 'audio scrub playhead 音频 擦洗 拖拽 试听', window.toggle_audio_scrub),
        (tr('Roll edit tool (N)'), 'roll edit cut adjacent n 滚动 剪辑 工具', lambda: window.set_timeline_tool_mode('roll')),
        (tr('Slip edit tool (Y)'), 'slip source content y 滑移 工具', lambda: window.set_timeline_tool_mode('slip')),
        (tr('Slide edit tool (U)'), 'slide clip neighbors u 滑动 工具', lambda: window.set_timeline_tool_mode('slide')),
        (tr('3-point Insert from Source (F9)'), '3-point insert source monitor f9 三点 插入', window.three_point_insert_from_source),
        (tr('3-point Overwrite from Source (F10)'), '3-point overwrite source monitor f10 三点 覆盖', window.three_point_overwrite_from_source),
        (tr('Enable / disable selected clip (D)'), 'enable disable mute clip toggle d 禁用 启用 片段', window.toggle_selected_clips_enabled),
        (tr('Cinema Optics & Film Finishing…'), 'cinema optics halation bloom defish lens distortion chromatic aberration anamorphic flare deflicker 胶片 辉光 畸变 防闪烁 光学', window.open_cinema_optics_dialog),
        (tr('Visual 3D LUT Thumbnail Gallery…'), 'visual lut gallery thumbnail preview cube 缩略图 调色 预览 库', window.open_lut_gallery_dialog),
        (tr('Sequences & Version Snapshots…'), 'sequences multi timeline version snapshot checkpoint 多序列 时间线 版本 快照 备份', lambda: window.open_project_organizer_dialog(0)),
        (tr('Smart Media Bins & Metadata…'), 'smart bin filter metadata exif timecode codec 智能 素材分组 元数据 时间码', lambda: window.open_project_organizer_dialog(2)),
        (tr('Sync Clips by Audio Waveform'), 'audio sync waveform cross correlation align 波形 自动对齐 同步 音画', window.sync_selected_clips_by_waveform),
        (tr('Review Export (Timecode & Watermark Burn-In)…'), 'review burn in timecode watermark logo export 审片 烧录 时间码 水印 导出', window.open_burnin_export_dialog),
        (tr('Storyboard Contact Sheet & Shot List…'), 'storyboard contact sheet shot list csv html png 故事板 分镜 接触表 镜头清单', window.open_storyboard_dialog),
        (tr('Smart Music Remix & Sidechain Ducking…'), 'music remix auto retime duration sidechain ducking 音乐 重混 配长 侧链 闪避', window.open_music_remix_dialog),
        (tr('Built-in Screen & Microphone Recorder…'), 'screen record capture desktop mic 录屏 屏幕录制 麦克风', window.open_screen_recorder_dialog),
        (tr('Bilingual Dual-Language Subtitles…'), 'bilingual dual language subtitle srt stacked 双语 字幕 合并 拆分', window.open_bilingual_captions_dialog),
        (tr('Creator Teleprompter…'), 'teleprompter script scroll mirror 提词器 滚动 镜像 口播', window.open_teleprompter_dialog),
        (tr('Export queue…'), 'export batch queue render 批量 导出 队列', lambda: __import__('lumen.ui_delivery_queue', fromlist=['open_queue']).open_queue(window)),
        (tr('General Object Tracker…'), 'object track follow sticker mask caption 通用 物体 追踪 贴纸 蒙版 字幕', lambda: __import__('lumen.ui_object_tracking', fromlist=['open_object_tracker']).open_object_tracker(window)),
        (tr('Proxy media manager…'), 'proxy media 720p fast preview 代理 媒体', lambda: __import__('lumen.ui_proxy_media', fromlist=['open_proxy_media']).open_proxy_media(window)),
        (tr('Track mixer…'), 'audio mixer eq compressor denoise 混音台 均衡 降噪', lambda: __import__('lumen.ui_mixer', fromlist=['open_mixer']).open_mixer(window)),
        (tr('Offline Brand Kit & Templates…'), 'brand kit template preset font lut 品牌包 模板', lambda: __import__('lumen.ui_brand_kit', fromlist=['open_brand_kit_dialog']).open_brand_kit_dialog(window)),
        (tr('Open-Source Model Manager…'), 'model hub facemesh whisper kokoro qwen 模型 管理', lambda: __import__('lumen.ui_model_hub', fromlist=['open_model_hub']).open_model_hub(window)),
        (tr('FFmpeg Environment & Guided Setup…'), 'ffmpeg ffprobe winget install setup 环境 安装 向导', lambda: __import__('lumen.ui_ffmpeg_setup', fromlist=['open_ffmpeg_setup']).open_ffmpeg_setup(window)),
        (tr('Export Animated GIF / PNG Sequence…'), 'gif png sequence export 动图 序列帧 导出', window.open_extra_export_ui),
        (tr('Add Adjustment Layer (Color & LUT)'), 'adjustment layer global color lut 调整图层 全局调色', window.add_adjustment_layer_ui),
        (tr('Add audio crossfade at cut'), 'audio crossfade fade cut click 音频 交叉淡化 过渡', window.add_audio_crossfade_ui),
        (tr('Smart Auto-Reframe (16:9 ↔ 9:16)…'), 'auto reframe vertical portrait crop track 自动重构图 竖屏 智能构图', window.open_auto_reframe_ui),
        (tr('Multicam Sync Studio…'), 'multicam multi camera sync angle 多机位 同步 切机位', window.open_multicam_ui),
        (tr('Transcript Text-Based Editing…'), 'transcript text edit rough cut 文本 删词 剪辑 口播', window.open_transcript_edit_ui),
        (tr('Record timeline voiceover…'), 'voiceover mic narration record 配音 麦克风 录音 旁白', window.open_voiceover_ui),
        (tr('Collect & Archive Project…'), 'collect archive package bundle zip 打包 归档 工程 素材', window.open_project_archive_ui),
        (tr('Batch Relink Offline Media…'), 'relink offline missing media path 离线 素材 重连', window.open_batch_relink_ui),
        (tr('Export Video Chapters (Timestamps & MP4)…'), 'chapters markers timestamps mp4 章节 时间戳 导出', window.open_chapters_ui),
        (tr('Add video track'), 'add video track +v 新增 视频轨 无限轨', window.add_video_track_ui),
        (tr('Add audio track'), 'add audio track +a 新增 音频轨 无限轨', window.add_audio_track_ui),
        (tr('Remove empty extra tracks'), 'remove empty track 清理 空轨', window.remove_empty_extra_tracks_ui),
        (tr('Split all unlocked tracks at playhead'), 'split all tracks razor 全轨 一刀切', window.split_all_unlocked_at_playhead),
        (tr('Ripple trim start to playhead (Q)'), 'ripple trim start q 波纹 裁剪 片头', window.ripple_trim_start_selected),
        (tr('Ripple trim end to playhead (W)'), 'ripple trim end w 波纹 裁剪 片尾', window.ripple_trim_end_selected),
        (tr('Duplicate clip (ripple)'), 'duplicate clone 克隆 复制 片段', window.duplicate_selected_clip),
        (tr('Auto-split long captions'), 'caption subtitle split 长字幕 拆条', window.auto_split_long_captions_ui),
        (tr('Fit timeline to window'), 'fit zoom timeline 自适应 缩放 时间轴', window.fit_timeline_to_window),
        (tr('Remove all unused project media'), 'clean whole project unused media 清理 未使用 素材', window.clean_unused_media_ui),
        (tr('Monitor: False Color (11-Zone IRE)'), 'false color ire exposure monitor 伪色 曝光 监视', lambda: window.set_monitor_exposure_assist('false_color')),
        (tr('Monitor: Exposure Zebra (95% Clip)'), 'zebra exposure clip warning 斑马纹 过曝 警告', lambda: window.set_monitor_exposure_assist('zebra_95')),
        (tr('Monitor: Exposure Assist Off'), 'exposure assist off false color zebra 关闭 伪色 斑马纹', lambda: window.set_monitor_exposure_assist('off')),
        (tr('Color Science Lab: RGB Channel Mixer & Split-Tone…'), 'channel mixer split tone color lut 通道混合 分离色调 调色', lambda: window.open_color_advanced_dialog(0)),
        (tr('24-Patch Color Chart Auto-Calibration…'), 'color chart 24 patch calibrate lut 色卡 校准 自动调色', lambda: window.open_color_advanced_dialog(1)),
        (tr('Auto Face Privacy Blur / Mosaic…'), 'face privacy blur mosaic censor 人脸 马赛克 隐私 模糊 打码', lambda: window.open_vfx_studio_dialog(0)),
        (tr('Depth Bokeh, Tilt-Shift & Motion Trail VFX…'), 'bokeh tilt shift motion trail echo 景深 虚化 移轴 残影 拖影', lambda: window.open_vfx_studio_dialog(1)),
        (tr('Sky Replacement & Foreground Harmonization…'), 'sky replacement sunset aurora vfx 换天空 天空替换 夕阳 极光', lambda: window.open_vfx_studio_dialog(2)),
        (tr('Render-in-Place Clip Cache…'), 'render in place cache bake pre-render 就地渲染 预渲染 缓存', lambda: window.open_editorial_pro_dialog(0)),
        (tr('Sequence & Snapshot Diff Inspector…'), 'sequence snapshot diff compare version 序列 对比 快照 差异 版本', lambda: window.open_editorial_pro_dialog(1)),
        (tr('Batch Media Transcoder (ProRes / H.264 / Proxy / WAV)…'), 'batch transcode ingest prores proxy wav 批量 转码 代理', lambda: window.open_editorial_pro_dialog(2)),
        (tr('AI Highlight & Viral Shorts Finder…'), 'highlight shorts viral hook peak 高光 精彩片段 爆款 短视频', lambda: window.open_creator_studio_dialog(0)),
        (tr('Auto Cover Thumbnail Designer…'), 'thumbnail cover hero frame png 封面 缩略图 自动抽帧', lambda: window.open_creator_studio_dialog(1)),
        (tr('LRC Lyrics Importer & Multi-Screen Collage Grid…'), 'lrc lyrics collage split screen grid 歌词 拼图 分屏 多画面', lambda: window.open_creator_studio_dialog(2)),
        (tr('CIE 1931 Chromaticity Gamut Scope…'), 'cie 1931 chromaticity gamut rec709 p3 bt2020 色域 示波器', lambda: window.open_color_master_lab_dialog(0)),
        (tr('PowerGrade Stills Album (Cross-Project Grade Library)…'), 'powergrade still gallery grade library 静帧 调色库 跨工程', lambda: window.open_color_master_lab_dialog(1)),
        (tr('3D LUT Lab: Blend, Cascade, Trim & Invert .cube…'), 'lut blend merge cascade invert cube 混合 合并 反演 调色', lambda: window.open_color_master_lab_dialog(2)),
        (tr('Broadcast Video Deinterlace, Denoise & Organic Film Grain…'), 'deinterlace bwdif denoise hqdn3d film grain 去隔行 降噪 胶片颗粒', lambda: window.open_broadcast_finishing_dialog(0)),
        (tr('Broadcast Audio Repair & Mastering Bus (De-Hum / Limiter / LUFS)…'), 'dehum declick dereverb multiband limiter lufs 去交流声 母带 响度', lambda: window.open_broadcast_finishing_dialog(1)),
        (tr('Boomerang, Seamless Loop & Retro Strobe Time-VFX…'), 'boomerang ping pong loop strobe stop motion 鬼畜 倒放循环 无缝循环 抽帧', lambda: window.open_broadcast_finishing_dialog(2)),
        (tr('Reactive Audio Spectrum & Waveform Visualizer…'), 'audio visualizer spectrum bars ring wave 音频可视化 频谱 动效', lambda: window.open_delivery_motion_studio_dialog(0)),
        (tr('Dynamic Ken Burns Photo Slideshow Generator…'), 'ken burns photo slideshow zoom pan 照片 电子相册 推拉', lambda: window.open_delivery_motion_studio_dialog(1)),
        (tr('Multi-Aspect Simultaneous Export Pack (16:9 + 9:16 + 1:1)…'), 'multi aspect batch export social pack 多画幅 同时导出 横竖屏', lambda: window.open_delivery_motion_studio_dialog(2)),
        (tr('Cue Sheet CSV, Publish Chapters & Review Notes Importer…'), 'cue sheet chapters review notes csv markers 音乐清单 章节 审片批注', lambda: window.open_delivery_motion_studio_dialog(3)),
        (tr('Broadcast Timeline QC Auditor & Auto-Fixer…'), 'qc audit gap flash frame offline check 质检 黑帧 闪帧 间隙 修复', lambda: window.open_qc_assembly_dialog(0)),
        (tr('Media Logging (Favorite/Reject) & Auto Rough-Cut Assembly…'), 'rough cut assembly favorite reject logging 粗剪 标记 收藏 自动拼片', lambda: window.open_qc_assembly_dialog(1)),
        (tr('Export Animated WebP & Lossless APNG Stickers…'), 'webp apng sticker loop export 表情包 动图 贴纸 导出', lambda: window.open_qc_assembly_dialog(2)),
        (tr('Stereo Phase Correlation Meter & Lissajous Goniometer…'), 'goniometer phase correlation stereo meter 相位表 声场 立体声 示波', lambda: window.open_audio_qc_stems_dialog(0)),
        (tr('Offline Vocal / Karaoke Instrumental Stem Splitter…'), 'stem split vocal karaoke accompaniment 伴奏 人声分离 消人声', lambda: window.open_audio_qc_stems_dialog(1)),
        (tr('Procedural Ambience & Broadcast Room-Tone Generator…'), 'ambience foley rain vinyl room tone 环境音 雨声 黑胶 室内底噪', lambda: window.open_audio_qc_stems_dialog(2)),
        (tr('Auto Skin-Tone I-Line Aligner & Gray-World Auto WB…'), 'skin tone align i-line auto wb white balance 肤色校准 自动白平衡', lambda: window.open_creative_motion_lab_dialog(0)),
        (tr('Weather Particles, Speed-Lines, Color Splash & Anime Stylize…'), 'snow rain bokeh speed lines color splash anime manga 雪花 雨滴 漫剪 留色 漫画', lambda: window.open_creative_motion_lab_dialog(1)),
        (tr('Animated Broadcast Lower-Third & Callout Title Cards…'), 'lower third callout title card 字幕条 人名条 标注卡', lambda: window.open_creative_motion_lab_dialog(2)),
        (tr('Video Reading Progress Bar & Countdown Timer Overlay…'), 'progress bar countdown timer overlay 进度条 倒计时 计时器', lambda: window.open_creative_motion_lab_dialog(3)),
        (tr('360° VR Reframe & Tiny Planet Virtual Camera…'), '360 vr equirectangular tiny planet fisheye 全景 小行星 视角', lambda: window.open_vr_compositor_dialog(0)),
        (tr('4-Point Perspective Screen Replacement / Mockup Insert…'), 'screen replace perspective mockup phone monitor 屏幕替换 贴屏 透视', lambda: window.open_vr_compositor_dialog(1)),
        (tr('Action Motion-Freeze Ghost Clone Trail VFX…'), 'ghost clone freeze trail sports dance 分身 残影 定格 运动', lambda: window.open_vr_compositor_dialog(2)),
        (tr('Batch Sequence Color Consistency Matcher…'), 'batch color match sequence hero shot 批量 镜头 色彩一致 匹配', lambda: window.open_color_qa_credits_dialog(0)),
        (tr('Color-Blindness Accessibility Proofing & 4-Up Look Sheet…'), 'colorblind protanopia deuteranopia quad look sheet 色盲 无障碍 四宫格', lambda: window.open_color_qa_credits_dialog(1)),
        (tr('Animated Movie End-Credits Rolling Crawl & Social CTA…'), 'end credits rolling crawl social follow cta 片尾 滚动字幕 演职员表 关注', lambda: window.open_color_qa_credits_dialog(2)),
        (tr('Vinyl Tape-Stop Brake, Spin-Up & 3D Auto-Pan Audio FX…'), 'vinyl tape stop brake spin up autopan orbit 黑胶 刹停 停转 环绕声', lambda: window.open_audio_fx_delivery_dialog(0)),
        (tr('One-Click Broadcast Podcast Auto-Mix Master…'), 'podcast automix voice leveler ducking lufs 播客 一键混音 口播', lambda: window.open_audio_fx_delivery_dialog(1)),
        (tr('Smart Target File-Size 2-Pass Video Compressor (MB)…'), 'target mb size compress two pass shrink 压缩 目标大小 二次编码', lambda: window.open_audio_fx_delivery_dialog(2)),
        (tr('Automated Watch-Folder Ingest & Transcode Queue…'), 'watch folder auto ingest transcode 监控文件夹 自动转码 导入', lambda: window.open_audio_fx_delivery_dialog(3)),
        (tr('Lens Distortion Undistort & Cinema Anamorphic Desqueeze…'), 'lens distortion fisheye defish anamorphic desqueeze 镜头畸变 鱼眼 变形宽银幕', lambda: window.open_optics_cst_studio_dialog(0)),
        (tr('Offline Color Space Transform (CST) & 33³ .cube LUT Bake…'), 'cst color space transform slog3 vlog clog3 dlog flog2 lut 色彩空间转换 灰片还原', lambda: window.open_optics_cst_studio_dialog(1)),
        (tr('Motion-Blurred Hyperlapse & Photo Time-Lapse Compiler…'), 'timelapse hyperlapse deflicker photo sequence 延时摄影 大范围延时 去闪烁', lambda: window.open_optics_cst_studio_dialog(2)),
        (tr('Procedural Handheld Camera Shake & Impact Synthesizer…'), 'camera shake handheld earthquake impact whip beat 镜头抖动 手持 震动 冲击', lambda: window.open_vfx_callout_studio_dialog(0)),
        (tr('RGB Chromatic Glitch, 1990s VHS Tape & CRT Scanlines…'), 'rgb glitch vhs crt retro scanline bad tv 故障风 复古 录像带 扫描线', lambda: window.open_vfx_callout_studio_dialog(1)),
        (tr('Dynamic Magnifier Zoom Loupe, Spotlight & Arrow Callout…'), 'magnifier loupe zoom spotlight callout arrow 放大镜 聚光灯 箭头标注 教程', lambda: window.open_vfx_callout_studio_dialog(2)),
        (tr('Visual Watermark, Corner Logo Bug & Anti-Leak Proofing…'), 'watermark logo bug draft confidential anti leak 水印 防泄密 角标 审片', lambda: window.open_vfx_callout_studio_dialog(3)),
        (tr('Subtitle Pro Toolbox (SRT / VTT / ASS / Shift / FPS / QC)…'), 'subtitle srt vtt ass shift fps retime qc 字幕 转换 平移 帧率 质检', lambda: window.open_finishing_toolbox_dialog(0)),
        (tr('Broadcast SMPTE Color Bars, Film Slate & Batch Loudness QC…'), 'smpte color bars slate clapper 2-pop lufs loudness 彩条 场记板 响度 质检', lambda: window.open_finishing_toolbox_dialog(1)),
        (tr('Smart Sharpest-Keyframe Extractor & MediaInfo Contact Sheet…'), 'keyframe sharpest still contact sheet mediainfo 选帧 缩略图墙 封面', lambda: window.open_finishing_toolbox_dialog(2)),
        (tr('Live Non-Destructive Timeline Clip FX Stack (Real-Time Nodes)…'), 'live fx stack non destructive timeline real time nodes 非破坏 实时特效栈', lambda: window.open_live_fx_stack_dialog(0)),
        (tr('Portrait Digital Makeup, Hair Tint & Eye Catchlight Studio…'), 'portrait makeup lipstick blush eyeshadow hair tint catchlight 彩妆 口红 腮红 发色 眼神光', lambda: window.open_live_fx_stack_dialog(1)),
        (tr('Auto-Speaker Podcast / Interview Multicam Switcher…'), 'auto speaker podcast interview multicam switch 播客 多机位 自动切机位 说话人', lambda: window.open_creator_motion_wave13_dialog(0)),
        (tr('Animated Data Charts & Travel Map Flight Route Generator…'), 'animated chart bar race line graph travel map route 数据图表 柱状图 折线图 地图轨迹', lambda: window.open_creator_motion_wave13_dialog(1)),
        (tr('Kinetic Typography & Reusable Motion Title Templates…'), 'kinetic typography elastic typewriter wave template 动能文字 动态标题 模板', lambda: window.open_creator_motion_wave13_dialog(2)),
        (tr('Interactive Waveform Rubber-Band Volume Envelope Editor…'), 'waveform volume envelope rubber band automation 波形 音量包络 折线 自动化', lambda: window.open_audio_review_wave13_dialog(0)),
        (tr('5.1 Cinema Surround Sound Panner & Multi-Channel Master…'), '5.1 surround sound panner lfe ac3 cinema 环绕声 多声道 低音炮', lambda: window.open_audio_review_wave13_dialog(1)),
        (tr('One-Click Studio Voice Isolation & Adaptive Speech Cleaner…'), 'voice isolation neural speech clean street noise 人声隔离 降噪 语音净化', lambda: window.open_audio_review_wave13_dialog(2)),
        (tr('Self-Contained Interactive HTML Client Review Package…'), 'html client review package timecode feedback csv 审片 批注 协作 网页审片', lambda: window.open_audio_review_wave13_dialog(3)),
        (tr('Tracked Video Object, Watermark & Passerby Remover…'), 'object remove watermark passerby inpaint erase 去水印 去路人 消除 擦除', lambda: window.open_wave14_pro_lab_dialog(0)),
        (tr('Audio Beat-Reactive Dynamic Video VFX (Zoom / Flash / RGB)…'), 'beat reactive music zoom punch flash strobe amv 鼓点 音乐卡点 闪白 缩放脉冲', lambda: window.open_wave14_pro_lab_dialog(1)),
        (tr('CinemaDNG & 16-bit Linear RAW Sequence Develop Lab…'), 'cinemadng raw debayer iso kelvin develop 电影机 raw 解码 调色', lambda: window.open_wave14_pro_lab_dialog(2)),
        (tr('Optical-Flow Super Slow-Motion (2x / 4x / 8x) & Dialogue Patch…'), 'super slow motion optical flow interpolation voice patch 慢动作 补帧 错字补录', lambda: window.open_wave14_pro_lab_dialog(3)),
        (tr('Curated Offline Project Template Hub (12 Production Blueprints)…'), 'project template hub vlog podcast shorts cinema 模板中心 一键套用 工程模板', lambda: window.open_wave14_pro_lab_dialog(4)),
        (tr('Smart Background Render Cache Manager (Red / Blue Bar)…'), 'smart render cache background pre-render red blue bar 智能 后台 预渲染 缓存 红蓝条', lambda: window.open_neural_cache_hub_dialog(0)),
        (tr('DirectML / ONNX Neural GPU Acceleration Hub (RIFE / LaMa / RNNoise)…'), 'directml onnx neural gpu rife lama esrgan rnnoise acceleration benchmark 神经网络 显卡加速 模型 测速', lambda: window.open_neural_cache_hub_dialog(1)),
        (tr('One-Click Multi-Platform Publish Kit (MP4 + 16:9 & 9:16 Covers + SRT + Chapters)…'), 'publish kit cover thumbnail 16:9 9:16 srt chapters bundle 发布包 封面 章节 字幕 打包', window.open_publish_kit_dialog),
        (tr('Pro Color Science (Dehaze / Backlight / Clarity / 8-Band HSL)…'), 'color dehaze backlight rescue clarity highlight rolloff hsl 8 band grain 去雾 逆光 清晰度 分区 调色 颗粒', lambda: window.open_pro_upgrade_studio_dialog(0)),
        (tr('Interactive Brush Liquefy (Push / Pinch / Bloat / Swirl)…'), 'brush liquefy warp push pinch bloat swirl portrait face body 液化 推拉 瘦脸 膨胀 漩涡 画笔', lambda: window.open_pro_upgrade_studio_dialog(1)),
        (tr('Continuous Analytical Curve Speed & Beat Auto-Ramp…'), 'continuous curve speed ramp beat auto smooth logarithmic pitch stft 连续 曲线变速 踩点 变速 变调 丝滑', lambda: window.open_pro_upgrade_studio_dialog(2)),
        (tr('Pro Formant Voice Changer, Musical Auto-Tune & DJ Scratch…'), 'audio voice formant pitch shift autotune scale robot dj vinyl scratch 变声 共振峰 电音 修音 搓盘 播音', lambda: window.open_pro_upgrade_studio_dialog(3)),
        (tr('Beauty & Atmosphere Auto-Edit Studio (Previewable Plan)…'), 'ai auto edit movie beauty portrait atmosphere sweet emotional fashion cinema beat plan 颜值 氛围 自动成片 情绪漫剪 计划', window.open_auto_movie_studio_dialog),
        (tr('Project Exchange Package (FCPXML / XML / EDL / OTIO / Handoff)…'), 'export project exchange fcpxml xmeml xml edl otio handoff bundle portable compatibility 工程交换 跨软件 导出 兼容报告 素材包', window.open_project_exchange_dialog),
        (tr('3D Camera Space Compositor, Dynamic Particles & OpenGL 3.3 GPU Benchmark…'), '3d camera space compositor dof bokeh particles flare speed lines opengl gpu 摄像机 空间合成 粒子 光斑 显卡测速', lambda: window.open_pro_studio_hub_dialog(0)),
        (tr('Interactive Smart Roto Brush (Optical-Flow) & Portrait Precision v4 Occlusion Shield…'), 'roto brush grabcut optical flow matte portrait v4 occlusion shield hands glasses 抠像 画笔 光流 人像遮挡 护眼', lambda: window.open_pro_studio_hub_dialog(1)),
        (tr('Real-Time Low-Latency Audio DSP, Submix Reverb Bus & Zero-Lag RAM Scrubbing…'), 'audio dsp realtime eq compressor gate submix reverb send ram scrub 实时音频 混音总线 混响 零延迟擦洗', lambda: window.open_pro_studio_hub_dialog(2)),
        (tr('VST3 / OpenFX External Plugin Scanner & Native Bridge…'), 'vst3 openfx ofx plugin host scanner bridge 插件 扫描 音效 滤镜', lambda: window.open_pro_studio_hub_dialog(3)),
        (tr('Install Desktop Shortcuts & .lumen File Association…'), 'install desktop shortcut start menu lumen association windows 安装 桌面快捷方式 文件关联', window.install_desktop_integration_ui),
    ]


class CommandPaletteDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._actions = collect_palette_actions(window)
        self.setWindowTitle(tr('Command Palette'))
        self.resize(520, 420)
        self.setStyleSheet(
            'QDialog { background: #161622; border: 1.5px solid #6b52c9; border-radius: 12px; }'
            'QLineEdit { background: #11111a; color: #f5f3ff; border: 1.5px solid #8a6bff; border-radius: 8px; padding: 9px 12px; font-size: 11pt; }'
            'QListWidget { background: #13131d; color: #e6e4f4; border: 1px solid #2a2940; border-radius: 8px; padding: 4px; outline: 0; }'
            'QLabel#paletteKbd { background: #232136; color: #b8aedb; border: 1px solid #3c385c; border-radius: 5px; padding: 3px 8px; font-family: Consolas, monospace; font-size: 9pt; }'
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr('Type a command (e.g. 踩点, 倒放, LUT, EDL, 去气口, beat)…'))
        top_row.addWidget(self.search, 1)
        kbd = QLabel(' / '.join(window.shortcuts.bindings['app.command_palette']))
        kbd.setVisible(bool(kbd.text()))
        kbd.setObjectName('paletteKbd')
        top_row.addWidget(kbd)
        layout.addLayout(top_row)

        self.results = QListWidget()
        self.results.setMouseTracking(True)
        self.results.setItemDelegate(_PaletteItemDelegate(self.results))
        layout.addWidget(self.results, 1)

        hint = QLabel(tr('Enter to run · Esc to close'))
        hint.setStyleSheet('color: #8f8ca8; font-size: 9pt; padding-left: 2px;')
        layout.addWidget(hint)

        self.search.textChanged.connect(self.filter_actions)
        self.search.returnPressed.connect(self.run_selected)
        self.results.itemActivated.connect(lambda *_: self.run_selected())
        self.filter_actions('')
        self.search.setFocus()

    def filter_actions(self, query: str):
        q = query.strip().lower()
        self.results.clear()
        for label, keywords, callback in self._actions:
            cat = _category_for(keywords)
            hay = f'{label} {keywords} {cat}'.lower()
            if not q or all(tok in hay for tok in q.split()):
                item = QListWidgetItem(str(label))
                item.setData(Qt.ItemDataRole.UserRole, callback)
                item.setData(_CATEGORY_ROLE, cat)
                self.results.addItem(item)
        if self.results.count() > 0:
            self.results.setCurrentRow(0)

    def run_selected(self):
        item = self.results.currentItem()
        if item is None:
            return
        callback = item.data(Qt.ItemDataRole.UserRole)
        self.accept()
        if callable(callback):
            callback()
