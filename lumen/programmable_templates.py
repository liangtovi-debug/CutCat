"""Programmable Parametric Templates Engine (Alan §3.2 — Templates as Code + MCP Callable).

Includes 10 built-in commercial-safe studio templates + user-saved custom templates under
`~/.cutcat/user_templates/`. Every template is parameterized JSON that applies canvas ratio,
Canvas Background Fill, color grade look, non-destructive Rust clip animations, curve speed,
Flower-Text subtitle style, and voice polish in 1 atomic Undo step (GUI & MCP parity).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from .clip_creative_configs import (
    CanvasBackgroundConfig,
    ClipAnimationConfig,
    FLOWER_TEXT_PRESETS,
    VoiceChangerConfig,
)


@dataclass(frozen=True)
class ProgrammableTemplate:
    id: str
    name_zh: str
    name_en: str
    category: str
    description_zh: str
    width: int = 1920
    height: int = 1080
    canvas_bg_mode: str = 'black'
    canvas_bg_blur: float = 0.55
    canvas_bg_primary: str = '#181624'
    canvas_bg_secondary: str = '#3A2D5C'
    in_preset: str = ''
    in_frames: int = 15
    out_preset: str = ''
    out_frames: int = 15
    combo_preset: str = ''
    flower_text_key: str = 'minimal_clean'
    voice_preset: str = ''
    grade_exposure: float = 0.0
    grade_contrast: float = 1.0
    grade_saturation: float = 1.0
    grade_temperature: float = 0.0
    curve_speed_points: tuple[tuple[float, float], ...] = ()
    license_note: str = 'CutCat Original · 100% Commercial-Safe'
    is_custom: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['curve_speed_points'] = [[float(x), float(y)] for x, y in self.curve_speed_points]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, is_custom: bool = True) -> 'ProgrammableTemplate':
        pts = tuple((float(p[0]), float(p[1])) for p in (data.get('curve_speed_points') or ()) if len(p) == 2)
        return cls(
            id=str(data['id']),
            name_zh=str(data.get('name_zh', data['id'])),
            name_en=str(data.get('name_en', data['id'])),
            category=str(data.get('category', 'custom')),
            description_zh=str(data.get('description_zh', '')),
            width=int(data.get('width', 1920)),
            height=int(data.get('height', 1080)),
            canvas_bg_mode=str(data.get('canvas_bg_mode', 'black')),
            canvas_bg_blur=float(data.get('canvas_bg_blur', 0.55)),
            canvas_bg_primary=str(data.get('canvas_bg_primary', '#181624')),
            canvas_bg_secondary=str(data.get('canvas_bg_secondary', '#3A2D5C')),
            in_preset=str(data.get('in_preset', '')),
            in_frames=int(data.get('in_frames', 15)),
            out_preset=str(data.get('out_preset', '')),
            out_frames=int(data.get('out_frames', 15)),
            combo_preset=str(data.get('combo_preset', '')),
            flower_text_key=str(data.get('flower_text_key', 'minimal_clean')),
            voice_preset=str(data.get('voice_preset', '')),
            grade_exposure=float(data.get('grade_exposure', 0.0)),
            grade_contrast=float(data.get('grade_contrast', 1.0)),
            grade_saturation=float(data.get('grade_saturation', 1.0)),
            grade_temperature=float(data.get('grade_temperature', 0.0)),
            curve_speed_points=pts,
            license_note=str(data.get('license_note', 'User Custom Preset')),
            is_custom=is_custom,
        )


BUILTIN_TEMPLATES: tuple[ProgrammableTemplate, ...] = (
    ProgrammableTemplate(
        id='vertical_talking_head',
        name_zh='竖屏爆款口播',
        name_en='Vertical Viral Talking Head',
        category='short_form',
        description_zh='9:16 竖屏 · 17 采样画布模糊填充 · 综艺醒目黄花字 · 轻快推进动画 · 播音磁感润色',
        width=1080, height=1920,
        canvas_bg_mode='blur', canvas_bg_blur=0.68,
        in_preset='zoom_in', in_frames=12, out_preset='fade_out', out_frames=10,
        flower_text_key='variety_yellow', voice_preset='broadcast_polish',
        grade_exposure=0.10, grade_contrast=1.08, grade_saturation=1.08, grade_temperature=0.05,
    ),
    ProgrammableTemplate(
        id='cinematic_vlog',
        name_zh='电影感青橙 Vlog',
        name_en='Cinematic Teal-Orange Vlog',
        category='vlog',
        description_zh='16:9 电影比例 · 柔和胶片对比 · 电影黑金描边字幕 · 渐显渐隐叙事节奏',
        width=1920, height=1080,
        canvas_bg_mode='black',
        in_preset='fade_in', in_frames=18, out_preset='fade_out', out_frames=18,
        flower_text_key='cinema_gold',
        grade_exposure=0.05, grade_contrast=1.14, grade_saturation=1.12, grade_temperature=0.12,
    ),
    ProgrammableTemplate(
        id='tech_review_clean',
        name_zh='科技数码测评',
        name_en='Clean Tech Review',
        category='knowledge',
        description_zh='16:9 高锐度清冷风格 · 赛博薄荷蓝信息卡片字幕 · 弹跳利落转场入场',
        width=1920, height=1080,
        canvas_bg_mode='gradient', canvas_bg_primary='#0B1021', canvas_bg_secondary='#1E294B',
        in_preset='bounce_pop', in_frames=10, out_preset='fade_out', out_frames=10,
        flower_text_key='cyber_cyan',
        grade_exposure=0.08, grade_contrast=1.12, grade_saturation=1.04, grade_temperature=-0.08,
    ),
    ProgrammableTemplate(
        id='beat_montage_amv',
        name_zh='高燃节奏卡点混剪',
        name_en='Beat Montage Speed Ramp',
        category='montage',
        description_zh='16:9 英雄时刻解析曲线变速 · 节拍律动组合动效 · 爆款红底白字冲击花字',
        width=1920, height=1080,
        canvas_bg_mode='black',
        in_preset='zoom_out', in_frames=10, combo_preset='pulse_beat',
        flower_text_key='viral_crimson',
        grade_contrast=1.18, grade_saturation=1.20,
        curve_speed_points=((0.0, 2.2), (0.35, 0.4), (0.65, 0.4), (1.0, 2.2)),
    ),
    ProgrammableTemplate(
        id='bilingual_edu',
        name_zh='双语知识干货课堂',
        name_en='Bilingual Knowledge Explainer',
        category='knowledge',
        description_zh='16:9 舒适通透白平衡 · 清新奶油底框易读字幕 · 播音磁感人声增强',
        width=1920, height=1080,
        canvas_bg_mode='solid', canvas_bg_primary='#151422',
        in_preset='slide_up', in_frames=12, out_preset='fade_out', out_frames=12,
        flower_text_key='cream_pill', voice_preset='broadcast_polish',
        grade_exposure=0.12, grade_contrast=1.05, grade_saturation=1.02,
    ),
    ProgrammableTemplate(
        id='podcast_clip_9x16',
        name_zh='播客精华竖屏切片',
        name_en='Vertical Podcast Highlight',
        category='short_form',
        description_zh='9:16 竖屏深紫工作室渐变背景 · 卡拉OK逐词高亮花字 · 播音磁感人声',
        width=1080, height=1920,
        canvas_bg_mode='gradient', canvas_bg_primary='#17102E', canvas_bg_secondary='#382266',
        in_preset='fade_in', in_frames=10,
        flower_text_key='karaoke_mint', voice_preset='broadcast_polish',
        grade_contrast=1.06, grade_saturation=1.05,
    ),
    ProgrammableTemplate(
        id='food_cafe_warm',
        name_zh='美食探店暖金氛围',
        name_en='Warm Cafe & Food Reel',
        category='short_form',
        description_zh='9:16 暖阳焦糖色调 · 强模糊压暗背景 · 奶油卡片字幕 · 电影推镜微动态',
        width=1080, height=1920,
        canvas_bg_mode='blur', canvas_bg_blur=0.80,
        combo_preset='cinema_ken_burns',
        flower_text_key='cream_pill',
        grade_exposure=0.06, grade_contrast=1.10, grade_saturation=1.18, grade_temperature=0.18,
    ),
    ProgrammableTemplate(
        id='travel_aerial_hdr',
        name_zh='旅行航拍风光大片',
        name_en='Travel Aerial Cinema',
        category='vlog',
        description_zh='16:9 高通透风景调色 · 电影推镜缓动 · 极简白字柔影字幕',
        width=1920, height=1080,
        canvas_bg_mode='black',
        in_preset='fade_in', in_frames=24, out_preset='fade_out', out_frames=24, combo_preset='cinema_ken_burns',
        flower_text_key='minimal_clean',
        grade_exposure=0.04, grade_contrast=1.15, grade_saturation=1.16, grade_temperature=0.04,
    ),
    ProgrammableTemplate(
        id='cyber_neon_opener',
        name_zh='赛博霓虹炫彩开场',
        name_en='Cyberpunk Neon Opener',
        category='montage',
        description_zh='16:9 高对比赛博冷紫调色 · 霓虹发光紫花字 · 旋转入场 + 悬浮漂移',
        width=1920, height=1080,
        canvas_bg_mode='gradient', canvas_bg_primary='#0F0724', canvas_bg_secondary='#2E1065',
        in_preset='spin_in', in_frames=14, combo_preset='float_drift',
        flower_text_key='neon_violet',
        grade_contrast=1.20, grade_saturation=1.25, grade_temperature=-0.16,
    ),
    ProgrammableTemplate(
        id='minimal_doc',
        name_zh='极简人文纪录片',
        name_en='Minimal Documentary',
        category='vlog',
        description_zh='16:9 克制低饱和电影影调 · 柔和渐显渐隐 · 极简白字柔影',
        width=1920, height=1080,
        canvas_bg_mode='black',
        in_preset='fade_in', in_frames=20, out_preset='fade_out', out_frames=20,
        flower_text_key='minimal_clean',
        grade_contrast=1.08, grade_saturation=0.86, grade_temperature=-0.03,
    ),
)


def user_templates_dir() -> Path:
    d = Path.home() / '.cutcat' / 'user_templates'
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_all_templates(*, custom_dir: Path | None = None) -> list[ProgrammableTemplate]:
    out = list(BUILTIN_TEMPLATES)
    cdir = custom_dir if custom_dir is not None else user_templates_dir()
    if cdir.is_dir():
        for p in sorted(cdir.glob('*.json')):
            try:
                data = json.loads(p.read_text(encoding='utf-8'))
                out.append(ProgrammableTemplate.from_dict(data, is_custom=True))
            except Exception:
                continue
    return out


def get_template_by_id(template_id: str, *, custom_dir: Path | None = None) -> ProgrammableTemplate | None:
    tid = str(template_id or '').strip()
    for t in list_all_templates(custom_dir=custom_dir):
        if t.id == tid:
            return t
    return None


def save_custom_template_from_project(
    project,
    name_zh: str,
    description_zh: str = '',
    *,
    custom_dir: Path | None = None,
) -> ProgrammableTemplate:
    """Capture the current project's canvas, background, primary clip look & subtitle style as a reusable template."""
    slug = re.sub(r'[^a-zA-Z0-9_\u4e00-\u9fff]+', '_', name_zh.strip()).strip('_')[:36] or 'custom_template'
    tid = f'user_{slug}'
    bg = getattr(project, 'canvas_background', None) or CanvasBackgroundConfig()
    v_clips = [c for c in getattr(project, 'clips', ()) if project.is_video_track(c.track)]
    c0 = v_clips[0] if v_clips else (project.clips[0] if getattr(project, 'clips', ()) else None)
    anim = getattr(c0, 'clip_animation', None) if c0 is not None else None
    vc = getattr(c0, 'voice_changer', None) if c0 is not None else None
    grade = getattr(c0, 'grade', None) if c0 is not None else None
    pts = tuple(tuple(p) for p in (getattr(c0, 'curve_speed_points', None) or ())) if c0 is not None else ()

    tpl = ProgrammableTemplate(
        id=tid,
        name_zh=name_zh.strip() or tid,
        name_en=name_zh.strip() or tid,
        category='custom',
        description_zh=description_zh.strip() or f'{project.width}×{project.height} 自定义工程模板',
        width=int(project.width),
        height=int(project.height),
        canvas_bg_mode=bg.mode,
        canvas_bg_blur=float(bg.blur_strength),
        canvas_bg_primary=bg.color_primary,
        canvas_bg_secondary=bg.color_secondary,
        in_preset=anim.in_preset if anim else '',
        in_frames=int(anim.in_duration_frames) if anim else 15,
        out_preset=anim.out_preset if anim else '',
        out_frames=int(anim.out_duration_frames) if anim else 15,
        combo_preset=anim.combo_preset if anim else '',
        voice_preset=vc.preset if vc else '',
        grade_exposure=float(getattr(grade, 'exposure', 0.0)) if grade else 0.0,
        grade_contrast=float(getattr(grade, 'contrast', 1.0)) if grade else 1.0,
        grade_saturation=float(getattr(grade, 'saturation', 1.0)) if grade else 1.0,
        grade_temperature=float(getattr(grade, 'temperature', 0.0)) if grade else 0.0,
        curve_speed_points=pts,
        is_custom=True,
    )
    cdir = custom_dir if custom_dir is not None else user_templates_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / f'{tid}.json').write_text(json.dumps(tpl.to_dict(), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return tpl


def apply_programmable_template(
    editor,
    template_id: str,
    *,
    overrides: dict[str, Any] | None = None,
    custom_dir: Path | None = None,
) -> dict[str, Any]:
    """Apply a programmable template atomically to the entire project (1 single Undo step!)."""
    tpl = get_template_by_id(template_id, custom_dir=custom_dir)
    if tpl is None:
        raise ValueError(f'Unknown template: {template_id}')
    ov = dict(overrides or {})
    w = int(ov.get('width', tpl.width))
    h = int(ov.get('height', tpl.height))
    flower_by_key = {f['key']: f for f in FLOWER_TEXT_PRESETS}
    f_spec = flower_by_key.get(str(ov.get('flower_text_key', tpl.flower_text_key)))

    def _mutate():
        proj = editor.project
        proj.width = max(128, min(7680, w))
        proj.height = max(128, min(7680, h))
        proj.canvas_background = CanvasBackgroundConfig(
            mode=str(ov.get('canvas_bg_mode', tpl.canvas_bg_mode)),
            blur_strength=float(ov.get('canvas_bg_blur', tpl.canvas_bg_blur)),
            color_primary=str(ov.get('canvas_bg_primary', tpl.canvas_bg_primary)),
            color_secondary=str(ov.get('canvas_bg_secondary', tpl.canvas_bg_secondary)),
        )
        if f_spec is not None:
            st = proj.caption_style
            st.color = f_spec['color']
            st.outline_color = f_spec['outline_color']
            st.outline_width = int(f_spec['outline_width'])
            st.shadow_enabled = bool(f_spec['shadow_enabled'])
            st.shadow_color = f_spec.get('shadow_color', st.shadow_color)
            st.shadow_offset = int(f_spec.get('shadow_offset', st.shadow_offset))
            st.box_enabled = bool(f_spec['box_enabled'])
            st.box_color = f_spec.get('box_color', st.box_color)
            st.box_opacity = float(f_spec.get('box_opacity', st.box_opacity))
            st.box_padding = int(f_spec.get('box_padding', st.box_padding))
            st.karaoke_highlight_color = f_spec.get('karaoke_highlight_color', st.karaoke_highlight_color)
            st.animation = str(f_spec.get('animation', st.animation))

        clips_updated = 0
        for c in proj.clips:
            if proj.is_video_track(c.track):
                c.clip_animation = ClipAnimationConfig(
                    in_preset=tpl.in_preset,
                    in_duration_frames=max(1, min(600, tpl.in_frames)),
                    out_preset=tpl.out_preset,
                    out_duration_frames=max(1, min(600, tpl.out_frames)),
                    combo_preset=tpl.combo_preset,
                )
                if hasattr(c, 'grade') and c.grade is not None:
                    c.grade.exposure = float(tpl.grade_exposure)
                    c.grade.contrast = float(tpl.grade_contrast)
                    c.grade.saturation = float(tpl.grade_saturation)
                    c.grade.temperature = float(tpl.grade_temperature)
                if tpl.curve_speed_points and len(tpl.curve_speed_points) >= 2:
                    c.curve_speed_points = [(float(x), float(y)) for x, y in tpl.curve_speed_points]
                clips_updated += 1
            if tpl.voice_preset:
                c.voice_changer = VoiceChangerConfig.from_preset(tpl.voice_preset)
        return clips_updated

    updated_count = editor._commit(_mutate)
    return {
        'template_id': tpl.id,
        'name_zh': tpl.name_zh,
        'width': w,
        'height': h,
        'clips_updated': int(updated_count),
    }
