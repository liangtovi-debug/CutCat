"""Offline Curated Project Template Center (12 Complete Creator Blueprints + .cctpl.json Export/Import)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from .live_fx_stack import LiveFxNode, LiveFxStack
from .model import Grade


@dataclass(frozen=True)
class ProjectTemplateBlueprint:
    id: str
    name: str
    category: str           # 'Vlog' | 'Podcast' | 'Shorts' | 'Cinema' | 'Editorial'
    description: str
    width: int
    height: int
    fps_num: int
    fps_den: int
    target_lufs: float
    grade_exposure: float = 0.0
    grade_contrast: float = 1.0
    grade_saturation: float = 1.0
    grade_temperature: float = 0.0
    live_fx_nodes: tuple[dict[str, Any], ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> 'ProjectTemplateBlueprint':
        data = json.loads(raw)
        valid = {f for f in cls.__dataclass_fields__}
        clean = {k: v for k, v in data.items() if k in valid}
        if 'live_fx_nodes' in clean:
            clean['live_fx_nodes'] = tuple(clean['live_fx_nodes'])
        return cls(**clean)


CURATED_PROJECT_TEMPLATES: tuple[ProjectTemplateBlueprint, ...] = (
    ProjectTemplateBlueprint(
        id='vlog_travel_4k', name='Travel Vlog 4K Cinema', category='Vlog',
        description='16:9 4K 30fps warm travel look with gentle tripod breathing & crisp saturation.',
        width=3840, height=2160, fps_num=30, fps_den=1, target_lufs=-14.0,
        grade_exposure=0.05, grade_contrast=1.08, grade_saturation=1.10, grade_temperature=0.08,
        live_fx_nodes=({'kind': 'camera_shake', 'opacity': 0.35, 'params': {'preset': 'breathing', 'intensity': 0.30}},),
    ),
    ProjectTemplateBlueprint(
        id='podcast_talk_1080', name='Broadcast Podcast & Interview Studio', category='Podcast',
        description='16:9 1080p 30fps clean skin neutral grade tuned for -16 LUFS vocal clarity.',
        width=1920, height=1080, fps_num=30, fps_den=1, target_lufs=-16.0,
        grade_exposure=0.04, grade_contrast=1.04, grade_saturation=1.02, grade_temperature=0.02,
    ),
    ProjectTemplateBlueprint(
        id='viral_shorts_916', name='Viral Vertical Shorts 9:16 60fps', category='Shorts',
        description='1080x1920 60fps punchy high-contrast mobile feed grade ready for bold captions.',
        width=1080, height=1920, fps_num=60, fps_den=1, target_lufs=-14.0,
        grade_exposure=0.06, grade_contrast=1.12, grade_saturation=1.14, grade_temperature=0.03,
    ),
    ProjectTemplateBlueprint(
        id='amv_beat_montage', name='AMV / Music Beat Montage 60fps', category='Shorts',
        description='16:9 1080p 60fps high-pop color with subtle RGB glitch edge energy.',
        width=1920, height=1080, fps_num=60, fps_den=1, target_lufs=-14.0,
        grade_contrast=1.16, grade_saturation=1.20,
        live_fx_nodes=({'kind': 'retro_glitch', 'opacity': 0.25, 'params': {'mode': 'rgb_glitch', 'intensity': 0.35, 'chromatic_shift': 6.0}},),
    ),
    ProjectTemplateBlueprint(
        id='cinema_trailer_239', name='Anamorphic Cinema Trailer (2.39:1)', category='Cinema',
        description='2560x1080 24fps widescreen cinema canvas with cool shadows, rich contrast & shallow bokeh.',
        width=2560, height=1080, fps_num=24, fps_den=1, target_lufs=-24.0,
        grade_contrast=1.15, grade_saturation=0.95, grade_temperature=-0.06,
        live_fx_nodes=({'kind': 'bokeh_tilt_shift', 'opacity': 0.65, 'params': {'mode': 'radial', 'focus_radius': 0.34, 'blur_radius': 14.0}},),
    ),
    ProjectTemplateBlueprint(
        id='tech_tutorial_loupe', name='Tech Review & Tutorial 60fps', category='Editorial',
        description='16:9 1080p 60fps crisp neutral screen capture profile with live Magnifier Loupe ready.',
        width=1920, height=1080, fps_num=60, fps_den=1, target_lufs=-14.0,
        grade_contrast=1.05, grade_saturation=1.03,
        live_fx_nodes=({'kind': 'callout_loupe', 'opacity': 1.0, 'params': {'style': 'magnifier_loupe', 'target_x': 0.55, 'target_y': 0.45, 'zoom_factor': 2.5}},),
    ),
    ProjectTemplateBlueprint(
        id='documentary_finance', name='Documentary & Finance Explainer', category='Editorial',
        description='16:9 1080p 24fps refined moody grade tailored for animated charts & narration.',
        width=1920, height=1080, fps_num=24, fps_den=1, target_lufs=-16.0,
        grade_contrast=1.10, grade_saturation=0.88, grade_temperature=-0.04,
    ),
    ProjectTemplateBlueprint(
        id='music_lyric_video', name='Music & Karaoke Lyric Video', category='Shorts',
        description='16:9 1080p 30fps atmospheric contrast tuned for vibrant synced lyrics.',
        width=1920, height=1080, fps_num=30, fps_den=1, target_lufs=-14.0,
        grade_exposure=-0.04, grade_contrast=1.14, grade_saturation=1.12,
    ),
    ProjectTemplateBlueprint(
        id='wedding_cinema_film', name='Romantic Wedding Cinema Film', category='Cinema',
        description='16:9 4K 24fps warm airy film look with delicate highlight softness.',
        width=3840, height=2160, fps_num=24, fps_den=1, target_lufs=-16.0,
        grade_exposure=0.08, grade_contrast=0.96, grade_saturation=1.04, grade_temperature=0.10,
    ),
    ProjectTemplateBlueprint(
        id='product_commercial_1x1', name='Social Square Product Commercial (1:1)', category='Shorts',
        description='1080x1080 30fps clean bright commercial canvas with crisp brand watermark bug.',
        width=1080, height=1080, fps_num=30, fps_den=1, target_lufs=-14.0,
        grade_exposure=0.06, grade_contrast=1.08, grade_saturation=1.08,
        live_fx_nodes=({'kind': 'watermark', 'opacity': 0.65, 'params': {'mode': 'corner_bug', 'text': 'OFFICIAL BRAND'}},),
    ),
    ProjectTemplateBlueprint(
        id='gaming_highlight_60', name='Gaming Highlight Reel 60fps', category='Shorts',
        description='16:9 1080p 60fps ultra-vivid highlight canvas with punchy clarity.',
        width=1920, height=1080, fps_num=60, fps_den=1, target_lufs=-14.0,
        grade_contrast=1.14, grade_saturation=1.18,
    ),
    ProjectTemplateBlueprint(
        id='news_broadcast_r128', name='EBU R128 Broadcast News Report', category='Podcast',
        description='16:9 1080p 25fps European broadcast compliant profile (-23 LUFS standard).',
        width=1920, height=1080, fps_num=25, fps_den=1, target_lufs=-23.0,
        grade_contrast=1.03, grade_saturation=1.00,
    ),
)


def get_template_by_id(template_id: str) -> ProjectTemplateBlueprint:
    for tpl in CURATED_PROJECT_TEMPLATES:
        if tpl.id == template_id:
            return tpl
    return CURATED_PROJECT_TEMPLATES[0]


def apply_template_to_project(editor, tpl: ProjectTemplateBlueprint, *, apply_to_existing_clips: bool = True) -> int:
    """Apply a ProjectTemplateBlueprint's canvas specs, look grade & live FX stack to a project."""
    proj = editor.project
    proj.width = int(tpl.width)
    proj.height = int(tpl.height)
    proj.fps_num = int(tpl.fps_num)
    proj.fps_den = int(tpl.fps_den)
    proj.validate()

    updated_clips = 0
    if apply_to_existing_clips:
        nodes = tuple(
            LiveFxNode(kind=str(n['kind']), opacity=float(n.get('opacity', 1.0)), params=dict(n.get('params') or {}))
            for n in tpl.live_fx_nodes
        )
        fx_stack = LiveFxStack(nodes=nodes) if nodes else None
        for clip in proj.clips:
            if proj.is_video_track(clip.track):
                new_grade = Grade(
                    enabled=True,
                    exposure=tpl.grade_exposure,
                    contrast=tpl.grade_contrast,
                    saturation=tpl.grade_saturation,
                    temperature=tpl.grade_temperature,
                )
                editor.update_clip(clip.id, grade=new_grade, live_fx_stack=fx_stack)
                updated_clips += 1
    return updated_clips
