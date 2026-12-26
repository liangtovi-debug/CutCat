"""Offline Brand Kit (.ccbrand.json) persistence, validation, and 1-click project application."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from .model import CAPTION_ANIMATIONS, CaptionStyle

DEFAULT_BRAND_KIT_DIR = Path.home() / '.cutcat' / 'brand_kits'
_HEX_RE = re.compile(r'^#[0-9a-fA-F]{6}$')


@dataclass(frozen=True)
class BrandKit:
    name: str
    primary_color: str = '#7C5CFF'
    accent_color: str = '#2DD4BF'
    font_family: str = 'DejaVu Sans'
    font_size: int = 44
    caption_color: str = '#FFFFFF'
    caption_outline_color: str = '#000000'
    caption_outline_width: int = 2
    caption_box_enabled: bool = False
    caption_shadow_enabled: bool = False
    caption_animation: str = 'none'
    karaoke_highlight_color: str = '#FFD84D'
    lut_path: str = ''
    canvas_width: int = 1920
    canvas_height: int = 1080
    fps_num: int = 30
    fps_den: int = 1

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 120:
            raise ValueError('Brand kit name must be 1 to 120 characters.')
        for c in (
            self.primary_color, self.accent_color, self.caption_color,
            self.caption_outline_color, self.karaoke_highlight_color,
        ):
            if not isinstance(c, str) or not _HEX_RE.match(c):
                raise ValueError('Brand kit colors must use #RRGGBB format.')
        if self.caption_animation not in CAPTION_ANIMATIONS:
            raise ValueError('Unsupported caption animation in brand kit.')
        if not 1 <= int(self.font_size) <= 400:
            raise ValueError('Brand kit font size out of range.')
        if not 64 <= int(self.canvas_width) <= 8192 or not 64 <= int(self.canvas_height) <= 8192:
            raise ValueError('Brand kit canvas dimensions out of range.')

    def to_dict(self) -> dict:
        return {'schema': 1, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict) -> BrandKit:
        if not isinstance(data, dict):
            raise ValueError('Invalid brand kit JSON object.')
        clean = {k: v for k, v in data.items() if k != 'schema' and k in cls.__dataclass_fields__}
        return cls(**clean)


def capture_brand_kit_from_project(project, name: str) -> BrandKit:
    style: CaptionStyle = project.caption_style
    lut = ''
    for c in project.clips:
        if project.is_video_track(c.track) and c.grade.lut_path:
            lut = c.grade.lut_path
            break
    return BrandKit(
        name=name.strip(),
        font_family=style.font_family,
        font_size=int(style.font_size),
        caption_color=style.color,
        caption_outline_color=style.outline_color,
        caption_outline_width=int(style.outline_width),
        caption_box_enabled=bool(getattr(style, 'box_enabled', False)),
        caption_shadow_enabled=bool(getattr(style, 'shadow_enabled', False)),
        caption_animation=str(getattr(style, 'animation', 'none')),
        karaoke_highlight_color=str(getattr(style, 'karaoke_highlight_color', '#FFD84D')),
        lut_path=lut,
        canvas_width=int(project.width),
        canvas_height=int(project.height),
        fps_num=int(project.fps_num),
        fps_den=int(project.fps_den),
    )


def save_brand_kit(kit: BrandKit, directory: Path | None = None) -> Path:
    root = Path(directory) if directory is not None else DEFAULT_BRAND_KIT_DIR
    root.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r'[^a-zA-Z0-9_\u4e00-\u9fff-]+', '_', kit.name).strip('_') or 'brand'
    dest = root / f'{slug}.ccbrand.json'
    dest.write_text(json.dumps(kit.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')
    return dest


def load_brand_kit(path: Path) -> BrandKit:
    p = Path(path)
    raw = p.read_text(encoding='utf-8')
    if len(raw) > 256 * 1024:
        raise ValueError('Brand kit file exceeds 256 KiB limit.')
    return BrandKit.from_dict(json.loads(raw))


def list_brand_kits(directory: Path | None = None) -> list[tuple[Path, BrandKit]]:
    root = Path(directory) if directory is not None else DEFAULT_BRAND_KIT_DIR
    if not root.is_dir():
        return []
    found: list[tuple[Path, BrandKit]] = []
    for p in sorted(root.glob('*.ccbrand.json')):
        try:
            found.append((p, load_brand_kit(p)))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return found


def apply_brand_kit_to_editor(editor, kit: BrandKit, *, apply_canvas: bool = False) -> None:
    """Apply a Brand Kit's typography, style, and optional LUT/canvas in one atomic transaction."""
    cube = None
    if kit.lut_path and Path(kit.lut_path).is_file():
        from .color import load_look_cube
        cube = load_look_cube(kit.lut_path)
    editor.update_caption_style(
        font_family=kit.font_family,
        font_size=int(kit.font_size),
        color=kit.caption_color,
        outline_color=kit.caption_outline_color,
        outline_width=int(kit.caption_outline_width),
        box_enabled=bool(kit.caption_box_enabled),
        shadow_enabled=bool(kit.caption_shadow_enabled),
        animation=kit.caption_animation,
        karaoke_highlight_color=kit.karaoke_highlight_color,
    )
    if apply_canvas:
        editor.set_canvas_size(int(kit.canvas_width), int(kit.canvas_height))
    if cube is not None:
        for clip in list(editor.project.clips):
            if editor.project.is_video_track(clip.track) and not editor.project.is_track_edit_locked(clip.track):
                grade = deepcopy(clip.grade)
                grade.enabled = True
                grade.lut_path = kit.lut_path
                grade.lut_before_grade = False
                editor.update_clip(clip.id, grade=grade)
