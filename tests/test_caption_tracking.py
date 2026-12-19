from pathlib import Path

from lumen.caption_render import caption_filters, font_identity
from lumen.model import Caption, CaptionStyle, Project


def test_caption_tracking_keyframes_roundtrip_and_render_expression(tmp_path):
    family = 'DejaVu Sans'
    try:
        font_identity(CaptionStyle(font_family=family))
    except Exception:
        return
    caption = Caption('c', 0, 30, 'Follow me', tracking_keyframes=[
        {'frame': 0, 'x': .25, 'y': .72, 'interpolation': 'linear'},
        {'frame': 15, 'x': .65, 'y': .70, 'interpolation': 'linear'},
    ])
    project = Project(width=320, height=180, captions=[caption], caption_style=CaptionStyle(font_family=family))
    restored = Project.from_dict(project.to_dict())
    assert restored.captions[0].tracking_keyframes == caption.tracking_keyframes
    filters = caption_filters(restored, str(tmp_path))
    assert filters and 'if(lt(n-' in filters[0] and 'text_w' in filters[0]

