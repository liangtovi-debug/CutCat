"""24 Visual Fancy Title, 3D Neon, Variety & Cinema Subtitle Style Cards."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPen, QPixmap

from .title_templates import TITLE_TEMPLATES, TitleTemplate


EXTRA_FANCY_TEMPLATES: tuple[TitleTemplate, ...] = (
    TitleTemplate(
        key='neon_cyber_3d',
        name='3D Neon Cyber Glow',
        sample_en='CYBER PULSE',
        sample_zh='赛博霓虹 3D 发光',
        duration_sec=3.0,
        style_overrides={
            'font_size': 56, 'color': '#38BDF8', 'outline': 4, 'outline_color': '#7C3AED',
            'position': 'middle', 'offset_x': 0, 'offset_y': 0,
            'box_enabled': False, 'shadow_enabled': True, 'shadow_color': '#EC4899', 'shadow_offset': 5,
            'animation': 'pop_in', 'animation_frames': 8,
        },
        badge_color='#38BDF8',
    ),
    TitleTemplate(
        key='variety_gold_punch',
        name='Variety Gold Punch',
        sample_en='WHOA! PLOT TWIST!',
        sample_zh='高能预警！名场面来了',
        duration_sec=2.5,
        style_overrides={
            'font_size': 54, 'color': '#FFE047', 'outline': 5, 'outline_color': '#B91C1C',
            'position': 'middle', 'offset_x': 0, 'offset_y': -30,
            'box_enabled': False, 'shadow_enabled': True, 'shadow_color': '#000000', 'shadow_offset': 5,
            'animation': 'pop_in', 'animation_frames': 6,
        },
        badge_color='#FACC15',
    ),
    TitleTemplate(
        key='variety_bubble_pink',
        name='Cute Bubble Pop',
        sample_en='SO CUTE ♡',
        sample_zh='心动瞬间 ♡ 超可爱',
        duration_sec=3.0,
        style_overrides={
            'font_size': 42, 'color': '#FFFFFF', 'outline': 2, 'outline_color': '#BE185D',
            'position': 'bottom', 'offset_x': 0, 'offset_y': -50,
            'box_enabled': True, 'box_color': '#EC4899', 'box_opacity': 0.90, 'box_padding': 16,
            'shadow_enabled': True, 'shadow_offset': 3,
            'animation': 'pop_in', 'animation_frames': 8,
        },
        badge_color='#F472B6',
    ),
    TitleTemplate(
        key='cinema_gold_serif',
        name='Anamorphic Gold Cinema',
        sample_en='A FILM BY CUTCAT',
        sample_zh='电影级鎏金字幕',
        duration_sec=4.0,
        style_overrides={
            'font_size': 48, 'color': '#F6D38B', 'outline': 1, 'outline_color': '#1C1917',
            'position': 'middle', 'offset_x': 0, 'offset_y': 0,
            'box_enabled': False, 'shadow_enabled': True, 'shadow_offset': 4,
            'animation': 'fade', 'animation_frames': 14,
        },
        badge_color='#EAB308',
    ),
    TitleTemplate(
        key='retro_arcade_8bit',
        name='Retro Arcade Neon',
        sample_en='LEVEL UP +999',
        sample_zh='复古街机 · 火力全开',
        duration_sec=2.5,
        style_overrides={
            'font_size': 46, 'color': '#4ADE80', 'outline': 3, 'outline_color': '#052E16',
            'position': 'top', 'offset_x': 0, 'offset_y': 56,
            'box_enabled': True, 'box_color': '#090D16', 'box_opacity': 0.88, 'box_padding': 14,
            'shadow_enabled': True, 'shadow_color': '#16A34A', 'shadow_offset': 4,
            'animation': 'typewriter', 'animation_frames': 8,
        },
        badge_color='#4ADE80',
    ),
    TitleTemplate(
        key='podcast_host_badge',
        name='Podcast Host Tag',
        sample_en='HOST · EPISODE 12',
        sample_zh='主播 · 第 12 期深度对话',
        duration_sec=4.0,
        style_overrides={
            'font_size': 34, 'color': '#F8FAFC', 'outline': 0,
            'position': 'bottom', 'offset_x': -200, 'offset_y': -56,
            'box_enabled': True, 'box_color': '#1E293B', 'box_opacity': 0.90, 'box_padding': 16,
            'shadow_enabled': True, 'shadow_offset': 2,
            'animation': 'slide_up', 'animation_frames': 10,
        },
        badge_color='#60A5FA',
    ),
    TitleTemplate(
        key='docu_warm_parchment',
        name='Documentary Archival',
        sample_en='ARCHIVE · 1998',
        sample_zh='纪录片档案 · 经典瞬间',
        duration_sec=4.0,
        style_overrides={
            'font_size': 36, 'color': '#FEF3C7', 'outline': 1, 'outline_color': '#451A03',
            'position': 'bottom', 'offset_x': 0, 'offset_y': -38,
            'box_enabled': True, 'box_color': '#292524', 'box_opacity': 0.82, 'box_padding': 14,
            'shadow_enabled': False,
            'animation': 'fade', 'animation_frames': 10,
        },
        badge_color='#D97706',
    ),
    TitleTemplate(
        key='tech_terminal_code',
        name='Tech Terminal HUD',
        sample_en='> BENCHMARK: 60 FPS',
        sample_zh='> 科技评测 · 实测数据',
        duration_sec=3.0,
        style_overrides={
            'font_size': 34, 'color': '#2DD4BF', 'outline': 0,
            'position': 'top', 'offset_x': -180, 'offset_y': 48,
            'box_enabled': True, 'box_color': '#0B1120', 'box_opacity': 0.88, 'box_padding': 14,
            'shadow_enabled': True, 'shadow_offset': 2,
            'animation': 'typewriter', 'animation_frames': 10,
        },
        badge_color='#2DD4BF',
    ),
    TitleTemplate(
        key='pastel_vlog_cream',
        name='Cream Pastel Vlog',
        sample_en='sunday coffee walk',
        sample_zh='周日午后 · 温柔漫步',
        duration_sec=3.5,
        style_overrides={
            'font_size': 38, 'color': '#3F2E26', 'outline': 0,
            'position': 'bottom', 'offset_x': 0, 'offset_y': -42,
            'box_enabled': True, 'box_color': '#FDEBD0', 'box_opacity': 0.92, 'box_padding': 14,
            'shadow_enabled': False,
            'animation': 'fade', 'animation_frames': 8,
        },
        badge_color='#FDBA74',
    ),
    TitleTemplate(
        key='sports_impact_slam',
        name='Sports Highlight Slam',
        sample_en='MATCH POINT!',
        sample_zh='绝杀时刻！全场沸腾',
        duration_sec=2.5,
        style_overrides={
            'font_size': 58, 'color': '#FFFFFF', 'outline': 5, 'outline_color': '#DC2626',
            'position': 'middle', 'offset_x': 0, 'offset_y': 0,
            'box_enabled': False, 'shadow_enabled': True, 'shadow_color': '#000000', 'shadow_offset': 6,
            'animation': 'zoom_in', 'animation_frames': 5,
        },
        badge_color='#EF4444',
    ),
    TitleTemplate(
        key='karaoke_emerald_wave',
        name='Emerald Karaoke Wave',
        sample_en='Feel the rhythm live',
        sample_zh='律动翡翠逐字卡拉 OK',
        duration_sec=3.5,
        style_overrides={
            'font_size': 44, 'color': '#E2E8F0', 'outline': 3,
            'position': 'bottom', 'offset_x': 0, 'offset_y': -34,
            'box_enabled': False, 'shadow_enabled': True, 'shadow_offset': 3,
            'animation': 'karaoke', 'karaoke_highlight_color': '#34D399',
        },
        badge_color='#10B981',
    ),
    TitleTemplate(
        key='breaking_alert_banner',
        name='Breaking Alert Banner',
        sample_en='BREAKING · MUST WATCH',
        sample_zh='重磅速递 · 必看焦点',
        duration_sec=3.5,
        style_overrides={
            'font_size': 36, 'color': '#FFFFFF', 'outline': 0,
            'position': 'top', 'offset_x': 0, 'offset_y': 40,
            'box_enabled': True, 'box_color': '#DC2626', 'box_opacity': 0.94, 'box_padding': 14,
            'shadow_enabled': True, 'shadow_offset': 3,
            'animation': 'slide_up', 'animation_frames': 8,
        },
        badge_color='#F87171',
    ),
)

ALL_FANCY_TITLE_STYLES: tuple[TitleTemplate, ...] = TITLE_TEMPLATES + EXTRA_FANCY_TEMPLATES


def render_title_style_icon(tpl: TitleTemplate, *, width: int = 96, height: int = 54) -> QIcon:
    """Paint a crisp miniature visual thumbnail showing the exact fancy title look."""
    pm = QPixmap(width, height)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    grad = QLinearGradient(0, 0, width, height)
    grad.setColorAt(0.0, QColor('#131624'))
    grad.setColorAt(1.0, QColor('#1E2236'))
    p.setBrush(grad)
    p.setPen(QPen(QColor(tpl.badge_color), 1.4))
    p.drawRoundedRect(QRectF(1.0, 1.0, width - 2.0, height - 2.0), 7.0, 7.0)

    ov = tpl.style_overrides
    box_on = bool(ov.get('box_enabled', False))
    txt_col = QColor(str(ov.get('color', '#FFFFFF')))
    outline_col = QColor(str(ov.get('outline_color', '#000000')))
    shadow_on = bool(ov.get('shadow_enabled', False))
    shadow_col = QColor(str(ov.get('shadow_color', '#000000')))

    if box_on:
        bcol = QColor(str(ov.get('box_color', '#18132B')))
        bcol.setAlpha(int(round(float(ov.get('box_opacity', 0.85)) * 240)))
        p.setBrush(bcol)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(10.0, 12.0, width - 20.0, height - 24.0), 5.0, 5.0)

    glyph = '花字 Aa' if ov.get('animation') != 'karaoke' else '♪ 逐字'
    font = QFont('Microsoft YaHei UI', 10, QFont.Weight.Bold)
    p.setFont(font)
    text_r = QRectF(6.0, 6.0, width - 12.0, height - 12.0)

    if shadow_on:
        p.setPen(shadow_col)
        p.drawText(text_r.translated(1.8, 1.8), Qt.AlignmentFlag.AlignCenter, glyph)
    if int(ov.get('outline', 0)) > 0:
        p.setPen(outline_col)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            p.drawText(text_r.translated(dx, dy), Qt.AlignmentFlag.AlignCenter, glyph)
    p.setPen(txt_col)
    p.drawText(text_r, Qt.AlignmentFlag.AlignCenter, glyph)

    # Tiny color accent bar at bottom edge
    p.setBrush(QColor(tpl.badge_color))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(QRectF(14.0, height - 6.0, width - 28.0, 2.5), 1.2, 1.2)
    p.end()
    return QIcon(pm)
