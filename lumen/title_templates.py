"""Curated Title Cards & Lower-Third Templates for one-click timeline insertion."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TitleTemplate:
    key: str
    name: str
    sample_en: str
    sample_zh: str
    duration_sec: float
    style_overrides: dict[str, Any]
    badge_color: str


TITLE_TEMPLATES: tuple[TitleTemplate, ...] = (
    TitleTemplate(
        key='opening_hero',
        name='Opening Hero Title',
        sample_en='STORY TITLE',
        sample_zh='开篇主标题',
        duration_sec=3.0,
        style_overrides={
            'font_size': 64, 'color': '#FFFFFF', 'outline': 3,
            'position': 'middle', 'offset_x': 0, 'offset_y': 0,
            'box_enabled': False, 'shadow_enabled': True, 'shadow_offset': 4,
            'animation': 'fade', 'animation_frames': 12,
        },
        badge_color='#7C5CFF',
    ),
    TitleTemplate(
        key='lower_third_speaker',
        name='Lower Third · Speaker',
        sample_en='Alex Chen · Lead Editor',
        sample_zh='陈明 · 剪辑指导',
        duration_sec=4.0,
        style_overrides={
            'font_size': 36, 'color': '#FFFFFF', 'outline': 0,
            'position': 'bottom', 'offset_x': -220, 'offset_y': -52,
            'box_enabled': True, 'box_color': '#18132B', 'box_opacity': 0.85, 'box_padding': 16,
            'shadow_enabled': True, 'shadow_offset': 2,
            'animation': 'slide_up', 'animation_frames': 10,
        },
        badge_color='#38BDF8',
    ),
    TitleTemplate(
        key='chapter_banner',
        name='Chapter Banner',
        sample_en='CHAPTER 01 · THE JOURNEY',
        sample_zh='第一章 · 启程',
        duration_sec=3.0,
        style_overrides={
            'font_size': 44, 'color': '#FFE08A', 'outline': 2,
            'position': 'top', 'offset_x': 0, 'offset_y': 64,
            'box_enabled': True, 'box_color': '#0F111A', 'box_opacity': 0.78, 'box_padding': 14,
            'shadow_enabled': True, 'shadow_offset': 2,
            'animation': 'pop', 'animation_frames': 8,
        },
        badge_color='#F59E0B',
    ),
    TitleTemplate(
        key='karaoke_neon',
        name='Neon Karaoke Lyric',
        sample_en='Sing along every single word',
        sample_zh='逐字高亮高燃歌词字幕',
        duration_sec=3.5,
        style_overrides={
            'font_size': 44, 'color': '#EAEAF5', 'outline': 3,
            'position': 'bottom', 'offset_x': 0, 'offset_y': -36,
            'box_enabled': False, 'shadow_enabled': True, 'shadow_offset': 3,
            'animation': 'karaoke', 'karaoke_highlight_color': '#FFE047',
        },
        badge_color='#EC4899',
    ),
    TitleTemplate(
        key='callout_subscribe',
        name='Action Callout Pill',
        sample_en='★ LIKE & FOLLOW FOR MORE',
        sample_zh='★ 点赞关注 · 不迷路',
        duration_sec=3.0,
        style_overrides={
            'font_size': 34, 'color': '#FFFFFF', 'outline': 0,
            'position': 'bottom', 'offset_x': 0, 'offset_y': -78,
            'box_enabled': True, 'box_color': '#6D3BFF', 'box_opacity': 0.92, 'box_padding': 16,
            'shadow_enabled': True, 'shadow_offset': 3,
            'animation': 'pop', 'animation_frames': 8,
        },
        badge_color='#A855F7',
    ),
    TitleTemplate(
        key='quote_card',
        name='Editorial Quote Card',
        sample_en='“Great stories happen in the cut.”',
        sample_zh='“好故事诞生于每一次精准剪辑。”',
        duration_sec=4.0,
        style_overrides={
            'font_size': 42, 'color': '#F8F9FF', 'outline': 0,
            'position': 'middle', 'offset_x': 0, 'offset_y': 0,
            'box_enabled': True, 'box_color': '#10131C', 'box_opacity': 0.82, 'box_padding': 22,
            'shadow_enabled': False,
            'animation': 'fade', 'animation_frames': 12,
        },
        badge_color='#2DD4BF',
    ),
    TitleTemplate(
        key='vlog_date_stamp',
        name='Vlog Date & Location',
        sample_en='DEC 24 · TOKYO',
        sample_zh='12月24日 · 城市漫游',
        duration_sec=3.5,
        style_overrides={
            'font_size': 30, 'color': '#F5F7FF', 'outline': 1,
            'position': 'top', 'offset_x': -240, 'offset_y': 42,
            'box_enabled': True, 'box_color': '#141722', 'box_opacity': 0.72, 'box_padding': 10,
            'shadow_enabled': False,
            'animation': 'typewriter', 'animation_frames': 10,
        },
        badge_color='#34D399',
    ),
    TitleTemplate(
        key='cinema_bilingual',
        name='Cinema Subtitle Bar',
        sample_en='Quiet moments speak loudest.',
        sample_zh='静谧瞬间，往往最动人心弦。',
        duration_sec=3.5,
        style_overrides={
            'font_size': 36, 'color': '#FFFDF5', 'outline': 2,
            'position': 'bottom', 'offset_x': 0, 'offset_y': -24,
            'box_enabled': False, 'shadow_enabled': True, 'shadow_offset': 2,
            'animation': 'fade', 'animation_frames': 6,
        },
        badge_color='#94A3B8',
    ),
    TitleTemplate(
        key='highlight_pop',
        name='Highlight Impact Pop',
        sample_en='KEY TAKEAWAY!',
        sample_zh='划重点！核心干货',
        duration_sec=2.5,
        style_overrides={
            'font_size': 52, 'color': '#FFE047', 'outline': 4,
            'position': 'middle', 'offset_x': 0, 'offset_y': -40,
            'box_enabled': False, 'shadow_enabled': True, 'shadow_offset': 4,
            'animation': 'pop', 'animation_frames': 6,
        },
        badge_color='#F97316',
    ),
    TitleTemplate(
        key='news_ticker',
        name='News / Info Strip',
        sample_en='LIVE UPDATE · STUDIO EDITION',
        sample_zh='快讯播报 · 重点动态速览',
        duration_sec=4.0,
        style_overrides={
            'font_size': 32, 'color': '#FFFFFF', 'outline': 0,
            'position': 'bottom', 'offset_x': 0, 'offset_y': -18,
            'box_enabled': True, 'box_color': '#B91C1C', 'box_opacity': 0.90, 'box_padding': 12,
            'shadow_enabled': False,
            'animation': 'slide_up', 'animation_frames': 8,
        },
        badge_color='#EF4444',
    ),
    TitleTemplate(
        key='minimal_clean',
        name='Minimal Soft Caption',
        sample_en='Simple. Clean. Focused.',
        sample_zh='极简留白 · 干净通透',
        duration_sec=3.0,
        style_overrides={
            'font_size': 34, 'color': '#F2F4F8', 'outline': 1,
            'position': 'bottom', 'offset_x': 0, 'offset_y': -32,
            'box_enabled': True, 'box_color': '#090B10', 'box_opacity': 0.55, 'box_padding': 12,
            'shadow_enabled': False,
            'animation': 'none',
        },
        badge_color='#64748B',
    ),
    TitleTemplate(
        key='end_credits',
        name='End Credits Thanks',
        sample_en='THANKS FOR WATCHING',
        sample_zh='感谢观看 · 下期再见',
        duration_sec=4.0,
        style_overrides={
            'font_size': 48, 'color': '#FFFFFF', 'outline': 2,
            'position': 'middle', 'offset_x': 0, 'offset_y': 0,
            'box_enabled': False, 'shadow_enabled': True, 'shadow_offset': 3,
            'animation': 'fade', 'animation_frames': 16,
        },
        badge_color='#818CF8',
    ),
)
