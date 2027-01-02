"""Multi-Platform Publishing Spec Presets & Bilingual Dual-Line Subtitle Engine (Alan §3.4 & §3.7)."""
from __future__ import annotations

from dataclasses import dataclass
import json
import ssl
import urllib.request
from typing import Any

from .api_settings import is_blocked_ai_model, is_blocked_ai_provider_name


@dataclass(frozen=True)
class PlatformPublishPreset:
    key: str
    name_zh: str
    width: int
    height: int
    fps: int
    target_lufs: float
    bitrate_mbps: int
    safe_guide: str
    recommended_tags: tuple[str, ...]
    notes_zh: str


PLATFORM_PUBLISH_PRESETS: tuple[PlatformPublishPreset, ...] = (
    PlatformPublishPreset(
        key='short_vertical_hd',
        name_zh='竖屏短视频（抖音 / 快手 / 视频号 1080×1920）',
        width=1080, height=1920, fps=30, target_lufs=-14.0, bitrate_mbps=14,
        safe_guide='social_916',
        recommended_tags=('#短视频剪辑', '#vlog日常', '#干货分享', '#剪辑猫Studio'),
        notes_zh='避开底部文案区与右侧互动图标，推荐 -14 LUFS 响度与 30/60fps。',
    ),
    PlatformPublishPreset(
        key='lifestyle_3x4',
        name_zh='图文/竖屏种草（小红书 3:4 · 1080×1440）',
        width=1080, height=1440, fps=30, target_lufs=-14.0, bitrate_mbps=12,
        safe_guide='safe_margins',
        recommended_tags=('#好物分享', '#生活美学', '#修图调色', '#剪辑猫Studio'),
        notes_zh='3:4 首图占比最高，适合人像美颜、美食探店与精致 Vlog。',
    ),
    PlatformPublishPreset(
        key='bilibili_4k60',
        name_zh='横屏高码率（B站 4K · 3840×2160 60fps）',
        width=3840, height=2160, fps=60, target_lufs=-16.0, bitrate_mbps=28,
        safe_guide='thirds',
        recommended_tags=('#4K超清', '#数码测评', '#影视剪辑', '#剪辑猫Studio'),
        notes_zh='4K 高码率直出，保留细节与宽色域，建议 -16 LUFS 舒适听感。',
    ),
    PlatformPublishPreset(
        key='youtube_4k',
        name_zh='国际横屏（YouTube 4K · 3840×2160 30fps）',
        width=3840, height=2160, fps=30, target_lufs=-14.0, bitrate_mbps=35,
        safe_guide='thirds',
        recommended_tags=('#4KVideo', '#Filmmaking', '#VideoEditing', '#CutCatStudio'),
        notes_zh='自动生成 YouTube 章节时间戳（00:00 开场…），匹配 -14 LUFS 响度规范。',
    ),
    PlatformPublishPreset(
        key='podcast_landscape',
        name_zh='横屏播客 / 课程录播（1920×1080 30fps）',
        width=1920, height=1080, fps=30, target_lufs=-16.0, bitrate_mbps=10,
        safe_guide='safe_margins',
        recommended_tags=('#播客', '#知识分享', '#访谈', '#剪辑猫Studio'),
        notes_zh='强调人声清晰度与双语字幕易读性，适合长视频交付。',
    ),
)


def build_publish_copy_kit(project, preset_key: str, *, title: str = '') -> str:
    """Build a ready-to-paste release copy block (title + chapters + hashtags + tech spec)."""
    preset = next((p for p in PLATFORM_PUBLISH_PRESETS if p.key == preset_key), PLATFORM_PUBLISH_PRESETS[0])
    fps = max(1.0, float(project.fps))
    proj_title = title.strip() or getattr(project, 'name', 'Untitled') or '未命名作品'
    lines = [
        f'【标题】{proj_title}',
        f'【发布规格】{preset.name_zh} ({preset.width}×{preset.height} · {preset.fps}fps · {preset.target_lufs:.0f} LUFS)',
        '',
        '【章节时间戳】',
        '00:00 开场',
    ]
    markers = sorted(getattr(project, 'timeline_markers', ()), key=lambda m: int(m.frame))
    for m in markers:
        sec = max(0, int(round(int(m.frame) / fps)))
        mm, ss = divmod(sec, 60)
        lines.append(f'{mm:02d}:{ss:02d} {m.label or "重点片段"}')
    if not markers and getattr(project, 'captions', ()):
        step = max(1, len(project.captions) // 4)
        for cap in project.captions[::step][:5]:
            sec = max(0, int(round(int(cap.start) / fps)))
            mm, ss = divmod(sec, 60)
            snippet = str(cap.text).splitlines()[0][:20]
            lines.append(f'{mm:02d}:{ss:02d} {snippet}')
    lines.append('')
    lines.append('【推荐话题标签】')
    lines.append(' '.join(preset.recommended_tags))
    return '\n'.join(lines)


_OFFLINE_PHRASE_DICT: dict[str, str] = {
    '剪辑猫': 'CutCat Studio',
    '欢迎大家': 'Welcome everyone',
    '欢迎观看': 'Thanks for watching',
    '大家好': 'Hello everyone',
    '点赞关注': 'Like & Subscribe',
    '一键三连': 'Like, Comment & Share',
    '下期再见': 'See you next episode',
    '专业视频剪辑': 'Pro Video Editing',
    '原生内核': 'Native Engine',
    '免费开源': 'Free & Local-First',
}


def _offline_translate_line(text: str) -> str:
    clean = str(text or '').strip()
    if not clean:
        return ''
    if '\n' in clean:
        return clean  # already bilingual
    out = clean
    replaced = False
    for zh, en in _OFFLINE_PHRASE_DICT.items():
        if zh in out:
            out = out.replace(zh, en)
            replaced = True
    if replaced and out != clean:
        return f'{clean}\n{out}'
    # If ASCII English, keep paired cleanly; otherwise attach concise English subtitle placeholder ready for quick edit
    if all(ord(c) < 128 for c in clean):
        return clean
    return f'{clean}\n[EN] {clean}'


def apply_bilingual_subtitles(
    editor,
    *,
    use_cloud_byok: bool = False,
    endpoint: str = '',
    api_key: str = '',
    model: str = 'gpt-4o-mini',
) -> int:
    """Upgrade all project captions into crisp stacked bilingual (`Original\\nTranslation`) in 1 Undo step."""
    captions = list(getattr(editor.project, 'captions', ()))
    if not captions:
        return 0
    translated: list[str] | None = None
    if use_cloud_byok and endpoint.strip() and api_key.strip():
        if is_blocked_ai_provider_name(endpoint) or is_blocked_ai_model(model):
            raise ValueError('Blocked AI provider/model per CutCat open-AI policy.')
        lines_in = [c.text.splitlines()[0] for c in captions]
        prompt = (
            'Translate each numbered subtitle line concisely between Simplified Chinese and natural English. '
            'Return ONLY a JSON array of strings matching the input order.\n'
            + json.dumps(lines_in, ensure_ascii=False)
        )
        req = urllib.request.Request(
            endpoint.rstrip('/') + '/chat/completions',
            data=json.dumps({
                'model': model,
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': 0.2,
            }).encode('utf-8'),
            headers={
                'Authorization': f'Bearer {api_key.strip()}',
                'Content-Type': 'application/json',
            },
            method='POST',
        )
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
            body = json.loads(resp.read().decode('utf-8'))
        content = body['choices'][0]['message']['content']
        s0, s1 = content.find('['), content.rfind(']')
        if s0 >= 0 and s1 > s0:
            arr = json.loads(content[s0:s1 + 1])
            if isinstance(arr, list) and len(arr) == len(captions):
                translated = [f'{orig}\n{str(tr_l).strip()}' for orig, tr_l in zip(lines_in, arr)]

    if translated is None:
        translated = [_offline_translate_line(c.text) for c in captions]

    def _mutate():
        cnt = 0
        for cap, new_txt in zip(editor.project.captions, translated):
            if new_txt and cap.text != new_txt:
                cap.text = new_txt
                cnt += 1
        return cnt

    return int(editor._commit(_mutate))
