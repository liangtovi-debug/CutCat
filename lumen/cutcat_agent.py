"""Unified CutCat Built-in Editing Agent shared by Agent Chat & 'AI Cut' (AI 剪片).

Executes real, undoable CutCat MCP tools (lumen.mcp_server) from natural-language
editing requests in Chinese or English. Supports:
1. Optional Custom Model API (OpenAI-compatible / Anthropic / Gemini tool-calling)
2. Built-in instant offline CutCat Smart Intent-to-MCP Planner (zero-config fallback)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any
from urllib.request import Request, urlopen

from .api_settings import ApiSettingsSession
from .mcp_server import COLOR_LOOK_PRESETS, CutCatMCPHandler, MCP_TOOLS


@dataclass(frozen=True)
class PlannedToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    summary: str = ''


@dataclass
class AgentTurnResult:
    prompt: str
    backend: str
    reply: str
    calls: list[PlannedToolCall] = field(default_factory=list)
    results: list[dict[str, Any]] = field(default_factory=list)
    changed: bool = False


_LOOK_KEYWORDS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (('青橙', 'teal', 'orange', '电影感', 'cinematic'), 'cinematic_teal_orange', '青橙电影调色'),
    (('柯达', 'kodak', '2383', '胶片色'), 'kodak_2383', '柯达 2383 胶片调色'),
    (('动漫', '漫剪', '鲜艳', '高饱和', 'anime', 'vibrant'), 'anime_vibrant', '动漫高饱和调色'),
    (('日落', '暖调', '暖色', '黄昏', 'sunset', 'warm'), 'warm_sunset', '日落暖调调色'),
    (('夜景', '冷调', '冷色', '蓝调', 'night', 'cool'), 'cool_night', '夜景冷调调色'),
    (('赛博', '朋克', '霓虹色', 'cyberpunk'), 'cyberpunk_neon', '赛博朋克调色'),
    (('黑白', '复古黑白', 'noir', 'monochrome', 'b&w'), 'monochrome_noir', '黑白电影调色'),
    (('低饱和', '哑光', '褪色', 'matte'), 'film_matte', '胶片哑光调色'),
    (('漂白', '高反差', 'bleach'), 'bleach_bypass', '漂白高反差调色'),
)

_BEAUTY_KEYWORDS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (('关闭美颜', '取消美颜', '美颜关闭', 'beauty off', 'disable beauty', 'turn off beauty', 'no beauty'), 'off', '关闭人像美颜'),
    (('韩系', '冷白', 'korean', 'porcelain'), 'korean_porcelain', '韩系冷白美颜'),
    (('蜜桃', '红润', '水光', 'peach'), 'peach_glow', '元气蜜桃美颜'),
    (('超清修容', '质感美颜', '高级美颜', '立体修容', 'editorial beauty', 'editorial sculpt'), 'editorial_sculpt', '质感高级美颜'),
    (('漫剪美颜', '通透美颜', 'anime beauty'), 'anime_radiance', '漫剪通透美颜'),
    (('美颜', '磨皮', '美白', '瘦脸', 'beauty', 'retouch'), 'natural_clear', '自然清透美颜'),
)

_FX_KEYWORDS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (('梦幻', '柔光', '光晕', 'bloom', 'dream glow'), 'dream_glow', '梦幻柔光'),
    (('rgb', '色差', '故障', 'glitch', 'chromatic'), 'rgb_split', 'RGB 色差故障'),
    (('胶片颗粒', '噪点', '颗粒', 'film grain', 'grain'), 'film_grain', '胶片颗粒'),
    (('暗角', 'vignette'), 'vignette', '电影暗角'),
    (('vhs', 'crt', '扫描线', '复古录像'), 'vhs_retro', 'VHS 复古扫描线'),
    (('霓虹边缘', '线稿', 'neon edge'), 'neon_edge', '霓虹边缘'),
    (('马赛克', '像素', 'mosaic', 'pixel'), 'pixel_mosaic', '像素马赛克'),
    (('鱼眼', '广角畸变', 'fisheye'), 'fisheye_lens', '鱼眼广角'),
    (('残影', '拖影', '重影', 'ghost'), 'ghost_trail', '残影拖尾'),
    (('镜像分屏', '对称分屏', 'mirror split'), 'mirror_split', '镜像对称'),
    (('动感模糊', '速度模糊', 'directional blur'), 'directional_blur', '动感模糊'),
    (('高斯模糊', '背景虚化', '模糊', 'blur'), 'blur', '高斯模糊'),
)

_MASK_KEYWORDS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (('取消蒙版', '关闭蒙版', '无蒙版', 'no mask'), 'none', '关闭蒙版'),
    (('圆形蒙版', '椭圆蒙版', '圆蒙版', 'ellipse mask', 'circle mask'), 'ellipse', '圆形/椭圆蒙版'),
    (('矩形蒙版', '方形蒙版', 'rectangle mask'), 'rectangle', '矩形蒙版'),
    (('线性蒙版', '渐变蒙版', '分割蒙版', 'linear mask'), 'linear', '线性分割蒙版'),
    (('镜面蒙版', '电影带蒙版', 'mirror mask'), 'mirror', '镜面带蒙版'),
    (('爱心蒙版', '心形蒙版', 'heart mask'), 'heart', '爱心蒙版'),
    (('星形蒙版', '五角星蒙版', 'star mask'), 'star', '星形蒙版'),
)

_BLEND_KEYWORDS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (('滤色', 'screen blend'), 'screen', '滤色混合'),
    (('正片叠底', 'multiply blend'), 'multiply', '正片叠底混合'),
    (('叠加模式', 'overlay blend'), 'overlay', '叠加混合'),
    (('变亮模式', 'lighten blend'), 'lighten', '变亮混合'),
    (('变暗模式', 'darken blend'), 'darken', '变暗混合'),
    (('线性减淡', '相加混合', 'add blend'), 'addition', '线性减淡混合'),
)


def _extract_seconds(text: str) -> int | None:
    m = re.search(r'(\d{1,4})\s*(?:秒钟|秒|s\b|sec\b|seconds?)', text, re.IGNORECASE)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 3600:
            return val
    return None


def _extract_speed(text: str) -> float | None:
    m = re.search(r'(\d+(?:\.\d+)?)\s*(?:倍速|倍|x\b|×)', text, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        if 0.25 <= val <= 4.0:
            return val
    low = text.lower()
    if any(k in low for k in ('慢动作', '放慢', 'slow motion', 'slow-mo', 'slowmo')):
        return 0.5
    if any(k in low for k in ('加速', '快进', 'speed up')):
        return 1.5
    return None


def _extract_caption_text(prompt: str) -> str | None:
    m = re.search(r'(?:字幕|标题|文字|caption|title)\s*[：:「“"\']\s*([^」”"\'\n]{1,80})', prompt, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.search(r'[「“"]([^「」“”"\n]{1,60})[」”"]', prompt)
    if m2 and any(k in prompt.lower() for k in ('字幕', '标题', '文字', 'caption', 'subtitle', 'title')):
        return m2.group(1).strip()
    return None


def plan_with_builtin_agent(prompt: str, state: dict[str, Any], *, open_new_tab: bool = False) -> list[PlannedToolCall]:
    """Deterministic multi-step Chinese/English natural-language → MCP tool planner."""
    text = (prompt or '').strip()
    low = text.lower()
    if not text:
        return []
    calls: list[PlannedToolCall] = []

    # 1. Undo / Redo
    if any(k in low for k in ('撤销', '撤回', 'undo')) and len(text) <= 40:
        return [PlannedToolCall('undo', {}, '撤销上一步剪辑操作')]
    if any(k in low for k in ('重做', '恢复刚才', 'redo')) and len(text) <= 40:
        return [PlannedToolCall('redo', {}, '重做剪辑操作')]

    # 2. Orientation & Canvas size (respect explicit "X to Y" / "X转Y" target direction!)
    orientation = 'keep'
    if any(k in low for k in ('转横屏', '变横屏', '改横屏', '改成横屏', 'to landscape', 'to horizontal', 'to 16:9')):
        orientation = 'landscape'
    elif any(k in low for k in ('转竖屏', '变竖屏', '改竖屏', '改成竖屏', 'to portrait', 'to vertical', 'to 9:16')):
        orientation = 'portrait'
    elif any(k in low for k in ('转方形', '变方形', '改方形', 'to square', 'to 1:1')):
        orientation = 'square'
    elif any(k in low for k in ('竖屏', '9:16', '抖音', '小红书', 'portrait', 'vertical', 'shorts', 'reels')):
        orientation = 'portrait'
    elif any(k in low for k in ('横屏', '16:9', 'landscape', 'horizontal', 'widescreen')):
        orientation = 'landscape'
    elif any(k in low for k in ('方形', '1:1', 'square')):
        orientation = 'square'

    # 3. Movie assembly / auto-cut ONLY on explicit video/movie/draft assembly phrases (never hijack "create a compound/caption/effect"!)
    wants_assemble = any(k in low for k in (
        '剪成', '成片', '拼接', '自动剪', '一键剪', '生成草稿', '剪一个', '剪一段', '混剪', '大片',
        '放进时间线', '添加到时间线', 'assemble', 'make a video', 'make a movie', 'create a video',
        'create a movie', 'create a draft', 'make a draft', 'montage', 'auto edit',
    ))
    seconds = _extract_seconds(text)
    if wants_assemble or (open_new_tab and state.get('media_count', 0) > 0):
        asm_args: dict[str, Any] = {
            'orientation': 'portrait' if orientation == 'portrait' else ('landscape' if orientation == 'landscape' else 'keep'),
            'open_new_tab': bool(open_new_tab),
        }
        if seconds is not None:
            asm_args['seconds'] = seconds
        desc = f'智能剪辑成片（{seconds}秒）' if seconds else 'AI 自主决定时长智能剪辑成片'
        calls.append(PlannedToolCall('assemble_movie_draft', asm_args, desc))
        if orientation == 'square':
            calls.append(PlannedToolCall('set_canvas_size', {'width': 1080, 'height': 1080}, '切换 1:1 方形画布'))
    elif orientation == 'portrait':
        calls.append(PlannedToolCall('set_canvas_size', {'width': 1080, 'height': 1920, 'layout': 'portrait'}, '切换 9:16 竖屏画布与竖屏剪辑布局'))
    elif orientation == 'landscape':
        calls.append(PlannedToolCall('set_canvas_size', {'width': 1920, 'height': 1080, 'layout': 'standard'}, '切换 16:9 横屏画布'))
    elif orientation == 'square':
        calls.append(PlannedToolCall('set_canvas_size', {'width': 1080, 'height': 1080}, '切换 1:1 方形画布'))

    # 4. DaVinci Color Look / Grading
    for kws, preset, label in _LOOK_KEYWORDS:
        if any(k in low for k in kws):
            calls.append(PlannedToolCall('apply_color_grade', {'preset': preset}, f'应用{label}'))
            break
    else:
        custom_grade: dict[str, Any] = {}
        if any(k in low for k in ('提亮', '亮一点', 'brighter', 'brighten')):
            custom_grade['linear_exposure'] = 0.35
        elif any(k in low for k in ('压暗', '暗一点', 'darker')):
            custom_grade['linear_exposure'] = -0.35
        if any(k in low for k in ('高对比', '对比度', 'contrast')):
            custom_grade['contrast'] = 1.22
        if any(k in low for k in ('鲜艳', '色彩增强', 'vibrance', 'color boost')):
            custom_grade['color_boost'] = 0.45
        if custom_grade:
            calls.append(PlannedToolCall('apply_color_grade', custom_grade, '应用达芬奇画面调色参数'))

    # 5. Wink Portrait Beauty
    for kws, preset, label in _BEAUTY_KEYWORDS:
        if any(k in low for k in kws):
            calls.append(PlannedToolCall('apply_beauty', {'preset': preset}, f'应用{label}'))
            break

    # 6. Speed & Frame Interpolation
    speed = _extract_speed(text)
    interp = None
    if any(k in low for k in ('光流', '补帧', '丝滑', 'optical flow', 'interpolat')):
        interp = 'optical_flow'
    elif any(k in low for k in ('帧融合', 'frame blend')):
        interp = 'blend'
    if speed is not None or interp is not None:
        sp_args: dict[str, Any] = {}
        if speed is not None:
            sp_args['speed'] = speed
        if interp is not None:
            sp_args['frame_interpolation'] = interp
        parts = []
        if speed is not None:
            parts.append(f'{speed:g}× 变速')
        if interp is not None:
            parts.append('光流法补帧' if interp == 'optical_flow' else '帧融合补帧')
        calls.append(PlannedToolCall('set_clip_speed', sp_args, ' + '.join(parts)))

    # 7. Mask, Opacity, Blend Mode & Spatial Keying
    mk_args: dict[str, Any] = {}
    mk_notes: list[str] = []
    if any(k in low for k in ('关闭蒙版', '清除蒙版', '取消蒙版', 'remove mask', 'clear mask', 'no mask')):
        mk_args['mask_shape'] = 'none'
        mk_notes.append('清除画面蒙版')
    else:
        for kws, shape, label in _MASK_KEYWORDS:
            if any(k in low for k in kws):
                mk_args['mask_shape'] = shape
                mk_notes.append(label)
                break
    for kws, bmode, label in _BLEND_KEYWORDS:
        if any(k in low for k in kws):
            mk_args['blend_mode'] = bmode
            mk_notes.append(label)
            break
    m_op = re.search(r'(?:不透明度|透明度|opacity)\s*(?:为|设为|到|=|:)?\s*(\d+(?:\.\d+)?)\s*(%)?', text, re.IGNORECASE)
    if m_op:
        raw_val = float(m_op.group(1))
        has_pct = bool(m_op.group(2))
        if not has_pct and 0.0 <= raw_val <= 1.0 and '.' in m_op.group(1):
            frac = raw_val
            pct = int(round(frac * 100))
        else:
            pct = max(0, min(100, int(round(raw_val))))
            frac = pct / 100.0
        mk_args['opacity'] = frac
        mk_notes.append(f'不透明度 {pct}%')
    elif '半透明' in text:
        mk_args['opacity'] = 0.5
        mk_notes.append('不透明度 50%')
    if any(k in low for k in ('绿幕', '抠绿', 'green screen', 'chroma key')):
        mk_args['spatial_key_mode'] = 'chroma'
        mk_args['key_color'] = '#00b140'
        mk_notes.append('绿幕空间抠像 + 去溢色')
    elif any(k in low for k in ('蓝幕', '抠蓝', 'blue screen')):
        mk_args['spatial_key_mode'] = 'chroma'
        mk_args['key_color'] = '#0047ab'
        mk_notes.append('蓝幕空间抠像 + 去溢色')
    elif any(k in low for k in ('亮度抠像', '抠黑底', '去黑底', 'luma key')):
        mk_args['spatial_key_mode'] = 'luma'
        mk_args['luma_threshold'] = 0.18
        mk_notes.append('亮度抠像（去黑底）')
    if mk_args:
        calls.append(PlannedToolCall('apply_mask_and_key', mk_args, ' + '.join(mk_notes)))

    # 8. Dedicated Stretchable FX Track Clip(s) — allow stacking multiple requested FX tracks!
    for kws, fx_kind, fx_label in _FX_KEYWORDS:
        if any(k in low for k in kws):
            fx_dur = float(seconds) if (seconds and not wants_assemble) else 0.0
            calls.append(PlannedToolCall(
                'add_fx_track_clip',
                {'kind': fx_kind, 'name': fx_label, 'start_seconds': 0.0, 'duration_seconds': fx_dur},
                f'添加独立特效轨「{fx_label}」（可自由拉长）',
            ))

    # 9. Subtitle / Title caption
    cap_txt = _extract_caption_text(text)
    if cap_txt:
        calls.append(PlannedToolCall('add_caption', {'text': cap_txt, 'start_seconds': 0.0, 'duration_seconds': 3.5}, f'添加字幕「{cap_txt}」'))

    # 10. Compound Clip / Grouping
    if any(k in low for k in ('复合片段', '嵌套', 'compound clip', 'nest')):
        calls.append(PlannedToolCall('create_compound_clip', {'name': 'AI 复合片段'}, '打包为嵌套复合片段'))
    elif any(k in low for k in ('编组', '分组', 'group clips')):
        calls.append(PlannedToolCall('group_clips', {}, '将时间线片段编组'))

    return calls


def _plan_with_openai_api(prompt: str, state: dict[str, Any], session: ApiSettingsSession) -> list[PlannedToolCall] | None:
    """Call user-configured OpenAI-compatible API with CutCat MCP tool schemas (no redirect key leak)."""
    if not session.base_url or not session.model:
        return None
    base = session.base_url.rstrip('/')
    if not base.endswith('/v1') and not base.endswith('/chat/completions'):
        url = base + '/v1/chat/completions' if base.startswith('https://api.openai.com') else base + '/chat/completions'
    elif base.endswith('/chat/completions'):
        url = base
    else:
        url = base + '/chat/completions'
    tools = [
        {'type': 'function', 'function': {'name': t['name'], 'description': t['description'], 'parameters': t['inputSchema']}}
        for t in MCP_TOOLS
    ]
    body = {
        'model': session.model,
        'temperature': 0.2,
        'messages': [
            {
                'role': 'system',
                'content': (
                    'You are CutCat Studio built-in video editing Agent. '
                    'Translate the user editing request into one or more CutCat MCP tool calls. '
                    f'Current project state JSON: {json.dumps(state, ensure_ascii=False)}'
                ),
            },
            {'role': 'user', 'content': prompt},
        ],
        'tools': tools,
        'tool_choice': 'auto',
    }
    headers = {'Content-Type': 'application/json'}
    if session.api_key:
        headers['Authorization'] = f'Bearer {session.api_key}'
    from urllib.request import HTTPRedirectHandler, build_opener

    class _NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            raise ValueError('Redirects are disabled to protect API credentials.')

    req = Request(url, data=json.dumps(body, ensure_ascii=False).encode('utf-8'), headers=headers, method='POST')
    opener = build_opener(_NoRedirect())
    with opener.open(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode('utf-8'))
    choice = (payload.get('choices') or [{}])[0]
    msg = choice.get('message') or {}
    raw_calls = msg.get('tool_calls') or []
    planned: list[PlannedToolCall] = []
    for tc in raw_calls:
        fn = tc.get('function') or {}
        name = str(fn.get('name', ''))
        if not name:
            continue
        raw_args = fn.get('arguments')
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                args = json.loads(raw_args or '{}')
            except (TypeError, ValueError):
                args = {}
        planned.append(PlannedToolCall(name, args if isinstance(args, dict) else {}, f'{name}'))
    return planned or None


class CutCatAgent:
    """Unified CutCat Agent used by BOTH the Local AI Chat console and 'AI Cut' (AI 剪片)."""

    def __init__(self, mcp_handler: CutCatMCPHandler):
        self.mcp = mcp_handler

    def run_prompt(
        self,
        prompt: str,
        *,
        api_session: ApiSettingsSession | None = None,
        prefer_api: bool = False,
        open_new_tab: bool = False,
    ) -> AgentTurnResult:
        state = self.mcp.call_tool('get_project_state', {})
        backend = 'cutcat-builtin-agent'
        calls: list[PlannedToolCall] = []

        if prefer_api and api_session is not None and api_session.base_url and api_session.model:
            try:
                api_calls = _plan_with_openai_api(prompt, state, api_session)
                if api_calls:
                    calls = api_calls
                    backend = f'api:{api_session.model}'
            except Exception:
                calls = []

        if not calls:
            calls = plan_with_builtin_agent(prompt, state, open_new_tab=open_new_tab)

        if not calls:
            return AgentTurnResult(
                prompt=prompt,
                backend=backend,
                reply='暂未识别到具体剪辑指令。你可以试试说：「改成9:16竖屏，用青橙电影调色，加梦幻柔光特效轨」「把导入的素材剪成20秒竖屏大片」「给当前片段开自然美颜和光流补帧」「加字幕：夏日约定」。',
                calls=[],
                results=[],
                changed=False,
            )

        results: list[dict[str, Any]] = []
        lines: list[str] = []
        changed = False
        read_only = {'get_project_state', 'list_media'}
        for call in calls:
            try:
                res = self.mcp.call_tool(call.name, call.arguments)
                step_ok = bool(res.get('ok', True)) if isinstance(res, dict) else True
                results.append({'tool': call.name, 'ok': step_ok, 'result': res})
                if step_ok:
                    if call.name not in read_only:
                        changed = True
                    lines.append(f'✓ {call.summary or call.name}')
                else:
                    lines.append(f'· {call.summary or call.name}（无可变更项）')
            except Exception as exc:
                results.append({'tool': call.name, 'ok': False, 'error': str(exc)})
                lines.append(f'✗ {call.summary or call.name}: {exc}')

        header = '已完成以下剪辑步骤（支持单步 Ctrl+Z 撤销）：' if changed else '未能执行剪辑操作：'
        return AgentTurnResult(
            prompt=prompt,
            backend=backend,
            reply=header + '\n' + '\n'.join(lines),
            calls=calls,
            results=results,
            changed=changed,
        )
