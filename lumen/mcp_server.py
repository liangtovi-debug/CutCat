"""Standard Model Context Protocol (MCP) JSON-RPC 2.0 server & tool suite for CutCat.

Exposes validated CutCat video-editing tools to:
1. CutCat's own built-in Agent (in-process direct dispatch)
2. Local external AI clients (Cursor, Antigravity, local agents, etc.) via
   localhost HTTP POST http://127.0.0.1:<port>/mcp OR stdio `python -m lumen.mcp_server`.
   Note: Connections from Claude / Anthropic clients are actively refused by CutCat policy.
"""
from __future__ import annotations

import copy
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable
from uuid import uuid4

from .agent_safety_protocol import (
    IdempotencyLedger,
    OptimisticRevisionError,
    ToolTaskBridge,
    summarize_project_diff,
)
from .beauty import BeautySettings, WINK_BEAUTY_PRESETS, ADVANCED_FIELDS, SIDE_FIELDS
from .clip_composite import ClipComposite
from .clip_mask import BLEND_MODES, ClipMask, MASK_SHAPES, SPATIAL_KEY_MODES, SpatialKeySettings
from .color_look_presets import COLOR_LOOK_PRESETS
from .model import Caption, ClipEffect, Editor, Grade, Project
from .movie_assembly import STALE, build_requested_movie, resolve_sources, selected_sources
from . import scene_tools


MCP_PROTOCOL_VERSION = '2024-11-05'
SERVER_INFO = {'name': 'cutcat-studio-mcp', 'version': '1.0.0'}
_BLOCKED_MCP_CLIENT_RE = re.compile(r'(?:claude|anthropic)', re.IGNORECASE)
_BLOCKED_MCP_CLIENT_ERROR = {
    'code': -32003,
    'message': 'Blocked: CutCat Studio MCP server refuses connections from Claude / Anthropic clients.',
}


def is_blocked_mcp_client(value: str | None) -> bool:
    """Return True if a client identifier or User-Agent identifies a blocked Claude / Anthropic client."""
    return bool(_BLOCKED_MCP_CLIENT_RE.search(value or ''))

MCP_TOOLS: list[dict[str, Any]] = [
    {
        'name': 'get_project_state',
        'description': 'Inspect the current CutCat timeline: canvas resolution, fps, duration, media, clips, FX track clips, compound clips, captions and groups.',
        'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
    },
    {
        'name': 'list_media',
        'description': 'List all imported media assets with resolution, portrait/landscape orientation, duration and color space.',
        'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
    },
    {
        'name': 'set_canvas_size',
        'description': 'Switch timeline canvas resolution and aspect ratio (e.g. 1080x1920 for 9:16 portrait, 1920x1080 for 16:9 landscape, 1080x1080 for 1:1 square).',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'width': {'type': 'integer', 'minimum': 160, 'maximum': 7680},
                'height': {'type': 'integer', 'minimum': 160, 'maximum': 7680},
                'layout': {'type': 'string', 'enum': ['standard', 'portrait', 'timeline_focus', 'color_studio', 'dual_screen']},
            },
            'required': ['width', 'height'],
        },
    },
    {
        'name': 'add_clip',
        'description': 'Add an imported media item to a video (0, 1) or audio (2, 3) timeline track.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'media_id': {'type': 'string'},
                'track': {'type': 'integer', 'default': 0},
                'duration_seconds': {'type': 'number'},
            },
            'required': ['media_id'],
        },
    },
    {
        'name': 'split_clip',
        'description': 'Split a timeline clip at a specific timestamp in seconds or frames.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'clip_id': {'type': 'string'},
                'at_seconds': {'type': 'number'},
                'at_frame': {'type': 'integer'},
            },
            'required': ['clip_id'],
        },
    },
    {
        'name': 'trim_clip',
        'description': 'Trim the left or right edge of a clip by delta_frames.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'clip_id': {'type': 'string'},
                'edge': {'type': 'string', 'enum': ['left', 'right']},
                'delta_frames': {'type': 'integer'},
            },
            'required': ['clip_id', 'edge', 'delta_frames'],
        },
    },
    {
        'name': 'delete_clips',
        'description': 'Delete one or more timeline clips by ID.',
        'inputSchema': {
            'type': 'object',
            'properties': {'clip_ids': {'type': 'array', 'items': {'type': 'string'}}},
            'required': ['clip_ids'],
        },
    },
    {
        'name': 'set_clip_speed',
        'description': 'Set playback speed (0.25x to 4x) and optional frame interpolation (none, blend, optical_flow) on a video clip.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'clip_id': {'type': 'string'},
                'speed': {'type': 'number', 'minimum': 0.25, 'maximum': 4.0},
                'frame_interpolation': {'type': 'string', 'enum': ['none', 'blend', 'optical_flow']},
            },
        },
    },
    {
        'name': 'apply_color_grade',
        'description': 'Apply a cinema color look preset or custom exposure/contrast/saturation/temperature/color_boost to selected or all video clips.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'clip_id': {'type': 'string', 'description': 'Optional target clip ID; omits or "all" applies to all video clips.'},
                'preset': {'type': 'string', 'enum': list(COLOR_LOOK_PRESETS.keys())},
                'linear_exposure': {'type': 'number'},
                'contrast': {'type': 'number'},
                'saturation': {'type': 'number'},
                'temperature': {'type': 'number'},
                'tint': {'type': 'number'},
                'color_boost': {'type': 'number'},
                'midtone_detail': {'type': 'number'},
            },
        },
    },
    {
        'name': 'apply_mask_and_key',
        'description': 'Apply Video Mask (ellipse/rectangle/linear/mirror/heart/star), opacity, blend mode, or spatial keying (chroma/luma/color_key) to a video clip.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'clip_id': {'type': 'string'},
                'opacity': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                'blend_mode': {'type': 'string', 'enum': list(BLEND_MODES)},
                'mask_shape': {'type': 'string', 'enum': list(MASK_SHAPES)},
                'mask_feather': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                'mask_invert': {'type': 'boolean'},
                'spatial_key_mode': {'type': 'string', 'enum': list(SPATIAL_KEY_MODES)},
                'key_color': {'type': 'string'},
                'luma_threshold': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
            },
        },
    },
    {
        'name': 'apply_beauty',
        'description': 'Apply Portrait Beauty preset and optional fine controls (relight, smooth, whiten, slim_face, big_eyes, lip_tint, master_strength, target_face_index) to target or all video clips.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'clip_id': {'type': 'string'},
                'preset': {'type': 'string', 'enum': ['natural_clear', 'korean_porcelain', 'peach_glow', 'pure_allure', 'editorial_sculpt', 'anime_radiance', 'off']},
                'master_strength': {'type': 'number'},
                'relight': {'type': 'number'},
                'smooth': {'type': 'number'},
                'whiten': {'type': 'number'},
                'slim_face': {'type': 'number'},
                'slim_cheekbone': {'type': 'number'},
                'small_face': {'type': 'number'},
                'big_eyes': {'type': 'number'},
                'bright_eyes': {'type': 'number'},
                'slim_nose': {'type': 'number'},
                'rosy': {'type': 'number'},
                'lip_tint': {'type': 'number'},
                'glow': {'type': 'number'},
                'target_face_index': {'type': 'integer'},
                'distinguish_faces': {'type': 'boolean'},
                **{key: {'type': 'number', 'minimum': -1 if key in SIDE_FIELDS else 0,
                         'maximum': 1} for key in ADVANCED_FIELDS},
            },
            'required': ['preset'],
        },
    },
    {
        'name': 'add_fx_track_clip',
        'description': 'Add a stretchable effect clip onto a dedicated FX track above all video tracks covering [start_seconds, start_seconds + duration_seconds).',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'kind': {
                    'type': 'string',
                    'enum': ['dream_glow', 'rgb_split', 'film_grain', 'vignette', 'blur', 'vhs_retro',
                             'neon_edge', 'pixel_mosaic', 'fisheye_lens', 'ghost_trail', 'mirror_split',
                             'directional_blur', 'portrait_glow', 'portrait_silhouette'],
                },
                'amount': {'type': 'number', 'default': 0.45},
                'start_seconds': {'type': 'number', 'default': 0.0},
                'duration_seconds': {'type': 'number', 'default': 4.0},
                'name': {'type': 'string'},
            },
            'required': ['kind'],
        },
    },
    {
        'name': 'add_caption',
        'description': 'Add a caption on dialogue layer 0 or independent title layers 1..7.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'text': {'type': 'string'},
                'layer': {'type':'integer', 'minimum':0, 'maximum':7, 'default':0},
                'start_seconds': {'type': 'number', 'default': 0.0},
                'duration_seconds': {'type': 'number', 'default': 3.0},
            },
            'required': ['text'],
        },
    },
    {
        'name': 'group_clips',
        'description': 'Group multiple timeline clips so they move and delete together.',
        'inputSchema': {
            'type': 'object',
            'properties': {'clip_ids': {'type': 'array', 'items': {'type': 'string'}}},
        },
    },
    {
        'name': 'create_compound_clip',
        'description': 'Nest selected or specified clips into a non-destructive Compound Clip.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'clip_ids': {'type': 'array', 'items': {'type': 'string'}},
                'name': {'type': 'string', 'default': 'Compound Clip'},
            },
        },
    },
    {
        'name': 'assemble_movie_draft',
        'description': 'Create a separate draft from selected videos, or all videos if none selected. An optional soundtrack replaces source audio on detected beats. Explicit open_new_tab=false replaces the entire timeline in one undoable edit.',
        'inputSchema': {
            'type': 'object',
            'additionalProperties': False,
            'properties': {
                'media_ids': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 100},
                'music_ids': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 1},
                'prompt': {'type': 'string', 'maxLength': 420},
                'seconds': {'type': 'integer', 'minimum': 1, 'maximum': 3600},
                'orientation': {'type': 'string', 'enum': ['keep', 'portrait', 'landscape'], 'default': 'keep'},
                'open_new_tab': {'type': 'boolean', 'default': True},
            },
        },
    },
    *scene_tools.TOOLS,
    {
        'name': 'undo',
        'description': 'Undo the last CutCat timeline edit.',
        'inputSchema': {'type': 'object', 'properties': {}},
    },
    {
        'name': 'redo',
        'description': 'Redo the previously undone CutCat timeline edit.',
        'inputSchema': {'type': 'object', 'properties': {}},
    },
]


class CutCatMCPHandler:
    """Executes standard MCP JSON-RPC 2.0 requests against a live CutCat Editor / MainWindow."""

    def __init__(
        self,
        editor_getter: Callable[[], Editor],
        *,
        on_changed: Callable[[], None] | None = None,
        window: Any = None,
        movie_planner: Callable | None = None,
        main_thread_invoker: Callable[[Callable[[], Any]], Any] | None = None,
    ):
        self._editor_getter = editor_getter
        self._on_changed = on_changed
        self._window = window
        self._movie_planner = movie_planner
        self._invoke = main_thread_invoker
        self._blocked_client = False
        self.idempotency = IdempotencyLedger()
        self.tool_tasks = ToolTaskBridge()

    def _run_on_owner(self, fn: Callable[[], Any]) -> Any:
        if self._invoke is not None:
            return self._invoke(fn)
        return fn()

    def _editor(self) -> Editor:
        return self._editor_getter()

    def _notify(self) -> None:
        if self._on_changed is not None:
            self._on_changed()

    def _target_video_clips(self, project: Project, clip_id: str | None) -> list[Any]:
        if clip_id and clip_id != 'all':
            found = [c for c in project.clips if c.id == clip_id and project.is_video_track(c.track)]
            if not found:
                raise ValueError(f'Video clip not found: {clip_id}')
            return found
        if self._window is not None and not clip_id:
            sel = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
            if sel is not None and project.is_video_track(sel.track):
                return [sel]
        return [c for c in project.clips if project.is_video_track(c.track)]

    def validate_batch(self, calls):
        """Dry-run a provider's entire sequence against a detached editor on its owner thread."""
        from types import SimpleNamespace

        def check():
            if self._window is not None and (getattr(self._window, 'closing', False)
                                              or getattr(self._window, 'jobs', None)):
                raise ValueError('Editor is busy.')
            source = self._editor()
            if any(call.name in ('undo', 'redo') for call in calls):
                shadow = copy.deepcopy(source)
            else:
                shadow = Editor(copy.deepcopy(source.project))
            selected = self._window.selected_clip() if hasattr(self._window, 'selected_clip') else None
            selected_id = selected.id if selected is not None else None
            stub = SimpleNamespace(
                selected_clip_ids=tuple(getattr(self._window, 'selected_clip_ids', ())),
                selected_clip=lambda: next((c for c in shadow.project.clips if c.id == selected_id), None),
            )
            detached = CutCatMCPHandler(lambda: shadow, window=stub)
            for call in calls:
                # Creating a tab changes the dispatch target. Plan it as a separate request.
                if call.name == 'create_storyboard_draft' or call.arguments.get('open_new_tab'):
                    raise ValueError('Create a draft in a separate request.')
                result = detached.call_tool(call.name, call.arguments)
                if not result.get('ok', True):
                    raise ValueError('Step cannot be applied.')
            shadow.project.validate()

        self._run_on_owner(check)

    def _picked_media(self):
        return tuple(self._window.selected_media_ids()) if hasattr(self._window, 'selected_media_ids') else ()

    _READ_ONLY_TOOLS = frozenset(('get_project_state', 'list_media', 'get_agent_task_status'))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None, *, cancel=None) -> dict[str, Any]:
        raw_args = dict(arguments or {})
        expected_revision = raw_args.pop('expected_revision', None)
        dry_run = bool(raw_args.pop('dry_run', False))
        request_id = raw_args.pop('request_id', None)
        tool_call_id = raw_args.pop('tool_call_id', None)

        if name == 'get_agent_task_status':
            if tool_call_id:
                return {'ok': True, 'task': self.tool_tasks.status_for_tool_call(str(tool_call_id))}
            tid = raw_args.get('tool_call_id')
            if tid:
                return {'ok': True, 'task': self.tool_tasks.status_for_tool_call(str(tid))}
            return {'ok': True, 'tasks': self.tool_tasks.snapshot()}
        if name == 'cancel_agent_task':
            tid = str(tool_call_id or raw_args.get('tool_call_id') or '').strip()
            if not tid:
                raise ValueError('tool_call_id is required.')
            cancelled = self.tool_tasks.cancel_by_tool_call_id(tid)
            return {'ok': cancelled, 'tool_call_id': tid, 'cancelled': cancelled}

        if name == 'assemble_movie_draft':
            from .cutcat_agent import _validate_argument
            schema = next(t['inputSchema'] for t in MCP_TOOLS if t['name'] == name)
            try:
                _validate_argument(raw_args, schema)
            except (TypeError, ValueError):
                raise ValueError('Invalid movie draft arguments.') from None
            if expected_revision is not None:
                ed = self._run_on_owner(self._editor)
                if int(expected_revision) != ed.revision:
                    raise OptimisticRevisionError(int(expected_revision), ed.revision, ed.session_id)
            if request_id and not dry_run:
                cached = self.idempotency.lookup(str(request_id), name, raw_args)
                if cached is not None:
                    return cached
            res = self._assemble_movie(copy.deepcopy(raw_args), cancel)
            if request_id and not dry_run:
                self.idempotency.record(str(request_id), name, raw_args, res)
            return res

        if name not in self._READ_ONLY_TOOLS and request_id and not dry_run:
            cached = self.idempotency.lookup(str(request_id), name, raw_args)
            if cached is not None:
                return cached

        def _execute_guarded():
            ed = self._editor()
            if expected_revision is not None and int(expected_revision) != ed.revision:
                raise OptimisticRevisionError(int(expected_revision), ed.revision, ed.session_id)
            if dry_run and name not in self._READ_ONLY_TOOLS:
                from types import SimpleNamespace
                before_dict = ed.project.to_dict()
                shadow = copy.deepcopy(ed) if name in ('undo', 'redo') else Editor(copy.deepcopy(ed.project))
                selected = self._window.selected_clip() if (self._window is not None and hasattr(self._window, 'selected_clip')) else None
                sel_id = selected.id if selected is not None else None
                stub = SimpleNamespace(
                    selected_clip_ids=tuple(getattr(self._window, 'selected_clip_ids', ())) if self._window is not None else (),
                    selected_clip=lambda: next((c for c in shadow.project.clips if c.id == sel_id), None),
                )
                detached = CutCatMCPHandler(lambda: shadow, window=stub)
                preview_res = detached._dispatch_tool(name, copy.deepcopy(raw_args))
                shadow.project.validate()
                after_dict = shadow.project.to_dict()
                return {
                    'ok': bool(preview_res.get('ok', True)),
                    'dry_run': True,
                    'base_revision': ed.revision,
                    'would_result': preview_res,
                    'diff': summarize_project_diff(before_dict, after_dict),
                }

            task_id = f'mcp-{uuid4().hex[:10]}'
            if tool_call_id:
                self.tool_tasks.bind(str(tool_call_id), task_id, name, status='running')
            try:
                result = self._dispatch_tool(name, raw_args)
            except Exception as exc:
                if tool_call_id:
                    self.tool_tasks.update(task_id, status='failed', error=str(exc))
                raise
            if isinstance(result, dict) and 'revision' not in result:
                result['revision'] = ed.revision
            if tool_call_id:
                self.tool_tasks.update(task_id, status='completed', progress=1.0)
                if isinstance(result, dict):
                    result['tool_call_id'] = str(tool_call_id)
                    result['task_id'] = task_id
            if name not in self._READ_ONLY_TOOLS and request_id and isinstance(result, dict):
                self.idempotency.record(str(request_id), name, raw_args, result)
            return result

        return self._run_on_owner(_execute_guarded)

    def _assemble_movie(self, args, cancel):
        # For HTTP callers only snapshot and publish on the editor thread.
        # FFmpeg work is performed by the calling worker outside the GUI.
        new_tab = args.get('open_new_tab', True)
        publish = getattr(self._window, '_open_movie_draft', None)

        def context():
            if ((cancel is not None and cancel.is_set()) or getattr(self._window, 'closing', False)
                    or getattr(self._window, 'jobs', None)
                    or (hasattr(self._window, '_preview_tab_is_current') and not self._window._preview_tab_is_current())):
                raise ValueError(STALE)
            ed = self._editor()
            return (ed, ed.session_id, ed.revision, self._picked_media(),
                    getattr(self._window, '_preview_tab_epoch', None))

        def capture():
            if new_tab and not callable(publish):
                raise ValueError('A draft tab requires a CutCat window. The original project was not changed.')
            current = context()
            source = current[0].project
            ids, music = resolve_sources(source, current[3], args)
            if not new_tab and any(source.track_edit_locks):
                raise ValueError('Unlock all tracks and turn off track mute and solo before replacing the timeline.')
            return current, copy.deepcopy(source), ids, music

        initial, source, ids, music = self._run_on_owner(capture)
        draft = build_requested_movie(source, ids, music, args, planner=self._movie_planner, cancel=cancel)

        def finish():
            if context() != initial:
                raise ValueError(STALE)
            ed = initial[0]
            fps = float(draft.fps)
            tracks = [c for c in draft.clips if draft.is_audio_track(c.track)]
            if new_tab:
                opened = publish(draft)
                if opened is None or opened is self._window:
                    raise ValueError('Could not open a separate draft tab.')
            else:
                from .movie_assembly import apply_reviewed_draft
                apply_reviewed_draft(ed, draft, self._window, self._notify)
            return {'ok': True, 'opened_new_tab': new_tab,
                    'clips': len(draft.clips), 'width': draft.width, 'height': draft.height,
                    'duration_frames': draft.duration_frames, 'duration_seconds': round(draft.duration_frames / fps, 3),
                    'soundtrack_id': tracks[0].media_id if tracks else None,
                    'source_audio': 'muted' if tracks else 'preserved'}

        return self._run_on_owner(finish)

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._window is not None:
            if getattr(self._window, 'closing', False):
                raise ValueError('CutCat window is closing.')
            if name not in ('get_project_state', 'list_media') and getattr(self._window, 'jobs', None):
                raise ValueError('Cancel or finish the current job before running MCP edits.')
        ed = self._editor()
        proj = ed.project
        fps = float(proj.fps)

        if any(t['name']==name for t in scene_tools.TOOLS):
            return scene_tools.dispatch(self,name,args)

        if name == 'get_project_state':
            picked = self._picked_media()
            available = {m.id for m in proj.media if not m.compound_id and (m.has_video or m.has_audio)}
            selected, sounds = selected_sources(proj, [mid for mid in picked if mid in available])
            return {
                'movie_session': ed.session_id, 'movie_revision': ed.revision,
                'selected_media_ids': selected,
                'selected_music_ids': sounds,
                'name': proj.name,
                'width': proj.width,
                'height': proj.height,
                'orientation': 'portrait' if proj.height > proj.width else ('square' if proj.width == proj.height else 'landscape'),
                'fps': fps,
                'duration_frames': proj.duration_frames,
                'duration_seconds': round(proj.duration_frames / fps, 3),
                'media_count': len(proj.media),
                'clip_count': len(proj.clips),
                'fx_clip_count': len(proj.effect_clips),
                'compound_count': len(proj.compounds),
                'caption_count': len(proj.captions),
                'group_count': len(proj.clip_groups),
                'clips': [
                    {'id': c.id, 'media_id': c.media_id, 'track': c.track,
                     'start_sec': round(c.start / fps, 2), 'duration_sec': round(c.duration / fps, 2),
                     'frames': c.duration, 'motion_key_count':len(c.motion_keyframes),
                     'speed': float(c.speed), 'mask': c.mask.shape, 'spatial_key': c.spatial_key.mode}
                    for c in proj.clips
                ],
                'fx_clips': [
                    {'id': ec.id, 'name': ec.name, 'track': ec.track, 'frames':ec.duration,
                     'start_sec': round(ec.start / fps, 2), 'duration_sec': round(ec.duration / fps, 2)}
                    for ec in proj.effect_clips
                ],
            }

        if name == 'list_media':
            return {
                'media': [
                    {
                        'id': m.id, 'name': m.name, 'width': m.width, 'height': m.height,
                        'orientation': ('audio' if not m.has_video else
                                        'portrait' if m.height > m.width else
                                        ('square' if m.width == m.height and m.width > 0 else 'landscape')),
                        'duration_sec': round(m.duration, 2), 'has_video': m.has_video, 'has_audio': m.has_audio,
                        'color_space': m.color_space, 'color_transfer': m.color_transfer,
                        'is_compound': bool(m.compound_id),
                    }
                    for m in proj.media
                ]
            }

        if name == 'set_canvas_size':
            w, h = int(args['width']), int(args['height'])
            ed.set_canvas_size(w, h)
            self._notify()
            layout = args.get('layout')
            if self._window is not None and hasattr(self._window, 'apply_layout_mode'):
                if layout:
                    self._window.apply_layout_mode(layout)
                elif h > w:
                    self._window.apply_layout_mode('portrait')
                elif getattr(self._window, '_layout_mode', 'standard') == 'portrait':
                    self._window.apply_layout_mode('standard')
            return {'ok': True, 'width': w, 'height': h}

        if name == 'add_clip':
            mid = str(args['media_id'])
            track = int(args.get('track', 0))
            clip = ed.add_clip(mid, track)
            if 'duration_seconds' in args and args['duration_seconds'] is not None:
                dur_f = max(1, int(round(float(args['duration_seconds']) * fps)))
                if dur_f < clip.duration:
                    ed.update_clip(clip.id, duration=dur_f)
            self._notify()
            return {'ok': True, 'clip_id': clip.id, 'start': clip.start, 'duration': clip.duration}

        if name == 'split_clip':
            cid = str(args['clip_id'])
            if args.get('at_frame') is not None:
                frame = int(args['at_frame'])
            elif args.get('at_seconds') is not None:
                frame = int(round(float(args['at_seconds']) * fps))
            else:
                raise ValueError('split_clip requires at_frame or at_seconds.')
            left, right = ed.split_clip(cid, frame)
            self._notify()
            return {'ok': True, 'left_id': left.id, 'right_id': right.id}

        if name == 'trim_clip':
            cid = str(args['clip_id'])
            edge = str(args['edge'])
            delta = int(args['delta_frames'])
            updated = ed.trim_edge(cid, edge, delta)
            self._notify()
            return {'ok': True, 'clip_id': updated.id, 'start': updated.start, 'duration': updated.duration}

        if name == 'delete_clips':
            raw_ids = args.get('clip_ids')
            if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
                raise ValueError('clip_ids must be a non-empty list of clip IDs.')
            ids = tuple(str(i) for i in raw_ids)
            ed.delete_clips(ids)
            self._notify()
            return {'ok': True, 'deleted': len(ids)}

        if name == 'set_clip_speed':
            targets = self._target_video_clips(proj, args.get('clip_id'))
            if not targets:
                raise ValueError('No video clip available on timeline.')
            changed_ids = []
            for c in targets:
                if 'speed' in args and args['speed'] is not None:
                    rate = Fraction(str(round(float(args['speed']), 3))).limit_denominator(100)
                    ed.set_clip_speed(c.id, rate)
                if 'frame_interpolation' in args and args['frame_interpolation']:
                    ed.update_clip(c.id, frame_interpolation=str(args['frame_interpolation']))
                changed_ids.append(c.id)
            self._notify()
            return {'ok': True, 'clips': changed_ids}

        if name == 'apply_color_grade':
            targets = self._target_video_clips(proj, args.get('clip_id'))
            if not targets:
                raise ValueError('No video clip available on timeline.')
            preset_key = args.get('preset')
            if preset_key is not None and preset_key not in COLOR_LOOK_PRESETS:
                raise ValueError(f'Unknown color look preset: {preset_key}')
            updates = {}
            for c in targets:
                grade = Grade(input_encoding=c.grade.input_encoding) if preset_key else copy.deepcopy(c.grade)
                grade.enabled = True
                if preset_key:
                    for k, v in COLOR_LOOK_PRESETS.get(preset_key, {}).items():
                        setattr(grade, k, copy.deepcopy(v))
                for field in ('linear_exposure', 'contrast', 'saturation', 'temperature', 'tint', 'color_boost', 'midtone_detail'):
                    if field in args and args[field] is not None:
                        setattr(grade, field, float(args[field]))
                updates[c.id] = {'grade': grade}
            if len(updates) == 1:
                cid, props = next(iter(updates.items()))
                ed.update_clip(cid, **props)
            else:
                ed.update_clips_batch(updates)
            self._notify()
            return {'ok': True, 'updated_clips': len(updates), 'preset': preset_key or 'custom'}

        if name == 'apply_mask_and_key':
            targets = self._target_video_clips(proj, args.get('clip_id'))
            if not targets:
                raise ValueError('No video clip available on timeline.')
            updates = {}
            for c in targets:
                props: dict[str, Any] = {}
                if 'opacity' in args or 'blend_mode' in args:
                    comp = copy.deepcopy(c.composite)
                    if 'opacity' in args and args['opacity'] is not None:
                        comp.opacity = max(0.0, min(1.0, float(args['opacity'])))
                    if 'blend_mode' in args and args['blend_mode']:
                        comp.blend_mode = str(args['blend_mode'])
                    props['composite'] = comp
                if any(k in args for k in ('mask_shape', 'mask_feather', 'mask_invert')):
                    mask = copy.deepcopy(c.mask)
                    if 'mask_shape' in args and args['mask_shape']:
                        mask.shape = str(args['mask_shape'])
                    if 'mask_feather' in args and args['mask_feather'] is not None:
                        mask.feather = float(args['mask_feather'])
                    if 'mask_invert' in args and args['mask_invert'] is not None:
                        mask.invert = bool(args['mask_invert'])
                    props['mask'] = mask
                if any(k in args for k in ('spatial_key_mode', 'key_color', 'luma_threshold')):
                    skey = copy.deepcopy(c.spatial_key)
                    if 'spatial_key_mode' in args and args['spatial_key_mode']:
                        skey.mode = str(args['spatial_key_mode'])
                    if 'key_color' in args and args['key_color']:
                        skey.key_color = str(args['key_color']).lower()
                    if 'luma_threshold' in args and args['luma_threshold'] is not None:
                        skey.luma_threshold = float(args['luma_threshold'])
                    props['spatial_key'] = skey
                if props:
                    updates[c.id] = props
            if len(updates) == 1:
                cid, props = next(iter(updates.items()))
                ed.update_clip(cid, **props)
            elif updates:
                ed.update_clips_batch(updates)
            self._notify()
            return {'ok': True, 'updated_clips': len(updates)}

        if name == 'apply_beauty':
            from .beauty import BEAUTY_FIELDS, validate_beauty_settings
            targets = self._target_video_clips(proj, args.get('clip_id'))
            if not targets:
                raise ValueError('No video clip available on timeline.')
            preset = str(args['preset'])
            alias = {
                'korean_porcelain': 'korean_cool',
                'peach_glow': 'peach_vitality',
                'peach_milk': 'peach_vitality',
                'anime_radiance': 'anime_glow',
                'off': 'reset',
            }.get(preset, preset)
            if alias not in WINK_BEAUTY_PRESETS:
                raise ValueError(f'Unknown beauty preset: {preset}')
            spec = dict(WINK_BEAUTY_PRESETS[alias])
            for fld in BEAUTY_FIELDS:
                if fld in args:
                    spec[fld] = max(0.0, min(1.0, float(args[fld])))
                    if spec[fld] > 0.0:
                        spec['enabled'] = True
            if 'master_strength' in args:
                spec['master_strength'] = max(0.0, min(1.0, float(args['master_strength'])))
            if 'distinguish_faces' in args:
                spec['distinguish_faces'] = bool(args['distinguish_faces'])
            if 'target_face_index' in args:
                spec['target_face_index'] = max(-1, min(15, int(args['target_face_index'])))
            updates = {}
            for clip in targets:
                local = {}
                if alias != 'reset':
                    # Paint belongs to its original face and clip. Applying a
                    # base look must never copy another person's adjustments.
                    local = {key: args.get(key, getattr(clip.beauty, key))
                             for key in ADVANCED_FIELDS}
                    local['retouch_strokes'] = copy.deepcopy(clip.beauty.retouch_strokes)
                    for key in ('distinguish_faces', 'target_face_index'):
                        if key not in args:
                            local[key] = getattr(clip.beauty, key)
                    for key in ('use_face_mesh', 'use_selfie_mask', 'waist_slim',
                                'tint_region', 'tint_rgb', 'tint_mix', 'use_feature_mask'):
                        local[key] = getattr(clip.beauty, key)
                beauty = BeautySettings(**{**spec, **local})
                validate_beauty_settings(beauty)
                updates[clip.id] = {'beauty': beauty}
            if len(updates) == 1:
                cid, props = next(iter(updates.items()))
                ed.update_clip(cid, **props)
            else:
                ed.update_clips_batch(updates)
            self._notify()
            return {'ok': True, 'updated_clips': len(updates), 'preset': preset}

        if name == 'add_fx_track_clip':
            kind = str(args['kind'])
            amount = float(args.get('amount', 3.0 if kind == 'blur' else 0.45))
            start_f = max(0, int(round(float(args.get('start_seconds', 0.0)) * fps)))
            dur_sec = float(args.get('duration_seconds', 0.0) or 0.0)
            if dur_sec <= 0:
                dur_f = max(1, proj.duration_frames - start_f) if proj.duration_frames > start_f else int(round(4.0 * fps))
            else:
                dur_f = max(1, int(round(dur_sec * fps)))
            label = str(args.get('name') or kind)
            ec = ed.add_effect_clip(
                [ClipEffect(id=uuid4().hex, kind=kind, amount=amount, enabled=True)],
                start=start_f, duration=dur_f, name=label,
            )
            self._notify()
            return {'ok': True, 'effect_clip_id': ec.id, 'track': ec.track, 'start': ec.start, 'duration': ec.duration}

        if name == 'add_caption':
            text = str(args['text']).strip()
            start_f = max(0, int(round(float(args.get('start_seconds', 0.0)) * fps)))
            dur_f = max(1, int(round(float(args.get('duration_seconds', 3.0)) * fps)))
            cap = ed.add_caption(start_f, dur_f, text, layer=args.get('layer',0))
            self._notify()
            return {'ok': True, 'caption_id': cap.id, 'start': start_f, 'duration': dur_f}

        if name == 'group_clips':
            if 'clip_ids' in args and args['clip_ids'] is not None:
                raw_ids = args['clip_ids']
                if not isinstance(raw_ids, (list, tuple)) or len(raw_ids) < 2:
                    raise ValueError('group_clips requires at least 2 clip IDs.')
                ids = tuple(str(i) for i in raw_ids)
            else:
                ids = tuple(getattr(self._window, 'selected_clip_ids', ())) if self._window is not None else ()
                if len(ids) < 2:
                    ids = tuple(c.id for c in proj.clips[:4])
            group = ed.group_clips(ids)
            self._notify()
            return {'ok': True, 'group_id': group.id, 'clip_count': len(group.clip_ids)}

        if name == 'create_compound_clip':
            ids = tuple(str(i) for i in args.get('clip_ids', ()))
            if not ids and self._window is not None:
                ids = tuple(getattr(self._window, 'selected_clip_ids', ()))
            if not ids:
                ids = tuple(c.id for c in proj.clips)
            cname = str(args.get('name') or f'Compound Clip {len(proj.compounds) + 1}')
            comp = ed.create_compound_clip(ids, name=cname)
            self._notify()
            return {'ok': True, 'clip_id': comp.id, 'name': cname}

        if name == 'undo':
            ok = ed.undo()
            if ok:
                self._notify()
            return {'ok': ok}

        if name == 'redo':
            ok = ed.redo()
            if ok:
                self._notify()
            return {'ok': ok}

        raise ValueError(f'Unknown MCP tool: {name}')

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(request, dict):
            return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'Invalid Request'}}
        req_id = request.get('id')
        has_id = 'id' in request
        method = str(request.get('method', ''))
        params = request.get('params')
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            return {'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32602, 'message': 'Invalid params'}}

        if method == 'notifications/initialized' or (not has_id and method.startswith('notifications/')):
            return None
        if method == 'initialize':
            client_info = params.get('clientInfo')
            if isinstance(client_info, dict):
                tokens = ' '.join(str(client_info.get(k, '')) for k in ('name', 'title', 'vendor', 'description'))
                if is_blocked_mcp_client(tokens):
                    self._blocked_client = True
                    return {'jsonrpc': '2.0', 'id': req_id, 'error': dict(_BLOCKED_MCP_CLIENT_ERROR)}
            self._blocked_client = False
            return {
                'jsonrpc': '2.0', 'id': req_id,
                'result': {
                    'protocolVersion': MCP_PROTOCOL_VERSION,
                    'capabilities': {'tools': {'listChanged': False}, 'resources': {'subscribe': False}},
                    'serverInfo': SERVER_INFO,
                },
            }
        if self._blocked_client:
            return {'jsonrpc': '2.0', 'id': req_id, 'error': dict(_BLOCKED_MCP_CLIENT_ERROR)}
        if method == 'ping':
            return {'jsonrpc': '2.0', 'id': req_id, 'result': {}}
        if method == 'tools/list':
            return {'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': MCP_TOOLS}}
        if method == 'tools/call':
            tool_name = str(params.get('name', ''))
            tool_args = params.get('arguments', {})
            try:
                payload = self.call_tool(tool_name, tool_args)
                return {
                    'jsonrpc': '2.0', 'id': req_id,
                    'result': {
                        'content': [{'type': 'text', 'text': json.dumps(payload, ensure_ascii=False)}],
                        'structuredContent': payload,
                        'isError': False,
                    },
                }
            except Exception as exc:
                return {
                    'jsonrpc': '2.0', 'id': req_id,
                    'result': {
                        'content': [{'type': 'text', 'text': str(exc)}],
                        'isError': True,
                    },
                }
        if method == 'resources/list':
            return {
                'jsonrpc': '2.0', 'id': req_id,
                'result': {
                    'resources': [{
                        'uri': 'cutcat://project/state',
                        'name': 'Current CutCat Project State',
                        'mimeType': 'application/json',
                    }]
                },
            }
        if method == 'resources/read':
            uri = str(params.get('uri', ''))
            if uri == 'cutcat://project/state':
                state = self.call_tool('get_project_state', {})
                return {
                    'jsonrpc': '2.0', 'id': req_id,
                    'result': {
                        'contents': [{'uri': uri, 'mimeType': 'application/json',
                                      'text': json.dumps(state, ensure_ascii=False)}]
                    },
                }
            return {'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32602, 'message': f'Unknown resource: {uri}'}}

        return {'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32601, 'message': f'Method not found: {method}'}}


class LocalMCPHttpServer:
    """Bounded localhost-only HTTP JSON-RPC 2.0 MCP server (127.0.0.1)."""

    def __init__(self, handler: CutCatMCPHandler, port: int = 18765):
        self.handler = handler
        self.port = int(port)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._server is not None

    @property
    def endpoint_url(self) -> str:
        return f'http://127.0.0.1:{self.port}/mcp'

    def start(self) -> int:
        if self._server is not None:
            return self.port
        mcp_handler = self.handler

        class _RequestHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _send_json(self, code: int, body: dict[str, Any] | None):
                raw = b'' if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                if raw:
                    self.wfile.write(raw)

            def _is_blocked_http_client(self, *, drain_body: bool = False) -> bool:
                for hdr in ('User-Agent', 'X-Client-Name', 'X-MCP-Client', 'Referer'):
                    if is_blocked_mcp_client(self.headers.get(hdr)):
                        if drain_body:
                            try:
                                length = int(self.headers.get('Content-Length', '0'))
                                if 0 < length <= 65536:
                                    self.rfile.read(length)
                            except (ValueError, OSError):
                                pass
                        self._send_json(403, {'jsonrpc': '2.0', 'id': None, 'error': dict(_BLOCKED_MCP_CLIENT_ERROR)})
                        return True
                return False

            def do_GET(self):
                if self._is_blocked_http_client():
                    return
                if self.path in ('/health', '/mcp'):
                    self._send_json(200, {'ok': True, 'status': 'ok', 'server': SERVER_INFO, 'tools': len(MCP_TOOLS)})
                else:
                    self._send_json(404, {'error': 'not found'})

            def do_POST(self):
                if self._is_blocked_http_client(drain_body=True):
                    return
                if self.path not in ('/mcp', '/'):
                    self._send_json(404, {'error': 'not found'})
                    return
                # Block cross-origin browser CSRF and DNS-rebinding attacks against localhost MCP.
                if self.headers.get('Origin'):
                    self._send_json(403, {'error': 'browser cross-origin requests are forbidden'})
                    return
                host = (self.headers.get('Host') or '').split(':', 1)[0].lower()
                if host and host not in ('127.0.0.1', 'localhost', '[::1]'):
                    self._send_json(403, {'error': 'invalid host header'})
                    return
                ctype = (self.headers.get('Content-Type') or '').split(';', 1)[0].strip().lower()
                if ctype and ctype != 'application/json':
                    self._send_json(415, {'error': 'application/json required'})
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                except ValueError:
                    self._send_json(400, {'error': 'invalid content-length'})
                    return
                if length <= 0:
                    self._send_json(400, {'error': 'empty request body'})
                    return
                if length > 2 * 1024 * 1024:
                    self._send_json(413, {'error': 'payload too large'})
                    return
                try:
                    req = json.loads(self.rfile.read(length).decode('utf-8'))
                except (ValueError, UnicodeDecodeError):
                    self._send_json(400, {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Parse error'}})
                    return
                try:
                    resp = mcp_handler.handle_jsonrpc(req)
                except Exception as exc:
                    self._send_json(500, {'jsonrpc': '2.0', 'id': req.get('id') if isinstance(req, dict) else None,
                                          'error': {'code': -32603, 'message': str(exc)}})
                    return
                self._send_json(204 if resp is None else 200, resp)

        class _LocalThreadingHTTPServer(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = _LocalThreadingHTTPServer(('127.0.0.1', self.port), _RequestHandler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, name='cutcat-mcp-http', daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        srv, thr = self._server, self._thread
        self._server = None
        self._thread = None
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        if thr is not None and thr.is_alive():
            thr.join(timeout=1.5)

    def client_config_json(self) -> str:
        return json.dumps({
            'mcpServers': {
                'cutcat': {
                    'url': self.endpoint_url,
                    'transport': 'http',
                }
            }
        }, ensure_ascii=False, indent=2)


def run_stdio_mcp(project_path: str | None = None) -> None:
    """Run CutCat MCP over standard stdin/stdout JSON-RPC lines."""
    project = Project.load(project_path) if project_path and Path(project_path).is_file() else Project()
    editor = Editor(project)

    def on_changed():
        if project_path:
            editor.project.save(project_path)

    handler = CutCatMCPHandler(lambda: editor, on_changed=on_changed)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            resp = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Parse error'}}
        else:
            resp = handler.handle_jsonrpc(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + '\n')
            sys.stdout.flush()


if __name__ == '__main__':
    proj_arg = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[1] == '--project' else None
    run_stdio_mcp(proj_arg)
