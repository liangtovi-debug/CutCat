"""Standard Model Context Protocol (MCP) JSON-RPC 2.0 server & tool suite for CutCat.

Exposes validated CutCat video-editing tools to:
1. CutCat's own built-in Agent (in-process direct dispatch)
2. Local external AI clients (Cursor, Antigravity, local agents, etc.) via
   localhost HTTP POST http://127.0.0.1:<port>/mcp OR stdio `python -m lumen.mcp_server`.
   Note: Connections from Claude / Anthropic clients are actively refused by CutCat policy.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from fractions import Fraction
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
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
SERVER_INFO = {'name': 'cutcat-studio-mcp', 'version': '1.1.0'}
MCP_SESSION_HEADER = 'Mcp-Session-Id'
MCP_SESSION_TTL_SECONDS = 24 * 60 * 60
_MAX_MCP_SESSIONS = 256
MCP_LOGGER = logging.getLogger('cutcat.mcp')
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
        'description': 'Set playback speed (0.25x to 4x) on a video or audio clip, plus optional frame interpolation (none, blend, optical_flow) on video clips.',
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
                'font_family': {'type': 'string'},
                'font_directory': {'type': 'string'},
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
        'name': 'get_mcp_capabilities',
        'description': 'Return the versioned CutCat MCP capability manifest, supported domains, session header, and safety protocol parameters.',
        'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
    },
    {
        'name': 'import_media',
        'description': 'Import one or more local video or audio files (or local folders) directly into the CutCat Media Bin without opening a file dialog. Rejects URLs and network shares.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'paths': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 32},
                'input_encoding': {'type': 'string', 'enum': ['rec709', 'apple_log_bt2020'], 'default': 'rec709'},
            },
            'required': ['paths'],
        },
    },
    {
        'name': 'list_sound_library',
        'description': 'Search or list CutCat built-in CC0 sound effects and audio assets without opening a file chooser.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'query': {'type': 'string'},
                'category': {'type': 'string'},
                'limit': {'type': 'integer', 'minimum': 1, 'maximum': 200, 'default': 50},
            },
        },
    },
    {
        'name': 'insert_builtin_sound',
        'description': 'Verify and place a built-in sound effect from list_sound_library directly onto an audio timeline track.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'sound_id': {'type': 'string'},
                'track': {'type': 'integer', 'default': 2},
                'start_seconds': {'type': 'number', 'minimum': 0.0, 'default': 0.0},
                'append': {'type': 'boolean', 'default': False},
                'gain_db': {'type': 'number', 'minimum': -60.0, 'maximum': 12.0},
            },
            'required': ['sound_id'],
        },
    },
    {
        'name': 'save_project',
        'description': 'Save the active CutCat project atomically to a local .lumen file without opening a save dialog, returning a SHA-256 receipt.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'path': {'type': 'string'},
                'overwrite': {'type': 'boolean', 'default': False},
            },
        },
    },
    {
        'name': 'open_project',
        'description': 'Open an existing local .lumen project file directly in CutCat without opening a file picker.',
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string'}},
            'required': ['path'],
        },
    },
    {
        'name': 'export_video',
        'description': 'Render and export the current timeline non-destructively to a new local MP4 or MOV file without opening an export dialog, returning file size and SHA-256 receipt.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'output_path': {'type': 'string'},
                'profile': {
                    'type': 'string',
                    'enum': ['h264_8bit', 'h264_hw_8bit', 'hevc_8bit', 'hevc_hw_8bit', 'av1_8bit', 'prores_422_hq_10bit'],
                    'default': 'h264_8bit',
                },
                'width': {'type': 'integer', 'minimum': 32, 'maximum': 7680},
                'height': {'type': 'integer', 'minimum': 32, 'maximum': 7680},
                'fps': {'type': 'number', 'minimum': 1.0, 'maximum': 120.0},
                'bitrate_tier': {'type': 'string', 'enum': ['auto', 'low', 'recommended', 'high'], 'default': 'auto'},
                'video_bitrate_kbps': {'type': 'integer', 'minimum': 100, 'maximum': 200000},
            },
            'required': ['output_path'],
        },
    },
    {
        'name': 'list_programmable_templates',
        'description': 'List all built-in commercial-safe and user-saved programmable CutCat project templates.',
        'inputSchema': {'type': 'object', 'properties': {}},
    },
    {
        'name': 'apply_programmable_template',
        'description': 'Apply a programmable template (canvas ratio, background fill, color look, Rust clip animation, Flower-Text style) atomically in 1 Undo step.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'template_id': {'type': 'string'},
                'width': {'type': 'integer', 'minimum': 128, 'maximum': 7680},
                'height': {'type': 'integer', 'minimum': 128, 'maximum': 7680},
                'flower_text_key': {'type': 'string'},
            },
            'required': ['template_id'],
        },
    },
    {
        'name': 'apply_canvas_background',
        'description': 'Configure project-level Canvas Background Fill (black, 17-tap blur, solid, or gradient) rendered live on GPU and in final export.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'mode': {'type': 'string', 'enum': ['black', 'blur', 'solid', 'gradient']},
                'blur_strength': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                'color_primary': {'type': 'string'},
                'color_secondary': {'type': 'string'},
                'dim_amount': {'type': 'number', 'minimum': 0.0, 'maximum': 0.85},
            },
            'required': ['mode'],
        },
    },
    {
        'name': 'apply_clip_animation',
        'description': 'Attach non-destructive Rust In/Out/Combo clip animations to a video clip (1 Undo).',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'clip_id': {'type': 'string'},
                'in_preset': {'type': 'string'},
                'in_duration_frames': {'type': 'integer', 'minimum': 1, 'maximum': 600},
                'out_preset': {'type': 'string'},
                'out_duration_frames': {'type': 'integer', 'minimum': 1, 'maximum': 600},
                'combo_preset': {'type': 'string'},
            },
            'required': ['clip_id'],
        },
    },
    {
        'name': 'apply_voice_changer',
        'description': 'Apply Rust WSOLA pitch-preserving 3-parameter formant voice changer preset or custom pitch/formant shifts to a clip (1 Undo).',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'clip_id': {'type': 'string'},
                'preset': {'type': 'string'},
                'pitch_semitones': {'type': 'number', 'minimum': -12.0, 'maximum': 12.0},
                'formant_semitones': {'type': 'number', 'minimum': -6.0, 'maximum': 6.0},
                'crispness': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                'robot_mod': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
            },
            'required': ['clip_id'],
        },
    },
    {
        'name': 'auto_remove_silences',
        'description': 'Detect silent and breath-pause gaps on an audio/video clip using Rust VAD and ripple-remove them cleanly in 1 Undo step.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'clip_id': {'type': 'string'},
                'threshold_db': {'type': 'number', 'minimum': -80.0, 'maximum': -3.0},
                'min_silence_sec': {'type': 'number', 'minimum': 0.1, 'maximum': 10.0},
                'pad_sec': {'type': 'number', 'minimum': 0.0, 'maximum': 0.5},
            },
            'required': ['clip_id'],
        },
    },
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
        self._session_lock = threading.RLock()
        self._sessions: OrderedDict[str, float] = OrderedDict()
        self.idempotency = IdempotencyLedger()
        self.tool_tasks = ToolTaskBridge()

    def create_session(self) -> str:
        """Create a bounded MCP session identifier."""
        sid = uuid4().hex
        now = time.time()
        with self._session_lock:
            self._sessions[sid] = now
            self._sessions.move_to_end(sid)
            while len(self._sessions) > _MAX_MCP_SESSIONS:
                self._sessions.popitem(last=False)
        return sid

    def has_session(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        key = str(session_id)
        now = time.time()
        with self._session_lock:
            started = self._sessions.get(key)
            if started is None:
                return False
            if now - started > MCP_SESSION_TTL_SECONDS:
                self._sessions.pop(key, None)
                return False
            self._sessions[key] = now
            self._sessions.move_to_end(key)
            return True

    def close_session(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        with self._session_lock:
            return self._sessions.pop(str(session_id), None) is not None

    def capabilities_manifest(self) -> dict[str, Any]:
        return {
            'ok': True,
            'server': dict(SERVER_INFO),
            'protocol_version': MCP_PROTOCOL_VERSION,
            'session_header': MCP_SESSION_HEADER,
            'tool_count': len(MCP_TOOLS),
            'tools': [t['name'] for t in MCP_TOOLS],
            'safety_protocol': ['expected_revision', 'dry_run', 'request_id', 'tool_call_id'],
            'capabilities': {
                'media_import': True,
                'sound_library': True,
                'timeline_editing': True,
                'color_and_beauty': True,
                'fx_and_captions': True,
                'project_persistence': True,
                'video_export': True,
                'session_receipts': True,
            },
        }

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
                call_args = dict(call.arguments)
                if call.name in ('import_media', 'save_project', 'open_project', 'export_video'):
                    call_args['dry_run'] = True
                result = detached.call_tool(call.name, call_args)
                if not result.get('ok', True):
                    raise ValueError('Step cannot be applied.')
            shadow.project.validate()

        self._run_on_owner(check)

    def _picked_media(self):
        return tuple(self._window.selected_media_ids()) if hasattr(self._window, 'selected_media_ids') else ()

    _READ_ONLY_TOOLS = frozenset((
        'get_project_state', 'list_media', 'get_agent_task_status',
        'get_mcp_capabilities', 'list_sound_library', 'list_programmable_templates',
    ))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None, *, cancel=None) -> dict[str, Any]:
        raw_args = dict(arguments or {})
        expected_revision = raw_args.pop('expected_revision', None)
        dry_run = bool(raw_args.pop('dry_run', False))
        request_id = raw_args.pop('request_id', None)
        tool_call_id = raw_args.pop('tool_call_id', None)

        if name == 'get_mcp_capabilities':
            return self.capabilities_manifest()
        if name == 'list_sound_library':
            return self._list_sound_library(raw_args)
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

        if name in ('import_media', 'export_video'):
            if request_id and not dry_run:
                cached = self.idempotency.lookup(str(request_id), name, raw_args)
                if cached is not None:
                    return cached
            task_id = f'mcp-{uuid4().hex[:10]}'
            if tool_call_id:
                self.tool_tasks.bind(str(tool_call_id), task_id, name, status='running')
            from .mascot.bridge import emit_mascot_event
            m_stage = 'exporting' if name == 'export_video' else 'analyzing'
            if not dry_run:
                emit_mascot_event('task_started', stage=m_stage, progress=0.1, message=f'MCP: {name}', task_id=task_id, task_name=f'MCP · {name}')
            try:
                if name == 'import_media':
                    res = self._import_media_off_gui(raw_args, expected_revision=expected_revision, dry_run=dry_run)
                else:
                    res = self._export_video_off_gui(raw_args, expected_revision=expected_revision, dry_run=dry_run, cancel=cancel)
            except Exception as exc:
                if tool_call_id:
                    self.tool_tasks.update(task_id, status='failed', error=str(exc))
                if not dry_run:
                    emit_mascot_event('failed', stage=m_stage, error=str(exc), message=f'MCP: {name}', task_id=task_id)
                raise
            if not dry_run:
                emit_mascot_event('succeeded', stage=m_stage, progress=1.0, message=f'MCP: {name}', task_id=task_id)
            if tool_call_id:
                self.tool_tasks.update(task_id, status='completed', progress=1.0)
                res['tool_call_id'] = str(tool_call_id)
                res['task_id'] = task_id
            if request_id and not dry_run:
                self.idempotency.record(str(request_id), name, raw_args, res)
            return res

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
                if name == 'save_project':
                    return self._preview_save_project(ed, raw_args)
                if name == 'open_project':
                    return self._preview_open_project(ed, raw_args)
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
            is_mutating = name not in self._READ_ONLY_TOOLS
            if is_mutating:
                from .mascot.bridge import emit_mascot_event
                emit_mascot_event('task_started', stage=name, progress=0.25, message=f'MCP: {name}', task_id=task_id, task_name=f'MCP · {name}')
            try:
                result = self._dispatch_tool(name, raw_args)
            except Exception as exc:
                if tool_call_id:
                    self.tool_tasks.update(task_id, status='failed', error=str(exc))
                if is_mutating:
                    from .mascot.bridge import emit_mascot_event
                    emit_mascot_event('failed', stage=name, error=str(exc), message=f'MCP: {name}', task_id=task_id)
                raise
            if is_mutating:
                from .mascot.bridge import emit_mascot_event
                emit_mascot_event('succeeded', stage=name, progress=1.0, message=f'MCP: {name}', task_id=task_id)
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

    def _list_sound_library(self, args: dict[str, Any]) -> dict[str, Any]:
        from .sound_library import builtin_sounds, extended_builtin_sounds
        entries = []
        for loader in (builtin_sounds, extended_builtin_sounds):
            try:
                entries.extend(loader())
            except (ValueError, OSError):
                continue
        needle = str(args.get('query') or '').strip().casefold()
        cat_filter = str(args.get('category') or '').strip().casefold()
        limit = max(1, min(200, int(args.get('limit', 50))))
        matched = []
        for e in entries:
            if cat_filter and str(e.category).casefold() != cat_filter:
                continue
            if needle:
                hay = ' '.join((
                    str(e.id), str(e.name_zh), str(e.name_en),
                    str(e.category), ' '.join(str(t) for t in getattr(e, 'tags', ())),
                )).casefold()
                if needle not in hay:
                    continue
            matched.append({
                'id': e.id,
                'name_zh': e.name_zh,
                'name_en': e.name_en,
                'category': e.category,
                'duration_sec': round(float(e.duration), 3),
                'license': e.license,
            })
        return {
            'ok': True,
            'total_matching': len(matched),
            'sounds': matched[:limit],
        }

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    def _import_media_off_gui(
        self,
        args: dict[str, Any],
        *,
        expected_revision: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        from .media import probe as probe_media
        from .ui_media_bins import _expand_import_candidates, local_import_path

        raw_paths = args.get('paths')
        if not isinstance(raw_paths, (list, tuple)) or not raw_paths or len(raw_paths) > 32:
            raise ValueError('import_media requires 1 to 32 local file or folder paths.')
        input_encoding = str(args.get('input_encoding') or 'rec709')
        if input_encoding not in ('rec709', 'apple_log_bt2020'):
            raise ValueError(f'Unsupported input_encoding: {input_encoding}')

        def _preflight():
            if self._window is not None:
                if getattr(self._window, 'closing', False):
                    raise ValueError('CutCat window is closing.')
                if getattr(self._window, 'jobs', None):
                    raise ValueError('Cancel or finish the current job before running MCP edits.')
            ed = self._editor()
            if expected_revision is not None and int(expected_revision) != ed.revision:
                raise OptimisticRevisionError(int(expected_revision), ed.revision, ed.session_id)
            known = set()
            for m in ed.project.media:
                if getattr(m, 'compound_id', ''):
                    continue
                try:
                    known.add(os.path.normcase(str(local_import_path(m.path).resolve())))
                except (OSError, RuntimeError, ValueError):
                    known.add(os.path.normcase(str(m.path)))
            return ed.session_id, ed.revision, known

        init_session, init_rev, seen = self._run_on_owner(_preflight)

        # Validate local-only paths before touching disk, then probe outside GUI thread.
        for rp in raw_paths:
            local_import_path(str(rp))
        expanded = _expand_import_candidates([str(p) for p in raw_paths])

        results = []
        skipped = []
        errors = []
        local_seen = set(seen)
        for raw in expanded:
            try:
                p = local_import_path(str(raw))
                if not p.exists():
                    errors.append(f'{Path(str(raw)).name}: File not found')
                    continue
                canonical = str(p.resolve())
                key = os.path.normcase(canonical)
                if key in local_seen:
                    skipped.append(canonical)
                    continue
                local_seen.add(key)
                m = (probe_media(canonical, fast=True) if input_encoding == 'rec709'
                     else probe_media(canonical, input_encoding=input_encoding, fast=True))
                m.path = canonical
                results.append(m)
            except Exception as exc:
                errors.append(f'{Path(str(raw)).name}: {exc}')

        if dry_run:
            return {
                'ok': bool(results or (skipped and not errors)),
                'dry_run': True,
                'base_revision': init_rev,
                'would_import': [
                    {'name': m.name, 'width': m.width, 'height': m.height,
                     'duration_sec': round(m.duration, 2), 'has_video': m.has_video, 'has_audio': m.has_audio}
                    for m in results
                ],
                'skipped_existing': skipped,
                'errors': errors,
            }

        if not results and errors and not skipped:
            raise ValueError('; '.join(errors))

        def _commit_imported():
            ed = self._editor()
            if ed.session_id != init_session:
                raise ValueError('Project session changed during media probe.')
            if expected_revision is not None and int(expected_revision) != ed.revision:
                raise OptimisticRevisionError(int(expected_revision), ed.revision, ed.session_id)
            added = ed.import_media_batch(results, None) if results else []
            if added:
                if self._window is not None and hasattr(self._window, 'refresh_media_browser'):
                    self._window.refresh_media_browser()
                self._notify()
            return {
                'ok': True,
                'imported_count': len(added),
                'imported_media': [
                    {
                        'id': m.id, 'name': m.name, 'width': m.width, 'height': m.height,
                        'duration_sec': round(m.duration, 2), 'has_video': m.has_video, 'has_audio': m.has_audio,
                        'orientation': ('audio' if not m.has_video else
                                        'portrait' if m.height > m.width else
                                        ('square' if m.width == m.height and m.width > 0 else 'landscape')),
                    }
                    for m in added
                ],
                'skipped_existing_count': len(skipped),
                'errors': errors,
                'revision': ed.revision,
            }

        return self._run_on_owner(_commit_imported)

    def _export_video_off_gui(
        self,
        args: dict[str, Any],
        *,
        expected_revision: int | None = None,
        dry_run: bool = False,
        cancel=None,
    ) -> dict[str, Any]:
        from .color_output import (
            PRORES_10BIT,
            validate_8k_timing,
            validate_delivery_size,
            validate_export_profile,
            validate_video_bitrate,
        )
        from .export_bitrate_matrix import recommend_export_bitrates
        from .export_timing import ExportTiming
        from .render import RenderEngine
        from .ui_media_bins import local_import_path

        raw_out = str(args.get('output_path') or '').strip()
        if not raw_out:
            raise ValueError('output_path is required.')
        dest = local_import_path(raw_out)
        profile = str(args.get('profile') or 'h264_8bit').strip()
        expected_suffix = '.mov' if profile == PRORES_10BIT.key else '.mp4'
        if dest.suffix.lower() not in ('.mp4', '.mov'):
            dest = Path(str(dest) + expected_suffix)
        if profile == PRORES_10BIT.key and dest.suffix.lower() != '.mov':
            raise ValueError('ProRes 422 HQ 10-bit requires a .mov output_path.')
        if dest.exists():
            raise ValueError('This editor never overwrites existing exports or source files. Choose a new output_path.')

        out_w = args.get('width')
        out_h = args.get('height')
        if (out_w is None) != (out_h is None):
            raise ValueError('Specify both width and height, or omit both to match the project canvas.')
        output_size = (int(out_w), int(out_h)) if out_w is not None and out_h is not None else None
        if output_size is not None and output_size not in ((3840, 2160), (2160, 3840), (7680, 4320)):
            validate_delivery_size(output_size)

        output_rate = None
        if args.get('fps') is not None:
            output_rate = Fraction(str(round(float(args['fps']), 3))).limit_denominator(1001)

        def _snapshot_for_export():
            if self._window is not None:
                if getattr(self._window, 'closing', False):
                    raise ValueError('CutCat window is closing.')
                if getattr(self._window, 'jobs', None):
                    raise ValueError('Cancel or finish the current job before running MCP export.')
            ed = self._editor()
            if expected_revision is not None and int(expected_revision) != ed.revision:
                raise OptimisticRevisionError(int(expected_revision), ed.revision, ed.session_id)
            if not ed.project.clips:
                raise ValueError('Cannot export an empty timeline. Add at least one clip first.')
            snap = copy.deepcopy(ed.project)
            eff_w, eff_h = output_size if output_size is not None else (snap.width, snap.height)
            timing = ExportTiming(output_rate, False)
            eff_fps = float(timing.rate(snap))

            kbps = args.get('video_bitrate_kbps')
            tier = str(args.get('bitrate_tier') or 'auto').strip().lower()
            if kbps is not None:
                kbps = int(kbps)
            elif tier in ('low', 'recommended', 'high') and profile in ('h264_8bit', 'hevc_8bit', 'av1_8bit'):
                kbps = recommend_export_bitrates(eff_w, eff_h, eff_fps, profile).kbps_for(tier)

            validate_export_profile(snap, profile, output_size=output_size)
            validate_video_bitrate(profile, kbps)
            validate_8k_timing(snap, output_size, timing, kbps)
            frames = timing.frame_count(snap)
            return snap, ed.revision, kbps, frames, eff_fps

        snapshot, snap_rev, bitrate_kbps, frame_count, eff_fps = self._run_on_owner(_snapshot_for_export)
        if dry_run:
            return {
                'ok': True,
                'dry_run': True,
                'base_revision': snap_rev,
                'output_path': str(dest),
                'profile': profile,
                'frames': frame_count,
                'fps': round(eff_fps, 3),
                'video_bitrate_kbps': bitrate_kbps,
            }

        dest.parent.mkdir(parents=True, exist_ok=True)
        workspace = None
        if self._window is not None:
            try:
                from .ui_workspace import selected_workspace
                workspace = self._run_on_owner(lambda: selected_workspace(self._window))
            except Exception:
                workspace = None
        engine = RenderEngine(workspace=workspace) if workspace is not None else RenderEngine()
        try:
            rendered = Path(engine.render(
                snapshot,
                str(dest),
                cancel=cancel,
                export_profile=profile,
                output_size=output_size,
                output_rate=output_rate,
                optical_flow=False,
                video_bitrate_kbps=bitrate_kbps,
            ))
        finally:
            engine.close()

        size_bytes = rendered.stat().st_size
        digest = self._file_sha256(rendered)
        return {
            'ok': True,
            'output_path': str(rendered),
            'profile': profile,
            'bytes': size_bytes,
            'sha256': digest,
            'frames': frame_count,
            'fps': round(eff_fps, 3),
            'duration_seconds': round(frame_count / eff_fps, 3) if eff_fps > 0 else 0.0,
            'video_bitrate_kbps': bitrate_kbps,
            'revision': snap_rev,
        }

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

    def _validate_save_project_target(self, proj: Project, args: dict[str, Any]) -> tuple[Path, Path | None, bool, bool]:
        from .ui_media_bins import local_import_path
        raw_path = str(args.get('path') or '').strip()
        overwrite = bool(args.get('overwrite', False))
        win_path = getattr(self._window, 'project_path', None) if self._window is not None else None
        if raw_path:
            raw_dest = local_import_path(raw_path)
            dest = raw_dest if raw_dest.suffix.lower() == '.lumen' else Path(str(raw_dest) + '.lumen')
        elif win_path is not None:
            raw_dest = Path(win_path)
            dest = raw_dest if raw_dest.suffix.lower() == '.lumen' else Path(str(raw_dest) + '.lumen')
        else:
            raise ValueError('save_project requires path when the project has not been saved yet.')
        raw_resolved = raw_dest.resolve()
        dest_resolved = dest.resolve()
        protected = set()
        for m in proj.media:
            if not getattr(m, 'compound_id', ''):
                try:
                    protected.add(Path(m.path).resolve())
                except OSError:
                    pass
        for c in proj.clips:
            if getattr(c.grade, 'lut_path', ''):
                try:
                    protected.add(Path(c.grade.lut_path).resolve())
                except OSError:
                    pass
        if raw_resolved in protected or dest_resolved in protected:
            raise ValueError('Cannot replace source media or a LUT with a project file.')
        same_as_open = False
        if win_path is not None:
            try:
                same_as_open = Path(win_path).resolve() == dest_resolved
            except OSError:
                same_as_open = False
        if dest.exists() and not overwrite and not same_as_open:
            raise ValueError('Destination project already exists. Pass overwrite=true or choose a new .lumen path.')
        return dest, (Path(win_path) if win_path is not None else None), overwrite, same_as_open

    def _preview_save_project(self, ed: Editor, args: dict[str, Any]) -> dict[str, Any]:
        dest, _win_path, overwrite, same_as_open = self._validate_save_project_target(ed.project, args)
        return {
            'ok': True,
            'dry_run': True,
            'base_revision': ed.revision,
            'would_save_path': str(dest),
            'would_overwrite': bool(dest.exists() and (overwrite or same_as_open)),
        }

    def _preview_open_project(self, ed: Editor, args: dict[str, Any]) -> dict[str, Any]:
        from .ui_media_bins import local_import_path
        raw_path = str(args.get('path') or '').strip()
        if not raw_path:
            raise ValueError('open_project requires a local .lumen path.')
        src = local_import_path(raw_path)
        if not src.is_file():
            raise ValueError(f'Project file not found: {src}')
        loaded = Project.load(str(src))
        return {
            'ok': True,
            'dry_run': True,
            'base_revision': ed.revision,
            'path': str(src),
            'would_open': {
                'name': loaded.name,
                'width': loaded.width,
                'height': loaded.height,
                'media_count': len(loaded.media),
                'clip_count': len(loaded.clips),
                'fx_clip_count': len(loaded.effect_clips),
                'caption_count': len(loaded.captions),
            },
        }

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
            cid = args.get('clip_id')
            if cid and cid != 'all':
                targets = [c for c in proj.clips if c.id == cid]
                if not targets:
                    raise ValueError(f'Clip not found: {cid}')
            elif cid == 'all':
                targets = list(proj.clips)
            else:
                sel = self._window.selected_clip() if (self._window is not None and hasattr(self._window, 'selected_clip')) else None
                targets = [sel] if sel is not None else list(proj.clips)
            if not targets:
                raise ValueError('No clip available on timeline.')
            changed_ids = []
            for c in targets:
                if 'speed' in args and args['speed'] is not None:
                    rate = Fraction(str(round(float(args['speed']), 3))).limit_denominator(100)
                    ed.set_clip_speed(c.id, rate)
                if 'frame_interpolation' in args and args['frame_interpolation'] and proj.is_video_track(c.track):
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
            font_updates: dict[str, Any] = {}
            if args.get('font_family'):
                font_updates['font_family'] = str(args['font_family']).strip()
            if args.get('font_directory'):
                font_updates['font_directory'] = str(args['font_directory']).strip()
            if font_updates:
                ed.update_caption_style(**font_updates)
            elif proj.caption_style.font_family == 'DejaVu Sans' and not proj.caption_style.font_directory:
                from .caption_render import CaptionRenderError, font_identity
                from .model import CaptionStyle
                has_non_ascii = any(ord(ch) > 127 for ch in text)
                need_pick = has_non_ascii
                if not need_pick:
                    try:
                        font_identity(proj.caption_style)
                    except CaptionRenderError:
                        need_pick = True
                if need_pick:
                    if sys.platform == 'win32':
                        candidates = ('Microsoft YaHei', 'SimHei', 'Arial', 'Segoe UI')
                    elif sys.platform == 'darwin':
                        candidates = ('PingFang SC', 'Hiragino Sans GB', 'Helvetica', 'Arial')
                    else:
                        candidates = ('Noto Sans CJK SC', 'DejaVu Sans', 'Liberation Sans')
                    for fam in candidates:
                        try:
                            font_identity(CaptionStyle(font_family=fam))
                        except CaptionRenderError:
                            continue
                        ed.update_caption_style(font_family=fam)
                        break
            cap = ed.add_caption(start_f, dur_f, text, layer=args.get('layer',0))
            self._notify()
            return {'ok': True, 'caption_id': cap.id, 'start': start_f, 'duration': dur_f,
                    'font_family': proj.caption_style.font_family}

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

        if name == 'insert_builtin_sound':
            from .i18n import get_locale
            from .model import Media, SoundProvenance
            from .sound_library import builtin_sounds, extended_builtin_sounds, verify_sound
            from .sound_sources import SOURCE_FIELDS

            sid = str(args.get('sound_id') or '').strip()
            if not sid:
                raise ValueError('sound_id is required.')
            entries = []
            for loader in (builtin_sounds, extended_builtin_sounds):
                try:
                    entries.extend(loader())
                except (ValueError, OSError):
                    continue
            entry = next((e for e in entries if e.id == sid), None)
            if entry is None:
                raise ValueError(f'Unknown built-in sound_id: {sid}')
            verify_sound(entry)
            default_audio_track = proj.audio_tracks[0] if proj.audio_tracks else 2
            track = int(args.get('track', default_audio_track))
            if not proj.is_audio_track(track):
                raise ValueError(f'Track {track} is not an audio track. Available audio tracks: {list(proj.audio_tracks)}')
            if bool(args.get('append', False)):
                start_f = max((c.end for c in proj.clips if c.track == track), default=0)
            else:
                start_f = max(0, int(round(float(args.get('start_seconds', 0.0)) * fps)))
            label = entry.name_zh if get_locale() == 'zh-CN' else entry.name_en
            media = Media(
                uuid4().hex,
                str(entry.path),
                label,
                entry.duration,
                has_video=False,
                has_audio=True,
                sound_provenance=SoundProvenance(
                    entry.id, entry.origin, entry.license,
                    entry.source_sha256, entry.sha256, entry.sample_rate, entry.sample_count,
                    **{fld: getattr(entry, fld) for fld in SOURCE_FIELDS},
                ),
            )
            clip = ed.add_sound_clip(media, track, start_f)
            if 'gain_db' in args and args['gain_db'] is not None:
                ed.update_clip(clip.id, gain_db=max(-60.0, min(12.0, float(args['gain_db']))))
            self._notify()
            return {
                'ok': True,
                'clip_id': clip.id,
                'media_id': media.id,
                'sound_id': entry.id,
                'name': label,
                'track': clip.track,
                'start_frame': clip.start,
                'duration_frames': clip.duration,
                'duration_sec': round(clip.duration / fps, 3),
            }

        if name == 'save_project':
            dest, win_path, overwrite, same_as_open = self._validate_save_project_target(proj, args)
            dest.parent.mkdir(parents=True, exist_ok=True)
            require_new = not (overwrite or same_as_open)
            proj.save(
                dest,
                overwrite=True,
                source_project=win_path,
                require_new=require_new,
                allow_verified_create=require_new,
            )
            if self._window is not None:
                self._window.project_path = dest
                self._window.dirty = False
                if hasattr(self._window, 'recovery_saved'):
                    try:
                        self._window.recovery_saved()
                    except Exception:
                        pass
                if hasattr(self._window, 'refresh'):
                    self._window.refresh()
            return {
                'ok': True,
                'path': str(dest),
                'bytes': dest.stat().st_size,
                'sha256': self._file_sha256(dest),
            }

        if name == 'open_project':
            from .ui_media_bins import local_import_path
            raw_path = str(args.get('path') or '').strip()
            if not raw_path:
                raise ValueError('open_project requires a local .lumen path.')
            src = local_import_path(raw_path)
            if not src.is_file():
                raise ValueError(f'Project file not found: {src}')
            # Pre-validate project payload before handing to GUI so invalid files never pop a blocking dialog.
            loaded = Project.load(str(src))
            if self._window is not None and hasattr(self._window, 'open_project_path'):
                if hasattr(self._window, '_can_review_project') and not self._window._can_review_project():
                    raise ValueError('Editor is busy reviewing a dialog or modal state.')
                opened = bool(self._window.open_project_path(str(src), confirm_discard=False))
                if not opened:
                    raise ValueError(f'Could not open project: {src}')
            else:
                ed.project = loaded
                self._notify()
            new_ed = self._editor()
            new_proj = new_ed.project
            return {
                'ok': True,
                'path': str(src),
                'movie_session': new_ed.session_id,
                'movie_revision': new_ed.revision,
                'width': new_proj.width,
                'height': new_proj.height,
                'media_count': len(new_proj.media),
                'clip_count': len(new_proj.clips),
                'fx_clip_count': len(new_proj.effect_clips),
                'caption_count': len(new_proj.captions),
                'revision': new_ed.revision,
            }

        if name == 'list_programmable_templates':
            from .programmable_templates import list_all_templates
            tpls = list_all_templates()
            return {
                'ok': True,
                'count': len(tpls),
                'templates': [t.to_dict() for t in tpls],
            }

        if name == 'apply_programmable_template':
            from .programmable_templates import apply_programmable_template
            tid = str(args.get('template_id') or '').strip()
            ov = {k: args[k] for k in ('width', 'height', 'flower_text_key') if k in args and args[k] is not None}
            res = apply_programmable_template(ed, tid, overrides=ov)
            self._notify()
            return {'ok': True, **res}

        if name == 'apply_canvas_background':
            from .clip_creative_configs import CanvasBackgroundConfig
            cur = getattr(proj, 'canvas_background', None) or CanvasBackgroundConfig()
            cfg = CanvasBackgroundConfig(
                mode=str(args.get('mode', cur.mode)),
                blur_strength=float(args.get('blur_strength', cur.blur_strength)),
                color_primary=str(args.get('color_primary', cur.color_primary)),
                color_secondary=str(args.get('color_secondary', cur.color_secondary)),
                dim_amount=float(args.get('dim_amount', cur.dim_amount)),
            )
            ed.set_canvas_background(cfg)
            self._notify()
            return {'ok': True, 'canvas_background': cfg.to_dict()}

        if name == 'apply_clip_animation':
            from .clip_creative_configs import ClipAnimationConfig
            cid = str(args['clip_id'])
            cfg = ClipAnimationConfig(
                in_preset=str(args.get('in_preset', '')),
                in_duration_frames=int(args.get('in_duration_frames', 15)),
                out_preset=str(args.get('out_preset', '')),
                out_duration_frames=int(args.get('out_duration_frames', 15)),
                combo_preset=str(args.get('combo_preset', '')),
            )
            ed.set_clip_animation(cid, cfg)
            self._notify()
            return {'ok': True, 'clip_id': cid, 'clip_animation': cfg.to_dict()}

        if name == 'apply_voice_changer':
            from .clip_creative_configs import VoiceChangerConfig
            cid = str(args['clip_id'])
            preset = str(args.get('preset', '') or '')
            if preset:
                base = VoiceChangerConfig.from_preset(preset)
                cfg = VoiceChangerConfig(
                    preset=base.preset,
                    pitch_semitones=float(args.get('pitch_semitones', base.pitch_semitones)),
                    formant_semitones=float(args.get('formant_semitones', base.formant_semitones)),
                    crispness=float(args.get('crispness', base.crispness)),
                    robot_mod=float(args.get('robot_mod', base.robot_mod)),
                )
            else:
                cfg = VoiceChangerConfig(
                    pitch_semitones=float(args.get('pitch_semitones', 0.0)),
                    formant_semitones=float(args.get('formant_semitones', 0.0)),
                    crispness=float(args.get('crispness', 0.0)),
                    robot_mod=float(args.get('robot_mod', 0.0)),
                )
            ed.set_clip_voice_changer(cid, cfg)
            self._notify()
            return {'ok': True, 'clip_id': cid, 'voice_changer': cfg.to_dict()}

        if name == 'auto_remove_silences':
            from .ui_audio_mixer import apply_smart_silence_removal
            cid = str(args['clip_id'])
            removed = apply_smart_silence_removal(
                ed,
                cid,
                threshold_db=float(args.get('threshold_db', -34.0)),
                min_silence_sec=float(args.get('min_silence_sec', 0.35)),
                pad_sec=float(args.get('pad_sec', 0.06)),
            )
            self._notify()
            return {'ok': True, 'clip_id': cid, 'silences_removed': int(removed)}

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

    def handle_jsonrpc(self, request: dict[str, Any], session_id: str | None = None) -> dict[str, Any] | None:
        if not isinstance(request, dict):
            return {
                'jsonrpc': '2.0', 'id': None,
                'error': {'code': -32600, 'message': 'Invalid Request', 'data': {'kind': 'invalid_request'}},
            }
        req_id = request.get('id')
        has_id = 'id' in request
        method = str(request.get('method', ''))
        params = request.get('params')
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            return {
                'jsonrpc': '2.0', 'id': req_id,
                'error': {'code': -32602, 'message': 'Invalid params', 'data': {'kind': 'invalid_params'}},
            }

        if method == 'notifications/initialized' or (not has_id and method.startswith('notifications/')):
            return None
        if method == 'initialize':
            requested = params.get('protocolVersion')
            if requested is not None and not isinstance(requested, str):
                return {
                    'jsonrpc': '2.0', 'id': req_id,
                    'error': {
                        'code': -32602,
                        'message': 'protocolVersion must be a string',
                        'data': {'kind': 'invalid_protocol_version'},
                    },
                }
            client_info = params.get('clientInfo')
            if isinstance(client_info, dict):
                tokens = ' '.join(str(client_info.get(k, '')) for k in ('name', 'title', 'vendor', 'description'))
                if is_blocked_mcp_client(tokens):
                    if session_id is None:
                        self._blocked_client = True
                    return {'jsonrpc': '2.0', 'id': req_id, 'error': dict(_BLOCKED_MCP_CLIENT_ERROR)}
            self._blocked_client = False
            new_session_id = self.create_session()
            return {
                'jsonrpc': '2.0', 'id': req_id,
                'result': {
                    'protocolVersion': MCP_PROTOCOL_VERSION,
                    'capabilities': {
                        'tools': {'listChanged': False},
                        'resources': {'subscribe': False, 'listChanged': False},
                    },
                    'serverInfo': SERVER_INFO,
                    'sessionId': new_session_id,
                },
            }

        if session_id is not None:
            if not self.has_session(session_id):
                return {
                    'jsonrpc': '2.0', 'id': req_id,
                    'error': {
                        'code': -32001,
                        'message': 'MCP session not found or expired',
                        'data': {'kind': 'session_not_found', 'sessionHeader': MCP_SESSION_HEADER},
                    },
                }
        elif self._blocked_client:
            return {'jsonrpc': '2.0', 'id': req_id, 'error': dict(_BLOCKED_MCP_CLIENT_ERROR)}

        if method == 'ping':
            return {'jsonrpc': '2.0', 'id': req_id, 'result': {}}
        if method == 'tools/list':
            return {'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': MCP_TOOLS, 'nextCursor': None}}
        if method == 'tools/call':
            tool_name = str(params.get('name', ''))
            tool_args = params.get('arguments', {})
            try:
                payload = self.call_tool(tool_name, tool_args)
                receipt = {
                    'requestId': str(req_id) if req_id is not None else None,
                    'sessionId': session_id,
                    'tool': tool_name,
                    'ok': True,
                    'revision': payload.get('revision') if isinstance(payload, dict) else None,
                }
                return {
                    'jsonrpc': '2.0', 'id': req_id,
                    'result': {
                        'content': [{'type': 'text', 'text': json.dumps(payload, ensure_ascii=False)}],
                        'structuredContent': payload,
                        'isError': False,
                        '_meta': {'cutcatReceipt': receipt},
                    },
                }
            except Exception as exc:
                error_kind = type(exc).__name__
                message = str(exc) or error_kind
                receipt = {
                    'requestId': str(req_id) if req_id is not None else None,
                    'sessionId': session_id,
                    'tool': tool_name,
                    'ok': False,
                    'errorType': error_kind,
                }
                MCP_LOGGER.warning('MCP tools/call failed request_id=%s tool=%s error=%s', receipt['requestId'], tool_name, message)
                error_payload = {
                    'ok': False,
                    'error': {
                        'code': error_kind,
                        'message': message,
                        'requestId': receipt['requestId'],
                        'tool': tool_name,
                    },
                }
                return {
                    'jsonrpc': '2.0', 'id': req_id,
                    'result': {
                        'content': [{'type': 'text', 'text': message}],
                        'structuredContent': error_payload,
                        'isError': True,
                        '_meta': {'cutcatReceipt': receipt},
                    },
                }
        if method == 'resources/list':
            return {
                'jsonrpc': '2.0', 'id': req_id,
                'result': {
                    'resources': [
                        {
                            'uri': 'cutcat://project/state',
                            'name': 'Current CutCat Project State',
                            'mimeType': 'application/json',
                        },
                        {
                            'uri': 'cutcat://capabilities',
                            'name': 'CutCat MCP Capabilities Manifest',
                            'mimeType': 'application/json',
                        },
                    ],
                    'nextCursor': None,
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
            if uri == 'cutcat://capabilities':
                manifest = self.capabilities_manifest()
                return {
                    'jsonrpc': '2.0', 'id': req_id,
                    'result': {
                        'contents': [{'uri': uri, 'mimeType': 'application/json',
                                      'text': json.dumps(manifest, ensure_ascii=False)}]
                    },
                }
            return {
                'jsonrpc': '2.0', 'id': req_id,
                'error': {'code': -32602, 'message': f'Unknown resource: {uri}',
                          'data': {'kind': 'unknown_resource', 'uri': uri}},
            }

        return {
            'jsonrpc': '2.0', 'id': req_id,
            'error': {'code': -32601, 'message': f'Method not found: {method}',
                      'data': {'kind': 'method_not_found', 'method': method}},
        }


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

            def _send_json(self, code: int, body: dict[str, Any] | None, headers: dict[str, str] | None = None):
                raw = b'' if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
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
                    self._send_json(200, {
                        'ok': True, 'status': 'ok', 'server': SERVER_INFO,
                        'protocolVersion': MCP_PROTOCOL_VERSION,
                        'sessionHeader': MCP_SESSION_HEADER,
                        'capabilities': {'tools': True, 'resources': True},
                        'tools': len(MCP_TOOLS),
                    })
                else:
                    self._send_json(404, {'error': 'not found'})

            def do_DELETE(self):
                if self._is_blocked_http_client():
                    return
                if self.path not in ('/mcp', '/'):
                    self._send_json(404, {'error': 'not found'})
                    return
                if self.headers.get('Origin'):
                    self._send_json(403, {'error': 'browser cross-origin requests are forbidden'})
                    return
                host = (self.headers.get('Host') or '').split(':', 1)[0].lower()
                if host and host not in ('127.0.0.1', 'localhost', '[::1]'):
                    self._send_json(403, {'error': 'invalid host header'})
                    return
                sid = self.headers.get(MCP_SESSION_HEADER)
                closed = mcp_handler.close_session(sid)
                self._send_json(204 if closed else 404, None if closed else {
                    'error': {'code': -32001, 'message': 'MCP session not found or expired'},
                })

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
                incoming_session = self.headers.get(MCP_SESSION_HEADER)
                try:
                    resp = mcp_handler.handle_jsonrpc(req, session_id=incoming_session)
                except Exception as exc:
                    request_id = req.get('id') if isinstance(req, dict) else None
                    MCP_LOGGER.exception('MCP HTTP dispatch failed request_id=%s', request_id)
                    self._send_json(500, {
                        'jsonrpc': '2.0', 'id': request_id,
                        'error': {
                            'code': -32603,
                            'message': str(exc),
                            'data': {'kind': type(exc).__name__, 'requestId': str(request_id) if request_id is not None else None},
                        },
                    })
                    return
                resp_headers = {}
                if isinstance(resp, dict):
                    result = resp.get('result')
                    if isinstance(result, dict) and result.get('sessionId'):
                        resp_headers[MCP_SESSION_HEADER] = str(result['sessionId'])
                    elif incoming_session:
                        resp_headers[MCP_SESSION_HEADER] = incoming_session
                self._send_json(204 if resp is None else 200, resp, resp_headers)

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
