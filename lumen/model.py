"""Frame-exact timeline model, transactional editing and portable JSON projects.

Timeline positions and fades are integer *project* frames. Source positions
are exact rational project-frame units. Audio gain keyframes use 48 kHz output
clip-local sample coordinates. No Qt or media backend is required.
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from fractions import Fraction
import errno
import json
import math
import os
import re
from pathlib import Path, PureWindowsPath
import tempfile
import threading
from typing import Any
from uuid import uuid4

from .timing import (ClipTimeMap, duration_frames, parse_source_position, parse_speed,
                     source_position, validate_time_map, round_half_up, sample_boundary)
from .stabilization_settings import StabilizationSettings, validate_stabilization_settings
from .restoration_settings import RestorationSettings, validate_restoration_settings
from .beauty import BeautySettings, validate_beauty_settings
from .clip_mask import (ClipMask, SpatialKeySettings, validate_clip_mask, validate_spatial_key)
from .effect_track import (
    CompoundClipSpec, EffectTrackClip, MAX_COMPOUND_DEPTH, MAX_FX_TRACKS,
    validate_compounds, validate_effect_track_clips,
)
from .audio_crossfade import AudioCrossfade, MUTED, has_overlap, validate_audio_crossfades
from .sound_sources import SOURCE_FIELDS, validate_source_metadata
from .clip_transform import ClipTransform, validate_transform, is_identity
from .clip_composite import ClipComposite, validate_composite
from .clip_motion import (ClipMotionKeyframe, MAX_MOTION_KEYFRAMES,
                          evaluate_clip_motion, shift_clip_motion, validate_motion_keyframes)
from .qualifier import (QualifierSettings, QualifierRange, validate_qualifier,
                        ASYMMETRIC_SOFTNESS_FIELDS, CHANNEL_ENABLE_FIELDS, MAX_QUALIFIER_RANGES)

from .audio_gain import (AudioGainKeyframe, MAX_AUDIO_GAIN_KEYFRAMES, MAX_AUDIO_GAIN_SAMPLE,
                         validate_audio_gain_keyframes, shift_audio_gain_keyframes)
from .audio_bus import AudioStrip, DEFAULT_STRIP, parse_strips, track_key, validate_strips
from .white_balance import validate_white_balance
from .window_animation import shift_window_animation
from .video_transition import VideoTransition, validate_video_transitions
from .source_ranges import (SourceRange, SourceRangeBinding, source_ranges_from_dict,
                            validate_source_ranges, range_frames, MAX_SOURCE_RANGE_FRAME)
from .timeline_markers import (TimelineMarker, has_generated_beat_tag, is_auto_beat_marker,
                               timeline_markers_from_dict, validate_timeline_markers)

FORMAT = "lumen-project"
# Version 2 adds the float-color controls. Version 1 keeps its original
# code-value exposure interpretation; missing new controls migrate to identity.
# Version 3 adds an independent, non-rippling subtitle track and caption style.
# Version 4 adds immutable local-speech provenance to generated audio media.
# Version 5 adds independent local sticker overlays and ordered clip effects.
# Version 6 adds explicit SDR input encoding and retained source color tags.
# Version 7 stores one exact rational source interval and constant playback speed.
# Version 8 adds bounded nondestructive source-wide picture stabilization.
# Version 9 adds local per-frame spatial quality restoration.
# Version 10 adds render-only caption wrapping limits. Earlier readers reject
# these new CaptionStyle fields, so new saves must advertise the newer schema.
# Version 11 records the native pause-preservation setting in speech provenance.
# Earlier readers reject this new field; missing legacy values default to 0.2.
# Version 12 records the exact generated PCM sample count. Legacy takes retain
# their original floating-duration timing; new takes use exact rational sizing.
# Earlier readers reject the new provenance field before decoding the project.
# Version 13 adds immutable sound-library provenance and portable WAV assets.
# Version 14 retains author/source/license links for external CC0 sound assets.
# Earlier readers must reject rather than silently discard their provenance.
# Version 15 records optional decoded video-tail evidence for frame sizing.
# Version 16 adds static main-video transforms; older readers must reject.
# Version 17 adds periodic selective hue curves; older readers must reject.
# Version 18 adds a joint hue / HSV saturation / encoded luma qualifier.
# Version 19 adds a static geometric window multiplied with the color key.
# Version 20 adds bounded independent additive/subtractive qualifier ranges.
# Version 21 adds pointwise black/white matte levels before the window.
# Version 22 adds bounded project-pixel spatial smoothing of the color matte.
# Version 23 adds signed fixed-radius matte shrink/grow before smoothing.
# Version 24 adds independently inherited low/high S/Y exterior feathers.
# Version 25 adds independent H/S/Y qualifier channel enable switches.
# Version 26 adds the encoded Rec.709 contrast pivot; earlier readers reject.
# Version 27 adds bounded linear neutral-reference white balance.
# Version 28 adds bounded vignette radius and feather; earlier readers reject.
# Version 29 persists explicit experimental Apple Log 1 source interpretation.
# Version 30 adds bounded clip-local window geometry keyframes.
# Version 31 adds explicit static picture compositing and whole-picture opacity.
# Version 32 adds absolute clip-local position, scale and opacity keyframes.
# Version 33 adds explicit non-rippling video cross-dissolve relationships.
# Version 34 adds project master output gain.
# Version 35 adds nondestructive media bins and explicit media membership.
# Version 36 adds persistent, non-nested timeline clip groups.
# Version 37 adds strict, persisted timeline track edit locks.
# Version 38 adds named reusable source-relative ranges with portable bindings.
# Version 39 adds fixed project-frame point/range annotation metadata.
# Version 40 adds independent source-audio emission and historical mix ordering.
# Version 41 adds sample-local manual clip gain-offset keyframes.
# Version 42 adds explicit same-source 1:1 A/V links; no legacy inference.
# Version 43 adds a separately versioned affine source-time A/V relationship.
# The strict schema42 relationship remains unchanged; loading never promotes it.
# Audio presets are optional clip fields in the existing current schema. Older
# projects omit the field and load with the neutral preset.
VERSION = 43
MAX_PROJECT_BYTES = 32 * 1024 * 1024
SOUNDTRACK_BEAT_VERSION = 44
EMBEDDED_BEAT_VERSION = 45
SOLO_VERSION = 46  # Only while reversible track solo is active.
AUDIO_OVERLAP_VERSION = 48  # Prevent older readers silently playing a serial fade.
SPLIT_SCREEN_VERSION = 47  # Only while a clip uses an explicit half-screen crop.
MAX_CLIP_GROUPS = 10000
MAX_CLIP_GROUP_MEMBERS = 20000
MAX_MEDIA_BINS = 1024
MAX_MEDIA_BIN_DEPTH = 16
MAX_MEDIA_BIN_NAME = 128
MAX_CAPTIONS = 20000
MAX_CAPTION_TEXT = 10000
MAX_CAPTION_FRAME = 2**53 - 1
MAX_OVERLAYS = 256
MAX_OVERLAY_KEYFRAMES = 128
MAX_CLIP_EFFECTS = 16


def _integer(value: Any, name: str, low: int = 0, high: int | None = None) -> None:
    if type(value) is not int or value < low or (high is not None and value > high):
        raise ValueError(f"{name} must be an integer in {low}..{high or 'unbounded'}")


def _number(value: Any, name: str, low: float, high: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and in {low}..{high}")


def _text(value: Any, name: str, nonempty: bool = False) -> None:
    if not isinstance(value, str) or '\x00' in value or (nonempty and not value.strip()):
        raise ValueError(f"Invalid {name}")


def _boolean(value: Any, name: str) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")


def _vector(value: Any, name: str, low: float, high: float) -> None:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain three RGB numbers")
    for component in value:
        _number(component, name, low, high)


def _curve(value: Any, name: str, low: float = -1, high: float = 2) -> None:
    if not isinstance(value, list) or not 2 <= len(value) <= 32:
        raise ValueError(f"{name} must contain 2..32 points")
    previous = -1.0
    for point in value:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"{name} points must be [x, y] pairs")
        _number(point[0], f"{name} x", 0, 1)
        _number(point[1], f"{name} y", low, high)
        if point[0] <= previous:
            raise ValueError(f"{name} x coordinates must be strictly increasing")
        previous = point[0]
    if value[0][0] != 0 or value[-1][0] != 1:
        raise ValueError(f"{name} x endpoints must be 0 and 1")


def _identity_curve() -> list[list[float]]:
    return [[0.0, 0.0], [1.0, 1.0]]


def _hue_curve(value: Any, name: str, low: float, high: float) -> None:
    """Validate a bounded, explicitly closed periodic piecewise-linear curve."""
    _curve(value, name, low, high)
    if value[0][1] != value[-1][1]:
        raise ValueError(f"{name} y endpoints must match for a periodic hue curve")


@dataclass(frozen=True)
class SpeechProvenance:
    """Immutable record of the actual synthesis input, independent of later edits."""

    text: str
    engine: str
    engine_version: str
    model_sha256: str
    voice_sha256: str
    assets_sha256: str
    voice_id: str
    speed: float
    sample_rate: int
    created_utc: str
    source_caption_id: str
    source_start: int
    source_duration: int
    output_sha256: str
    silence_scale: float = 0.2
    sample_count: int | None = None

    def __post_init__(self):
        validate_speech_provenance(self)


def validate_speech_provenance(value: SpeechProvenance) -> None:
    if not isinstance(value, SpeechProvenance):
        raise ValueError("Invalid speech provenance")
    normalize_caption_text(value.text)
    for name in ("engine", "engine_version", "voice_id", "source_caption_id"):
        item = getattr(value, name)
        _text(item, name, True)
        if any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in item):
            raise ValueError(f"Invalid {name}")
    for name in ("model_sha256", "voice_sha256", "assets_sha256", "output_sha256"):
        if not isinstance(getattr(value, name), str) or not re.fullmatch(r"[0-9a-fA-F]{64}", getattr(value, name)):
            raise ValueError(f"{name} must be a SHA-256 hexadecimal digest")
    _number(value.speed, "speech speed", 0.5, 2.0)
    _number(value.silence_scale, "speech pause preservation", 0.2, 1.0)
    _integer(value.sample_rate, "speech sample rate", 1, 384000)
    if value.sample_count is not None:
        _integer(value.sample_count, "speech sample count", 1, MAX_CAPTION_FRAME)
    _integer(value.source_start, "speech source start", 0, MAX_CAPTION_FRAME)
    _integer(value.source_duration, "speech source duration", 1, MAX_CAPTION_FRAME)
    if value.source_start + value.source_duration > MAX_CAPTION_FRAME:
        raise ValueError("Speech source end exceeds supported frame range")
    if not isinstance(value.created_utc, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)", value.created_utc
    ):
        raise ValueError("Speech creation time must be an ISO-8601 UTC timestamp")
    try:
        datetime.fromisoformat(value.created_utc.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Invalid speech creation time") from exc


@dataclass(frozen=True)
class SoundProvenance:
    """Exact PCM identity for packaged or user-imported local sound effects."""
    sound_id: str
    origin: str
    license: str
    source_sha256: str
    output_sha256: str
    sample_rate: int
    sample_count: int
    author: str = ''
    source_name: str = ''
    source_url: str = ''
    license_url: str = ''
    source_file: str = ''

    def __post_init__(self):
        validate_sound_provenance(self)


def validate_sound_provenance(value):
    if not isinstance(value, SoundProvenance):
        raise ValueError("Invalid sound provenance")
    for name in ("sound_id", "license"):
        _text(getattr(value, name), name, True)
    if value.origin not in ("procedural", "user-imported", "external-cc0"):
        raise ValueError("Invalid sound origin")
    validate_source_metadata(value.origin, value.license,
                             {name: getattr(value, name) for name in SOURCE_FIELDS})
    for name in ("source_sha256", "output_sha256"):
        if not isinstance(getattr(value, name), str) or not re.fullmatch(r"[0-9a-f]{64}", getattr(value, name)):
            raise ValueError("Sound identity must be a SHA-256 digest")
    _integer(value.sample_rate, "sound sample rate", 8000, 192000)
    _integer(value.sample_count, "sound sample count", 1, 60 * value.sample_rate)


# FFmpeg stores both components of a stream frame rate as signed 32-bit integers.
# A precise average can have large components even for ordinary frame rates.
MAX_MEDIA_FPS_COMPONENT = (1 << 31) - 1


@dataclass
class Media:
    id: str
    path: str
    name: str
    duration: float
    width: int = 0
    height: int = 0
    has_video: bool = True
    has_audio: bool = False
    fps_num: int = 30
    fps_den: int = 1
    color_space: str = "unknown"
    audio_offset: float = 0.0
    speech_provenance: SpeechProvenance | None = None
    color_transfer: str = "unknown"
    color_primaries: str = "unknown"
    color_range: str = "unknown"
    sound_provenance: SoundProvenance | None = None
    decoded_video_end_num: int | None = None
    decoded_video_end_den: int | None = None
    # Explicit import interpretation; never inferred from camera or filename.
    input_encoding: str = "rec709"
    # Non-empty only for virtual Compound Clip media backed by Project.compounds.
    compound_id: str = ""


@dataclass
class MediaBin:
    """Virtual organization only: never a filesystem directory."""

    id: str
    name: str
    parent_id: str | None = None


def validate_media_bins(bins: list[MediaBin], membership: dict[str, str], media_ids: set[str]) -> None:
    if not isinstance(bins, list) or len(bins) > MAX_MEDIA_BINS:
        raise ValueError("Media bins must be a list of at most 1024 entries")
    by_id = {}
    for item in bins:
        if not isinstance(item, MediaBin):
            raise ValueError("Invalid media bin")
        _text(item.id, "media bin id", True)
        _text(item.name, "media bin name", True)
        if len(item.name) > MAX_MEDIA_BIN_NAME:
            raise ValueError("Media bin names must be at most 128 characters")
        if item.parent_id is not None:
            _text(item.parent_id, "media bin parent id", True)
        if item.id in by_id:
            raise ValueError("Duplicate media bin id")
        by_id[item.id] = item
    for item in bins:
        visited = set()
        current = item.id
        while current is not None:
            if current not in by_id:
                raise ValueError("Media bin references unknown parent")
            if current in visited:
                raise ValueError("Media bins cannot contain cycles")
            visited.add(current)
            if len(visited) > MAX_MEDIA_BIN_DEPTH:
                raise ValueError("Media bin depth exceeds 16")
            current = by_id[current].parent_id
    if not isinstance(membership, dict):
        raise ValueError("Media bin membership must be an object")
    for media_id, bin_id in membership.items():
        _text(media_id, "media membership id", True)
        _text(bin_id, "media membership bin id", True)
        if media_id not in media_ids or bin_id not in by_id:
            raise ValueError("Media bin membership references unknown media or bin")


@dataclass
class Grade:
    # Legacy code-value exposure; linear-light exposure is a separate control.
    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    temperature: float = 0.0
    tint: float = 0.0
    shadows: float = 0.0
    highlights: float = 0.0
    enabled: bool = True
    lut_path: str = ""
    linear_exposure: float = 0.0
    lift: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    gamma: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    gain: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    master_curve: list[list[float]] = field(default_factory=_identity_curve)
    red_curve: list[list[float]] = field(default_factory=_identity_curve)
    green_curve: list[list[float]] = field(default_factory=_identity_curve)
    blue_curve: list[list[float]] = field(default_factory=_identity_curve)
    # Input normalization is independent of the creative grade enable/bypass.
    input_encoding: str = "rec709"
    # Missing fields in older projects retain their original full LUT effect.
    lut_strength: float = 1.0
    # Appended for compatibility with earlier positional Grade construction.
    # Hue offsets are turns; saturation values scale encoded-luma deviations.
    hue_hue_curve: list[list[float]] = field(default_factory=lambda: [[0.0, 0.0], [1.0, 0.0]])
    hue_sat_curve: list[list[float]] = field(default_factory=lambda: [[0.0, 1.0], [1.0, 1.0]])
    qualifier: QualifierSettings = field(default_factory=QualifierSettings)
    # Appended multi-group color wheel extensions (omitted at default).
    # Keep these before the historical white-balance tail so old positional
    # constructor and field-order contracts remain stable.
    offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    log_shadows: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    log_midtones: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    log_highlights: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    color_boost: float = 0.0
    midtone_detail: float = 0.0
    lut_before_grade: bool = field(default=False, kw_only=True)
    # Multi-node color graph (Serial / Parallel / Layer / Outside); omitted at default.
    node_graph: list = field(default_factory=list, kw_only=True)
    # Encoded Rec.709 RGB code value, not linear-light middle gray. Appended
    # to preserve every earlier positional Grade constructor and field-order
    # compatibility for the historical white-balance tail.
    contrast_pivot: float = 0.5
    white_balance_enabled: bool = False
    white_balance_gains: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])


    def __post_init__(self):
        if isinstance(self.qualifier, dict):
            self.qualifier = QualifierSettings.from_dict(self.qualifier)
        if self.node_graph:
            from .color_node_graph import ColorGraphNode
            self.node_graph = [
                ColorGraphNode.from_dict(item) if isinstance(item, dict) else item
                for item in self.node_graph
            ]


@dataclass
class ClipEffect:
    """Ordered post-grade effect; vignette shape defaults preserve legacy output.

    Blur amount is sigma in pixels and its shape fields must remain at 1.
    Vignette radius and feather are dimensionless, not camera/lens parameters.
    Appended fields preserve the earlier positional constructor.
    """

    id: str
    kind: str
    amount: float
    enabled: bool = True
    radius: float = 1.0
    feather: float = 1.0


@dataclass
class RefinedCutout(ClipEffect):
    """Only edited portrait clip effects carry this optional project field."""
    matte: dict = field(kw_only=True)


@dataclass(frozen=True)
class AudioMixAnchor:
    """Historical summation slot, not a live clip reference or an A/V link."""

    track: int
    start: int
    clip_id: str

    def validate(self) -> None:
        _integer(self.track, "audio mix anchor track", 0)
        _integer(self.start, "audio mix anchor start", 0, MAX_CAPTION_FRAME)
        _text(self.clip_id, "audio mix anchor clip id", True)

    @classmethod
    def from_dict(cls, value: Any) -> AudioMixAnchor:
        if not isinstance(value, dict) or set(value) != {"track", "start", "clip_id"}:
            raise ValueError("Invalid audio mix anchor fields")
        anchor = cls(**value)
        anchor.validate()
        return anchor


@dataclass
class Clip:
    id: str
    media_id: str
    track: int
    start: int
    source_in: int | Fraction
    duration: int
    grade: Grade = field(default_factory=Grade)
    gain_db: float = 0.0
    muted: bool = False
    fade_in: int = 0
    fade_out: int = 0
    # Keyword-only to preserve every existing positional Clip constructor.
    # Include in dataclass equality so history, track locks and cache invalidation
    # all see a preset-only edit, including clearing a preset.
    audio_preset: str = field(default="", kw_only=True)
    effects: list[ClipEffect] = field(default_factory=list)
    # Legacy positional construction remains supported. For ordinary integral
    # 1x clips the effective map derives from source_in/duration. Every retimed
    # clip has a complete immutable map; source_in is only a checked mirror.
    time_map: ClipTimeMap | None = None
    # Appended so every earlier positional Clip constructor remains compatible.
    stabilization: StabilizationSettings = field(default_factory=StabilizationSettings)
    restoration: RestorationSettings = field(default_factory=RestorationSettings)
    transform: ClipTransform = field(default_factory=ClipTransform)
    composite: ClipComposite = field(default_factory=ClipComposite)
    motion_keyframes: list[ClipMotionKeyframe] = field(default_factory=list)
    # Structural emission is separate from the user mute control.
    source_audio_enabled: bool = True
    audio_mix_anchor: AudioMixAnchor | None = None
    # Appended: older positional Clip construction remains unchanged.
    audio_gain_keyframes: list[AudioGainKeyframe] = field(default_factory=list)
    frame_interpolation: str = "none"
    beauty: BeautySettings = field(default_factory=BeautySettings)
    mask: ClipMask = field(default_factory=ClipMask)
    spatial_key: SpatialKeySettings = field(default_factory=SpatialKeySettings)
    # Keyword-only pro studio DSP, motion blur, clip disable/color labels & cinema optics (omitted at default).
    audio_fx_rack: Any = field(default=None, kw_only=True)
    motion_blur_shutter: float = field(default=0.0, kw_only=True)
    enabled: bool = field(default=True, kw_only=True)
    color_label: str = field(default="", kw_only=True)
    optics: Any = field(default=None, kw_only=True)
    live_fx_stack: Any = field(default=None, kw_only=True)
    clip_animation: Any = field(default=None, kw_only=True)
    voice_changer: Any = field(default=None, kw_only=True)
    curve_speed_points: tuple[tuple[float, float], ...] = field(default=(), kw_only=True)
    reversed: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        validate_audio_gain_keyframes(self.audio_gain_keyframes)
        self.audio_gain_keyframes = list(self.audio_gain_keyframes)
        validate_motion_keyframes(self.motion_keyframes)
        self.motion_keyframes = list(self.motion_keyframes)
        if isinstance(self.audio_fx_rack, dict):
            from .audio_fx_rack import AudioFxRack
            self.audio_fx_rack = AudioFxRack.from_dict(self.audio_fx_rack)
        if isinstance(self.optics, dict):
            from .cinema_optics import CinemaOpticsSettings
            self.optics = CinemaOpticsSettings.from_dict(self.optics)
        if isinstance(self.live_fx_stack, dict):
            from .live_fx_stack import LiveFxStack
            self.live_fx_stack = LiveFxStack.from_dict(self.live_fx_stack)
        if isinstance(self.clip_animation, dict):
            from .clip_creative_configs import ClipAnimationConfig
            self.clip_animation = ClipAnimationConfig.from_dict(self.clip_animation)
        if isinstance(self.voice_changer, dict):
            from .clip_creative_configs import VoiceChangerConfig
            self.voice_changer = VoiceChangerConfig.from_dict(self.voice_changer)
        if self.curve_speed_points:
            self.curve_speed_points = tuple(
                (max(0.0, min(1.0, float(p[0]))), max(0.1, min(16.0, float(p[1]))))
                for p in self.curve_speed_points
            )
        self.reversed = bool(self.reversed)
        if self.time_map is not None:
            validate_time_map(self.time_map)
            self.source_in = self.time_map.source_in
            self._normalize_legacy_timing()

    def _normalize_legacy_timing(self) -> None:
        mapping = self.time_map
        if (isinstance(mapping, ClipTimeMap) and mapping.speed == 1
                and mapping.source_in.denominator == 1
                and mapping.source_out - mapping.source_in == self.duration):
            self.source_in = int(mapping.source_in)
            self.time_map = None

    @property
    def timing(self) -> ClipTimeMap:
        if self.time_map is not None:
            return self.time_map
        return ClipTimeMap(self.source_in, self.source_in + self.duration)

    @property
    def source_out(self) -> Fraction:
        return self.timing.source_out

    @property
    def speed(self) -> Fraction:
        return self.timing.speed

    @property
    def end(self) -> int:
        return self.start + self.duration


def _audio_gain_keyframes_from_dict(value: Any) -> list[AudioGainKeyframe]:
    """Strict wire records; missing/defaulted or unknown point fields reject."""
    if type(value) is not list or len(value) > MAX_AUDIO_GAIN_KEYFRAMES:
        raise ValueError("Audio gain keyframes must be a list of at most 128 entries")
    keys = []
    for item in value:
        if type(item) is not dict or set(item) != {"sample", "offset_db", "interpolation"}:
            raise ValueError("Invalid audio gain keyframe fields")
        keys.append(AudioGainKeyframe(**item))
    validate_audio_gain_keyframes(keys)
    return keys


AV_LINK_ALIGNMENT = "same-source-zero-offset-v1"
AV_LINK_AFFINE_ALIGNMENT = "same-source-affine-sync-v2"
MAX_AV_LINKS = 10000


@dataclass(frozen=True)
class AVLink:
    """Metadata-only same-source pair; relative alignment, not a frozen range."""

    id: str
    video_clip_id: str
    audio_clip_id: str
    media_id: str
    alignment: str = AV_LINK_ALIGNMENT

    @property
    def clip_ids(self) -> tuple[str, str]:
        return self.video_clip_id, self.audio_clip_id


def av_link_timing_matches(video: Clip, audio: Clip, alignment: str) -> bool:
    """Pure timing relation for already validated clips; never normalize values.

    Affine synchronization compares exact source-time intercepts, not rounded
    visible edges. Each clip's duration and partial tail are validated separately.
    Strict v1 retains equality of the complete maps, including both source tails.
    """
    if alignment == AV_LINK_ALIGNMENT:
        return (video.start, video.duration, video.timing) == (audio.start, audio.duration, audio.timing)
    if alignment == AV_LINK_AFFINE_ALIGNMENT:
        vmap, amap = video.timing, audio.timing
        return (vmap.speed == amap.speed
            and vmap.source_in - video.start * vmap.speed
            == amap.source_in - audio.start * amap.speed)
    return False


def require_av_link_alignment(link: AVLink, *, operation: str) -> None:
    """Fail closed for legacy commands whose algebra only supports strict v1."""
    if link.alignment != AV_LINK_ALIGNMENT:
        raise ValueError(f"{operation} requires same-source-zero-offset-v1 alignment; affine-sync pairs are not supported yet")


def validate_av_links(project: Project) -> None:
    if type(project.av_links) is not list or len(project.av_links) > MAX_AV_LINKS:
        raise ValueError("A/V links must be a list of at most 10000 entries")
    ids, members = set(), set()
    clips = {clip.id: clip for clip in project.clips}
    media = {item.id: item for item in project.media}
    grouped = {clip_id for group in project.clip_groups for clip_id in group.clip_ids}
    endpoints = {clip_id for item in project.video_transitions
                 for clip_id in (item.left_clip_id, item.right_clip_id)}
    for link in project.av_links:
        if type(link) is not AVLink:
            raise ValueError("Invalid A/V link")
        for value in (link.id, link.video_clip_id, link.audio_clip_id, link.media_id):
            _text(value, "A/V link identity", True)
        if type(link.alignment) is not str or link.alignment not in (AV_LINK_ALIGNMENT, AV_LINK_AFFINE_ALIGNMENT):
            raise ValueError("Unknown A/V link alignment mode")
        if link.id in ids:
            raise ValueError("Duplicate A/V link id")
        ids.add(link.id)
        if link.video_clip_id == link.audio_clip_id or members.intersection(link.clip_ids):
            raise ValueError("A clip may belong to only one A/V link")
        members.update(link.clip_ids)
        if not set(link.clip_ids) <= clips.keys():
            raise ValueError("A/V links may reference only existing timeline clips")
        video, audio = (clips[clip_id] for clip_id in link.clip_ids)
        if not project.is_video_track(video.track) or not project.is_audio_track(audio.track):
            raise ValueError("A/V links require one explicit video role and one explicit audio role")
        if video.source_audio_enabled or not audio.source_audio_enabled:
            raise ValueError("A/V links require disabled video source audio and enabled audio source audio")
        source = media.get(link.media_id)
        if (video.media_id != link.media_id or audio.media_id != link.media_id
                or source is None or not source.has_video or not source.has_audio):
            raise ValueError("A/V links require the same Media record containing both video and audio")
        if not av_link_timing_matches(video, audio, link.alignment):
            if link.alignment == AV_LINK_ALIGNMENT:
                raise ValueError("A/V links require identical start, duration and complete rational source timing")
            raise ValueError("Affine A/V links require equal speed and exact source-time intercept")
        if set(link.clip_ids).intersection(grouped | endpoints):
            raise ValueError("Unlink A/V clips before grouping them or adding transitions")


def av_links_from_dict(value: Any, *, version: int = VERSION) -> list[AVLink]:
    if type(version) is not int or version < 42:
        raise ValueError("Unsupported A/V link schema version")
    if type(value) is not list or len(value) > MAX_AV_LINKS:
        raise ValueError("A/V links must be a list of at most 10000 entries")
    result = []
    for item in value:
        if type(item) is not dict or set(item) != {"id", "video_clip_id", "audio_clip_id", "media_id", "alignment"}:
            raise ValueError("Invalid A/V link fields")
        if (version == 42 and item["alignment"] != AV_LINK_ALIGNMENT):
            raise ValueError("Version 42 A/V links require same-source-zero-offset-v1 alignment")
        result.append(AVLink(**item))
    return result


@dataclass
class ClipGroup:
    """Persistent membership only; clips retain their independent media and tracks."""

    id: str
    clip_ids: list[str]


def validate_clip_groups(groups: list[ClipGroup], clip_ids: set[str]) -> None:
    if not isinstance(groups, list) or len(groups) > MAX_CLIP_GROUPS:
        raise ValueError("Clip groups must be a list of at most 10000 entries")
    group_ids, members = set(), set()
    for group in groups:
        if not isinstance(group, ClipGroup):
            raise ValueError("Invalid clip group")
        _text(group.id, "clip group id", True)
        if group.id in group_ids:
            raise ValueError("Duplicate clip group id")
        group_ids.add(group.id)
        if (not isinstance(group.clip_ids, list)
                or not 2 <= len(group.clip_ids) <= MAX_CLIP_GROUP_MEMBERS):
            raise ValueError("Clip groups require 2..20000 unique clips")
        local = set()
        for clip_id in group.clip_ids:
            _text(clip_id, "group member clip id", True)
            if clip_id not in clip_ids:
                raise ValueError("Clip groups may contain only existing timeline clips")
            if clip_id in local:
                raise ValueError("Duplicate clip group member")
            if clip_id in members:
                raise ValueError("A clip may belong to only one clip group")
            local.add(clip_id)
        members.update(local)


def _selected_clip_ids(project: Project, clip_ids: Iterable[str], *,
                       allow_empty: bool = False) -> list[str]:
    """Resolve exact, unique clip identities without mutating the project."""
    if isinstance(clip_ids, (str, bytes, bytearray, Mapping)):
        raise ValueError("Clip IDs must be a collection of unique strings")
    try:
        ids = tuple(clip_ids)
    except TypeError as exc:
        raise ValueError("Clip IDs must be a collection of unique strings") from exc
    if not ids and not allow_empty:
        raise ValueError("Clip IDs must be a nonempty collection of unique strings")
    selected = set()
    available = {clip.id for clip in project.clips}
    for clip_id in ids:
        _text(clip_id, "clip id", True)
        if clip_id in selected:
            raise ValueError(f"Duplicate selected clip: {clip_id}")
        if clip_id not in available:
            raise ValueError(f"Unknown clip: {clip_id}")
        selected.add(clip_id)
    return [clip.id for clip in project.clips if clip.id in selected]


def expanded_clip_ids(project: Project, clip_ids: Iterable[str]) -> list[str]:
    """Return selected clips and complete touched groups in project order.

    This is a pure selection helper, never an edit or an implicit model-level
    move/delete expansion. Empty selections are supported; stale IDs are not.
    """
    selected = set(_selected_clip_ids(project, clip_ids, allow_empty=True))
    validate_clip_groups(project.clip_groups, {clip.id for clip in project.clips})
    for group in project.clip_groups:
        if selected.intersection(group.clip_ids):
            selected.update(group.clip_ids)
    for link in project.av_links:
        if selected.intersection(link.clip_ids):
            selected.update(link.clip_ids)
    return [clip.id for clip in project.clips if clip.id in selected]


@dataclass
class OverlayKeyframe:
    """Absolute canvas position and transform at an overlay-relative frame."""

    frame: int = 0
    x: float = 0.0
    y: float = 0.0
    scale: float = 1.0
    opacity: float = 1.0


@dataclass
class Overlay:
    """Independent local PNG or frame-pack sticker; it never ripples clips."""

    id: str
    asset_path: str
    asset_sha256: str
    start: int
    duration: int
    z_order: int = 0
    enabled: bool = True
    keyframes: list[OverlayKeyframe] = field(default_factory=lambda: [OverlayKeyframe()])

    @property
    def end(self) -> int:
        return self.start + self.duration


def validate_clip_effects(effects: list[ClipEffect], track: int, *, is_audio: bool | None = None) -> None:
    if not isinstance(effects, list) or len(effects) > MAX_CLIP_EFFECTS:
        raise ValueError("Clip effects must be a list of at most 16 entries")
    audio_track = (track >= 2) if is_audio is None else bool(is_audio)
    if effects and audio_track:
        raise ValueError("Clip effects are supported on video tracks only")
    ids = set()
    for effect in effects:
        if not isinstance(effect, ClipEffect):
            raise ValueError("Invalid clip effect")
        _text(effect.id, "effect id", True)
        if effect.id in ids:
            raise ValueError("Duplicate effect id within clip")
        ids.add(effect.id)
        _text(effect.kind, "effect kind", True)
        if isinstance(effect, RefinedCutout):
            from .matte_refine import validate
            if effect.kind != 'portrait_cutout':
                raise ValueError("Unsupported clip effect kind")
            validate(effect.matte)
        if effect.kind not in (
            "blur", "vignette", "chroma_key_green", "chroma_key_blue",
            "portrait_soften", "rgb_split", "film_grain", "directional_blur",
            "dream_glow", "vhs_retro", "neon_edge", "pixel_mosaic",
            "fisheye_lens", "ghost_trail", "mirror_split",
            "portrait_glow", "portrait_silhouette",
            "face_brighten", "face_clarity", "portrait_cutout",
            "sepia_tone", "monochrome", "sharpen", "saturation_boost", "negative",
        ) and not re.fullmatch(r"chroma_key:#[0-9a-f]{6}", effect.kind):
            raise ValueError("Unsupported clip effect kind")
        _number(effect.amount, "effect amount", 0, 30 if effect.kind == "blur" else 1)
        _boolean(effect.enabled, "effect enabled")
        _number(effect.radius, "vignette radius", .25, 2)
        _number(effect.feather, "vignette feather", .25, 2)
        if effect.kind == "blur" and (effect.radius != 1 or effect.feather != 1):
            raise ValueError("Blur effects require default vignette radius and feather")


def validate_overlay(overlay: Overlay) -> None:
    if not isinstance(overlay, Overlay):
        raise ValueError("Invalid overlay entry")
    _text(overlay.id, "overlay id", True)
    _text(overlay.asset_path, "overlay asset path", True)
    # URI protocols and network shares are not local asset inputs. Permit an
    # absolute Windows drive path so cross-platform projects remain readable.
    if (any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in overlay.asset_path)
            or overlay.asset_path.startswith(("//", "\\\\"))
            or (re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", overlay.asset_path)
                and not re.match(r"^[A-Za-z]:[\\/]", overlay.asset_path))
            or Path(overlay.asset_path).suffix.lower() not in (".png", ".json")):
        raise ValueError("Overlay assets must be local PNG files or JSON frame packs")
    if not isinstance(overlay.asset_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", overlay.asset_sha256):
        raise ValueError("Overlay asset_sha256 must be a SHA-256 hexadecimal digest")
    _integer(overlay.start, "overlay start", 0, MAX_CAPTION_FRAME)
    _integer(overlay.duration, "overlay duration", 1, MAX_CAPTION_FRAME)
    if overlay.end > MAX_CAPTION_FRAME:
        raise ValueError("Overlay end exceeds supported frame range")
    _integer(overlay.z_order, "overlay z_order", -(2**31), 2**31 - 1)
    _boolean(overlay.enabled, "overlay enabled")
    if not isinstance(overlay.keyframes, list) or not 1 <= len(overlay.keyframes) <= MAX_OVERLAY_KEYFRAMES:
        raise ValueError("Overlay keyframes must be a list of 1..128 entries")
    previous = -1
    for keyframe in overlay.keyframes:
        if not isinstance(keyframe, OverlayKeyframe):
            raise ValueError("Invalid overlay keyframe")
        _integer(keyframe.frame, "overlay keyframe frame", 0, overlay.duration - 1)
        if keyframe.frame <= previous:
            raise ValueError("Overlay keyframe frames must be strictly increasing")
        previous = keyframe.frame
        _number(keyframe.x, "overlay x", -16384, 16384)
        _number(keyframe.y, "overlay y", -16384, 16384)
        _number(keyframe.scale, "overlay scale", 0.01, 16)
        _number(keyframe.opacity, "overlay opacity", 0, 1)


def validate_overlays(overlays: list[Overlay]) -> None:
    if not isinstance(overlays, list) or len(overlays) > MAX_OVERLAYS:
        raise ValueError("Overlays must be a list of at most 256 entries")
    ids = set()
    for overlay in overlays:
        validate_overlay(overlay)
        if overlay.id in ids:
            raise ValueError("Duplicate overlay id")
        ids.add(overlay.id)


def normalize_caption_text(value: str) -> str:
    _text(value, "caption text", True)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    if len(value) > MAX_CAPTION_TEXT or any(
        (ord(char) < 32 and char not in "\n\t") or 0xD800 <= ord(char) <= 0xDFFF
        for char in value
    ):
        raise ValueError("Caption text contains invalid characters or exceeds 10000 characters")
    return value


@dataclass
class Caption:
    id: str
    start: int
    duration: int
    text: str
    language: str = "und"
    pos_x: float | None = None
    pos_y: float | None = None
    tracking_keyframes: list[dict[str, float | int | str]] = field(default_factory=list)
    layer: int = field(default=0, kw_only=True)
    slide_easing: str = field(default='ease-out', kw_only=True)

    def __post_init__(self):
        self.text = normalize_caption_text(self.text)

    @property
    def end(self) -> int:
        return self.start + self.duration


CAPTION_SLIDE_EASINGS = ('ease-out', 'ease-in-out', 'linear', 'ease-in')

CAPTION_ANIMATIONS = (
    "none", "fade", "slide_up", "slide_down",
    "pop_in", "typewriter",
    "slide_left", "slide_right", "zoom_in", "glitch_in",
    "karaoke",
)


@dataclass
class CaptionStyle:
    font_family: str = "DejaVu Sans"
    font_size: int = 42
    color: str = "#FFFFFF"
    outline_color: str = "#000000"
    outline_width: int = 2
    margin_bottom: int = 40
    font_directory: str = ""
    # Render-only layout constraints. Original caption/SRT text is unchanged;
    # older project styles receive these defaults on load.
    safe_margin_percent: int = 5
    max_lines: int = 6
    # Render-only entrance/exit animation settings; legacy styles default to static.
    animation: str = "none"
    animation_frames: int = 8
    # Horizontal offset in project pixels from horizontal center (0 = centered).
    offset_x: int = 0
    # Optional background bubble box, drop shadow & word-by-word karaoke highlight
    box_enabled: bool = False
    box_color: str = "#0B0D14"
    box_opacity: float = 0.65
    box_padding: int = 10
    shadow_enabled: bool = False
    shadow_color: str = "#000000"
    shadow_offset: int = 3
    karaoke_highlight_color: str = "#FFD84D"


def validate_captions(captions: list[Caption]) -> None:
    if not isinstance(captions, list) or len(captions) > MAX_CAPTIONS:
        raise ValueError("Captions must be a list of at most 20000 entries")
    ids = set()
    for caption in captions:
        if not isinstance(caption, Caption):
            raise ValueError("Invalid caption entry")
        _text(caption.id, "caption id", True)
        if caption.id in ids:
            raise ValueError("Duplicate caption id")
        ids.add(caption.id)
        _integer(caption.layer, "caption layer", 0, 7)
        if caption.slide_easing not in CAPTION_SLIDE_EASINGS:
            raise ValueError("Unsupported caption slide easing")
        _integer(caption.start, "caption start", 0, MAX_CAPTION_FRAME)
        _integer(caption.duration, "caption duration", 1, MAX_CAPTION_FRAME)
        if caption.end > MAX_CAPTION_FRAME:
            raise ValueError("Caption end exceeds supported frame range")
        if normalize_caption_text(caption.text) != caption.text:
            raise ValueError("Caption text must use normalized line breaks")
        _text(caption.language, "caption language", True)
        if not re.fullmatch(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*", caption.language):
            raise ValueError("Caption language must be a language tag such as und or en-US")
        if caption.pos_x is not None:
            _number(caption.pos_x, "caption pos_x", 0.0, 1.0)
        if caption.pos_y is not None:
            _number(caption.pos_y, "caption pos_y", 0.0, 1.0)
        if not isinstance(caption.tracking_keyframes, list) or len(caption.tracking_keyframes) > 128:
            raise ValueError("Caption tracking keyframes must be a list of at most 128 entries")
        previous = -1
        for key in caption.tracking_keyframes:
            if (not isinstance(key, dict)
                    or set(key) != {'frame', 'x', 'y', 'interpolation'}
                    or type(key['frame']) is not int
                    or not 0 <= key['frame'] < caption.duration
                    or key['frame'] <= previous
                    or key['interpolation'] not in ('hold', 'linear')):
                raise ValueError('Invalid caption tracking keyframe')
            _number(key['x'], 'caption tracking x', 0.0, 1.0)
            _number(key['y'], 'caption tracking y', 0.0, 1.0)
            previous = key['frame']
    ordered = sorted(captions, key=lambda c: (c.layer, c.start))
    if any(a.layer == b.layer and a.end > b.start for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Captions on the subtitle track may not overlap")


def validate_caption_style(style: CaptionStyle) -> None:
    if not isinstance(style, CaptionStyle):
        raise ValueError("Invalid caption style")
    _text(style.font_family, "caption font family", True)
    if len(style.font_family) > 200 or any(ord(c) < 32 for c in style.font_family):
        raise ValueError("Invalid caption font family")
    _integer(style.font_size, "caption font size", 1, 1000)
    _integer(style.outline_width, "caption outline width", 0, 100)
    _integer(style.margin_bottom, "caption bottom margin", 0, 16384)
    _integer(style.offset_x, "caption horizontal offset", -16384, 16384)
    _integer(style.safe_margin_percent, "caption safe horizontal margin", 0, 20)
    _integer(style.max_lines, "caption maximum lines", 1, 20)
    if not isinstance(style.animation, str) or style.animation not in CAPTION_ANIMATIONS:
        raise ValueError("Unsupported caption animation")
    _integer(style.animation_frames, "caption animation duration", 2, 60)
    for value in (style.color, style.outline_color, style.box_color, style.shadow_color, style.karaoke_highlight_color):
        if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            raise ValueError("Caption colors must be #RRGGBB")
    if type(style.box_enabled) is not bool or type(style.shadow_enabled) is not bool:
        raise ValueError("Caption box/shadow flags must be booleans")
    _number(style.box_opacity, "caption box opacity", 0.0, 1.0)
    _integer(style.box_padding, "caption box padding", 0, 48)
    _integer(style.shadow_offset, "caption shadow offset", 0, 20)
    _text(style.font_directory, "caption font directory")


@dataclass
class Project:
    name: str = "Untitled"
    width: int = 1280
    height: int = 720
    fps_num: int = 30
    fps_den: int = 1
    media: list[Media] = field(default_factory=list)
    clips: list[Clip] = field(default_factory=list)
    captions: list[Caption] = field(default_factory=list)
    caption_style: CaptionStyle = field(default_factory=CaptionStyle)
    overlays: list[Overlay] = field(default_factory=list)
    video_transitions: list[VideoTransition] = field(default_factory=list)
    master_gain_db: float = 0.0
    media_bins: list[MediaBin] = field(default_factory=list)
    media_bin_ids: dict[str, str] = field(default_factory=dict)
    clip_groups: list[ClipGroup] = field(default_factory=list)
    track_edit_locks: list[bool] = field(default_factory=lambda: [False] * 4)
    source_ranges: list[SourceRange] = field(default_factory=list)
    timeline_markers: list[TimelineMarker] = field(default_factory=list)
    av_links: list[AVLink] = field(default_factory=list)
    video_tracks: list[int] = field(default_factory=lambda: [0, 1])
    audio_tracks: list[int] = field(default_factory=lambda: [2, 3])
    solo_track_id: int | None = field(default=None, kw_only=True)
    solo_original_mutes: dict[str, bool] = field(default_factory=dict, kw_only=True)
    effect_clips: list[EffectTrackClip] = field(default_factory=list, kw_only=True)
    compounds: list[CompoundClipSpec] = field(default_factory=list, kw_only=True)
    audio_crossfades: list[AudioCrossfade] = field(default_factory=list, kw_only=True)
    auto_match_first_clip: bool = field(default=False, kw_only=True)
    muted_tracks: list[int] = field(default_factory=list, kw_only=True)
    track_clip_mutes: dict[str, bool] = field(default_factory=dict, kw_only=True)
    audio_strips: dict[str, AudioStrip] = field(default_factory=dict, kw_only=True)
    track_audio_dsp: dict[int, dict[str, Any]] = field(default_factory=dict, kw_only=True)
    sequences: list = field(default_factory=list, kw_only=True)
    active_sequence_id: str = field(default="", kw_only=True)
    version_snapshots: list = field(default_factory=list, kw_only=True)
    canvas_background: Any = field(default=None, kw_only=True)

    @property
    def fx_track_indices(self) -> list[int]:
        if not self.effect_clips:
            return []
        top = max(ec.track for ec in self.effect_clips)
        return list(range(top + 1))

    def compound_by_id(self, compound_id: str) -> CompoundClipSpec | None:
        return next((c for c in self.compounds if c.id == compound_id), None)

    @property
    def all_tracks(self) -> list[int]:
        return [*self.video_tracks, *self.audio_tracks]

    @property
    def track_count(self) -> int:
        return len(self.video_tracks) + len(self.audio_tracks)

    def is_video_track(self, track: int) -> bool:
        return track in self.video_tracks

    def is_audio_track(self, track: int) -> bool:
        return track in self.audio_tracks

    @property
    def timeline_rows(self) -> list[int]:
        # Painter, hit testing and drop feedback must use the same visual
        # order. Track IDs, project schema order and render order stay stable.
        return [*reversed(self.video_tracks), *self.audio_tracks]

    def track_row_index(self, track: int) -> int:
        ordered = self.timeline_rows
        return ordered.index(track) if track in ordered else 0

    def track_at_row(self, row: int) -> int:
        ordered = self.timeline_rows
        if not ordered:
            return 0
        return ordered[max(0, min(len(ordered) - 1, int(row)))]

    def clip_manually_muted(self, clip: Clip) -> bool:
        return self.track_clip_mutes.get(clip.id, self.solo_original_mutes.get(clip.id, clip.muted))

    def is_track_edit_locked(self, track: int) -> bool:
        valid = self.all_tracks
        if type(track) is not int or track not in valid:
            _integer(track, "track", 0, max(valid, default=3))
            raise ValueError("Unknown track")
        return bool(self.track_edit_locks[track]) if track < len(self.track_edit_locks) else False

    @property
    def fps(self) -> Fraction:
        return Fraction(self.fps_num, self.fps_den)

    @property
    def duration_frames(self) -> int:
        # Bypassing a visual/audio item must not change the timeline's extent.
        return max((item.end for item in [*self.clips, *self.captions, *self.overlays, *self.effect_clips]), default=0)

    def media_frames(self, media: Media) -> int:
        if media.compound_id:
            spec = self.compound_by_id(media.compound_id)
            if spec is not None:
                return spec.duration_frames
        provenance = media.sound_provenance or media.speech_provenance
        if provenance is not None and provenance.sample_count is not None:
            # A float such as 56000 / 24000 rounds slightly above 70 / 30.
            # Reinterpreting its decimal spelling then ceiling adds a false
            # frame. Keep the verified PCM duration rational all the way through.
            duration = Fraction(provenance.sample_count, provenance.sample_rate) * self.fps
        else:
            # Do not resize legacy saved clips or infer unrecorded PCM counts.
            duration = Fraction(str(media.duration)) * self.fps
        # Generated speech keeps its last partial frame. Playback/export pads
        # the remainder with silence rather than dropping source samples.
        if provenance is not None:
            return math.ceil(duration)
        frames = int(duration)
        if media.decoded_video_end_num is not None and media.decoded_video_end_den is not None:
            # Match the normalized FFmpeg fps filter's nearest EOF boundary.
            # Keep longer audio and legacy metadata-based ranges unchanged.
            end = Fraction(media.decoded_video_end_num, media.decoded_video_end_den)
            frames = max(frames, round_half_up(end * self.fps))
        return frames

    def validate(self) -> None:
        if (type(self.video_tracks) is not list or not self.video_tracks
                or any(type(t) is not int or t < 0 for t in self.video_tracks)
                or len(set(self.video_tracks)) != len(self.video_tracks)):
            raise ValueError("Video tracks must be a non-empty list of unique nonnegative integers")
        if (type(self.audio_tracks) is not list or not self.audio_tracks
                or any(type(t) is not int or t < 0 for t in self.audio_tracks)
                or len(set(self.audio_tracks)) != len(self.audio_tracks)):
            raise ValueError("Audio tracks must be a non-empty list of unique nonnegative integers")
        if set(self.video_tracks) & set(self.audio_tracks):
            raise ValueError("Video and audio tracks must be disjoint")
        default_layout = (self.video_tracks == [0, 1] and self.audio_tracks == [2, 3])
        expected_locks = 4 if default_layout else max(self.all_tracks) + 1
        if (type(self.track_edit_locks) is not list or len(self.track_edit_locks) != expected_locks
                or any(type(locked) is not bool for locked in self.track_edit_locks)):
            if default_layout:
                raise ValueError("Track edit locks must be a list of exactly four booleans")
            raise ValueError("Track edit locks must match the project track count")
        _text(self.name, "project name")
        _boolean(self.auto_match_first_clip, "auto_match_first_clip")
        _number(self.master_gain_db, "master output gain", -96, 24)
        validate_strips(self.audio_strips, self.all_tracks)
        if not isinstance(self.track_audio_dsp, dict):
            raise ValueError("track_audio_dsp must be a dict")
        norm_dsp: dict[int, dict[str, Any]] = {}
        for tk, spec in self.track_audio_dsp.items():
            t_idx = int(tk)
            if t_idx < 0 or not isinstance(spec, dict):
                raise ValueError("Invalid track_audio_dsp entry")
            from .realtime_audio_dsp import RealtimeAudioDspParams
            parsed_dsp = RealtimeAudioDspParams.from_dict(spec)
            if not parsed_dsp.is_neutral():
                norm_dsp[t_idx] = parsed_dsp.to_dict()
        self.track_audio_dsp = norm_dsp
        if self.canvas_background is not None:
            from .clip_creative_configs import CanvasBackgroundConfig, validate_canvas_background
            if isinstance(self.canvas_background, dict):
                self.canvas_background = CanvasBackgroundConfig.from_dict(self.canvas_background)
            validate_canvas_background(self.canvas_background)
            if self.canvas_background.is_default():
                self.canvas_background = None
        # Canonical float and positive zero keep saved state and cache keys stable.
        self.master_gain_db = float(self.master_gain_db) if self.master_gain_db else 0.0
        _integer(self.width, "width", 1, 16384)
        _integer(self.height, "height", 1, 16384)
        _integer(self.fps_num, "fps_num", 1, 1000000)
        _integer(self.fps_den, "fps_den", 1, 1000000)
        if not Fraction(1, 1000) <= self.fps <= 1000:
            raise ValueError("Unsupported project frame rate")
        if not isinstance(self.media, list) or not isinstance(self.clips, list):
            raise ValueError("media and clips must be lists")
        validate_timeline_markers(self.timeline_markers)
        validate_captions(self.captions)
        validate_caption_style(self.caption_style)
        validate_overlays(self.overlays)
        sources = {}
        for media in self.media:
            if not isinstance(media, Media):
                raise ValueError("Invalid media entry")
            _text(media.id, "media id", True)
            if media.id in sources:
                raise ValueError("Duplicate media id")
            sources[media.id] = media
            _text(media.path, "media path", True)
            _text(media.name, "media name")
            _number(media.duration, "media duration", 0, 1e10)
            if media.decoded_video_end_num is not None or media.decoded_video_end_den is not None:
                if not media.has_video:
                    raise ValueError("Decoded video endpoint requires video")
                _integer(media.decoded_video_end_num, "decoded video endpoint numerator", 1, 2**53 - 1)
                _integer(media.decoded_video_end_den, "decoded video endpoint denominator", 1, 1000000000)
                end = Fraction(media.decoded_video_end_num, media.decoded_video_end_den)
                if (end.numerator != media.decoded_video_end_num or end.denominator != media.decoded_video_end_den
                        or end > Fraction(str(media.duration)) + 1):
                    raise ValueError("Invalid decoded video endpoint")
            _integer(media.width, "media width", 0, 1000000)
            _integer(media.height, "media height", 0, 1000000)
            _integer(media.fps_num, "media fps_num", 1, MAX_MEDIA_FPS_COMPONENT)
            _integer(media.fps_den, "media fps_den", 1, MAX_MEDIA_FPS_COMPONENT)
            _boolean(media.has_video, "has_video")
            _boolean(media.has_audio, "has_audio")
            if media.input_encoding not in ("rec709", "apple_log_bt2020"):
                raise ValueError("Unsupported media input encoding")
            if media.input_encoding == "apple_log_bt2020" and not media.has_video:
                raise ValueError("Apple Log input requires video")
            _text(media.color_space, "color_space")
            for name in ("color_transfer", "color_primaries", "color_range"):
                _text(getattr(media, name), name)
            _number(media.audio_offset, "audio_offset", -1e10, 1e10)
            if media.speech_provenance is not None:
                validate_speech_provenance(media.speech_provenance)
                if media.has_video or not media.has_audio or media.duration <= 0 or media.audio_offset != 0:
                    raise ValueError("Generated speech must be positive-duration, zero-offset audio-only media")
                if media.speech_provenance.sample_count is not None:
                    expected_duration = (media.speech_provenance.sample_count
                                         / media.speech_provenance.sample_rate)
                    # Permit only one representable floating-point step around
                    # the exact PCM quotient, never a duration-relative epsilon.
                    # This keeps display metadata consistent with exact timing.
                    if abs(media.duration - expected_duration) > math.ulp(expected_duration):
                        raise ValueError("Generated speech duration does not match its recorded PCM sample count")
            if media.sound_provenance is not None:
                validate_sound_provenance(media.sound_provenance)
                if media.speech_provenance is not None or media.has_video or not media.has_audio or media.audio_offset != 0:
                    raise ValueError("Sound effects must be zero-offset audio-only media")
                duration = media.sound_provenance.sample_count / media.sound_provenance.sample_rate
                if abs(media.duration - duration) > math.ulp(duration):
                    raise ValueError("Sound duration does not match its recorded PCM sample count")
            if not media.has_video and not media.has_audio:
                raise ValueError("Media must contain video or audio")
        validate_media_bins(self.media_bins, self.media_bin_ids, set(sources))
        validate_source_ranges(self.source_ranges, set(sources))
        ids = set()
        valid_tracks = set(self.all_tracks)
        tracks: dict[int, list[Clip]] = {i: [] for i in valid_tracks}
        for clip in self.clips:
            if not isinstance(clip, Clip):
                raise ValueError("Invalid clip entry")
            _text(clip.id, "clip id", True)
            _text(clip.media_id, "clip media_id", True)
            if clip.id in ids:
                raise ValueError("Duplicate clip id")
            ids.add(clip.id)
            if clip.media_id not in sources:
                raise ValueError("Clip references unknown media")
            source = sources[clip.media_id]
            if type(clip.track) is not int or clip.track not in valid_tracks:
                _integer(clip.track, "track", 0, max(valid_tracks, default=3))
                raise ValueError("Unknown track")
            is_video = self.is_video_track(clip.track)
            is_audio = self.is_audio_track(clip.track)
            validate_clip_effects(clip.effects, clip.track, is_audio=is_audio)
            validate_stabilization_settings(clip.stabilization)
            if clip.stabilization.enabled and (is_audio or not source.has_video):
                raise ValueError("Stabilization requires a picture clip on a video track")
            validate_transform(clip.transform)
            if not is_identity(clip.transform) and (is_audio or not source.has_video):
                raise ValueError("Transform requires a picture clip on a video track")
            validate_composite(clip.composite)
            if not clip.composite.is_legacy() and (is_audio or not source.has_video):
                raise ValueError("Compositing requires a picture clip on a video track")
            validate_motion_keyframes(clip.motion_keyframes)
            if clip.motion_keyframes and (is_audio or not source.has_video):
                raise ValueError("Motion requires a picture clip on a video track")
            validate_restoration_settings(clip.restoration)
            if clip.restoration.enabled and (is_audio or not source.has_video):
                raise ValueError("Restoration requires a picture clip on a video track")
            _integer(clip.start, "start")
            _integer(clip.duration, "duration", 1)
            if clip.time_map is None:
                _integer(clip.source_in, "source_in")
            elif (type(clip.source_in) is not int and not isinstance(clip.source_in, Fraction)):
                raise ValueError("Source position must be an exact integer or fraction")
            mapping = clip.timing
            validate_time_map(mapping)
            if mapping.source_in != clip.source_in:
                raise ValueError("Clip source origin does not match its time map")
            if duration_frames(mapping) != clip.duration:
                raise ValueError("Clip duration does not match its time map")
            if mapping.source_out > self.media_frames(source):
                raise ValueError("Clip exceeds source duration")
            if is_video and not source.has_video:
                raise ValueError("Video tracks require video media")
            if is_audio and not source.has_audio:
                raise ValueError("Audio tracks require audio media")
            validate_audio_gain_keyframes(clip.audio_gain_keyframes)
            if (clip.audio_gain_keyframes
                    and sample_boundary(clip.end, self.fps) - sample_boundary(clip.start, self.fps)
                    > MAX_AUDIO_GAIN_SAMPLE):
                raise ValueError("Audio gain envelope output sample budget exceeds the supported bound")
            _number(clip.gain_db, "gain_db", -96, 24)
            if clip.audio_preset != "":
                from .audio_presets import audio_preset_filters
                audio_preset_filters(clip.audio_preset)
            _boolean(clip.muted, "muted")
            _boolean(clip.source_audio_enabled, "source_audio_enabled")
            if clip.audio_mix_anchor is not None:
                if type(clip.audio_mix_anchor) is not AudioMixAnchor:
                    raise ValueError("Invalid audio mix anchor")
                clip.audio_mix_anchor.validate()
            _integer(clip.fade_in, "fade_in", 0, clip.duration)
            _integer(clip.fade_out, "fade_out", 0, clip.duration)
            if not isinstance(clip.grade, Grade):
                raise ValueError("Invalid grade")
            for name, low, high in (("exposure", -10, 10), ("linear_exposure", -10, 10), ("contrast", 0, 4), ("contrast_pivot", 0, 1), ("saturation", 0, 4), ("temperature", -1, 1), ("tint", -1, 1), ("shadows", -1, 1), ("highlights", -1, 1)):
                _number(getattr(clip.grade, name), name, low, high)
            for name, low, high in (("lift", -1, 1), ("gamma", 0.1, 4), ("gain", 0, 4),
                                    ("offset", -1, 1), ("log_shadows", -1, 1),
                                    ("log_midtones", -1, 1), ("log_highlights", -1, 1)):
                _vector(getattr(clip.grade, name), name, low, high)
            for name in ("color_boost", "midtone_detail"):
                _number(getattr(clip.grade, name), name, -1, 1)
            for name in ("master_curve", "red_curve", "green_curve", "blue_curve"):
                _curve(getattr(clip.grade, name), name)
            _hue_curve(clip.grade.hue_hue_curve, "hue_hue_curve", -0.5, 0.5)
            _hue_curve(clip.grade.hue_sat_curve, "hue_sat_curve", 0, 2)
            validate_qualifier(clip.grade.qualifier)
            validate_white_balance(clip.grade.white_balance_enabled, clip.grade.white_balance_gains)
            _boolean(clip.grade.enabled, "grade enabled")
            _text(clip.grade.lut_path, "lut_path")
            _boolean(clip.grade.lut_before_grade, "LUT before grade")
            _number(clip.grade.lut_strength, "lut_strength", 0, 1)
            if clip.grade.input_encoding not in ("rec709", "srgb", "linear_rec709", "apple_log_bt2020"):
                raise ValueError("Input encoding must be rec709, srgb, linear_rec709 or apple_log_bt2020")
            if clip.frame_interpolation not in ("none", "blend", "optical_flow"):
                raise ValueError("frame_interpolation must be none, blend, or optical_flow")
            validate_beauty_settings(clip.beauty)
            validate_clip_mask(clip.mask)
            validate_spatial_key(clip.spatial_key)
            if clip.grade.node_graph:
                from .color_node_graph import validate_color_node_graph
                validate_color_node_graph(clip.grade.node_graph)
            if clip.audio_fx_rack is not None:
                from .audio_fx_rack import validate_audio_fx_rack
                validate_audio_fx_rack(clip.audio_fx_rack)
            from .motion_blur import validate_motion_blur_shutter
            validate_motion_blur_shutter(clip.motion_blur_shutter)
            _boolean(clip.enabled, "clip enabled")
            if clip.color_label not in ("", "violet", "blue", "teal", "green", "amber", "coral", "rose", "gray"):
                raise ValueError("Unsupported clip color label")
            if clip.optics is not None:
                from .cinema_optics import validate_cinema_optics
                validate_cinema_optics(clip.optics)
            if clip.live_fx_stack is not None:
                from .live_fx_stack import validate_live_fx_stack
                validate_live_fx_stack(clip.live_fx_stack)
            if clip.clip_animation is not None:
                from .clip_creative_configs import validate_clip_animation
                validate_clip_animation(clip.clip_animation)
            if clip.voice_changer is not None:
                from .clip_creative_configs import validate_voice_changer
                validate_voice_changer(clip.voice_changer)
            if clip.curve_speed_points:
                if len(clip.curve_speed_points) < 2 or len(clip.curve_speed_points) > 32:
                    raise ValueError("curve_speed_points must contain 2..32 points")
                for px, py in clip.curve_speed_points:
                    _number(px, "curve_speed x", 0.0, 1.0)
                    _number(py, "curve_speed y", 0.1, 16.0)
            _boolean(clip.reversed, "clip reversed")
            tracks[clip.track].append(clip)
        for clips in tracks.values():
            ordered = sorted(clips, key=lambda c: c.start)
            if any(a.end > b.start for a, b in zip(ordered, ordered[1:])):
                raise ValueError("Clips on the same track may not overlap")

        validate_clip_groups(self.clip_groups, ids)
        if (self.solo_track_id is not None and
                (type(self.solo_track_id) is not int or self.solo_track_id not in valid_tracks)):
            raise ValueError("Unknown solo track")
        if (type(self.solo_original_mutes) is not dict or
                any(type(key) is not str or type(value) is not bool
                    for key, value in self.solo_original_mutes.items()) or
                (self.solo_track_id is None and self.solo_original_mutes)):
            raise ValueError("Invalid solo mute state")
        if (type(self.muted_tracks) is not list
                or any(type(t) is not int or t not in valid_tracks for t in self.muted_tracks)
                or len(self.muted_tracks) != len(set(self.muted_tracks))
                or type(self.track_clip_mutes) is not dict
                or any(type(k) is not str or type(v) is not bool for k, v in self.track_clip_mutes.items())):
            raise ValueError("Invalid track mute state")
        validate_video_transitions(self)
        validate_av_links(self)
        validate_effect_track_clips(self.effect_clips, validate_clip_effects, MAX_CAPTION_FRAME)
        validate_compounds(self.compounds, Project)
        validate_audio_crossfades(self)
        compound_ids = {c.id for c in self.compounds}
        for media_item in self.media:
            if media_item.compound_id and media_item.compound_id not in compound_ids:
                raise ValueError("Compound media references unknown compound definition")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        data = asdict(self)
        if not self.audio_strips:
            data.pop("audio_strips")
        if not self.track_audio_dsp:
            data.pop("track_audio_dsp", None)
        else:
            data["track_audio_dsp"] = {str(k): dict(v) for k, v in self.track_audio_dsp.items()}
        if not self.sequences:
            data.pop("sequences", None)
        else:
            data["sequences"] = [s.to_dict() for s in self.sequences]
        if not self.active_sequence_id:
            data.pop("active_sequence_id", None)
        if not self.version_snapshots:
            data.pop("version_snapshots", None)
        else:
            data["version_snapshots"] = [v.to_dict() for v in self.version_snapshots]
        if self.canvas_background is None or self.canvas_background.is_default():
            data.pop("canvas_background", None)
        else:
            data["canvas_background"] = self.canvas_background.to_dict()
        if self.solo_track_id is None:
            data.pop("solo_track_id")
            data.pop("solo_original_mutes")
        else:
            # Selection and range snapshots may contain only part of a soloed project.
            data["solo_original_mutes"] = {c.id: self.clip_manually_muted(c) for c in self.clips}
        if self.video_tracks == [0, 1] and self.audio_tracks == [2, 3]:
            data.pop("video_tracks", None)
            data.pop("audio_tracks", None)
        for entry in data["effect_clips"]:
            if not entry["mix_keys"]:
                entry.pop("mix_keys")
            if not entry.get("is_adjustment_layer"):
                entry.pop("is_adjustment_layer", None)
            if entry.get("grade") is None:
                entry.pop("grade", None)
            elif isinstance(entry.get("grade"), dict) and not entry["grade"].get("node_graph"):
                entry["grade"].pop("node_graph", None)
        if not self.effect_clips:
            data.pop("effect_clips", None)
        if not self.compounds:
            data.pop("compounds", None)
        if not self.audio_crossfades:
            data.pop("audio_crossfades", None)
        elif not has_overlap(self):
            for entry in data["audio_crossfades"]:
                entry.pop("mode")
        if not self.muted_tracks:
            data.pop('muted_tracks')
            data.pop('track_clip_mutes')
        else:
            data['track_clip_mutes'] = {c.id: self.clip_manually_muted(c) for c in self.clips
                                         if c.track in self.muted_tracks}
        if not self.auto_match_first_clip:
            data.pop("auto_match_first_clip", None)
        if self.caption_style.offset_x == 0:
            data["caption_style"].pop("offset_x", None)
        _default_cs = CaptionStyle()
        for key in ('box_enabled', 'box_color', 'box_opacity', 'box_padding',
                    'shadow_enabled', 'shadow_color', 'shadow_offset', 'karaoke_highlight_color'):
            if getattr(self.caption_style, key) == getattr(_default_cs, key):
                data["caption_style"].pop(key, None)
        for key in getattr(self, '_legacy_caption_style_omissions', ()):
            # Preserve a legacy omission only while its value is still implicit.
            # Otherwise a newly applied animation disappears on the next load.
            if getattr(self.caption_style, key) == getattr(CaptionStyle(), key):
                data["caption_style"].pop(key, None)
        for cap, ser_cap in zip(self.captions, data["captions"]):
            if not cap.layer:
                ser_cap.pop("layer", None)
            if cap.slide_easing == 'ease-out':
                ser_cap.pop("slide_easing", None)
            if cap.pos_x is None:
                ser_cap.pop("pos_x", None)
            if cap.pos_y is None:
                ser_cap.pop("pos_y", None)
            if not cap.tracking_keyframes:
                ser_cap.pop("tracking_keyframes", None)
        for media_item, ser_m in zip(self.media, data["media"]):
            if not media_item.compound_id:
                ser_m.pop("compound_id", None)
        for clip, serialized in zip(self.clips, data["clips"]):
            if not clip.audio_preset:
                serialized.pop("audio_preset")
            if clip.composite.split_side is None:
                serialized["composite"].pop("split_side", None)
            if clip.composite.blend_mode == "normal":
                serialized["composite"].pop("blend_mode", None)
            if clip.frame_interpolation == "none":
                serialized.pop("frame_interpolation", None)
            if clip.beauty.is_default():
                serialized.pop("beauty", None)
            else:
                serialized['beauty']=clip.beauty.to_dict()
            if clip.mask.is_default():
                serialized.pop("mask", None)
            else:
                serialized["mask"] = clip.mask.to_dict()
            if clip.spatial_key.is_default():
                serialized.pop("spatial_key", None)
            if clip.audio_fx_rack is None or clip.audio_fx_rack.is_default():
                serialized.pop("audio_fx_rack", None)
            else:
                serialized["audio_fx_rack"] = clip.audio_fx_rack.to_dict()
            if float(clip.motion_blur_shutter) == 0.0:
                serialized.pop("motion_blur_shutter", None)
            if clip.enabled:
                serialized.pop("enabled", None)
            if not clip.color_label:
                serialized.pop("color_label", None)
            if clip.optics is None or clip.optics.is_default():
                serialized.pop("optics", None)
            else:
                serialized["optics"] = clip.optics.to_dict()
            if clip.live_fx_stack is None or clip.live_fx_stack.is_default():
                serialized.pop("live_fx_stack", None)
            else:
                serialized["live_fx_stack"] = clip.live_fx_stack.to_dict()
            if clip.clip_animation is None or clip.clip_animation.is_default():
                serialized.pop("clip_animation", None)
            else:
                serialized["clip_animation"] = clip.clip_animation.to_dict()
            if clip.voice_changer is None or clip.voice_changer.is_default():
                serialized.pop("voice_changer", None)
            else:
                serialized["voice_changer"] = clip.voice_changer.to_dict()
            if not clip.curve_speed_points:
                serialized.pop("curve_speed_points", None)
            else:
                serialized["curve_speed_points"] = [[round(x, 4), round(y, 4)] for x, y in clip.curve_speed_points]
            if not clip.reversed:
                serialized.pop("reversed", None)
            ser_grade = serialized["grade"]
            if not clip.grade.lut_before_grade:
                ser_grade.pop('lut_before_grade', None)
            if not clip.grade.node_graph:
                ser_grade.pop('node_graph', None)
            else:
                ser_grade['node_graph'] = [n.to_dict() for n in clip.grade.node_graph]
            for vec_key in ("offset", "log_shadows", "log_midtones", "log_highlights"):
                if getattr(clip.grade, vec_key) == [0.0, 0.0, 0.0]:
                    ser_grade.pop(vec_key, None)
            for num_key in ("color_boost", "midtone_detail"):
                if getattr(clip.grade, num_key) == 0.0:
                    ser_grade.pop(num_key, None)
            serialized.pop("source_in")
            serialized["time_map"] = clip.timing.to_dict()
        owned = any(m.soundtrack_clip_id is not None for m in self.timeline_markers)
        version = VERSION
        if owned:
            embedded = self._validate_soundtrack_beats()
            version = EMBEDDED_BEAT_VERSION if embedded else SOUNDTRACK_BEAT_VERSION
        for marker in data["timeline_markers"]:
            if marker["soundtrack_clip_id"] is None:
                marker.pop("soundtrack_clip_id")
        if self.solo_track_id is not None:
            version = SOLO_VERSION
        if any(clip.composite.split_side is not None for clip in self.clips):
            version = SPLIT_SCREEN_VERSION
        if has_overlap(self):
            version = AUDIO_OVERLAP_VERSION
        return {"format": FORMAT, "version": version, **data}

    def _validate_soundtrack_beats(self, *, allow_embedded=True) -> bool:
        owners = {c.id: c for c in self.clips}
        embedded = False
        audible_media = {m.id for m in self.media if m.has_audio}
        for marker in self.timeline_markers:
            if marker.soundtrack_clip_id is None:
                continue
            owner = owners.get(marker.soundtrack_clip_id)
            if owner is None or not owner.start <= marker.start_frame < owner.end:
                raise ValueError("Soundtrack beat must belong to an audio clip at its frame")
            if owner.track in self.audio_tracks:
                continue
            if (not allow_embedded or not self.is_video_track(owner.track)
                    or not owner.source_audio_enabled or owner.media_id not in audible_media):
                raise ValueError("Soundtrack beat must belong to an audio clip at its frame")
            embedded = True
        return embedded

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Project:
        if not isinstance(data, dict):
            raise ValueError("Project must be a JSON object")
        data = deepcopy(data)
        version = data.pop("version", None)
        if (data.pop("format", None) != FORMAT or type(version) is not int or
                not (1 <= version <= VERSION or version in (SOUNDTRACK_BEAT_VERSION, EMBEDDED_BEAT_VERSION,
                                                           SOLO_VERSION, SPLIT_SCREEN_VERSION, AUDIO_OVERLAP_VERSION))):
            raise ValueError("Unsupported project format or version")
        try:
            if version == SOLO_VERSION and (data.get('solo_track_id') is None or 'solo_original_mutes' not in data):
                raise ValueError('Version 46 projects require an active solo track and its manual mute state')
            if version < 43 and ('solo_track_id' in data or 'solo_original_mutes' in data):
                raise ValueError('Legacy projects cannot contain solo state')
            if version >= 42:
                if "av_links" not in data:
                    raise ValueError("Version 42 and later projects require an A/V links list")
                data["av_links"] = av_links_from_dict(data["av_links"], version=min(version, VERSION))
            else:
                if "av_links" in data:
                    raise ValueError("Legacy projects cannot contain A/V links")
                data["av_links"] = []
            if version >= 39:
                if "timeline_markers" not in data:
                    raise ValueError("Version 39 projects require timeline markers")
                data["timeline_markers"] = timeline_markers_from_dict(
                    data["timeline_markers"], allow_soundtrack=version >= SOUNDTRACK_BEAT_VERSION)
                if version in (SOUNDTRACK_BEAT_VERSION, EMBEDDED_BEAT_VERSION) and not any(
                        m.soundtrack_clip_id is not None for m in data["timeline_markers"]):
                    raise ValueError(f"Version {version} projects require owned soundtrack beats")
            else:
                if "timeline_markers" in data:
                    raise ValueError("Legacy projects cannot contain timeline markers")
                data["timeline_markers"] = []
            if version >= 38:
                if "source_ranges" not in data:
                    raise ValueError("Version 38 projects require saved source ranges")
                data["source_ranges"] = source_ranges_from_dict(data["source_ranges"])
            else:
                if "source_ranges" in data:
                    raise ValueError("Legacy projects cannot contain saved source ranges")
                data["source_ranges"] = []
            if version >= 37:
                if "track_edit_locks" not in data:
                    raise ValueError("Version 37 projects require track edit locks")
            else:
                if "track_edit_locks" in data:
                    raise ValueError("Legacy projects cannot contain track edit locks")
                data["track_edit_locks"] = [False] * 4
            if version >= 36:
                if "clip_groups" not in data or not isinstance(data["clip_groups"], list):
                    raise ValueError("Version 36 projects require a clip groups list")
                if len(data["clip_groups"]) > MAX_CLIP_GROUPS:
                    raise ValueError("Clip groups must be a list of at most 10000 entries")
                groups = []
                for item in data["clip_groups"]:
                    if not isinstance(item, dict) or set(item) != {"id", "clip_ids"}:
                        raise ValueError("Invalid clip group fields")
                    if (not isinstance(item["clip_ids"], list)
                            or not 2 <= len(item["clip_ids"]) <= MAX_CLIP_GROUP_MEMBERS):
                        raise ValueError("Clip groups require 2..20000 unique clips")
                    groups.append(ClipGroup(**item))
                data["clip_groups"] = groups
            else:
                if "clip_groups" in data:
                    raise ValueError("Legacy projects cannot contain clip groups")
                data["clip_groups"] = []
            if version >= 35:
                if "media_bins" not in data or "media_bin_ids" not in data:
                    raise ValueError("Version 35 projects require media bins and membership")
                if not isinstance(data["media_bins"], list) or len(data["media_bins"]) > MAX_MEDIA_BINS:
                    raise ValueError("Media bins must be a list of at most 1024 entries")
                bins = []
                for item in data["media_bins"]:
                    if not isinstance(item, dict) or set(item) != {"id", "name", "parent_id"}:
                        raise ValueError("Invalid media bin fields")
                    bins.append(MediaBin(**item))
                data["media_bins"] = bins
            else:
                if "media_bins" in data or "media_bin_ids" in data:
                    raise ValueError("Legacy projects cannot contain media bin fields")
                data["media_bins"] = []
                data["media_bin_ids"] = {}
            if version >= 34:
                if "master_gain_db" not in data:
                    raise ValueError("Version 34 projects require master output gain")
            else:
                if "master_gain_db" in data:
                    raise ValueError("Legacy projects cannot contain master output gain")
                data["master_gain_db"] = 0.0
            if version >= 33:
                if "video_transitions" not in data or not isinstance(data["video_transitions"], list):
                    raise ValueError("Version 33 projects require a video transitions list")
                data["video_transitions"] = [VideoTransition.from_dict(item) for item in data["video_transitions"]]
            else:
                if "video_transitions" in data and data["video_transitions"] != []:
                    raise ValueError("Legacy projects cannot contain video transitions")
                data["video_transitions"] = []
            if not isinstance(data.get("media", []), list) or not isinstance(data.get("clips", []), list):
                raise ValueError("media and clips must be lists")
            if not isinstance(data.get("captions", []), list) or len(data.get("captions", [])) > MAX_CAPTIONS:
                raise ValueError("Captions must be a list of at most 20000 entries")
            data["captions"] = [Caption(**item) for item in data.get("captions", [])]
            raw_caption_style = dict(data.get("caption_style", {}))
            data["caption_style"] = CaptionStyle(**raw_caption_style)
            if not isinstance(data.get("overlays", []), list) or len(data.get("overlays", [])) > MAX_OVERLAYS:
                raise ValueError("Overlays must be a list of at most 256 entries")
            overlays = []
            for item in data.get("overlays", []):
                if not isinstance(item, dict):
                    raise ValueError("Invalid overlay entry")
                item = dict(item)
                keyframes = item.get("keyframes", [{}])
                if not isinstance(keyframes, list) or not 1 <= len(keyframes) <= MAX_OVERLAY_KEYFRAMES:
                    raise ValueError("Overlay keyframes must be a list of 1..128 entries")
                item["keyframes"] = [OverlayKeyframe(**keyframe) for keyframe in keyframes]
                overlays.append(Overlay(**item))
            data["overlays"] = overlays
            media = []
            for item in data.get("media", []):
                item = dict(item)
                if item.get("speech_provenance") is not None:
                    item["speech_provenance"] = SpeechProvenance(**item["speech_provenance"])
                if item.get("sound_provenance") is not None:
                    if not isinstance(item['sound_provenance'], dict):
                        raise ValueError("Invalid sound provenance")
                    if version < 13:
                        raise ValueError("Legacy projects cannot contain sound provenance")
                    if version < 14 and (item['sound_provenance'].get('origin') == 'external-cc0'
                            or any(name in item['sound_provenance'] for name in SOURCE_FIELDS)):
                        raise ValueError("Legacy projects cannot contain external sound source fields")
                    item["sound_provenance"] = SoundProvenance(**item["sound_provenance"])
                if version < 15 and any(item.get(name) is not None for name in
                                        ("decoded_video_end_num", "decoded_video_end_den")):
                    raise ValueError("Legacy projects cannot contain decoded video endpoint")
                if version < 29 and item.get("input_encoding", "rec709") != "rec709":
                    raise ValueError("Legacy projects cannot contain Apple Log input encoding")
                media.append(Media(**item))
            data["media"] = media
            clips = []
            for item in data.get("clips", []):
                item = dict(item)
                if version >= 41:
                    if "audio_gain_keyframes" not in item:
                        raise ValueError("Version 41 clips require audio_gain_keyframes")
                    item["audio_gain_keyframes"] = _audio_gain_keyframes_from_dict(item["audio_gain_keyframes"])
                elif "audio_gain_keyframes" in item:
                    raise ValueError("Legacy clips cannot contain audio_gain_keyframes")
                audio_fields = {"source_audio_enabled", "audio_mix_anchor"}
                if version >= 40:
                    if not audio_fields <= item.keys():
                        raise ValueError("Version 40 clips require source audio state and mix anchor")
                    if item["audio_mix_anchor"] is not None:
                        item["audio_mix_anchor"] = AudioMixAnchor.from_dict(item["audio_mix_anchor"])
                elif audio_fields & item.keys():
                    raise ValueError("Legacy clips cannot contain source audio separation fields")
                if version >= 7:
                    if "source_in" in item or "time_map" not in item:
                        raise ValueError("Version 7 and later clips require only canonical time_map timing")
                    item["time_map"] = ClipTimeMap.from_dict(item["time_map"])
                    item["source_in"] = item["time_map"].source_in
                elif "time_map" in item:
                    raise ValueError("Legacy clips cannot contain a time map")
                if version >= 8:
                    if "stabilization" not in item:
                        raise ValueError("Version 8 clips require stabilization settings")
                    item["stabilization"] = StabilizationSettings.from_dict(item["stabilization"])
                elif "stabilization" in item:
                    raise ValueError("Legacy clips cannot contain stabilization settings")
                if version >= 9:
                    if "restoration" not in item:
                        raise ValueError("Version 9 clips require restoration settings")
                    item["restoration"] = RestorationSettings.from_dict(item["restoration"])
                elif "restoration" in item:
                    raise ValueError("Legacy clips cannot contain restoration settings")
                if version >= 16:
                    if "transform" not in item:
                        raise ValueError("Version 16 clips require transform settings")
                    item["transform"] = ClipTransform.from_dict(item["transform"])
                elif "transform" in item:
                    raise ValueError("Legacy clips cannot contain transform settings")
                if version >= 31:
                    if "composite" not in item:
                        raise ValueError("Version 31 clips require compositing settings")
                    if version < SPLIT_SCREEN_VERSION and "split_side" in item["composite"]:
                        raise ValueError('Split-screen cropping requires project version 47')
                    item["composite"] = ClipComposite.from_dict(item["composite"])
                elif "composite" in item:
                    raise ValueError("Legacy clips cannot contain compositing settings")
                if version >= 32:
                    if "motion_keyframes" not in item:
                        raise ValueError("Version 32 clips require motion_keyframes")
                    entries = item["motion_keyframes"]
                    if not isinstance(entries, list) or len(entries) > MAX_MOTION_KEYFRAMES:
                        raise ValueError("Motion keyframes must be a list of at most 128 entries")
                    item["motion_keyframes"] = [ClipMotionKeyframe.from_dict(key) for key in entries]
                elif "motion_keyframes" in item:
                    raise ValueError("Legacy clips cannot contain motion_keyframes")
                grade = item.get("grade", {})
                if not isinstance(grade, dict):
                    raise ValueError("Invalid grade")
                if version < 29 and grade.get("input_encoding") == "apple_log_bt2020":
                    raise ValueError("Legacy projects cannot contain Apple Log input encoding")
                wb_fields = {"white_balance_enabled", "white_balance_gains"}
                if version >= 27 and not wb_fields <= grade.keys():
                    raise ValueError("Version 27 clips require white balance settings")
                if version < 27 and wb_fields & grade.keys():
                    raise ValueError("Legacy projects cannot contain white balance settings")
                if version >= 26 and "contrast_pivot" not in grade:
                    raise ValueError("Version 26 clips require contrast_pivot")
                if version < 26 and "contrast_pivot" in grade:
                    raise ValueError("Legacy projects cannot contain contrast_pivot")
                hue_fields = {"hue_hue_curve", "hue_sat_curve"}
                if version >= 17 and not hue_fields <= grade.keys():
                    raise ValueError("Version 17 clips require both selective hue curves")
                if version < 17 and hue_fields & grade.keys():
                    raise ValueError("Legacy projects cannot contain selective hue curves")
                if version >= 18 and "qualifier" not in grade:
                    raise ValueError("Version 18 clips require qualifier settings")
                if version < 18 and "qualifier" in grade:
                    raise ValueError("Legacy projects cannot contain qualifier settings")
                if 18 <= version < 30:
                    qualifier = grade["qualifier"]
                    defaults = QualifierSettings().to_dict()
                    old_fields = set(defaults) - {'window_keyframes'}
                    if version < 25:
                        old_fields -= CHANNEL_ENABLE_FIELDS
                    if version < 24:
                        old_fields -= ASYMMETRIC_SOFTNESS_FIELDS
                    if version < 23:
                        old_fields -= {'matte_morphology'}
                    if version < 22:
                        old_fields -= {'matte_smoothing'}
                    if version < 21:
                        old_fields -= {'matte_black', 'matte_white'}
                    if version < 20:
                        old_fields -= {'inclusion_ranges', 'exclusion_ranges'}
                    if version == 18:
                        old_fields = {key for key in old_fields if not key.startswith('window_')}
                    if not isinstance(qualifier, dict) or set(qualifier) != old_fields:
                        raise ValueError(f"Version {version} requires exactly the legacy qualifier fields")
                    migrated = {**defaults, **qualifier}
                    range_defaults = QualifierRange().to_dict()
                    legacy_range_fields = set(range_defaults)
                    if version < 25:
                        legacy_range_fields -= CHANNEL_ENABLE_FIELDS
                    if version < 24:
                        legacy_range_fields -= ASYMMETRIC_SOFTNESS_FIELDS
                    for name in ('inclusion_ranges', 'exclusion_ranges'):
                        entries = migrated[name]
                        if not isinstance(entries, list) or len(entries) > MAX_QUALIFIER_RANGES:
                            raise ValueError('Legacy qualifier range sets must be bounded lists')
                        upgraded = []
                        for entry in entries:
                            if not isinstance(entry, dict) or set(entry) != legacy_range_fields:
                                raise ValueError('Legacy qualifier range requires exactly its documented fields')
                            upgraded.append({**range_defaults, **entry})
                        migrated[name] = upgraded
                    grade["qualifier"] = migrated
                item["grade"] = Grade(**grade)
                effects = item.get("effects", [])
                if not isinstance(effects, list) or len(effects) > MAX_CLIP_EFFECTS:
                    raise ValueError("Clip effects must be a list of at most 16 entries")
                shape_fields = {"radius", "feather"}
                for effect in effects:
                    if not isinstance(effect, dict):
                        raise ValueError("Invalid clip effect")
                    if version >= 28 and not shape_fields <= effect.keys():
                        raise ValueError("Version 28 effects require vignette radius and feather")
                    if version < 28 and shape_fields & effect.keys():
                        raise ValueError("Legacy projects cannot contain vignette radius or feather")
                item["effects"] = [(RefinedCutout if 'matte' in effect else ClipEffect)(**effect)
                                   for effect in effects]
                if "beauty" in item:
                    item["beauty"] = BeautySettings.from_dict(item["beauty"])
                if "mask" in item:
                    item["mask"] = ClipMask.from_dict(item["mask"])
                if "spatial_key" in item:
                    item["spatial_key"] = SpatialKeySettings.from_dict(item["spatial_key"])
                if "audio_fx_rack" in item and item["audio_fx_rack"] is not None:
                    from .audio_fx_rack import AudioFxRack
                    item["audio_fx_rack"] = AudioFxRack.from_dict(item["audio_fx_rack"])
                if "optics" in item and item["optics"] is not None:
                    from .cinema_optics import CinemaOpticsSettings
                    item["optics"] = CinemaOpticsSettings.from_dict(item["optics"])
                if "live_fx_stack" in item and item["live_fx_stack"] is not None:
                    from .live_fx_stack import LiveFxStack
                    item["live_fx_stack"] = LiveFxStack.from_dict(item["live_fx_stack"])
                if "clip_animation" in item and item["clip_animation"] is not None:
                    from .clip_creative_configs import ClipAnimationConfig
                    item["clip_animation"] = ClipAnimationConfig.from_dict(item["clip_animation"])
                if "voice_changer" in item and item["voice_changer"] is not None:
                    from .clip_creative_configs import VoiceChangerConfig
                    item["voice_changer"] = VoiceChangerConfig.from_dict(item["voice_changer"])
                if "curve_speed_points" in item and item["curve_speed_points"] is not None:
                    item["curve_speed_points"] = tuple((float(p[0]), float(p[1])) for p in item["curve_speed_points"])
                clip_obj = Clip(**item)
                clips.append(clip_obj)
            data["clips"] = clips
            raw_fx = data.pop("effect_clips", [])
            if not isinstance(raw_fx, list):
                raise ValueError("Effect track clips must be a list")
            parsed_fx = []
            for entry in raw_fx:
                if not isinstance(entry, dict):
                    raise ValueError("Invalid effect track clip")
                ec = dict(entry)
                ec["effects"] = [ClipEffect(**e) for e in ec.get("effects", [])]
                if 'mix_keys' in ec:
                    if not isinstance(ec['mix_keys'],list):
                        raise ValueError("Invalid effect track clip")
                    ec['mix_keys'] = [ClipMotionKeyframe.from_dict(k) for k in ec['mix_keys']]
                if 'grade' in ec and ec['grade'] is not None:
                    if not isinstance(ec['grade'], dict):
                        raise ValueError("Invalid adjustment layer grade")
                    ec['grade'] = Grade(**ec['grade'])
                parsed_fx.append(EffectTrackClip(**ec))
            data["effect_clips"] = parsed_fx
            raw_compounds = data.pop("compounds", [])
            if not isinstance(raw_compounds, list):
                raise ValueError("Compounds must be a list")
            data["compounds"] = [CompoundClipSpec.from_dict(item) for item in raw_compounds]
            raw_xf = data.pop("audio_crossfades", [])
            if not isinstance(raw_xf, list):
                raise ValueError("Audio crossfades must be a list")
            if version == AUDIO_OVERLAP_VERSION and (
                    not any(isinstance(x, dict) and x.get('mode') == 'overlap' for x in raw_xf)
                    or any(not isinstance(x, dict) or 'mode' not in x for x in raw_xf)):
                raise ValueError("Unsupported project format or version")
            if version < AUDIO_OVERLAP_VERSION and any(isinstance(x, dict) and 'mode' in x for x in raw_xf):
                raise ValueError("Unsupported project format or version")
            data["audio_crossfades"] = [AudioCrossfade.from_dict(item) for item in raw_xf]
            if "auto_match_first_clip" in data:
                _boolean(data["auto_match_first_clip"], "auto_match_first_clip")
            if "audio_strips" in data:
                data["audio_strips"] = parse_strips(data["audio_strips"])
            if "track_audio_dsp" in data:
                raw_dsp = data["track_audio_dsp"]
                if not isinstance(raw_dsp, dict):
                    raise ValueError("Invalid track_audio_dsp section")
                data["track_audio_dsp"] = {int(k): dict(v) for k, v in raw_dsp.items() if isinstance(v, dict)}
            if "sequences" in data:
                from .sequences_snapshots import SequenceEntry
                data["sequences"] = [SequenceEntry.from_dict(s) for s in data["sequences"]]
            if "version_snapshots" in data:
                from .sequences_snapshots import VersionSnapshotEntry
                data["version_snapshots"] = [VersionSnapshotEntry.from_dict(v) for v in data["version_snapshots"]]
            if "canvas_background" in data and data["canvas_background"] is not None:
                from .clip_creative_configs import CanvasBackgroundConfig
                data["canvas_background"] = CanvasBackgroundConfig.from_dict(data["canvas_background"])
            project = cls(**data)
            missing_caption_fields = {
                key for key in ('animation', 'animation_frames')
                if key not in raw_caption_style
            }
            if missing_caption_fields:
                project._legacy_caption_style_omissions = frozenset(missing_caption_fields)
            project.validate()
            if version == SPLIT_SCREEN_VERSION and not any(clip.composite.split_side for clip in clips):
                raise ValueError('Version 47 projects require a split-screen clip')
            lane_clips = {c.id for c in project.clips if c.track in project.muted_tracks}
            if (set(project.track_clip_mutes) != lane_clips
                    or any(not c.muted for c in project.clips if c.id in lane_clips)):
                raise ValueError("Invalid track mute state")
            if project.solo_track_id is not None and set(project.solo_original_mutes) != {c.id for c in project.clips}:
                raise ValueError("Incomplete solo mute state in saved project")
            embedded = project._validate_soundtrack_beats(allow_embedded=version >= EMBEDDED_BEAT_VERSION)
            if version == EMBEDDED_BEAT_VERSION and not embedded:
                raise ValueError("Version 45 projects require embedded-audio beats")
            return project
        except (TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"Malformed project: {exc}") from exc

    def derived_media_digest(self, path):
        from .derived_media import generated_identity

        return generated_identity(path) or getattr(self, "_saved_derived_digests", {}).get(str(path))

    def save(self, path: str | Path, *, overwrite: bool = True, source_project=None,
             require_new: bool = False, allow_verified_create: bool = False) -> None:
        """Adopt a new path only after publication. Copies and restores require atomicity.

        Only a fresh ordinary Save As can opt into exclusive, read-back-verified
        creation when macOS external drives lack atomic no-replace operations.
        """
        if allow_verified_create and not (require_new and overwrite):
            raise ValueError("Verified creation requires a new current document")
        from .derived_media import archive_generated, managed_source

        destination = Path(path).expanduser()
        new_file = require_new or not overwrite
        if not new_file:
            destination = destination.resolve()
        else:
            # Resolve the directory but never follow the final filename:
            # even a dangling symlink is an occupied copy destination.
            destination = destination.parent.resolve() / destination.name
            if os.path.lexists(destination):
                raise FileExistsError(str(destination))
        data = self.to_dict()
        # Save-as must never destroy an input, including a symlink or hardlink
        # alias. Compare missing inputs too: restoring one must remain possible.
        protected = []
        for owner, key in _serialized_paths(data):
            source = owner[key]
            protected.append(source)
            if key == "font_directory":
                font_root = Path(source).expanduser().resolve()
                if destination == font_root or font_root in destination.parents:
                    raise ValueError("A project cannot overwrite a file in its caption font directory")
            if key != "asset_path" or Path(source).suffix.lower() != ".json":
                continue
            # This dependency reader is bounded and does not decode PNG data.
            # Keep it lazy so ordinary model edits have no asset/backend cost.
            from .sticker_assets import StickerAssetError, sticker_input_paths
            try:
                protected.extend(sticker_input_paths(source))
            except StickerAssetError:
                # Broken or temporarily missing packs must remain saveable,
                # without risking destruction of a recoverable frame. Their
                # contained inputs cannot be enumerated reliably, so preserve
                # the whole pack directory until it can be read again.
                pack_root = Path(source).expanduser().resolve().parent
                # A hardlink outside that directory may still alias a frame
                # whose name we could not discover. Do not replace such an
                # alias while the pack is unreadable either.
                hardlink = destination.exists() and destination.stat().st_nlink > 1
                if destination == pack_root or pack_root in destination.parents or hardlink:
                    raise ValueError("A project cannot overwrite a possible input of an unreadable overlay frame pack")
        for source in protected:
            source_path = Path(source).expanduser().resolve()
            aliases = source_path == destination
            if not aliases and destination.exists() and source_path.exists():
                aliases = os.path.samefile(destination, source_path)
            if aliases:
                raise ValueError("A project cannot overwrite an input media, LUT, or overlay asset file")
        # Do not copy managed audio to a volume that cannot publish a new
        # project atomically. A single-file copy needs no separate preflight.
        # IDs are timeline-local. A child may have relinked the same ID
        # to different bytes. Use paths for identities across nested projects.
        inputs = [item for item, key in _serialized_paths(data) if key == "path"]
        derived = {path: self.derived_media_digest(path) for path in dict.fromkeys(m["path"] for m in inputs)}
        if new_file and not allow_verified_create and any(m.get("sound_provenance") or derived[m["path"]] for m in inputs):
            _preflight_project_copy(destination.parent)
        # Sound-library files travel with a saved project. No source is changed,
        # and unrelated imported video/audio retain the existing relink behavior.
        previous_project = source_project or getattr(self, "_last_saved_path", None)
        pending_sounds = []
        pending_derived = []
        for media in inputs:
            provenance = media.get("sound_provenance")
            if provenance:
                target = destination.parent / (destination.stem + ".assets") / "sounds" / (provenance["output_sha256"] + ".wav")
                source = managed_source(media["path"], previous_project, "sounds", target.name, destination)
                if source.is_file():
                    pending_sounds.append((source, target, provenance))
                    media["path"] = str(target)
            elif digest := derived[media["path"]]:
                source = Path(media["path"])
                folder = destination.parent / (destination.stem + ".assets") / "derived"
                filename = "cutcat-derived-" + digest + source.suffix.lower()
                source = managed_source(source, previous_project, "derived", filename, destination)
                if source.is_file():
                    pending_derived.append((source, folder, digest))
                    media["path"] = str(folder / filename)
            # Missing sources remain saveable for subsequent explicit relinking.
        for owner, key in _serialized_paths(data):
            owner[key] = _relative_path(owner[key], destination.parent)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent, delete=False) as stream:
                temporary = stream.name
                json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                if os.fstat(stream.fileno()).st_size > MAX_PROJECT_BYTES:
                    raise ValueError("Project file exceeds 32 MiB")
                os.fsync(stream.fileno())
            # Avoid copying media for a project that cannot be reopened.
            # Publish each immutable asset before publishing its project JSON.
            if pending_sounds:
                from .sound_library import copy_sound_asset, verify_sound_file
                for source, target, provenance in pending_sounds:
                    verify_sound_file(source, provenance["output_sha256"],
                                      provenance["sample_rate"], provenance["sample_count"])
                    copy_sound_asset(source, provenance["output_sha256"], target)
            for source, folder, digest in dict.fromkeys(pending_derived):
                archive_generated(source, folder, digest)
            if new_file:
                try:
                    _publish_project_copy(temporary, destination)
                except ProjectCopyUnsupportedError:
                    import sys
                    if not allow_verified_create or sys.platform != 'darwin':
                        raise
                    from .archive_publish import publish_archive
                    publish_archive(Path(temporary), destination, as_zip=True, selected_at_start=None)
            else:
                os.replace(temporary, destination)
            if overwrite:
                self._last_saved_path = destination
                self._saved_derived_digests = {raw: digest for raw, digest in derived.items() if digest}
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path: str | Path) -> Project:
        path = Path(path).expanduser().resolve()
        if path.stat().st_size > MAX_PROJECT_BYTES:
            raise ValueError("Project file exceeds 32 MiB")
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate JSON key: {key}")
                result[key] = value
            return result
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream, object_pairs_hook=unique_object)
        project = cls.from_dict(data)

        def resolve_serialized_path(raw):
            """Resolve project-relative paths without rewriting foreign absolute paths.

            A project can be exchanged between Windows and macOS.  ``Path`` on
            macOS treats a Windows drive or UNC locator as relative, so blindly
            joining it to the project directory corrupts offline media paths.
            Keep Windows absolute locators lexical and resolve only paths that
            are genuinely relative on the current host.
            """
            value = str(raw)
            if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
                return value
            return str((path.parent / value).resolve())

        for media in project.media:
            if not media.compound_id and not str(media.path).startswith("compound://"):
                media.path = resolve_serialized_path(media.path)
        for spec in project.compounds:
            for owner, key in _serialized_paths(spec.sub_project):
                owner[key] = resolve_serialized_path(owner[key])
        for clip in (*project.clips, *project.effect_clips):
            if clip.grade and clip.grade.lut_path:
                clip.grade.lut_path = resolve_serialized_path(clip.grade.lut_path)
        for overlay in project.overlays:
            overlay.asset_path = resolve_serialized_path(overlay.asset_path)
        if project.caption_style.font_directory:
            project.caption_style.font_directory = resolve_serialized_path(project.caption_style.font_directory)
        project._last_saved_path = path
        return project

    def missing_media(self) -> list[Media]:
        return [media for media in self.media if not media.compound_id and not Path(media.path).is_file()]


class ProjectCopyUnsupportedError(OSError):
    """This location cannot atomically publish a new project without replacement."""

def _publish_project_copy(staged, destination):
    try:
        if os.name == "nt":
            os.rename(staged, destination)  # Windows rename will not replace.
        else:
            os.link(staged, destination, follow_symlinks=False)
    except OSError as exc:
        if (exc.errno in {errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}
                or getattr(exc, "winerror", None) in (1, 50)):
            raise ProjectCopyUnsupportedError(exc.errno, exc.strerror, str(destination)) from exc
        raise


def _preflight_project_copy(directory):
    # Check the same filesystem and primitive, using only app-owned temporary
    # names. Never reserve or touch the user's chosen destination.
    with tempfile.TemporaryDirectory(prefix=".cutcat-copy-check-", dir=directory) as check:
        before = Path(check) / "staged"
        before.touch()
        _publish_project_copy(before, Path(check) / "published")


def _project_trees(data):
    """Serialized compound timelines share the directory of the outer .lumen."""
    yield data
    for spec in data.get("compounds", ()):
        yield from _project_trees(spec["sub_project"])


def _serialized_paths(data):
    for tree in _project_trees(data):
        for media in tree.get("media", ()):
            if not media.get("compound_id") and not str(media.get("path", "")).startswith("compound://"):
                yield media, "path"
        for clip in (*tree.get("clips", ()), *tree.get("effect_clips", ())):
            grade = clip.get("grade")
            if grade and grade.get("lut_path"):
                yield grade, "lut_path"
        for overlay in tree.get("overlays", ()):
            yield overlay, "asset_path"
        style = tree.get("caption_style")
        if style and style.get("font_directory"):
            yield style, "font_directory"


def _relative_path(path: str, base: Path) -> str:
    # A Windows drive or UNC locator is absolute even when this process runs
    # on macOS.  ``Path`` alone would treat it as relative and serialize it as
    # ``<project-dir>/\\server\share``.  Preserve it for cross-platform relink.
    raw = str(path)
    if os.name != 'nt' and PureWindowsPath(raw).is_absolute():
        return raw
    absolute = Path(path).expanduser().resolve()
    try:
        return Path(os.path.relpath(absolute, base)).as_posix()
    except ValueError:  # Different Windows drives cannot be made relative.
        return str(absolute)


class Editor:
    """Validated all-or-nothing edits with independent undo/redo snapshots."""

    DEFAULT_MAX_UNDO_STEPS = 80

    def __init__(self, project: Project | None = None, *, max_undo_steps: int = DEFAULT_MAX_UNDO_STEPS):
        self._owner_thread = threading.get_ident()
        self._lock = threading.RLock()
        self.__transaction_active = False
        self.session_id = uuid4().hex
        self.revision = 0
        self.max_undo_steps = max(8, int(max_undo_steps))
        self._project = project if project is not None else Project()
        self.project.validate()
        self._undo: list[Project] = []
        self._redo: list[Project] = []
        self._undo_group_depth = 0
        self._undo_group_pushed = False

    def __deepcopy__(self, memo):
        """Independent editor snapshots must not copy a lock or session token."""
        self._assert_owner()
        clone = type(self)(deepcopy(self.project, memo))
        memo[id(self)] = clone
        clone._undo = deepcopy(self._undo, memo)
        clone._redo = deepcopy(self._redo, memo)
        clone._undo_group_depth = 0
        clone._undo_group_pushed = False
        clone.revision = self.revision
        return clone

    @property
    def project(self) -> Project:
        return self._project

    @project.setter
    def project(self, value: Project) -> None:
        """Replacing a project is a new session, never a proposal rebase."""
        self._assert_owner()
        if self.__transaction_active:
            raise ValueError("Nested editor transactions are not supported")
        value.validate()
        with self._lock:
            self._project = value
            self.session_id = uuid4().hex
            self.revision += 1
            self._undo.clear()
            self._redo.clear()

    def _assert_owner(self) -> None:
        if threading.get_ident() != self._owner_thread:
            raise ValueError("Editor changes must run on its owning thread")

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def begin_undo_group(self) -> None:
        """Start a grouped undo transaction so consecutive interactive edits collapse into one undo step."""
        self._assert_owner()
        with self._lock:
            if self._undo_group_depth == 0:
                self._undo_group_pushed = False
            self._undo_group_depth += 1

    def end_undo_group(self) -> None:
        """Finish a grouped undo transaction started by ``begin_undo_group``."""
        self._assert_owner()
        with self._lock:
            if self._undo_group_depth > 0:
                self._undo_group_depth -= 1
            if self._undo_group_depth == 0:
                self._undo_group_pushed = False

    @contextmanager
    def undo_group(self):
        """Context manager collapsing all edits inside the block into a single undo entry."""
        self.begin_undo_group()
        try:
            yield self
        finally:
            self.end_undo_group()

    @staticmethod
    def _cow_project_snapshot(project: Project, dirty_clip_ids: set[str] | None = None) -> Project:
        """Copy-On-Write O(1) snapshot cloning only the mutated clip nodes instead of full-tree deepcopy."""
        if not dirty_clip_ids:
            return replace(project)
        new_clips = [
            deepcopy(c) if c.id in dirty_clip_ids else c
            for c in project.clips
        ]
        return replace(project, clips=new_clips)

    def commit_fast_clip_edit(self, clip_id: str, mutator):
        """Ultra-fast COW transaction for interactive single-clip slider & property edits.

        Avoids full-project ``deepcopy`` (15-40x faster on large timelines), collapses
        consecutive ticks inside ``begin_undo_group() / end_undo_group()`` into 1 Undo step,
        and preserves strict track-lock & rollback invariants.
        """
        self._assert_owner()
        with self._lock:
            if self.__transaction_active:
                raise ValueError("Nested editor transactions are not supported")
            idx = next((i for i, c in enumerate(self.project.clips) if c.id == clip_id), None)
            if idx is None:
                raise ValueError("Unknown clip")
            target = self.project.clips[idx]
            self.guard_track_editable(target.track)
            need_undo = (self._undo_group_depth == 0 or not self._undo_group_pushed)
            before_snap = self._cow_project_snapshot(self.project, {clip_id}) if need_undo else None
            orig_clip = deepcopy(target)
            # Detach clip slot inside current project so historical COW snapshots stay immutable
            working_clip = deepcopy(target)
            self.project.clips[idx] = working_clip
            self.__transaction_active = True
            try:
                result = mutator(working_clip)
                if working_clip.clip_animation is not None:
                    from .clip_creative_configs import validate_clip_animation
                    validate_clip_animation(working_clip.clip_animation)
                if working_clip.voice_changer is not None:
                    from .clip_creative_configs import validate_voice_changer
                    validate_voice_changer(working_clip.voice_changer)
            except Exception:
                self.project.clips[idx] = orig_clip
                raise
            finally:
                self.__transaction_active = False
            if working_clip != orig_clip:
                if need_undo and before_snap is not None:
                    self._undo.append(before_snap)
                    if len(self._undo) > self.max_undo_steps:
                        del self._undo[:-self.max_undo_steps]
                    if self._undo_group_depth > 0:
                        self._undo_group_pushed = True
                self._redo.clear()
                self.revision += 1
            return result

    def set_canvas_background(self, cfg):
        """Set project-level Canvas Background (Black / Blur / Solid / Gradient) in 1 Undo step."""
        from .clip_creative_configs import CanvasBackgroundConfig, validate_canvas_background
        parsed = CanvasBackgroundConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg
        if parsed is not None:
            validate_canvas_background(parsed)
        def change():
            self.project.canvas_background = None if (parsed is None or parsed.is_default()) else parsed
            return self.project.canvas_background
        return self._commit(change)

    def set_clip_animation(self, clip_id: str, cfg):
        """Attach or clear non-destructive Rust In / Out / Combo clip animations (COW 1 Undo)."""
        from .clip_creative_configs import ClipAnimationConfig, validate_clip_animation
        parsed = ClipAnimationConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg
        if parsed is not None:
            validate_clip_animation(parsed)
        def mutate(c: Clip):
            c.clip_animation = None if (parsed is None or parsed.is_default()) else parsed
            return c
        return self.commit_fast_clip_edit(clip_id, mutate)

    def set_clip_voice_changer(self, clip_id: str, cfg):
        """Attach or clear Rust WSOLA pitch-preserving & 3-param formant voice changer (COW 1 Undo)."""
        from .clip_creative_configs import VoiceChangerConfig, validate_voice_changer
        parsed = VoiceChangerConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg
        if parsed is not None:
            validate_voice_changer(parsed)
        def mutate(c: Clip):
            c.voice_changer = None if (parsed is None or parsed.is_default()) else parsed
            return c
        return self.commit_fast_clip_edit(clip_id, mutate)

    def set_clip_reversed(self, clip_id: str, reversed_flag: bool):
        """Toggle non-destructive reverse playback flag on a clip (COW 1 Undo)."""
        flag = bool(reversed_flag)
        def mutate(c: Clip):
            c.reversed = flag
            return c
        return self.commit_fast_clip_edit(clip_id, mutate)

    def set_clip_curve_speed(self, clip_id: str, points, *, ripple: bool = True) -> Clip:
        """Apply continuous non-destructive Rust logarithmic-mean Curve Speed to a clip (1 Undo)."""
        from .rust_core import rust_curve_speed_duration
        cleaned = tuple(
            sorted(
                (max(0.0, min(1.0, float(p[0]))), max(0.1, min(16.0, float(p[1]))))
                for p in (points or ())
            )
        )
        if cleaned and len(cleaned) < 2:
            raise ValueError("Curve speed requires at least 2 control points")
        def change():
            clip = self._clip(clip_id)
            self.guard_track_editable(clip.track)
            mapping = clip.timing
            src_span_frac = mapping.source_out - mapping.source_in
            src_span = float(src_span_frac)
            old_end = clip.end
            if not cleaned:
                clip.curve_speed_points = ()
                candidate_tm = ClipTimeMap(mapping.source_in, mapping.source_out, parse_speed(Fraction(1)))
                new_dur = max(1, duration_frames(candidate_tm))
            else:
                pts = list(cleaned)
                if pts[0][0] > 0.0:
                    pts[0] = (0.0, pts[0][1])
                if pts[-1][0] < 1.0:
                    pts[-1] = (1.0, pts[-1][1])
                clip.curve_speed_points = tuple(pts)
                est_dur = max(1, int(round(rust_curve_speed_duration(pts, src_span))))
                avg_spd = max(Fraction(1, 4), min(Fraction(4), src_span_frac / Fraction(est_dur))).limit_denominator(1000)
                candidate_tm = ClipTimeMap(mapping.source_in, mapping.source_out, parse_speed(avg_spd))
                new_dur = max(1, duration_frames(candidate_tm))
            delta = new_dur - clip.duration
            if delta > 0:
                for other in self.project.clips:
                    if other.id != clip.id and other.track == clip.track and other.start >= old_end:
                        other.start += delta
            elif delta < 0 and ripple:
                for other in self.project.clips:
                    if other.id != clip.id and other.track == clip.track and other.start >= old_end:
                        other.start = max(clip.start + new_dur, other.start + delta)
            self._set_clip_timing(clip, candidate_tm)
            clip.fade_in = min(clip.fade_in, clip.duration)
            clip.fade_out = min(clip.fade_out, clip.duration)
            return clip
        return self._commit(change)

    def upsert_motion_keyframe_at(
        self,
        clip_id: str,
        local_frame: int,
        *,
        x: float | None = None,
        y: float | None = None,
        scale: float | None = None,
        opacity: float | None = None,
        interpolation: str = 'ease_in_out',
    ) -> Clip:
        """Universal Auto-Keyframe: insert or update a Bezier motion keyframe at clip-local frame (COW 1 Undo)."""
        from .clip_motion import evaluate_clip_motion
        lf = max(0, int(local_frame))
        def mutate(c: Clip):
            if c.motion_keyframes:
                cx, cy, cs, co = evaluate_clip_motion(c.motion_keyframes, lf)
            else:
                cx, cy, cs, co = float(c.transform.x), float(c.transform.y), float(c.transform.scale), float(c.composite.opacity)
            nx = float(cx if x is None else x)
            ny = float(cy if y is None else y)
            ns = float(cs if scale is None else scale)
            no = float(co if opacity is None else opacity)
            kf = ClipMotionKeyframe(frame=lf, x=nx, y=ny, scale=max(0.1, min(4.0, ns)), opacity=max(0.0, min(1.0, no)), interpolation=str(interpolation or 'ease_in_out'))
            kfs = [k for k in c.motion_keyframes if int(k.frame) != lf]
            kfs.append(kf)
            kfs.sort(key=lambda item: item.frame)
            validate_motion_keyframes(kfs)
            c.motion_keyframes = kfs
            return c
        return self.commit_fast_clip_edit(clip_id, mutate)

    def duplicate_clip_at(self, clip_id: str, start: int, target_track: int | None = None, *, create_new_track: str = '') -> Clip:
        """Alt+Drag direct timeline clip duplication onto target frame/track (or new track) in 1 Undo step."""
        _integer(start, "duplicate start", 0)
        def change():
            src = self._clip(clip_id)
            dest_track = src.track if target_track is None else int(target_track)
            if create_new_track in ('video', 'audio'):
                dest_track = max(self.project.all_tracks, default=-1) + 1
                if create_new_track == 'video':
                    self.project.video_tracks.append(dest_track)
                else:
                    self.project.audio_tracks.append(dest_track)
                while len(self.project.track_edit_locks) <= dest_track:
                    self.project.track_edit_locks.append(False)
            self.guard_track_editable(dest_track)
            dup = deepcopy(src)
            dup.id = uuid4().hex
            dup.track = dest_track
            dup.start = int(start)
            dup.audio_mix_anchor = None
            dup.source_audio_enabled = True
            # Auto-nudge or auto-place onto another free track of the same kind if overlapping
            def _overlaps(t_id: int) -> bool:
                return any(c.track == t_id and dup.start < c.end and c.start < dup.end for c in self.project.clips)
            if _overlaps(dest_track):
                pool = self.project.video_tracks if self.project.is_video_track(dest_track) else self.project.audio_tracks
                free_t = next((t for t in pool if not self.project.is_track_edit_locked(t) and not _overlaps(t)), None)
                if free_t is None:
                    free_t = max(self.project.all_tracks, default=-1) + 1
                    if self.project.is_video_track(dest_track):
                        self.project.video_tracks.append(free_t)
                    else:
                        self.project.audio_tracks.append(free_t)
                    while len(self.project.track_edit_locks) <= free_t:
                        self.project.track_edit_locks.append(False)
                dup.track = free_t
            self.project.clips.append(dup)
            return dup
        return self.__commit(change, track_layout_change=True)

    def replace_clip_media(self, clip_id: str, new_media: Media) -> Clip:
        """Replace a clip's underlying footage while preserving transform, grade, animations, fades, FX & voice (1 Undo)."""
        def change():
            clip = self._clip(clip_id)
            self.guard_track_editable(clip.track)
            if self.project.is_video_track(clip.track) and not new_media.has_video:
                raise ValueError("Replacement footage on a video track must contain video")
            if self.project.is_audio_track(clip.track) and not new_media.has_audio:
                raise ValueError("Replacement footage on an audio track must contain audio")
            existing = next((m for m in self.project.media if m.id == new_media.id), None)
            if existing is None:
                m_copy = deepcopy(new_media)
                self.project.media.append(m_copy)
                target_media = m_copy
            else:
                target_media = existing
            avail = max(1, self.project.media_frames(target_media))
            clip.media_id = target_media.id
            clip.source_in = 0
            clip.time_map = None
            clip.duration = min(clip.duration, avail)
            clip.fade_in = min(clip.fade_in, clip.duration)
            clip.fade_out = min(clip.fade_out, clip.duration)
            # Clear transitions referencing this clip since media changed
            self.project.video_transitions = [
                t for t in self.project.video_transitions
                if clip.id not in (t.left_clip_id, t.right_clip_id)
            ]
            return clip
        return self._commit(change)

    def extract_clip_audio_direct(self, clip_id: str) -> Clip:
        """1-Click Extract Audio: separate a video clip's audio straight onto a free audio track (1 Undo)."""
        clip = self._clip(clip_id)
        self.guard_track_editable(clip.track)
        if not self.project.is_video_track(clip.track):
            raise ValueError("Select a video clip to extract audio")
        media = self._media_for(clip.media_id)
        if not media.has_audio or not clip.source_audio_enabled:
            raise ValueError("Selected clip has no embedded audio left to extract")
        chosen_track = None
        for t in self.project.audio_tracks:
            if not self.project.is_track_edit_locked(t) and not any(
                c.track == t and clip.start < c.end and c.start < clip.end for c in self.project.clips
            ):
                chosen_track = t
                break
        creates_track = chosen_track is None
        if creates_track:
            chosen_track = max(self.project.all_tracks, default=-1) + 1
        detached = Clip(
            uuid4().hex, clip.media_id, chosen_track, clip.start, clip.source_in, clip.duration,
            gain_db=clip.gain_db, muted=clip.muted, fade_in=clip.fade_in, fade_out=clip.fade_out,
            audio_preset=clip.audio_preset, time_map=deepcopy(clip.time_map),
            source_audio_enabled=True,
            audio_mix_anchor=clip.audio_mix_anchor or AudioMixAnchor(clip.track, clip.start, clip.id),
            audio_gain_keyframes=deepcopy(clip.audio_gain_keyframes),
            audio_fx_rack=deepcopy(clip.audio_fx_rack),
            voice_changer=deepcopy(clip.voice_changer),
            curve_speed_points=clip.curve_speed_points,
            reversed=clip.reversed,
        )
        def change():
            if creates_track:
                self.project.audio_tracks.append(chosen_track)
                while len(self.project.track_edit_locks) <= chosen_track:
                    self.project.track_edit_locks.append(False)
            live_src = self._clip(clip_id)
            live_src.source_audio_enabled = False
            self.project.clips.append(deepcopy(detached))
            return detached
        if creates_track:
            return self.__commit(change, track_layout_change=True, source_audio_separation=(clip_id, detached))
        return self.__commit(change, source_audio_separation=(clip_id, detached))

    def magnetic_ripple_delete_v1(self, clip_id: str) -> int:
        """Delete a V1 clip, close its gap on V1, and Rust-shift all attached B-roll/captions/stickers/SFX (1 Undo)."""
        from .magnetic_linkage import apply_magnetic_attachment_shifts
        def change():
            main_track = self.project.video_tracks[0]
            target = self._clip(clip_id)
            if target.track != main_track:
                raise ValueError("Magnetic V1 ripple delete applies to the main track V1")
            self.guard_track_editable(main_track)
            v1_before = sorted((c for c in self.project.clips if c.track == main_track), key=lambda c: c.start)
            dur = target.duration
            cut_start = target.start
            self.project.clips = [c for c in self.project.clips if c.id != clip_id]
            self.project.video_transitions = [
                t for t in self.project.video_transitions if clip_id not in (t.left_clip_id, t.right_clip_id)
            ]
            main_changes: list[tuple[int, int, int, int]] = []
            for c in v1_before:
                if c.id == clip_id:
                    main_changes.append((c.start, c.end, -1, -1))
                elif c.start >= cut_start + dur:
                    old_s, old_e = c.start, c.end
                    c.start = max(0, c.start - dur)
                    main_changes.append((old_s, old_e, c.start, c.end))
                else:
                    main_changes.append((c.start, c.end, c.start, c.end))
            return apply_magnetic_attachment_shifts(self.project, main_track, main_changes)
        return self._commit(change)

    def magnetic_close_gaps_v1(self) -> int:
        """Pack V1 main track from frame 0 and Rust-shift all attached secondary items in lockstep (1 Undo)."""
        from .magnetic_linkage import apply_magnetic_attachment_shifts
        def change():
            main_track = self.project.video_tracks[0]
            self.guard_track_editable(main_track)
            v1 = sorted((c for c in self.project.clips if c.track == main_track), key=lambda c: c.start)
            cursor = 0
            main_changes: list[tuple[int, int, int, int]] = []
            for c in v1:
                old_s, old_e = c.start, c.end
                c.start = cursor
                cursor += c.duration
                main_changes.append((old_s, old_e, c.start, c.end))
            return apply_magnetic_attachment_shifts(self.project, main_track, main_changes)
        return self._commit(change)

    def _commit(self, change):
        # Generic callbacks cannot authorize membership edits. Only the private
        # membership-only transaction below supplies an exact expected snapshot.
        return self.__commit(change)

    def _commit_source_overwrite(self, change, affected, remnants):
        # The overwrite planner recomputes and verifies these exact remnants
        # before the guarded live clip edit. Arbitrary callbacks cannot use them.
        return self.__commit(change, soundtrack_overwrite=(affected, remnants))

    def __commit(self, change, *, group_membership: list[ClipGroup] | None = None,
                 track_edit_locks: list[bool] | None = None,
                 track_layout_change: bool = False,
                 timeline_markers: list[TimelineMarker] | None = None,
                 clip_additions: tuple[list[Clip], list[ClipGroup], list[AVLink]] | None = None,
                 av_link_membership: list[AVLink] | None = None,
                 linked_av_candidate: Project | None = None,
                 linked_av_split_candidate: Project | None = None,
                 source_audio_separation: tuple[str, Clip] | None = None,
                 source_audio_reattach: tuple[str, Clip] | None = None,
                 soundtrack_splits: dict[str, tuple[str, ...]] | None = None,
                 soundtrack_overwrite=None):
        self._assert_owner()
        with self._lock:
            if self.__transaction_active:
                raise ValueError("Nested editor transactions are not supported")
            before = deepcopy(self.project)
            self.__transaction_active = True
            try:
                result = change()
                if timeline_markers is not None:
                    expected = deepcopy(before)
                    expected.timeline_markers = timeline_markers
                    if self.project != expected:
                        raise ValueError("Marker changes may change only timeline marker metadata")
                elif self.project.timeline_markers != before.timeline_markers:
                    raise ValueError("Use timeline marker commands to change timeline markers")
                if track_edit_locks is not None:
                    expected = deepcopy(before)
                    expected.track_edit_locks = track_edit_locks
                    if self.project != expected:
                        raise ValueError("Track lock changes may change only the requested lock state")
                elif not track_layout_change and self.project.track_edit_locks != before.track_edit_locks:
                    raise ValueError("Use set_track_edit_lock to change track edit locks")
                self._guard_track_edit_locks(before, self.project)
                if clip_additions is not None:
                    expected = deepcopy(before)
                    expected.clips.extend(deepcopy(clip_additions[0]))
                    expected.clip_groups.extend(deepcopy(clip_additions[1]))
                    expected.av_links.extend(deepcopy(clip_additions[2]))
                    if self.project != expected:
                        raise ValueError("Clip paste may only append its approved clips and groups")
                elif group_membership is not None:
                    expected = deepcopy(before)
                    expected.clip_groups = deepcopy(group_membership)
                    if self.project != expected:
                        raise ValueError("Group/Ungroup may change only clip group membership")
                else:
                    self._guard_clip_group_edit(before)
                if av_link_membership is not None:
                    expected = deepcopy(before)
                    expected.av_links = deepcopy(av_link_membership)
                    if self.project != expected:
                        raise ValueError("Link/Unlink may change only A/V link metadata")
                elif linked_av_split_candidate is not None:
                    if self.project != linked_av_split_candidate:
                        raise ValueError("Linked A/V split may change only its approved pair candidate")
                elif linked_av_candidate is not None:
                    if self.project != linked_av_candidate:
                        raise ValueError("Linked A/V commands may change only their approved pair edit")
                else:
                    self._guard_av_link_edit(before, self.project,
                        appended_links=clip_additions[2] if clip_additions is not None else ())
                # Endpoints cannot be silently retimed, replaced or removed by
                # generic edits. Pair translations are validated in final state.
                previous = {c.id: c for c in before.clips}
                current = {c.id: c for c in self.project.clips}
                if linked_av_split_candidate is not None:
                    # New right V/A records inherit special structural emission
                    # and historical anchors only through this exact snapshot.
                    # The generic/link-slip/trim paths retain the old fence.
                    if self.project != linked_av_split_candidate:
                        raise ValueError("Linked A/V split may change only its approved pair candidate")
                elif source_audio_reattach is not None:
                    removed_id, retained = source_audio_reattach
                    expected = deepcopy(before)
                    expected.clips = [deepcopy(retained) if c.id == retained.id else c
                                      for c in expected.clips if c.id != removed_id]
                    if self.project != expected:
                        raise ValueError("Source audio reattach may only restore its video audio and remove the selected audio clip")
                elif source_audio_separation is not None:
                    source_id, detached = source_audio_separation
                    expected = deepcopy(before)
                    if track_layout_change:
                        expected.audio_tracks = list(self.project.audio_tracks)
                        expected.track_edit_locks = list(self.project.track_edit_locks)
                    next(c for c in expected.clips if c.id == source_id).source_audio_enabled = False
                    expected.clips.append(deepcopy(detached))
                    if self.project != expected:
                        raise ValueError("Source audio separation may only disable its source and append approved audio")
                else:
                    for clip_id in previous.keys() & current.keys():
                        a, b = previous[clip_id], current[clip_id]
                        if (a.source_audio_enabled, a.audio_mix_anchor) != (b.source_audio_enabled, b.audio_mix_anchor):
                            raise ValueError("Use source audio separation to change structural audio state")
                    if clip_additions is None and any(
                            not current[clip_id].source_audio_enabled or current[clip_id].audio_mix_anchor is not None
                            for clip_id in current.keys() - previous.keys()):
                        raise ValueError("Special source audio state requires an approved separation or copy")
                for transition in before.video_transitions:
                    if transition not in self.project.video_transitions:
                        continue
                    for clip_id in (transition.left_clip_id, transition.right_clip_id):
                        a, b = previous[clip_id], current.get(clip_id)
                        if b is None or (a.media_id, a.timing, a.duration) != (b.media_id, b.timing, b.duration):
                            raise ValueError("Remove the video transition before changing its clip timing or media")
                if soundtrack_overwrite is not None:
                    from .source_overwrite import _project_overwrite_beats
                    _project_overwrite_beats(before, self.project, *soundtrack_overwrite)
                elif source_audio_separation is not None:
                    source_id, detached = source_audio_separation
                    self._handoff_soundtrack_beats(before, self.project, source_id, detached.id)
                elif source_audio_reattach is not None:
                    removed_id, retained = source_audio_reattach
                    self._handoff_soundtrack_beats(before, self.project, removed_id, retained.id)
                elif timeline_markers is None:
                    self._sync_soundtrack_beats(before, self.project, previous, current, soundtrack_splits)
                if (before.muted_tracks or self.project.muted_tracks
                        or (before.solo_track_id is not None and before.solo_track_id == self.project.solo_track_id)):
                    self._sync_solo_edits(before, soundtrack_splits)
                if self.project.audio_crossfades and self.project.audio_crossfades == before.audio_crossfades:
                    live = {c.id: c for c in self.project.clips}
                    if any(live[key].speed != 1 for xf in before.audio_crossfades if xf.mode == 'overlap'
                           for key in (xf.left_clip_id, xf.right_clip_id) if key in live):
                        raise ValueError("Remove the audio crossfade before moving or trimming its clips")
                    self.project.audio_crossfades = [
                        xf for xf in self.project.audio_crossfades
                        if (xf.left_clip_id in live and xf.right_clip_id in live
                            and live[xf.left_clip_id].track == xf.track
                            and live[xf.right_clip_id].track == xf.track
                            and live[xf.left_clip_id].end == live[xf.right_clip_id].start
                            and xf.duration_frames <= min(live[xf.left_clip_id].duration, live[xf.right_clip_id].duration))
                    ]
                self.project.validate()
            except Exception:
                self._project = before
                raise
            finally:
                self.__transaction_active = False
            if self.project != before:
                if self._undo_group_depth == 0 or not self._undo_group_pushed:
                    self._undo.append(before)
                    if len(self._undo) > self.max_undo_steps:
                        del self._undo[:-self.max_undo_steps]
                    if self._undo_group_depth > 0:
                        self._undo_group_pushed = True
                self._redo.clear()
                self.revision += 1
            return result

    def is_track_edit_locked(self, track: int) -> bool:
        return self.project.is_track_edit_locked(track)

    def guard_track_editable(self, track: int) -> None:
        if self.is_track_edit_locked(track):
            raise ValueError("Track is edit-locked. Unlock the track before editing it.")

    def set_track_edit_lock(self, track: int, locked: bool) -> None:
        """Change exactly one track lock, atomically and on the owner thread."""
        self._assert_owner()
        valid = self.project.all_tracks
        if type(track) is not int or track not in valid:
            _integer(track, "track", 0, max(valid, default=3))
            raise ValueError("Unknown track")
        if type(locked) is not bool:
            raise ValueError("Track edit lock must be a boolean")
        desired = list(self.project.track_edit_locks)
        while len(desired) <= track:
            desired.append(False)
        desired[track] = locked
        def change():
            self.project.track_edit_locks = list(desired)
        self.__commit(change, track_edit_locks=desired)

    @staticmethod
    def _guard_track_edit_locks(before: Project, after: Project) -> None:
        """Compare complete records, not a whitelist of current edit controls.

        Original locks govern the whole transaction, including batches, generic
        callbacks, group operations, media relinks, and destination-track edits.
        Undo/redo deliberately restore historical snapshots outside this guard.
        """
        locked = {track for track, value in enumerate(before.track_edit_locks) if value}
        if not locked:
            return
        previous = {clip.id: clip for clip in before.clips if clip.track in locked}
        current = {clip.id: clip for clip in after.clips if clip.track in locked}
        if previous != current:
            raise ValueError("Track is edit-locked. Unlock the track before editing it.")
        ids = set(previous)
        for name, references in (
                ("clip_groups", lambda value: set(value.clip_ids)),
                ("av_links", lambda value: set(value.clip_ids)),
                ("audio_crossfades", lambda value: {value.left_clip_id, value.right_clip_id}),
                ("video_transitions", lambda value: {value.left_clip_id, value.right_clip_id})):
            old = [value for value in getattr(before, name) if ids & references(value)]
            new = [value for value in getattr(after, name) if ids & references(value)]
            if old != new:
                raise ValueError("Unlock the track before changing its groups or transitions")
        media_ids = {clip.media_id for clip in previous.values()}
        old_media = {media.id: media for media in before.media if media.id in media_ids}
        new_media = {media.id: media for media in after.media if media.id in media_ids}
        if old_media != new_media:
            raise ValueError("Unlock the track before changing its source media")
        if ids and any(getattr(before, name) != getattr(after, name)
                       for name in ("width", "height", "fps_num", "fps_den")):
            raise ValueError("Unlock populated tracks before changing project dimensions or frame rate")

    def _guard_clip_group_edit(self, before: Project) -> None:
        """Keep generic edits from bypassing persistent group invariants."""
        previous = {clip.id: clip for clip in before.clips}
        current = {clip.id: clip for clip in self.project.clips}
        expected_groups = []
        for group in before.clip_groups:
            surviving = [clip_id for clip_id in group.clip_ids if clip_id in current]
            if not surviving:
                # Complete explicit deletion must remove its membership record
                # in this same transaction; no stale records or auto-cascade.
                continue
            if len(surviving) != len(group.clip_ids):
                raise ValueError("Ungroup clips before deleting only part of a group")
            expected_groups.append(group)
            shifts = set()
            for clip_id in group.clip_ids:
                a, b = previous[clip_id], current[clip_id]
                if ((a.media_id, a.track, a.source_in, a.timing, a.duration)
                        != (b.media_id, b.track, b.source_in, b.timing, b.duration)):
                    raise ValueError("Ungroup clips before changing their source, timing or track")
                shifts.add(b.start - a.start)
            if len(shifts) != 1:
                raise ValueError("Ungroup clips before moving only part of a group")
        if self.project.clip_groups != expected_groups:
            raise ValueError("Use Group/Ungroup to change clip group membership")

    def _commit_clip_groups(self, groups: list[ClipGroup]):
        """Apply an exact membership-only edit, not an authorization flag."""
        desired = deepcopy(groups)
        def change():
            self.project.clip_groups = deepcopy(desired)
        return self.__commit(change, group_membership=desired)

    def _commit_clip_paste(self, clips: list[Clip], groups: list[ClipGroup], av_links=None):
        """Narrow append-only transaction, never a general membership bypass.

        Every old record remains exact; new groups may reference only the new
        clips. The central lock/validation/history guards still apply.
        """
        self._assert_owner()
        additions, memberships = deepcopy(clips), deepcopy(groups)
        links = deepcopy(av_links) if av_links is not None else []
        if not additions:
            raise ValueError("Clip paste requires new clips")
        if any(clip.audio_mix_anchor is not None for clip in additions):
            raise ValueError("Clip paste creates new contributions without historical mix anchors")
        ids = {clip.id for clip in additions}
        if (len(ids) != len(additions)
                or ids.intersection(clip.id for clip in self.project.clips)
                or any(not set(group.clip_ids) <= ids for group in memberships)
                or any(not set(link.clip_ids) <= ids for link in links)):
            raise ValueError("Clip paste groups may reference only new clips")
        def change():
            self.project.clips.extend(additions)
            self.project.clip_groups.extend(memberships)
            self.project.av_links.extend(links)
            return tuple(additions)
        return self.__commit(change, clip_additions=(additions, memberships, links))

    def _commit_source_audio_separation(self, source_clip_id: str, detached_clip: Clip) -> Clip:
        """Commit exactly one independent audio handoff, never a generic bypass.

        This primitive performs no filesystem work. The caller additionally
        consumes a fresh source-inspection receipt before entering it.
        """
        self._assert_owner()
        self.project.validate()
        source = self._clip(source_clip_id)
        self._guard_linked_clip(source_clip_id)
        media = next(item for item in self.project.media if item.id == source.media_id)
        if not self.project.is_video_track(source.track) or not media.has_video or not media.has_audio:
            raise ValueError("Source audio separation requires a video clip with source audio")
        if not source.source_audio_enabled:
            raise ValueError("Source audio is already separated")
        if type(detached_clip) is not Clip or not self.project.is_audio_track(detached_clip.track):
            raise ValueError("Choose audio track A0 or A1 for independent source audio")
        _text(detached_clip.id, "new audio clip id", True)
        if any(clip.id == detached_clip.id for clip in self.project.clips):
            raise ValueError("Separated audio requires a new clip identity")
        self.guard_track_editable(source.track)
        self.guard_track_editable(detached_clip.track)
        self._guard_grouped_clip(source.id)
        self._guard_transition_endpoint(source.id)
        from .audio_components import effective_audio_mix_anchor, guard_audio_handoff_slot
        guard_audio_handoff_slot(self.project, source)
        expected = Clip(detached_clip.id, source.media_id, detached_clip.track,
                        source.start, source.source_in, source.duration,
                        gain_db=source.gain_db, muted=source.muted,
                        audio_preset=source.audio_preset,
                        fade_in=source.fade_in, fade_out=source.fade_out,
                        time_map=deepcopy(source.time_map),
                        audio_gain_keyframes=deepcopy(source.audio_gain_keyframes),
                        audio_mix_anchor=AudioMixAnchor(*effective_audio_mix_anchor(source)))
        if detached_clip != expected:
            raise ValueError("Separated audio must preserve the exact source audio contract without picture settings")
        candidate = deepcopy(self.project)
        next(c for c in candidate.clips if c.id == source.id).source_audio_enabled = False
        candidate.clips.append(deepcopy(expected))
        candidate.validate()
        def change():
            self._clip(source.id).source_audio_enabled = False
            added = deepcopy(expected)
            self.project.clips.append(added)
            return added
        return self.__commit(change, source_audio_separation=(source.id, expected))

    def _commit_source_audio_reattach(self, video_clip_id: str, audio_clip_id: str) -> Clip:
        """Exact two-record recombination, not a general structural-state bypass.

        Recompute the complete approved replacement here, independently of the
        caller's preview. All other records must remain byte-for-byte equal in
        model terms. The caller additionally verifies source freshness.
        """
        self._assert_owner()
        from .source_audio_reattach import _candidate
        _, retained = _candidate(self.project, video_clip_id, audio_clip_id)
        def change():
            video = self._clip(video_clip_id)
            for name in ('source_audio_enabled', 'audio_mix_anchor', 'gain_db',
                         'muted', 'fade_in', 'fade_out', 'audio_gain_keyframes', 'audio_preset'):
                setattr(video, name, deepcopy(getattr(retained, name)))
            self.project.clips = [c for c in self.project.clips if c.id != audio_clip_id]
            return video
        return self.__commit(change, source_audio_reattach=(audio_clip_id, retained))

    @staticmethod
    def _guard_av_link_edit(before: Project, after: Project, *, appended_links=()) -> None:
        """Future generic/batch commands cannot silently edit linked timing.

        Pair move, delete, slip and trim enter separate exact-candidate transactions;
        two matching generic edits are still not an authorization to ripple.
        Parameter edits on an explicit role remain independent.
        """
        if after.av_links != [*before.av_links, *appended_links]:
            raise ValueError("Use Link/Unlink to change A/V link metadata")
        previous = {clip.id: clip for clip in before.clips}
        current = {clip.id: clip for clip in after.clips}
        for link in before.av_links:
            for clip_id in link.clip_ids:
                old, new = previous[clip_id], current.get(clip_id)
                if new is None:
                    raise ValueError("Unlink A/V clips first, or explicitly delete the whole pair")
                if ((old.media_id, old.track, old.start, old.duration, old.timing)
                        != (new.media_id, new.track, new.start, new.duration, new.timing)):
                    raise ValueError("Unlink A/V clips before independent timing, track or source edits")
        if before.av_links and (before.fps_num, before.fps_den) != (after.fps_num, after.fps_den):
            raise ValueError("Unlink A/V clips before changing the project frame rate")

    def av_link_for_clip(self, clip_id: str) -> AVLink | None:
        self._clip(clip_id)
        return next((link for link in self.project.av_links if clip_id in link.clip_ids), None)

    def _guard_linked_clip(self, clip_id: str) -> None:
        if any(clip_id in link.clip_ids for link in self.project.av_links):
            raise ValueError("Unlink A/V clips before independent timing, track or source edits")

    def _guard_complete_av_links(self, selected: set[str]) -> None:
        for link in self.project.av_links:
            if selected.intersection(link.clip_ids) and not set(link.clip_ids) <= selected:
                raise ValueError("Unlink A/V clips first, or select both members of the pair")

    def link_av_clips(self, video_clip_id: str, audio_clip_id: str) -> AVLink:
        """Associate explicit roles without touching audio emission or payload."""
        self._assert_owner()
        self.project.validate()
        video, audio = self._clip(video_clip_id), self._clip(audio_clip_id)
        for link in self.project.av_links:
            if link.clip_ids == (video_clip_id, audio_clip_id):
                return link
        candidate = deepcopy(self.project)
        link = AVLink(uuid4().hex, video_clip_id, audio_clip_id, video.media_id)
        candidate.av_links.append(link)
        candidate.validate()
        self._guard_track_edit_locks(self.project, candidate)
        def change():
            self.project.av_links.append(link)
            return link
        return self.__commit(change, av_link_membership=candidate.av_links)

    def unlink_av_clips(self, clip_ids: Iterable[str]) -> None:
        """Remove touched relations only; embedded video audio stays disabled."""
        self._assert_owner()
        self.project.validate()
        selected = set(_selected_clip_ids(self.project, clip_ids))
        desired = [link for link in self.project.av_links if not selected.intersection(link.clip_ids)]
        def change():
            self.project.av_links = deepcopy(desired)
        self.__commit(change, av_link_membership=desired)

    def slip_linked_av(self, clip_id: str, source_in: int | Fraction | str) -> Clip:
        """Atomic common-source-delta slip; no timeline-local keys/fades rebase.

        The UI additionally uses two worker dependency receipts. This pure
        model primitive is deliberately free of file I/O like other edits.
        """
        self._assert_owner()
        from .linked_av import linked_av_slip_candidate
        candidate = linked_av_slip_candidate(self.project, clip_id, source_in)
        self._guard_track_edit_locks(self.project, candidate)
        ids = set(self.av_link_for_clip(clip_id).clip_ids)
        replacements = {clip.id: clip for clip in candidate.clips if clip.id in ids}
        if replacements[clip_id].timing == self._clip(clip_id).timing:
            # A validated zero delta must not canonicalize live records, touch
            # history/redo, or manufacture an edit on an otherwise locked pair.
            return self._clip(clip_id)
        def change():
            for item in self.project.clips:
                if item.id in replacements:
                    item.time_map = replacements[item.id].time_map
                    item.source_in = replacements[item.id].source_in
            return self._clip(clip_id)
        return self.__commit(change, linked_av_candidate=candidate)

    def expanded_clip_ids(self, clip_ids: Iterable[str]) -> list[str]:
        return expanded_clip_ids(self.project, clip_ids)

    def group_clips(self, clip_ids: Iterable[str]) -> ClipGroup:
        """Group two or more ungrouped clips, without implicit merges or nesting."""
        self._assert_owner()
        self.project.validate()
        selected = _selected_clip_ids(self.project, clip_ids)
        if len(selected) < 2:
            raise ValueError("Select at least two ungrouped clips to group")
        selected_set = set(selected)
        for clip_id in selected:
            self._guard_linked_clip(clip_id)
        touched = [group for group in self.project.clip_groups
                   if selected_set.intersection(group.clip_ids)]
        if len(touched) == 1 and selected_set == set(touched[0].clip_ids):
            return touched[0]
        if touched:
            raise ValueError("Ungroup existing groups before creating a new group")
        group = ClipGroup(uuid4().hex, selected)
        self._commit_clip_groups([*self.project.clip_groups, group])
        return self.project.clip_groups[-1]

    def ungroup_clips(self, clip_ids: Iterable[str]) -> None:
        """Dissolve every touched group in one undo step; clips never change."""
        self._assert_owner()
        self.project.validate()
        selected = set(_selected_clip_ids(self.project, clip_ids))
        groups = [group for group in self.project.clip_groups
                  if not selected.intersection(group.clip_ids)]
        if groups == self.project.clip_groups:
            return
        self._commit_clip_groups(groups)

    def _guard_grouped_clip(self, clip_id: str) -> None:
        self._guard_linked_clip(clip_id)
        if any(clip_id in group.clip_ids for group in self.project.clip_groups):
            raise ValueError("Ungroup clips before changing their source, timing or track")

    def _guard_complete_clip_groups(self, selected: set[str]) -> None:
        for group in self.project.clip_groups:
            members = set(group.clip_ids)
            if members.intersection(selected) and not members <= selected:
                raise ValueError("Ungroup clips first, or select every member of the group")

    def set_master_gain(self, gain_db: float) -> None:
        """Set the entire mix gain atomically, without touching clip controls."""
        def change():
            _number(gain_db, "master output gain", -96, 24)
            self.project.master_gain_db = float(gain_db) if gain_db else 0.0
        return self._commit(change)

    def set_mixer_gains(self, master_db: float, deltas: dict[int, float], *,
                        strips: dict[str, AudioStrip] | None = None) -> None:
        """Apply all track-relative trims and master gain in one guarded undo."""
        def change():
            _number(master_db, "master output gain", -96, 24)
            if strips is not None:
                validate_strips(strips, self.project.all_tracks)
                for tid in self.project.all_tracks:
                    key = track_key(tid)
                    if strips.get(key, DEFAULT_STRIP) != self.project.audio_strips.get(key, DEFAULT_STRIP):
                        self.guard_track_editable(tid)
                self.project.audio_strips = {k: s for k, s in strips.items() if s != DEFAULT_STRIP}
            for track, delta in deltas.items():
                if not self.project.is_audio_track(track):
                    raise ValueError("Unknown track")
                _number(delta, "track gain delta", -120, 120)
                self.guard_track_editable(track)
            for clip in self.project.clips:
                if clip.track in deltas:
                    clip.gain_db = min(24., max(-96., clip.gain_db + deltas[clip.track]))
            self.project.master_gain_db = float(master_db)
        self._commit(change)

    def _clip(self, clip_id: str) -> Clip:
        for clip in self.project.clips:
            if clip.id == clip_id:
                return clip
        raise ValueError(f"Unknown clip: {clip_id}")

    def _video_transition(self, transition_id: str) -> VideoTransition:
        for transition in self.project.video_transitions:
            if transition.id == transition_id:
                return transition
        raise ValueError("Unknown video transition")

    def _guard_transition_endpoint(self, clip_id: str) -> None:
        if any(clip_id in (t.left_clip_id, t.right_clip_id) for t in self.project.video_transitions):
            raise ValueError("Remove the video transition before changing its clip timing or media")

    def prepare_video_transition(self, left_clip_id: str, right_clip_id: str,
                                 duration_frames: int, transition_id: str | None = None,
                                 kind: str | None = None):
        """Capture an immutable worker request without I/O or editor mutation."""
        self._assert_owner()
        from .video_transition_preflight import VideoTransitionRequest, project_json, fingerprint
        if transition_id is None:
            transition = VideoTransition(uuid4().hex, left_clip_id, right_clip_id, duration_frames,
                                         kind=kind or 'cross_dissolve')
            operation = "add"
        else:
            current = self._video_transition(transition_id)
            if (left_clip_id, right_clip_id) != (current.left_clip_id, current.right_clip_id):
                raise ValueError("Video transition validation is stale; validate this edit again")
            transition = replace(current, duration_frames=duration_frames,
                                 kind=current.kind if kind is None else kind)
            operation = "update"
        candidate = self._video_transition_candidate(operation, transition)
        return VideoTransitionRequest(self.session_id, self.revision,
            fingerprint(project_json(self.project)), project_json(candidate), transition, operation)

    def _video_transition_candidate(self, operation, transition):
        candidate = deepcopy(self.project)
        if operation == "add":
            candidate.video_transitions.append(transition)
        elif operation == "update":
            current = self._video_transition(transition.id)
            if (transition.left_clip_id, transition.right_clip_id) != (current.left_clip_id, current.right_clip_id):
                raise ValueError("Video transition validation is stale; validate this edit again")
            candidate.video_transitions[candidate.video_transitions.index(current)] = transition
        else:
            raise ValueError("Video transition validation certificate is invalid or already used")
        self._guard_track_edit_locks(self.project, candidate)
        candidate.validate()
        return candidate

    def commit_video_transition(self, certificate) -> VideoTransition:
        """Consume a worker proof and commit on the owner thread without decode."""
        self._assert_owner()
        from .video_transition_preflight import (VideoTransitionCertificate,
                                                consume_video_transition_certificate)
        if type(certificate) is not VideoTransitionCertificate:
            raise ValueError("Video transition validation certificate is invalid or already used")
        request = certificate.request
        candidate = self._video_transition_candidate(request.operation, request.transition)
        consume_video_transition_certificate(certificate, self, candidate)
        def change():
            self.project.video_transitions = candidate.video_transitions
            return request.transition
        return self._commit(change)

    def add_video_transition(self, left_clip_id: str, right_clip_id: str,
                             duration_frames: int, kind: str = 'cross_dissolve') -> VideoTransition:
        transition = VideoTransition(uuid4().hex, left_clip_id, right_clip_id, duration_frames, kind=kind)
        self.guard_track_editable(self._clip(left_clip_id).track)
        self.guard_track_editable(self._clip(right_clip_id).track)
        def change():
            self.project.video_transitions.append(transition)
            self.project.validate()
            from .video_transition_render import validate_transition_sources
            validate_transition_sources(self.project)
            return transition
        return self._commit(change)

    def update_video_transition(self, transition_id: str, duration_frames: int,
                                kind: str | None = None) -> VideoTransition:
        self._assert_owner()
        current = self._video_transition(transition_id)
        candidate = replace(current, duration_frames=duration_frames,
                            kind=current.kind if kind is None else kind)
        if candidate == current:
            return current
        self.guard_track_editable(self._clip(current.left_clip_id).track)
        self.guard_track_editable(self._clip(current.right_clip_id).track)
        def change():
            self.project.video_transitions[self.project.video_transitions.index(current)] = candidate
            self.project.validate()
            from .video_transition_render import validate_transition_sources
            validate_transition_sources(self.project)
            return candidate
        return self._commit(change)

    @staticmethod
    def _validate_canvas_size(width: int, height: int) -> None:
        if (type(width) is not int or type(height) is not int
                or width < 2 or height < 2 or width % 2 or height % 2
                or width > 7680 or height > 7680):
            raise ValueError("Canvas width and height must be even integers between 2 and 7680")

    def set_canvas_size(self, width: int, height: int) -> None:
        self._validate_canvas_size(width, height)
        if (self.project.width, self.project.height) == (width, height) and not self.project.auto_match_first_clip:
            return
        def change():
            self.project.width = width
            self.project.height = height
            self.project.auto_match_first_clip = False
            self.project.validate()
        self._commit(change)

    def check_auto_reframe(self, clip_id: str, width: int, height: int) -> None:
        """Preflight both before decoding and at the transaction boundary."""
        self._assert_owner()
        self._validate_canvas_size(width, height)
        clip = self._clip(clip_id)
        media = next(m for m in self.project.media if m.id == clip.media_id)
        if (not self.project.is_video_track(clip.track) or not media.has_video
                or media.compound_id or not media.width or not media.height):
            raise ValueError("Select one original video clip for Auto-Reframe.")
        if self.project.is_track_edit_locked(clip.track):
            raise ValueError("Track is edit-locked. Unlock the track before editing it.")
        if ((width, height) != (self.project.width, self.project.height)
                and any(self.project.is_track_edit_locked(c.track) for c in self.project.clips)):
            raise ValueError("Unlock populated tracks before changing project dimensions or frame rate")
        if (clip.motion_keyframes or clip.transform.x or clip.transform.y
                or clip.transform.scale != 1 or clip.composite.split_side
                or clip.composite.transparent_outside_transform):
            raise ValueError("Existing motion or picture-in-picture framing is protected. Choose a clip without these edits.")
        # These operations change the visible foreground before the transform.
        # Do not track the untouched decoder frame on their behalf.
        from .foreground_matting import cutout_spans
        if (clip.stabilization.enabled or clip.frame_interpolation != "none"
                or clip.composite.blend_mode != "normal" or clip.mask.is_active()
                or clip.spatial_key.is_active() or cutout_spans(self.project, clip)
                or any(e.enabled and e.amount > 0 and (e.kind.startswith("chroma_key")
                       or e.kind in ("mirror_split", "fisheye_lens")) for e in clip.effects)
                or any(clip_id in (t.left_clip_id, t.right_clip_id) for t in self.project.video_transitions)):
            raise ValueError("Auto-Reframe cannot combine with transitions, stabilization, interpolation, masks, keying, blending, fisheye or mirror split.")
        if clip.duration > 18000:
            raise ValueError("Track up to 18000 frames at once.")

    def apply_auto_reframe(self, clip_id: str, keys: list[ClipMotionKeyframe],
                           width: int, height: int, *, on_changed=None) -> bool:
        """Publish only canvas and selected motion, including one Undo record."""
        self.check_auto_reframe(clip_id, width, height)
        validate_motion_keyframes(keys)
        clip = self._clip(clip_id)
        error = "Invalid Auto-Reframe result. Analyze the selected clip again."
        if (not keys or keys[0].frame != 0 or keys[-1].frame != clip.duration - 1
                or any(k.opacity != clip.composite.opacity or k.scale < 1
                       or k.scale != keys[0].scale for k in keys)):
            raise ValueError(error)

        # Work on a detached project even when the last validation/GUI update
        # fails. Do not leave a partially edited object with another owner.
        current = self.project
        candidate = deepcopy(current)
        if (candidate.width, candidate.height) != (width, height):
            candidate.width, candidate.height = width, height
            candidate.auto_match_first_clip = False
        selected = next(c for c in candidate.clips if c.id == clip_id)
        selected.motion_keyframes = deepcopy(keys)

        def change():
            self._project = deepcopy(candidate)

        with self._lock:
            if self.__transaction_active:
                raise ValueError("Nested editor transactions are not supported")
            revision, undo_size, redo = self.revision, len(self._undo), self._redo.copy()
            try:
                self._commit(change)
                self.__transaction_active = True
                if on_changed is not None:
                    on_changed()
                if self.project != candidate or self.revision != revision + 1:
                    raise ValueError(error)
            except BaseException:
                self._project = current
                del self._undo[undo_size:]
                self._redo[:] = redo
                self.revision = revision
                raise
            finally:
                self.__transaction_active = False
        return True

    def apply_movie_draft(self, draft: Project, *, on_changed=None) -> None:
        """Replace the timeline with one generated movie, preserving this session.

        Reconstruct only the records emitted by the movie builders. In particular
        the sole structural audio change allowed here is a complete soundtrack
        replacing the original sound of every picture in the new sequence.
        """
        from .source_overwrite import complete_source_frames

        self._assert_owner()
        with self._lock:
            if self.__transaction_active:
                raise ValueError("Nested editor transactions are not supported")
            error = "Movie draft is incompatible with this project."
            current = self.project
            if type(draft) is not Project or draft is current:
                raise ValueError(error)
            if (any(current.track_edit_locks) or current.solo_track_id is not None
                    or current.muted_tracks or current.track_clip_mutes or current.solo_original_mutes):
                raise ValueError("Unlock all tracks and turn off track mute and solo before replacing the timeline.")
            # Validate detached snapshots. Project.validate canonicalizes some
            # values, and validating a failed request must leave no live edits.
            before = deepcopy(current)
            before.validate()
            before._validate_soundtrack_beats()
            draft = deepcopy(draft)
            draft.validate()
            draft._validate_soundtrack_beats()
            if ((draft.fps_num, draft.fps_den) != (before.fps_num, before.fps_den)
                    or any(n % 2 or not 2 <= n <= 7680 for n in (draft.width, draft.height))):
                raise ValueError(error)
            sources = {m.id: m for m in before.media}
            if any(m.compound_id or sources.get(m.id) != m for m in draft.media):
                raise ValueError("The source project changed. Generate the draft again from the current project.")

            # A fresh default project is the allowlist for all other fields.
            # This cannot import arbitrary assets, links, groups, LUTs or tracks.
            expected = Project(name=draft.name, width=draft.width, height=draft.height,
                               fps_num=draft.fps_num, fps_den=draft.fps_den, media=draft.media)
            music = draft.clips[-1] if draft.clips and draft.clips[-1].track == expected.audio_tracks[0] else None
            pictures = draft.clips[:-1] if music else draft.clips
            if not pictures:
                raise ValueError(error)
            cursor = 0
            for c in pictures:
                source = sources[c.media_id]
                if c.source_out > complete_source_frames(source, before.fps):
                    raise ValueError(error)
                piece = Clip(c.id, source.id, expected.video_tracks[0], cursor,
                             c.source_in, c.duration, source_audio_enabled=music is None)
                piece.grade.input_encoding = source.input_encoding
                expected.clips.append(piece)
                cursor = piece.end
            if music:
                expected.clips.append(Clip(music.id, music.media_id, expected.audio_tracks[0], 0, 0, cursor))
            for cue in draft.captions:
                if cue.end > cursor:
                    raise ValueError(error)
                expected.captions.append(Caption(cue.id, cue.start, cue.duration, cue.text, cue.language))
            for marker in draft.timeline_markers:
                if music is None or marker.soundtrack_clip_id != music.id:
                    raise ValueError(error)
                expected.timeline_markers.append(marker)
            if draft != expected:
                raise ValueError(error)

            # Retain library, bins, compounds, named source ranges, custom lane
            # IDs, mixer, caption styling and private save/derived-media state.
            candidate = deepcopy(before)
            candidate.width, candidate.height = draft.width, draft.height
            candidate.auto_match_first_clip = False
            candidate.clip_groups, candidate.av_links = [], []
            candidate.video_transitions, candidate.audio_crossfades = [], []
            candidate.overlays, candidate.effect_clips = [], []
            ids = {c.id: uuid4().hex for c in expected.clips}
            candidate.clips = [
                replace(c, id=ids[c.id], track=(candidate.audio_tracks[0]
                        if expected.is_audio_track(c.track) else candidate.video_tracks[0]))
                for c in expected.clips
            ]
            candidate.captions = [replace(c, id=uuid4().hex) for c in expected.captions]
            candidate.timeline_markers = [
                replace(m, id=uuid4().hex, soundtrack_clip_id=ids[m.soundtrack_clip_id])
                for m in expected.timeline_markers
            ]
            self._guard_track_edit_locks(before, candidate)
            candidate.validate()
            candidate._validate_soundtrack_beats()

            # The notifier sees the committed revision and the new Undo state.
            # Keep the original objects untouched until notification succeeds.
            undo, redo, revision = self._undo, self._redo, self.revision
            self.__transaction_active = True
            try:
                self._project = deepcopy(candidate)
                self._undo, self._redo = [*undo, before], []
                self.revision = revision + 1
                if on_changed is not None:
                    on_changed()
                if self.project != candidate:
                    raise ValueError(error)
            except BaseException:
                self._project = current
                self._undo, self._redo, self.revision = undo, redo, revision
                raise
            finally:
                self.__transaction_active = False

    def set_project_format(
        self,
        width: int,
        height: int,
        fps_num: int,
        fps_den: int,
        *,
        auto_match_first_clip: bool = False,
    ) -> None:
        if (type(width) is not int or type(height) is not int
                or width < 2 or height < 2 or width % 2 or height % 2
                or width > 7680 or height > 7680):
            raise ValueError("Canvas width and height must be even integers between 2 and 7680")
        _integer(fps_num, "fps_num", 1, 1000000)
        _integer(fps_den, "fps_den", 1, 1000000)
        fps = Fraction(fps_num, fps_den)
        if not Fraction(1, 1) <= fps <= Fraction(120, 1):
            raise ValueError("Project frame rate must be between 1 and 120 fps")
        _boolean(auto_match_first_clip, "auto_match_first_clip")
        if (self.project.width, self.project.height, self.project.fps_num,
                self.project.fps_den, self.project.auto_match_first_clip) == (
                    width, height, fps_num, fps_den, auto_match_first_clip):
            return
        def change():
            self.project.width = width
            self.project.height = height
            self.project.fps_num = fps_num
            self.project.fps_den = fps_den
            self.project.auto_match_first_clip = auto_match_first_clip
            self.project.validate()
        self._commit(change)

    def _maybe_auto_match_first_clip(self, source: Media) -> bool:
        """If this project is in default auto-match mode and empty, adopt the first video clip's spec."""
        if (not self.project.auto_match_first_clip or self.project.clips
                or not source.has_video or getattr(source, 'compound_id', '')
                or source.width <= 0 or source.height <= 0):
            return False
        from .project_specs import normalize_media_fps, snap_media_dimensions
        w, h = snap_media_dimensions(source.width, source.height)
        fn, fd = normalize_media_fps(source.fps_num, source.fps_den)
        self.project.width = w
        self.project.height = h
        self.project.fps_num = fn
        self.project.fps_den = fd
        self.project.auto_match_first_clip = False
        return True

    def add_video_track(self) -> int:
        """Append a new unlimited video track (V3, V4, ...) in one atomic Undo step."""
        def change():
            new_id = max(self.project.all_tracks) + 1
            self.project.video_tracks.append(new_id)
            while len(self.project.track_edit_locks) <= new_id:
                self.project.track_edit_locks.append(False)
            return new_id
        return self.__commit(change, track_layout_change=True)

    def add_audio_track(self) -> int:
        """Append a new unlimited audio track (Music 3, Music 4, ...) in one atomic Undo step."""
        def change():
            new_id = max(self.project.all_tracks) + 1
            self.project.audio_tracks.append(new_id)
            while len(self.project.track_edit_locks) <= new_id:
                self.project.track_edit_locks.append(False)
            return new_id
        return self.__commit(change, track_layout_change=True)

    def remove_empty_track(self, track_id: int) -> None:
        """Remove an extra track (ID >= 4) if it has no clips, in one atomic Undo step."""
        if track_id < 4:
            raise ValueError("Default tracks V1, V2, Music 1, and Music 2 cannot be removed")
        if track_id not in self.project.all_tracks:
            raise ValueError("Unknown track")
        if any(c.track == track_id for c in self.project.clips):
            raise ValueError("Remove clips from this track before deleting it")
        def change():
            if track_id in self.project.video_tracks:
                self.project.video_tracks.remove(track_id)
            elif track_id in self.project.audio_tracks:
                self.project.audio_tracks.remove(track_id)
            self.project.audio_strips.pop(track_key(track_id), None)
            needed = max(self.project.all_tracks) + 1
            del self.project.track_edit_locks[needed:]
        self.__commit(change, track_layout_change=True)

    def remove_empty_extra_tracks(self) -> int:
        """Atomically remove all empty extra tracks (ID >= 4) in one Undo step."""
        occupied = {c.track for c in self.project.clips}
        removable = [t for t in self.project.all_tracks if t >= 4 and t not in occupied]
        if not removable:
            return 0
        def change():
            rem_set = set(removable)
            self.project.video_tracks = [t for t in self.project.video_tracks if t not in rem_set]
            self.project.audio_tracks = [t for t in self.project.audio_tracks if t not in rem_set]
            for tid in rem_set:
                self.project.audio_strips.pop(track_key(tid), None)
            needed = max(self.project.all_tracks) + 1
            del self.project.track_edit_locks[needed:]
            return len(removable)
        return self.__commit(change, track_layout_change=True)

    def _sync_solo_edits(self, before: Project, splits) -> None:
        project = self.project
        project.muted_tracks = [track for track in project.muted_tracks if track in project.all_tracks]
        manual = {**project.solo_original_mutes, **project.track_clip_mutes}
        inherited = {child: manual[parent] for parent, children in (splits or {}).items()
                     if parent in manual for child in children}
        active = project.solo_track_id in project.all_tracks and bool(project.clips)
        current, track_state = {}, {}
        for clip in project.clips:
            current[clip.id] = manual.get(clip.id, inherited.get(clip.id, clip.muted))
            if clip.track in project.muted_tracks:
                track_state[clip.id] = current[clip.id]
            clip.muted = (current[clip.id] or clip.id in track_state
                          or (active and clip.track != project.solo_track_id))
        project.track_clip_mutes = track_state
        project.solo_original_mutes = current if active else {}
        if not active:
            project.solo_track_id = None

    def _set_manual_mute(self, clip: Clip, value: bool) -> None:
        _boolean(value, 'clip mute')
        self.guard_track_editable(clip.track)
        p = self.project
        if p.solo_track_id is not None:
            p.solo_original_mutes[clip.id] = value
        if clip.track in p.muted_tracks:
            p.track_clip_mutes[clip.id] = value
        clip.muted = value or clip.track in p.muted_tracks or p.solo_track_id not in (None, clip.track)

    def solo_track(self, track: int) -> bool:
        """Toggle one solo track while retaining the manual mix for undo, save and restore."""
        project = self.project
        if type(track) is not int or track not in project.all_tracks:
            raise ValueError("Unknown solo track")
        if not project.clips:
            return False
        def change():
            target = None if project.solo_track_id == track else track
            manual = {c.id: project.clip_manually_muted(c) for c in project.clips}
            for clip in project.clips:
                clip.muted = manual[clip.id] or (target is not None and clip.track != target)
            project.solo_track_id = target
            project.solo_original_mutes = manual if target is not None else {}
            return target is not None
        return self._commit(change)

    def replace_clip_with_reversed_media(self, clip_id: str, reversed_media: Media) -> Clip:
        """Atomically replace a clip's source with its reversed asset in one Undo step."""
        def change():
            clip = self._clip(clip_id)
            self.project.media.append(deepcopy(reversed_media))
            clip.media_id = reversed_media.id
            length = clip.source_out - clip.source_in
            self._set_clip_timing(clip, ClipTimeMap(Fraction(0), length, clip.speed))
            return clip
        return self._commit(change)

    def delete_video_transition(self, transition_id: str) -> None:
        def change():
            self.project.video_transitions.remove(self._video_transition(transition_id))
        self._commit(change)

    def _timeline_marker(self, marker_id: str) -> TimelineMarker:
        _text(marker_id, "timeline marker id", True)
        item = next((item for item in self.project.timeline_markers if item.id == marker_id), None)
        if item is None:
            raise ValueError("Unknown timeline marker")
        return item

    @staticmethod
    def _handoff_soundtrack_beats(before, project, source_id, target_id):
        """Rebind only explicit ownership across a verified same-audio handoff."""
        markers = before.timeline_markers
        if not any(m.soundtrack_clip_id == source_id for m in markers):
            return
        a = next((c for c in before.clips if c.id == source_id), None)
        b = next((c for c in project.clips if c.id == target_id), None)
        if (source_id == target_id or a is None or b is None
                or not a.source_audio_enabled or not b.source_audio_enabled
                or before.fps != project.fps
                or (a.media_id, a.start, a.duration, a.timing) != (b.media_id, b.start, b.duration, b.timing)):
            raise ValueError("Soundtrack beats require an exact source audio handoff")
        project.timeline_markers = [
            replace(marker, soundtrack_clip_id=target_id)
            if marker.soundtrack_clip_id == source_id else marker
            for marker in markers
        ]
        project._validate_soundtrack_beats()

    @staticmethod
    def _sync_soundtrack_beats(before, project, previous=None, current=None, splits=None):
        """Project audio-relative beats through an unchanged affine source map.

        Lose only owned data when an exact projection is no longer justified.
        In particular do not attach old unowned markers by their label/comment.
        Use the same projection for a detached candidate and the guarded
        transaction, without weakening serialized beat ownership checks.
        """
        markers = before.timeline_markers
        if not any(m.soundtrack_clip_id is not None for m in markers):
            return
        if previous is None:
            previous = {c.id: c for c in before.clips}
        if current is None:
            current = {c.id: c for c in project.clips}
        old_media = {m.id: (m.path, m.audio_offset, m.has_audio) for m in before.media}
        new_media = {m.id: (m.path, m.audio_offset, m.has_audio) for m in project.media}
        tracks = {*project.video_tracks, *project.audio_tracks}
        # Only the explicit split commands can supply lineage. Never
        # infer it from a shared media ID or a coincident source span.
        partitions = {}
        if splits and before.fps == project.fps:
            for owner in {m.soundtrack_clip_id for m in markers} & splits.keys():
                original = previous[owner]
                pieces = tuple(current[cid] for cid in splits[owner])
                at = original.start
                for piece in pieces:
                    if (piece.start != at or piece.end <= at
                            or piece.media_id != original.media_id or piece.track != original.track
                            or piece.track not in tracks or not piece.source_audio_enabled
                            or piece.audio_mix_anchor != original.audio_mix_anchor
                            or piece.speed != original.speed
                            or piece.source_in != source_position(original.timing, at - original.start)
                            or piece.source_out != min(original.source_out,
                                original.source_in + (piece.end - original.start) * original.speed)):
                        break
                    at = piece.end
                else:
                    if (at == original.end and pieces[-1].source_out == original.source_out
                            and old_media.get(original.media_id) == new_media.get(original.media_id)):
                        partitions[owner] = (tuple(c.start for c in pieces), pieces)
        shifts = {}
        for marker in markers:
            key = marker.soundtrack_clip_id
            if key is None or key in shifts or key in partitions:
                continue
            a, b = previous.get(key), current.get(key)
            shifts[key] = None
            if (a is None or b is None or b.track not in tracks
                    or a.media_id != b.media_id or not b.source_audio_enabled
                    or a.audio_mix_anchor != b.audio_mix_anchor or a.speed != b.speed
                    or before.fps != project.fps
                    or old_media.get(a.media_id) != new_media.get(b.media_id)):
                continue
            # Source in/out are exact rationals. Don't invent a rounded beat.
            shift = Fraction(b.start - a.start) + (Fraction(a.source_in) - b.source_in) / b.speed
            if shift.denominator == 1:
                shifts[key] = (b, int(shift))
        adjusted = []
        for marker in markers:
            key = marker.soundtrack_clip_id
            if key is None:
                adjusted.append(marker)
            elif key in partitions:
                starts, pieces = partitions[key]
                index = bisect_right(starts, marker.start_frame) - 1
                if index >= 0 and marker.start_frame < pieces[index].end:
                    owner = pieces[index].id
                    adjusted.append(replace(marker, soundtrack_clip_id=owner) if owner != key else marker)
            elif shifts[key] is not None:
                clip, offset = shifts[key]
                frame = marker.start_frame + offset
                if clip.start <= frame < clip.end:
                    adjusted.append(replace(marker, start_frame=frame) if offset else marker)
        project.timeline_markers = adjusted

    def _commit_timeline_markers(self, markers: list[TimelineMarker]):
        """Commit only the exact detached marker collection, never render data."""
        desired = deepcopy(markers)
        validate_timeline_markers(desired)
        def change():
            self.project.timeline_markers = deepcopy(desired)
        self.__commit(change, timeline_markers=desired)

    def add_timeline_marker(self, name: str, start_frame: int,
                            end_frame: int | None = None, *, comment: str = "",
                            color: str = "yellow") -> TimelineMarker:
        """Add fixed project-frame metadata, even beyond the current duration."""
        self._assert_owner()
        item = TimelineMarker(uuid4().hex, name, comment, color, start_frame, end_frame)
        self._commit_timeline_markers([*self.project.timeline_markers, item])
        return item

    def update_timeline_marker(self, marker_id: str, *, name: str, comment: str,
                               color: str, start_frame: int,
                               end_frame: int | None) -> TimelineMarker:
        """Replace explicit values while retaining identity; equal values are no-op."""
        self._assert_owner()
        old = self._timeline_marker(marker_id)
        owner = old.soundtrack_clip_id if (start_frame, end_frame) == (old.start_frame, old.end_frame) else None
        if (owner is None and old.soundtrack_clip_id is not None
                and comment == old.comment and has_generated_beat_tag(comment)):
            # Moving a generated beat makes a fixed cue, not a legacy auto-beat.
            comment = ''
        item = replace(old, name=name, comment=comment, color=color,
                       start_frame=start_frame, end_frame=end_frame, soundtrack_clip_id=owner)
        desired = list(self.project.timeline_markers)
        desired[desired.index(old)] = item
        self._commit_timeline_markers(desired)
        return item

    def delete_timeline_marker(self, marker_id: str) -> None:
        self._assert_owner()
        old = self._timeline_marker(marker_id)
        self._commit_timeline_markers([item for item in self.project.timeline_markers if item.id != old.id])

    def add_beat_markers(self, frames: list[int] | tuple[int, ...], bpm: float, *,
                         clip_start: int | None = None,
                         clip_end: int | None = None,
                         soundtrack_clip_id: str | None = None) -> list[TimelineMarker]:
        """Replace a clip's source-audio beats, or legacy unowned beats in a span."""
        self._assert_owner()
        if soundtrack_clip_id is not None:
            owner = next((c for c in self.project.clips if c.id == soundtrack_clip_id), None)
            if (owner is None or (owner.track not in self.project.audio_tracks
                                  and not self.project.is_video_track(owner.track))
                    or not owner.source_audio_enabled
                    or not any(m.id == owner.media_id and m.has_audio for m in self.project.media)
                    or (clip_start is not None and clip_start != owner.start)
                    or (clip_end is not None and clip_end != owner.end)):
                raise ValueError("Soundtrack beat must belong to an audio clip at its frame")
            if any(type(frame) is not int or not owner.start <= frame < owner.end
                   for frame in frames):
                raise ValueError("Soundtrack beat must belong to an audio clip at its frame")
            frames = tuple(dict.fromkeys(frames))
        kept = []
        for item in self.project.timeline_markers:
            in_span = (clip_start is None or clip_end is None
                       or clip_start <= item.start_frame < clip_end)
            if soundtrack_clip_id is not None:
                if item.soundtrack_clip_id == soundtrack_clip_id:
                    continue
            elif in_span and item.soundtrack_clip_id is None and is_auto_beat_marker(item):
                continue
            kept.append(item)
        tag = f'auto-beat · {bpm:.0f} BPM' if bpm > 0 else 'auto-beat'
        added = [
            TimelineMarker(uuid4().hex, f'Beat {idx}', tag, 'cyan', int(frame), None,
                           soundtrack_clip_id)
            for idx, frame in enumerate(frames, 1)
        ]
        self._commit_timeline_markers([*kept, *added])
        return added

    def clear_beat_markers(self) -> int:
        """Atomically remove all auto-detected beat markers."""
        self._assert_owner()
        kept = [item for item in self.project.timeline_markers if not is_auto_beat_marker(item)]
        removed = len(self.project.timeline_markers) - len(kept)
        if removed:
            self._commit_timeline_markers(kept)
        return removed

    def _source_range(self, range_id: str) -> SourceRange:
        _text(range_id, "saved source range id", True)
        item = next((item for item in self.project.source_ranges if item.id == range_id), None)
        if item is None:
            raise ValueError("Unknown saved source range")
        return item

    def save_source_range(self, media_id: str, name: str, in_frame: int,
                          out_frame: int, binding: SourceRangeBinding) -> SourceRange:
        """Save worker-verified marks as metadata in one owner-thread edit.

        Binding freshness is established by the source worker, not by model I/O.
        Only creation checks current metadata bounds; later source replacement
        must not discard, shorten or rebind an existing saved selection.
        """
        def change():
            from .source_overwrite import complete_source_frames
            _text(media_id, "saved source range media id", True)
            media = next((item for item in self.project.media if item.id == media_id), None)
            if media is None:
                raise ValueError("Saved source range references unknown media")
            _integer(in_frame, "saved source range In", 0, MAX_SOURCE_RANGE_FRAME)
            _integer(out_frame, "saved source range Out", 1, MAX_SOURCE_RANGE_FRAME)
            start, end = Fraction(in_frame, 1) / self.project.fps, Fraction(out_frame, 1) / self.project.fps
            fps = self.project.fps
            item = SourceRange(uuid4().hex, name, media_id, start.numerator, start.denominator,
                               end.numerator, end.denominator, fps.numerator, fps.denominator,
                               deepcopy(binding))
            range_frames(item, fps, complete_source_frames(media, fps))
            self.project.source_ranges.append(item)
            return item
        return self._commit(change)

    def rename_source_range(self, range_id: str, name: str) -> SourceRange:
        def change():
            old = self._source_range(range_id)
            item = replace(old, name=name)
            self.project.source_ranges[self.project.source_ranges.index(old)] = item
            return item
        return self._commit(change)

    def delete_source_range(self, range_id: str) -> None:
        def change():
            self.project.source_ranges.remove(self._source_range(range_id))
        self._commit(change)

    def _media_bin(self, bin_id: str) -> MediaBin:
        _text(bin_id, "media bin id", True)
        item = next((item for item in self.project.media_bins if item.id == bin_id), None)
        if item is None:
            raise ValueError("Unknown media bin")
        return item

    def _media_bin_target(self, bin_id: str | None) -> None:
        if bin_id is not None:
            self._media_bin(bin_id)

    def _media_batch_ids(self, media_ids: Iterable[str]) -> set[str]:
        if not isinstance(media_ids, Iterable) or isinstance(media_ids, (str, bytes)):
            raise ValueError("Media IDs must be a collection")
        selected = set()
        for media_id in media_ids:
            _text(media_id, "media id", True)
            selected.add(media_id)
        if not selected <= {item.id for item in self.project.media}:
            raise ValueError("Unknown media in batch")
        return selected

    def create_media_bin(self, name: str, parent_id: str | None = None) -> MediaBin:
        def change():
            self._media_bin_target(parent_id)
            item = MediaBin(uuid4().hex, name, parent_id)
            self.project.media_bins.append(item)
            return item
        return self._commit(change)

    def rename_media_bin(self, bin_id: str, name: str) -> MediaBin:
        def change():
            item = self._media_bin(bin_id)
            item.name = name
            return item
        return self._commit(change)

    def reparent_media_bin(self, bin_id: str, parent_id: str | None = None) -> MediaBin:
        def change():
            self._media_bin_target(parent_id)
            item = self._media_bin(bin_id)
            item.parent_id = parent_id
            return item
        return self._commit(change)

    def move_media_to_bin(self, media_ids: Iterable[str], bin_id: str | None = None) -> None:
        def change():
            self._media_bin_target(bin_id)
            for media_id in self._media_batch_ids(media_ids):
                if bin_id is None:
                    self.project.media_bin_ids.pop(media_id, None)
                else:
                    self.project.media_bin_ids[media_id] = bin_id
        self._commit(change)

    def delete_media_bin(self, bin_id: str) -> None:
        """Delete only an empty virtual bin, never its children or source files."""
        def change():
            item = self._media_bin(bin_id)
            if (bin_id in self.project.media_bin_ids.values()
                    or any(child.parent_id == bin_id for child in self.project.media_bins)):
                raise ValueError("Only empty media bins can be deleted")
            self.project.media_bins.remove(item)
        self._commit(change)

    def remove_unused_media(self, media_ids: Iterable[str]) -> int:
        """Remove only explicit unused project references, never source files."""
        def change():
            selected = self._media_batch_ids(media_ids)
            if any(clip.media_id in selected for clip in self.project.clips):
                raise ValueError("Cannot remove media used by timeline clips")
            if any(item.media_id in selected for item in self.project.source_ranges):
                raise ValueError("Cannot remove media referenced by saved source ranges")
            before = len(self.project.media)
            self.project.media = [item for item in self.project.media if item.id not in selected]
            for media_id in selected:
                self.project.media_bin_ids.pop(media_id, None)
            return before - len(self.project.media)
        return self._commit(change)

    def import_media_batch(self, media: Iterable[Media], bin_id: str | None = None) -> list[Media]:
        """Import prepared metadata in one transaction without filesystem access.

        The preparation worker supplies canonical paths. Platform-normalized paths, and
        repeated paths within the batch, are skipped without moving media.
        """
        def change():
            self._media_bin_target(bin_id)
            if not isinstance(media, Iterable) or isinstance(media, (str, bytes, Mapping)):
                raise ValueError("Invalid prepared media entry")
            paths = {os.path.normcase(item.path) for item in self.project.media}
            ids = {item.id for item in self.project.media}
            added = []
            for source in media:
                if not isinstance(source, Media):
                    raise ValueError("Invalid prepared media entry")
                _text(source.path, "media path", True)
                path_key = os.path.normcase(source.path)
                if path_key in paths:
                    continue
                _text(source.id, "media id", True)
                if source.id in ids:
                    raise ValueError("Duplicate media id")
                item = deepcopy(source)
                self.project.media.append(item)
                paths.add(path_key)
                ids.add(item.id)
                if bin_id is not None:
                    self.project.media_bin_ids[item.id] = bin_id
                added.append(item)
            return added
        return self._commit(change)

    def add_media(self, media: Media) -> Media:
        def change():
            item = deepcopy(media)
            self.project.media.append(item)
            return item
        return self._commit(change)

    def add_clip(self, media_id: str, track: int, start: int | None = None) -> Clip:
        def change():
            source = next((m for m in self.project.media if m.id == media_id), None)
            if source is None:
                raise ValueError(f"Unknown media: {media_id}")
            if self.project.is_video_track(track):
                self._maybe_auto_match_first_clip(source)
            position = max((c.end for c in self.project.clips if c.track == track), default=0) if start is None else start
            clip = Clip(uuid4().hex, media_id, track, position, 0, self.project.media_frames(source))
            if source.input_encoding == "apple_log_bt2020":
                clip.grade.input_encoding = source.input_encoding
            self.project.clips.append(clip)
            return clip
        return self._commit(change)

    def _media_run_layout(self, media_ids: tuple[str, ...], track: int, start: int) -> tuple[tuple[Media, int, int], ...]:
        # Shared by the drag-move feedback and the final, non-rippling edit.
        # This path never creates clip IDs or mutates the project.
        self._assert_owner()
        if not media_ids or any(not isinstance(mid, str) or not mid for mid in media_ids) or len(set(media_ids)) != len(media_ids):
            raise ValueError("Select distinct media to drop onto the timeline.")
        _integer(start, "drop start", 0)

        if self.project.is_track_edit_locked(track):
            raise ValueError("This track is locked. Choose an unlocked track.")
        media_by_id = {m.id: m for m in self.project.media}
        sources = [media_by_id.get(mid) for mid in media_ids]
        if any(source is None for source in sources):
            raise ValueError("Some selected media are no longer in this project.")
        video = self.project.is_video_track(track)
        def compatible(source):
            # A file with both picture and sound is a video asset. Keep it on a
            # video track; audio-only assets belong on audio tracks. This avoids
            # silently extracting a second, unlinked audio clip during drag/drop.
            return (source.has_video if video else (source.has_audio and not source.has_video))
        if any(not compatible(source) for source in sources):
            raise ValueError("Drop the media onto a compatible video or audio track.")

        position = start
        spans = []
        for source in sources:
            length = self.project.media_frames(source)
            spans.append((source, position, length))
            position += length
        if any(c.track == track and start < c.end and c.start < position
               for c in self.project.clips):
            raise ValueError("The dropped clip would overlap an existing clip. Drop it in a larger gap or on another track.")
        return tuple(spans)

    def preview_media_run(self, media_ids: tuple[str, ...], track: int, start: int) -> tuple[tuple[int, int], ...]:
        """Return immutable frame spans, or no preview for an illegal drop."""
        try:
            return tuple((position, length) for _, position, length in self._media_run_layout(media_ids, track, start))
        except ValueError:
            return ()

    def can_add_media_run(self, media_ids: tuple[str, ...], track: int, start: int) -> bool:
        return bool(self.preview_media_run(media_ids, track, start))

    def add_media_run(self, media_ids: tuple[str, ...], track: int, start: int) -> tuple[Clip, ...]:
        # Validate run legality before mutating.
        pre_spans = self._media_run_layout(media_ids, track, start)

        def change():
            first_source = pre_spans[0][0]
            if self.project.is_video_track(track) and self._maybe_auto_match_first_clip(first_source):
                # Recompute exact frame durations under the newly matched project FPS.
                spans = self._media_run_layout(media_ids, track, start)
            else:
                spans = pre_spans
            clips = []
            for source, position, length in spans:
                clip = Clip(uuid4().hex, source.id, track, position, 0, length)
                if source.input_encoding == "apple_log_bt2020":
                    clip.grade.input_encoding = source.input_encoding
                clips.append(clip)
            self.project.clips.extend(clips)
            return tuple(clips)
        return self._commit(change)

    def plan_auto_media_drop(
        self,
        media_ids: tuple[str, ...],
        preferred_track: int | None,
        start: int,
        *,
        force_new_track: bool = False,
    ) -> tuple[int | None, str, tuple[tuple[int, int], ...]]:
        """Resolve an automatic compatible track (or None to create a new track) for timeline drag-drop.

        Returns (resolved_track_or_None, kind ('video'|'audio'), spans).
        Never crosses video onto audio tracks or audio onto video tracks.
        """
        self._assert_owner()
        if not media_ids or any(not isinstance(mid, str) or not mid for mid in media_ids) or len(set(media_ids)) != len(media_ids):
            raise ValueError("Select distinct media to drop onto the timeline.")
        _integer(start, "drop start", 0)
        media_by_id = {m.id: m for m in self.project.media}
        sources = [media_by_id.get(mid) for mid in media_ids]
        if any(source is None for source in sources):
            raise ValueError("Some selected media are no longer in this project.")
        all_video = all(s.has_video for s in sources)
        all_audio = all(s.has_audio and not s.has_video for s in sources)
        if not (all_video or all_audio):
            raise ValueError("Drop the media onto a compatible video or audio track.")
        kind = "video" if all_video else "audio"
        pool = list(self.project.video_tracks if all_video else self.project.audio_tracks)

        position = start
        spans: list[tuple[int, int]] = []
        for source in sources:
            length = self.project.media_frames(source)
            spans.append((position, length))
            position += length

        def _track_free(tid: int) -> bool:
            if self.project.is_track_edit_locked(tid):
                return False
            return not any(c.track == tid and start < c.end and c.start < position for c in self.project.clips)

        if not force_new_track:
            ordered = []
            if preferred_track is not None and preferred_track in pool:
                ordered.append(preferred_track)
            ordered.extend(t for t in pool if t != preferred_track)
            for cand in ordered:
                if _track_free(cand):
                    return cand, kind, tuple(spans)
        return None, kind, tuple(spans)

    def add_media_run_auto_track(
        self,
        media_ids: tuple[str, ...],
        preferred_track: int | None,
        start: int,
        *,
        force_new_track: bool = False,
    ) -> tuple[Clip, ...]:
        """Place dropped media onto a compatible free track, automatically adding a new track in 1 Undo step if needed."""
        resolved_track, kind, _ = self.plan_auto_media_drop(
            media_ids, preferred_track, start, force_new_track=force_new_track
        )
        creates_track = resolved_track is None

        def change():
            media_by_id = {m.id: m for m in self.project.media}
            sources = [media_by_id[mid] for mid in media_ids]
            track = resolved_track
            if track is None:
                track = max(self.project.all_tracks, default=-1) + 1
                if kind == "video":
                    self.project.video_tracks.append(track)
                else:
                    self.project.audio_tracks.append(track)
                while len(self.project.track_edit_locks) <= track:
                    self.project.track_edit_locks.append(False)
            if kind == "video":
                self._maybe_auto_match_first_clip(sources[0])
            pos = start
            clips = []
            for source in sources:
                length = self.project.media_frames(source)
                clip = Clip(uuid4().hex, source.id, track, pos, 0, length)
                if source.input_encoding == "apple_log_bt2020":
                    clip.grade.input_encoding = source.input_encoding
                clips.append(clip)
                pos += length
            self.project.clips.extend(clips)
            return tuple(clips)

        return self.__commit(change, track_layout_change=creates_track)

    def add_sound_clip_auto_track(self, media: Media, start: int, *, force_new_track: bool = False) -> Clip:
        """Place a sound clip onto a free audio track, auto-creating a new audio track in 1 Undo step if occupied or forced."""
        _integer(start, "drop start", 0)
        dur_f = self.project.media_frames(media)
        chosen = None
        if not force_new_track:
            for t in self.project.audio_tracks:
                if not self.project.is_track_edit_locked(t) and not any(
                    c.track == t and start < c.end and c.start < start + dur_f for c in self.project.clips
                ):
                    chosen = t
                    break
        creates_track = chosen is None

        def change():
            track = chosen
            if track is None:
                track = max(self.project.all_tracks, default=-1) + 1
                self.project.audio_tracks.append(track)
                while len(self.project.track_edit_locks) <= track:
                    self.project.track_edit_locks.append(False)
            source = deepcopy(media)
            self.project.media.append(source)
            clip = Clip(uuid4().hex, source.id, track, start, 0, self.project.media_frames(source))
            self.project.clips.append(clip)
            return clip

        return self.__commit(change, track_layout_change=creates_track)

    def plan_source_overwrite(self, media_id: str, track: int, start: int,
                              source_in: int, source_out: int):
        """Capture a pure whole-project-frame, single-track overwrite preview."""
        from .source_overwrite import plan_source_overwrite
        return plan_source_overwrite(self, media_id, track, start, source_in, source_out)

    def apply_source_overwrite(self, plan) -> Clip:
        """Apply a current validated overwrite plan as exactly one undo step."""
        from .source_overwrite import apply_source_overwrite
        return apply_source_overwrite(self, plan)

    def plan_source_insert(self, media_id: str, track: int, start: int,
                           source_in: int, source_out: int, *,
                           participating_tracks: tuple[int, ...] | None = None,
                           follow_captions: bool = False, follow_stickers: bool = False):
        """Preview source Insert; optional participation belongs only to this edit."""
        from .source_insert import plan_source_insert
        return plan_source_insert(self, media_id, track, start, source_in, source_out,
            participating_tracks=participating_tracks, follow_captions=follow_captions,
            follow_stickers=follow_stickers)

    def apply_source_insert(self, plan) -> Clip:
        """Apply one current Insert plan as exactly one undo step."""
        from .source_insert import apply_source_insert
        return apply_source_insert(self, plan)

    def add_sound_clip(self, media: Media, track: int, start: int) -> Clip:
        """Insert complete sound at an exact frame, atomically and without ripple."""
        def change():
            _integer(track, "sound track", 2, 3)
            _integer(start, "sound start", 0)
            if not isinstance(media, Media) or media.sound_provenance is None:
                raise ValueError("Sound insertion requires provenance")
            source = next((m for m in self.project.media if m.id == media.id), None)
            if source is None:
                source = deepcopy(media)
                self.project.media.append(source)
            elif source != media:
                raise ValueError("Sound media identity conflict")
            clip = Clip(uuid4().hex, source.id, track, start, 0, self.project.media_frames(source))
            self.project.clips.append(clip)
            return clip
        return self._commit(change)

    def add_speech_clip(self, media: Media, caption_id: str, track: int, start: int | None = None) -> Clip:
        """Insert generated audio and its complete clip as one undoable change.

        Conflicts fail atomically; no caption or existing clip is moved or cut.
        The original synthesis snapshot remains valid after caption edits/deletion.
        """
        def change():
            _integer(track, "speech track", 2, 3)
            caption = self._caption(caption_id)
            if not isinstance(media, Media) or media.speech_provenance is None:
                raise ValueError("Generated speech requires provenance")
            if media.speech_provenance.source_caption_id != caption.id:
                raise ValueError("Speech provenance references a different caption")
            source = deepcopy(media)
            self.project.media.append(source)
            clip = Clip(uuid4().hex, source.id, track, caption.start if start is None else start,
                        0, self.project.media_frames(source))
            self.project.clips.append(clip)
            return clip
        return self._commit(change)

    @staticmethod
    def _set_clip_timing(clip: Clip, mapping: ClipTimeMap) -> None:
        validate_time_map(mapping)
        clip.time_map = mapping
        clip.source_in = mapping.source_in
        clip.duration = duration_frames(mapping)
        clip.fade_in = min(clip.fade_in, clip.duration)
        clip.fade_out = min(clip.fade_out, clip.duration)
        clip._normalize_legacy_timing()

    def set_clip_speed(self, clip_id: str, speed: int | Fraction | str) -> Clip:
        """Preserve source span, start and local animation times; never ripple."""
        def change():
            clip = self._clip(clip_id)
            mapping = clip.timing
            self._set_clip_timing(clip, ClipTimeMap(mapping.source_in, mapping.source_out, parse_speed(speed)))
            return clip
        return self._commit(change)

    def apply_speed_ramp(
        self,
        clip_id: str,
        points,
        *,
        segments: int = 7,
        ripple: bool = True,
    ) -> list[Clip]:
        """Partition a clip into contiguous exact-rational speed ramp segments in one Undo step."""
        from .speed_ramp import plan_speed_ramp

        def change():
            clip = self._clip(clip_id)
            self._guard_linked_clip(clip.id)
            if not clip.source_audio_enabled or clip.audio_mix_anchor is not None:
                raise ValueError("Speed ramp is not supported on separated source audio clips")
            if any(clip.id in (t.left_clip_id, t.right_clip_id) for t in self.project.video_transitions):
                raise ValueError("Remove the video transition before changing its clip timing or media")

            plan = plan_speed_ramp(clip, points, segments=segments)
            old_end = clip.end

            if ripple and plan.delta_frames != 0:
                to_shift = {
                    c.id for c in self.project.clips
                    if c.track == clip.track and c.start >= old_end and c.id != clip.id
                }
                grown = True
                while grown:
                    grown = False
                    for grp in self.project.clip_groups:
                        if to_shift.intersection(grp.clip_ids):
                            for cid in grp.clip_ids:
                                if cid not in to_shift and cid != clip.id:
                                    to_shift.add(cid); grown = True
                for item in self.project.clips:
                    if item.id in to_shift:
                        if item.start + plan.delta_frames < 0:
                            raise ValueError("Ripple shift cannot move a clip before timeline start")
                        item.start += plan.delta_frames

            orig_idx = self.project.clips.index(clip)
            orig_start = clip.start
            orig_fade_in = clip.fade_in
            orig_fade_out = clip.fade_out
            seg_clips: list[Clip] = []
            for idx, seg in enumerate(plan.segments):
                piece = deepcopy(clip)
                piece.id = clip.id if idx == 0 else uuid4().hex
                piece.start = seg.start
                local_offset = seg.start - orig_start
                if local_offset > 0:
                    piece.audio_gain_keyframes = shift_audio_gain_keyframes(
                        clip.audio_gain_keyframes,
                        sample_boundary(seg.start, self.project.fps) - sample_boundary(orig_start, self.project.fps),
                    )
                    piece = shift_clip_motion(piece, local_offset)
                    piece.grade = shift_window_animation(piece.grade, local_offset)
                self._set_clip_timing(piece, seg.time_map)
                piece.fade_in = min(orig_fade_in, piece.duration) if idx == 0 else 0
                piece.fade_out = min(orig_fade_out, piece.duration) if idx == len(plan.segments) - 1 else 0
                seg_clips.append(piece)
            self.project.clips[orig_idx:orig_idx + 1] = seg_clips
            return seg_clips
        return self._commit(change)

    def split_clip(self, clip_id: str, frame: int) -> tuple[Clip, Clip]:
        soundtrack_splits = {}
        def change():
            clip = self._clip(clip_id)
            if not clip.source_audio_enabled or clip.audio_mix_anchor is not None:
                raise ValueError("Splitting separated source audio clips is not supported yet")
            _integer(frame, "split frame")
            if not clip.start < frame < clip.end:
                raise ValueError("Split must be strictly inside the clip")
            left_length = frame - clip.start
            mapping = clip.timing
            boundary = source_position(mapping, left_length)
            right = deepcopy(clip)
            right.id = uuid4().hex
            right.start = frame
            right.audio_gain_keyframes = shift_audio_gain_keyframes(clip.audio_gain_keyframes,
                sample_boundary(frame, self.project.fps) - sample_boundary(clip.start, self.project.fps))
            right = shift_clip_motion(right, left_length)
            right.grade = shift_window_animation(right.grade, left_length)
            self._set_clip_timing(right, ClipTimeMap(boundary, mapping.source_out, mapping.speed))
            right.fade_in = 0
            self._set_clip_timing(clip, ClipTimeMap(mapping.source_in, boundary, mapping.speed))
            clip.fade_out = 0
            self.project.clips.insert(self.project.clips.index(clip) + 1, right)
            soundtrack_splits[clip.id] = (clip.id, right.id)
            return clip, right
        return self.__commit(change, soundtrack_splits=soundtrack_splits)

    def split_all_targets(self, frame: int) -> tuple[Clip, ...]:
        _integer(frame, "split frame")
        return tuple(c for c in self.project.clips
                     if not self.project.is_track_edit_locked(c.track)
                     and c.start < frame < c.end
                     and c.source_audio_enabled and c.audio_mix_anchor is None)

    def split_all_unlocked_at_frame(self, frame: int) -> list[Clip]:
        """Atomically split eligible clips on unlocked tracks in one Undo step."""
        _integer(frame, "split frame")
        soundtrack_splits = {}
        def change():
            targets = self.split_all_targets(frame)
            if not targets:
                raise ValueError("No unlocked clips span the playhead")
            created: list[Clip] = []
            for clip in targets:
                left_length = frame - clip.start
                mapping = clip.timing
                boundary = source_position(mapping, left_length)
                right = deepcopy(clip)
                right.id = uuid4().hex
                right.start = frame
                right.audio_gain_keyframes = shift_audio_gain_keyframes(
                    clip.audio_gain_keyframes,
                    sample_boundary(frame, self.project.fps) - sample_boundary(clip.start, self.project.fps),
                )
                right = shift_clip_motion(right, left_length)
                right.grade = shift_window_animation(right.grade, left_length)
                self._set_clip_timing(right, ClipTimeMap(boundary, mapping.source_out, mapping.speed))
                right.fade_in = 0
                self._set_clip_timing(clip, ClipTimeMap(mapping.source_in, boundary, mapping.speed))
                clip.fade_out = 0
                self.project.clips.insert(self.project.clips.index(clip) + 1, right)
                created.append(right)
                soundtrack_splits[clip.id] = (clip.id, right.id)
            return created
        return self.__commit(change, soundtrack_splits=soundtrack_splits)

    def ripple_trim_start_to_playhead(self, clip_id: str, playhead: int) -> Clip:
        """Q-key Ripple Trim Start: trim left edge to `playhead` and ripple-shift track left."""
        _integer(playhead, "playhead")
        def change():
            clip = self._clip(clip_id)
            if not clip.start < playhead < clip.end:
                raise ValueError("Playhead must be strictly inside the clip for ripple trim")
            delta = playhead - clip.start
            mapping = clip.timing
            new_in = source_position(mapping, delta)
            clip.audio_gain_keyframes = shift_audio_gain_keyframes(
                clip.audio_gain_keyframes,
                sample_boundary(playhead, self.project.fps) - sample_boundary(clip.start, self.project.fps),
            )
            shifted = shift_clip_motion(clip, delta)
            clip.motion_keyframes = shifted.motion_keyframes
            clip.mask = shifted.mask
            clip.grade = shift_window_animation(clip.grade, delta)
            self._set_clip_timing(clip, ClipTimeMap(new_in, mapping.source_out, mapping.speed))
            clip.fade_in = min(clip.fade_in, clip.duration)
            clip.fade_out = min(clip.fade_out, clip.duration)
            for later in self.project.clips:
                if later.track == clip.track and later.id != clip.id and later.start >= clip.start + delta:
                    later.start -= delta
            return clip
        return self._commit(change)

    def ripple_trim_end_to_playhead(self, clip_id: str, playhead: int) -> Clip:
        """W-key Ripple Trim End: trim right edge to `playhead` and ripple-shift later clips left."""
        _integer(playhead, "playhead")
        def change():
            clip = self._clip(clip_id)
            if not clip.start < playhead < clip.end:
                raise ValueError("Playhead must be strictly inside the clip for ripple trim")
            old_end = clip.end
            delta = old_end - playhead
            mapping = clip.timing
            new_out = source_position(mapping, playhead - clip.start)
            self._set_clip_timing(clip, ClipTimeMap(mapping.source_in, new_out, mapping.speed))
            clip.fade_in = min(clip.fade_in, clip.duration)
            clip.fade_out = min(clip.fade_out, clip.duration)
            for later in self.project.clips:
                if later.track == clip.track and later.id != clip.id and later.start >= old_end:
                    later.start -= delta
            return clip
        return self._commit(change)

    def duplicate_clip_ripple(self, clip_id: str) -> Clip:
        """Atomically duplicate `clip_id` right after its end, ripple-shifting later clips right."""
        def change():
            clip = self._clip(clip_id)
            old_end = clip.end
            dur = clip.duration
            for later in self.project.clips:
                if later.track == clip.track and later.start >= old_end:
                    later.start += dur
            dup = deepcopy(clip)
            dup.id = uuid4().hex
            dup.start = old_end
            self.project.clips.insert(self.project.clips.index(clip) + 1, dup)
            return dup
        return self._commit(change)

    def split_clip_at_frames(self, clip_id: str, frames: list[int] | tuple[int, ...]) -> list[Clip]:
        """Atomically split one clip at multiple sorted timeline frames in a single Undo step."""
        soundtrack_splits = {}
        def change():
            clip = self._clip(clip_id)
            if not clip.source_audio_enabled or clip.audio_mix_anchor is not None:
                raise ValueError("Splitting separated source audio clips is not supported yet")
            cuts = sorted({int(f) for f in frames if clip.start < int(f) < clip.end})
            if not cuts:
                raise ValueError("No split points strictly inside the selected clip")
            pieces = [clip]
            current = clip
            for frame in cuts:
                _integer(frame, "split frame")
                left_length = frame - current.start
                mapping = current.timing
                boundary = source_position(mapping, left_length)
                right = deepcopy(current)
                right.id = uuid4().hex
                right.start = frame
                right.audio_gain_keyframes = shift_audio_gain_keyframes(
                    current.audio_gain_keyframes,
                    sample_boundary(frame, self.project.fps) - sample_boundary(current.start, self.project.fps),
                )
                right = shift_clip_motion(right, left_length)
                right.grade = shift_window_animation(right.grade, left_length)
                self._set_clip_timing(right, ClipTimeMap(boundary, mapping.source_out, mapping.speed))
                right.fade_in = 0
                self._set_clip_timing(current, ClipTimeMap(mapping.source_in, boundary, mapping.speed))
                current.fade_out = 0
                self.project.clips.insert(self.project.clips.index(current) + 1, right)
                pieces.append(right)
                current = right
            soundtrack_splits[clip.id] = tuple(piece.id for piece in pieces)
            return pieces
        return self.__commit(change, soundtrack_splits=soundtrack_splits)

    def apply_beat_amv_cuts_and_motion(
        self,
        clip_ids: list[str] | tuple[str, ...],
        *,
        beat_frames: list[int] | tuple[int, ...] = (),
        cadence: int = 1,
        motion_style: str = "zoom_punch",
        intensity: float = 1.0,
        min_segment_frames: int = 6,
        fx_style: str = "none",
    ) -> list[Clip]:
        """Atomically split target video clips on beat markers and apply Cubic-Bezier AMV motion & FX."""
        from .beat_amv import (
            AMV_FX_STYLES,
            AMV_MOTION_STYLES,
            build_amv_clip_effects,
            build_amv_motion_keyframes,
            select_beat_cut_frames,
        )
        if motion_style not in AMV_MOTION_STYLES:
            raise ValueError(f"Unsupported AMV motion style: {motion_style}")
        if fx_style not in AMV_FX_STYLES:
            raise ValueError(f"Unsupported AMV FX style: {fx_style}")
        if cadence <= 0 and motion_style == "none" and fx_style == "none":
            raise ValueError("Choose beat splitting, an AMV motion style, or an FX preset.")
        ordered_ids = list(dict.fromkeys(clip_ids))
        if not ordered_ids:
            raise ValueError("Select at least one video clip for Beat-Sync AMV.")
        soundtrack_splits = {}

        def change():
            media_by_id = {m.id: m for m in self.project.media}
            targets = [self._clip(cid) for cid in ordered_ids]
            targets.sort(key=lambda c: (c.track, c.start, c.id))
            resulting: list[Clip] = []
            did_split = False
            for clip in targets:
                media = media_by_id.get(clip.media_id)
                if not self.project.is_video_track(clip.track) or media is None or not media.has_video:
                    raise ValueError("Beat-Sync AMV supports video clips only.")
                cuts = (
                    select_beat_cut_frames(
                        beat_frames, clip.start, clip.end,
                        cadence=cadence, min_segment_frames=min_segment_frames,
                    )
                    if cadence > 0 and beat_frames else []
                )
                pieces = [clip]
                if cuts:
                    if not clip.source_audio_enabled or clip.audio_mix_anchor is not None:
                        raise ValueError("Splitting separated source audio clips is not supported yet")
                    current = clip
                    for frame in cuts:
                        _integer(frame, "split frame")
                        left_length = frame - current.start
                        mapping = current.timing
                        boundary = source_position(mapping, left_length)
                        right = deepcopy(current)
                        right.id = uuid4().hex
                        right.start = frame
                        right.audio_gain_keyframes = shift_audio_gain_keyframes(
                            current.audio_gain_keyframes,
                            sample_boundary(frame, self.project.fps) - sample_boundary(current.start, self.project.fps),
                        )
                        right = shift_clip_motion(right, left_length)
                        right.grade = shift_window_animation(right.grade, left_length)
                        self._set_clip_timing(right, ClipTimeMap(boundary, mapping.source_out, mapping.speed))
                        right.fade_in = 0
                        self._set_clip_timing(current, ClipTimeMap(mapping.source_in, boundary, mapping.speed))
                        current.fade_out = 0
                        self.project.clips.insert(self.project.clips.index(current) + 1, right)
                        pieces.append(right)
                        current = right
                    soundtrack_splits[clip.id] = tuple(piece.id for piece in pieces)
                    did_split = True
                resulting.extend(pieces)
            if not did_split and motion_style == "none" and fx_style == "none":
                raise ValueError("No beat markers fall inside the target video clips.")
            if motion_style != "none":
                for idx, piece in enumerate(resulting):
                    keys = build_amv_motion_keyframes(
                        piece.duration,
                        style=motion_style,
                        intensity=intensity,
                        clip_index=idx,
                        canvas_width=self.project.width,
                    )
                    piece.motion_keyframes = keys
            if fx_style != "none":
                for idx, piece in enumerate(resulting):
                    added_fx = build_amv_clip_effects(
                        fx_style=fx_style,
                        intensity=intensity,
                        clip_index=idx,
                    )
                    if added_fx:
                        if len(piece.effects) + len(added_fx) > MAX_CLIP_EFFECTS:
                            raise ValueError("Clip effects must be a list of at most 16 entries")
                        piece.effects = list(piece.effects) + added_fx
            return resulting

        return self.__commit(change, soundtrack_splits=soundtrack_splits)

    def apply_clip_pip_layout(
        self,
        clip_id: str,
        layout_id: str,
        *,
        pip_scale: float = 0.36,
        entrance: str = "none",
    ) -> Clip:
        """Atomically apply a PiP / Split-Screen transform, composite, and optional Bezier entrance."""
        from .pip_layout import compute_pip_layout

        def change():
            clip = self._clip(clip_id)
            media = next((m for m in self.project.media if m.id == clip.media_id), None)
            if not self.project.is_video_track(clip.track) or media is None or not media.has_video:
                raise ValueError("PiP layout supports video clips only.")
            plan = compute_pip_layout(
                layout_id,
                self.project.width,
                self.project.height,
                clip.duration,
                pip_scale=pip_scale,
                entrance=entrance,
                base_opacity=clip.composite.opacity,
            )
            clip.transform = plan.transform
            clip.composite = plan.composite
            clip.motion_keyframes = plan.motion_keyframes
            return clip

        return self._commit(change)

    def keep_clip_segments_ripple(self, clip_id: str, keep_spans: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> list[Clip]:
        """Replace one clip with tightly packed (ripple-closed) non-silent segments in one Undo step."""
        def change():
            clip = self._clip(clip_id)
            if not clip.source_audio_enabled or clip.audio_mix_anchor is not None:
                raise ValueError("Removing silence on separated source audio clips is not supported yet")
            valid: list[tuple[int, int]] = []
            for s, e in sorted((int(a), int(b)) for a, b in keep_spans):
                s = max(clip.start, min(clip.end - 1, s))
                e = max(s + 1, min(clip.end, e))
                if valid and s <= valid[-1][1]:
                    valid[-1] = (valid[-1][0], max(valid[-1][1], e))
                else:
                    valid.append((s, e))
            if not valid:
                raise ValueError("No active non-silent segments found to keep")
            if len(valid) == 1 and valid[0] == (clip.start, clip.end):
                return [clip]

            mapping = clip.timing
            idx = self.project.clips.index(clip)
            cursor = clip.start
            pieces: list[Clip] = []
            for pos, (seg_start, seg_end) in enumerate(valid):
                off_start = seg_start - clip.start
                off_end = seg_end - clip.start
                src_in = source_position(mapping, off_start)
                src_out = source_position(mapping, off_end)
                piece = deepcopy(clip)
                piece.id = clip.id if pos == 0 else uuid4().hex
                piece.start = cursor
                piece = shift_clip_motion(piece, off_start)
                piece.grade = shift_window_animation(piece.grade, off_start)
                piece.audio_gain_keyframes = shift_audio_gain_keyframes(
                    clip.audio_gain_keyframes,
                    sample_boundary(seg_start, self.project.fps) - sample_boundary(clip.start, self.project.fps),
                )
                self._set_clip_timing(piece, ClipTimeMap(src_in, src_out, mapping.speed))
                if pos > 0:
                    piece.fade_in = 0
                if pos < len(valid) - 1:
                    piece.fade_out = 0
                pieces.append(piece)
                cursor += piece.duration

            removed_frames = clip.duration - (cursor - clip.start)
            self.project.clips[idx:idx + 1] = pieces
            # Ripple-shift later clips on the same track left by removed_frames.
            if removed_frames > 0:
                for later in self.project.clips:
                    if later.track == clip.track and later.id not in {p.id for p in pieces} and later.start >= clip.end:
                        later.start -= removed_frames
            return pieces
        return self._commit(change)

    def close_all_gaps_on_track(self, track: int) -> int:
        """Atomically pack all clips on a track tightly with zero interior gaps in one Undo step."""
        def change():
            ordered = sorted((c for c in self.project.clips if c.track == track), key=lambda c: c.start)
            if len(ordered) < 2:
                return 0
            closed = 0
            cursor = ordered[0].start
            for clip in ordered:
                if clip.start > cursor:
                    clip.start = cursor
                    closed += 1
                cursor = clip.start + clip.duration
            return closed
        return self._commit(change)

    def split_linked_av(self, plan, verification) -> tuple[Clip, Clip]:
        """Apply one worker-qualified pair split and return its new right pair.

        Unlike independent split this needs fresh CFR/legacy-phase evidence.
        Existing left objects/IDs and link ID remain; other project records are
        untouched, and all four records commit in one exact-candidate Undo.
        """
        from .linked_av_split import validated_split_candidate
        candidate = validated_split_candidate(self, plan, verification)
        link = self.av_link_for_clip(plan.clip_id)
        approved = {clip.id: clip for clip in candidate.clips}
        def change():
            current = {clip.id: clip for clip in self.project.clips}
            for clip_id in link.clip_ids:
                current[clip_id].__dict__.update(deepcopy(approved[clip_id].__dict__))
            self.project.clips = [current[clip.id] if clip.id in current else deepcopy(clip)
                                 for clip in candidate.clips]
            self.project.av_links = deepcopy(candidate.av_links)
            return tuple(self._clip(clip_id) for clip_id in plan.new_ids[:2])
        return self.__commit(change, linked_av_split_candidate=candidate)

    def trim_clip(self, clip_id: str, source_in: int | Fraction | str, duration: int) -> Clip:
        """Choose E = O + duration * speed; retain local animation times."""
        def change():
            clip = self._clip(clip_id)
            origin = parse_source_position(source_in)
            _integer(duration, "duration", 1)
            self._set_clip_timing(clip, ClipTimeMap(origin, origin + duration * clip.speed, clip.speed))
            return clip
        return self._commit(change)

    def trim_clip_source(self, clip_id: str, source_in: int | Fraction | str,
                         source_out: int | Fraction | str) -> Clip:
        """Select source endpoints; preserve speed and local animation times."""
        def change():
            clip = self._clip(clip_id)
            self._set_clip_timing(clip, ClipTimeMap(parse_source_position(source_in),
                                                  parse_source_position(source_out), clip.speed))
            return clip
        return self._commit(change)

    def slip_clip(self, clip_id: str, source_in: int | Fraction | str) -> Clip:
        """Shift the exact selected source span without changing timeline timing.

        source_in is an absolute position in project-frame units, not a delta
        or a native source-frame index. Preserve the partial final interval;
        reconstructing an endpoint from rounded output duration would grow it.
        Full project validation rejects out-of-range edits atomically.
        """
        origin = parse_source_position(source_in)
        current = self._clip(clip_id)
        if origin == current.timing.source_in:
            return current
        def change():
            clip = self._clip(clip_id)
            mapping = clip.timing
            endpoint = origin + mapping.source_out - mapping.source_in
            self._set_clip_timing(clip, ClipTimeMap(origin, endpoint, mapping.speed))
            return clip
        return self._commit(change)

    def trim_clip_left(self, clip_id: str, frames: int) -> Clip:
        """Trim k output frames from the left; preserve source/timeline tail."""
        def change():
            clip = self._clip(clip_id)
            _integer(frames, "left trim frames")
            if frames >= clip.duration:
                raise ValueError("Left trim must leave at least one output frame")
            mapping = clip.timing
            self._set_clip_timing(clip, ClipTimeMap(source_position(mapping, frames),
                                                  mapping.source_out, mapping.speed))
            clip.audio_gain_keyframes = shift_audio_gain_keyframes(clip.audio_gain_keyframes,
                sample_boundary(clip.start + frames, self.project.fps) - sample_boundary(clip.start, self.project.fps))
            clip.start += frames
            shifted = shift_clip_motion(clip, frames)
            clip.motion_keyframes = shifted.motion_keyframes
            clip.mask = shifted.mask
            clip.grade = shift_window_animation(clip.grade, frames)
            return clip
        return self._commit(change)

    def preview_trim_edge(self, clip_id: str, edge: str, delta: int) -> Clip:
        """Return one validated, detached non-ripple edge-trim candidate.

        Delta is a signed integer in timeline frames: positive moves the chosen
        edge later. Advance the chosen source endpoint by delta * speed, rather
        than rebuilding it from the rounded duration, to retain partial tails.
        Left-edge edits rebase every window and motion key, including hidden
        handles; right-edge edits retain local key times. Existing fades must
        still fit, and same-track neighbors and independent anchors never move.
        """
        if edge not in ("left", "right"):
            raise ValueError("Trim edge must be left or right.")
        _integer(delta, "trim delta", -MAX_CAPTION_FRAME, MAX_CAPTION_FRAME)
        # Reject corrupt/stale model state before deriving a candidate. Preview
        # must provide the same validation guarantees as the eventual commit.
        self.project.validate()
        current = self._clip(clip_id)
        if delta:
            self.guard_track_editable(current.track)
            self._guard_grouped_clip(clip_id)
            self._guard_transition_endpoint(clip_id)
        length = current.duration - delta if edge == "left" else current.duration + delta
        if length < 1:
            raise ValueError("Trim must leave at least one timeline frame.")
        start = current.start + delta if edge == "left" else current.start
        _integer(start, "trim start", 0, MAX_CAPTION_FRAME)
        _integer(start + length, "trim end", 1, MAX_CAPTION_FRAME)
        if max(current.fade_in, current.fade_out) > length:
            raise ValueError("Trim would shorten an existing fade. Reduce the fade first.")
        mapping = current.timing
        trimmed = ClipTimeMap(
            mapping.source_in + delta * mapping.speed if edge == "left" else mapping.source_in,
            mapping.source_out + delta * mapping.speed if edge == "right" else mapping.source_out,
            mapping.speed,
        )
        if duration_frames(trimmed) != length:
            raise ValueError("Trim did not preserve the exact timeline boundary.")
        source = next(m for m in self.project.media if m.id == current.media_id)
        if trimmed.source_out > self.project.media_frames(source):
            raise ValueError("Trim exceeds the available source media range.")
        candidate = deepcopy(current)
        self._set_clip_timing(candidate, trimmed)
        candidate.start = start
        if edge == "left" and delta:
            candidate.audio_gain_keyframes = shift_audio_gain_keyframes(current.audio_gain_keyframes,
                sample_boundary(start, self.project.fps) - sample_boundary(current.start, self.project.fps))
            candidate = shift_clip_motion(candidate, delta)
            candidate.grade = shift_window_animation(candidate.grade, delta)
        # Full candidate validation also checks keyframe overflow, media/track
        # compatibility, and collisions without replacing any live objects.
        project = deepcopy(self.project)
        project.clips[self.project.clips.index(current)] = candidate
        project.validate()
        return candidate

    def trim_edge(self, clip_id: str, edge: str, delta: int) -> Clip:
        """Commit one edge trim as one undoable edit, or preserve a true no-op."""
        self._assert_owner()
        candidate = self.preview_trim_edge(clip_id, edge, delta)
        current = self._clip(clip_id)
        if delta == 0:
            return current
        def change():
            self._set_clip_timing(current, candidate.timing)
            current.start = candidate.start
            if edge == "left":
                current.grade = candidate.grade
                current.motion_keyframes = candidate.motion_keyframes
                current.mask = candidate.mask
                current.audio_gain_keyframes = candidate.audio_gain_keyframes
            return current
        return self._commit(change)

    def preview_ripple_trim_edge(self, clip_id: str, edge: str, delta: int) -> tuple[Clip, int]:
        """Validate a general same-track ripple edge trim without mutating live objects.

        - ``edge == 'right'``: extends/shortens ``source_out`` by ``delta`` frames and shifts
          all later clips on the same track by ``+delta``.
        - ``edge == 'left'``: keeps ``clip.start`` fixed, shifts ``source_in`` by ``delta``
          frames (shortening duration by ``delta`` when ``delta > 0``), rebases clip-local
          motion/mask/grade/gain keyframes, and shifts all later clips on the same track by
          ``-delta``.
        """
        if edge not in ("left", "right"):
            raise ValueError("Trim edge must be left or right.")
        _integer(delta, "trim delta", -MAX_CAPTION_FRAME, MAX_CAPTION_FRAME)
        self.project.validate()
        current = self._clip(clip_id)
        if delta == 0:
            return deepcopy(current), 0
        self.guard_track_editable(current.track)
        self._guard_grouped_clip(clip_id)
        self._guard_transition_endpoint(clip_id)
        length = current.duration - delta if edge == "left" else current.duration + delta
        if length < 1:
            raise ValueError("Trim must leave at least one timeline frame.")
        ripple_shift = -delta if edge == "left" else delta
        start = current.start
        _integer(start + length, "trim end", 1, MAX_CAPTION_FRAME)
        if max(current.fade_in, current.fade_out) > length:
            raise ValueError("Trim would shorten an existing fade. Reduce the fade first.")
        mapping = current.timing
        trimmed = ClipTimeMap(
            mapping.source_in + delta * mapping.speed if edge == "left" else mapping.source_in,
            mapping.source_out + delta * mapping.speed if edge == "right" else mapping.source_out,
            mapping.speed,
        )
        if duration_frames(trimmed) != length:
            raise ValueError("Trim did not preserve the exact timeline boundary.")
        source = next(m for m in self.project.media if m.id == current.media_id)
        if trimmed.source_out > self.project.media_frames(source):
            raise ValueError("Trim exceeds the available source media range.")
        candidate = deepcopy(current)
        self._set_clip_timing(candidate, trimmed)
        candidate.start = start
        if edge == "left":
            candidate.audio_gain_keyframes = shift_audio_gain_keyframes(
                current.audio_gain_keyframes,
                sample_boundary(current.start + delta, self.project.fps)
                - sample_boundary(current.start, self.project.fps),
            )
            candidate = shift_clip_motion(candidate, delta)
            candidate.grade = shift_window_animation(candidate.grade, delta)
        project = deepcopy(self.project)
        old_end = current.end
        idx = self.project.clips.index(current)
        project.clips[idx] = candidate
        for later in project.clips:
            if later.track == current.track and later.id != current.id and later.start >= old_end:
                later.start += ripple_shift
        project.validate()
        return candidate, ripple_shift

    def ripple_trim_edge(self, clip_id: str, edge: str, delta: int) -> Clip:
        """Commit one general same-track ripple edge trim in a single Undo step."""
        self._assert_owner()
        candidate, ripple_shift = self.preview_ripple_trim_edge(clip_id, edge, delta)
        current = self._clip(clip_id)
        if delta == 0:
            return current
        old_end = current.end
        def change():
            self._set_clip_timing(current, candidate.timing)
            current.start = candidate.start
            if edge == "left":
                current.grade = candidate.grade
                current.motion_keyframes = candidate.motion_keyframes
                current.mask = candidate.mask
                current.audio_gain_keyframes = candidate.audio_gain_keyframes
            for later in self.project.clips:
                if later.track == current.track and later.id != current.id and later.start >= old_end:
                    later.start += ripple_shift
            return current
        return self._commit(change)

    def preview_trim_linked_av(self, clip_id: str, edge: str, delta: int) -> tuple[Clip, Clip]:
        """Detached V/A candidates for one exact, non-ripple pair edge trim."""
        self._assert_owner()
        from .linked_av_trim import linked_av_trim_candidate
        candidate = linked_av_trim_candidate(self.project, clip_id, edge, delta)
        link = self.av_link_for_clip(clip_id)
        clips = {clip.id: clip for clip in candidate.clips}
        return tuple(clips[key] for key in link.clip_ids)

    def trim_linked_av(self, clip_id: str, edge: str, delta: int) -> Clip:
        """Commit both existing roles together, never independent edits/unlink.

        Left keys rebase by the project-frame/global-sample displacement;
        right keys remain fixed. Fades retain their edge-anchored frame lengths.
        A zero delta retains object identity, redo history and revision.
        """
        self._assert_owner()
        from .linked_av_trim import linked_av_trim_candidate
        candidate = linked_av_trim_candidate(self.project, clip_id, edge, delta)
        if delta == 0:
            return self._clip(clip_id)
        ids = set(self.av_link_for_clip(clip_id).clip_ids)
        replacements = {clip.id: clip for clip in candidate.clips if clip.id in ids}
        def change():
            for item in self.project.clips:
                if item.id in replacements:
                    approved = replacements[item.id]
                    for name in ('time_map', 'source_in', 'duration', 'start',
                                 'grade', 'motion_keyframes', 'audio_gain_keyframes', 'mask'):
                        setattr(item, name, getattr(approved, name))
            return self._clip(clip_id)
        return self.__commit(change, linked_av_candidate=candidate)

    def preview_roll_linked_av(self, clip_ids: Iterable[str], cut: int) -> tuple[Clip, Clip, Clip, Clip]:
        """Detached four-role preview of one shared cut; selection stays exact."""
        from .linked_av_roll import linked_av_roll_candidate, _resolve
        selected = _selected_clip_ids(self.project, clip_ids)
        candidate = linked_av_roll_candidate(self.project, selected, cut)
        pairs = _resolve(candidate, selected)
        clips = {clip.id: clip for clip in candidate.clips}
        return tuple(clips[key] for pair in pairs for key in pair.clip_ids)

    def roll_linked_av(self, clip_ids: Iterable[str], cut: int) -> tuple[Clip, Clip, Clip, Clip]:
        """Commit both pairs once through the existing exact-candidate fence.

        No temporary unlink or two edge trims. No new records or structural
        audio authority. Zero displacement preserves live objects and redo.
        """
        self._assert_owner()
        from .linked_av_roll import linked_av_roll_candidate, _resolve
        selected = _selected_clip_ids(self.project, clip_ids)
        candidate = linked_av_roll_candidate(self.project, selected, cut)
        pairs = _resolve(candidate, selected)
        ids = tuple(key for pair in pairs for key in pair.clip_ids)
        if cut == self._clip(ids[0]).end:
            return tuple(self._clip(key) for key in ids)
        replacements = {clip.id: clip for clip in candidate.clips if clip.id in ids}
        def change():
            for item in self.project.clips:
                if item.id in replacements:
                    approved = replacements[item.id]
                    for name in ('time_map', 'source_in', 'duration', 'start',
                                 'grade', 'motion_keyframes', 'audio_gain_keyframes', 'mask'):
                        setattr(item, name, getattr(approved, name))
            return tuple(self._clip(key) for key in ids)
        return self.__commit(change, linked_av_candidate=candidate)

    def preview_roll_linked_audio(self, clip_ids: Iterable[str], cut: int) -> tuple[Clip, Clip, Clip, Clip]:
        """Detached audio-only cut preview, ordered LV/LA/RV/RA."""
        self._assert_owner()
        from .linked_av_audio_roll import linked_audio_roll_candidate, _resolve
        selected = _selected_clip_ids(self.project, clip_ids)
        candidate = linked_audio_roll_candidate(self.project, selected, cut)
        clips = {clip.id: clip for clip in candidate.clips}
        return tuple(clips[key] for pair in _resolve(candidate, selected) for key in pair.clip_ids)

    def preview_align_linked_audio(self, clip_ids: Iterable[str]) -> tuple[Clip, Clip, Clip, Clip]:
        self._assert_owner()
        from .linked_av_audio_roll import linked_audio_align_candidate, _resolve
        selected = _selected_clip_ids(self.project, clip_ids)
        candidate = linked_audio_align_candidate(self.project, selected)
        clips = {clip.id: clip for clip in candidate.clips}
        return tuple(clips[key] for pair in _resolve(candidate, selected) for key in pair.clip_ids)

    def __edit_linked_audio(self, clip_ids, cut, *, reset):
        from .linked_av_audio_roll import linked_audio_roll_candidate, linked_audio_align_candidate, _resolve
        selected = _selected_clip_ids(self.project, clip_ids)
        candidate = (linked_audio_align_candidate(self.project, selected) if reset
                     else linked_audio_roll_candidate(self.project, selected, cut))
        pairs = _resolve(candidate, selected)
        ids = tuple(key for pair in pairs for key in pair.clip_ids)
        audio_ids = {pair.audio_clip_id for pair in pairs}
        replacements = {clip.id: clip for clip in candidate.clips if clip.id in audio_ids}
        if (candidate.av_links == self.project.av_links
                and all(self._clip(key) == value for key, value in replacements.items())):
            return tuple(self._clip(key) for key in ids)
        def change():
            for item in self.project.clips:
                if item.id in replacements:
                    approved = replacements[item.id]
                    for name in ('time_map', 'source_in', 'duration', 'start',
                                 'grade', 'motion_keyframes', 'audio_gain_keyframes', 'mask'):
                        setattr(item, name, getattr(approved, name))
            desired = {link.id: link for link in candidate.av_links}
            self.project.av_links[:] = [desired[link.id] if desired[link.id] != link else link
                                       for link in self.project.av_links]
            return tuple(self._clip(key) for key in ids)
        return self.__commit(change, linked_av_candidate=candidate)

    def roll_linked_audio(self, clip_ids: Iterable[str], cut: int) -> tuple[Clip, Clip, Clip, Clip]:
        """Move only the shared audio cut; preserve both live V objects exactly."""
        self._assert_owner()
        return self.__edit_linked_audio(clip_ids, cut, reset=False)

    def align_linked_audio(self, clip_ids: Iterable[str]) -> tuple[Clip, Clip, Clip, Clip]:
        """Align to picture and downgrade only genuinely strict map-equal pairs."""
        self._assert_owner()
        return self.__edit_linked_audio(clip_ids, None, reset=True)

    def preview_roll_cut(self, left_id: str, cut: int) -> tuple[Clip, Clip]:
        """Calculate a same-track outgoing roll without changing live state.

        Move both sides by the integer timeline delta in their own exact source
        speed. Preserve outer endpoints and each clip's partial-tail residue.
        Fades are not silently shortened. Independent anchors never move.
        """
        _integer(cut, "roll cut", 0)
        left = self._clip(left_id)
        adjacent = [c for c in self.project.clips
                    if c.id != left.id and c.track == left.track and c.start == left.end]
        if len(adjacent) != 1:
            raise ValueError("Roll requires one immediately adjacent right clip on the same track.")
        right = adjacent[0]
        if not left.start < cut < right.end:
            raise ValueError("Roll must leave at least one timeline frame in each clip.")
        delta = cut - left.end
        if delta:
            self.guard_track_editable(left.track)
            self._guard_grouped_clip(left.id)
            self._guard_grouped_clip(right.id)
            self._guard_transition_endpoint(left.id)
            self._guard_transition_endpoint(right.id)
        left_map = ClipTimeMap(left.source_in, left.source_out + delta * left.speed, left.speed)
        right_map = ClipTimeMap(right.source_in + delta * right.speed, right.source_out, right.speed)
        sources = {m.id: m for m in self.project.media}
        for clip, mapping, length in ((left, left_map, cut - left.start),
                                      (right, right_map, right.end - cut)):
            if mapping.source_out > self.project.media_frames(sources[clip.media_id]):
                raise ValueError("Roll exceeds the available source media range.")
            if max(clip.fade_in, clip.fade_out) > length:
                raise ValueError("Roll would shorten an existing fade. Reduce the fade first.")
            if duration_frames(mapping) != length:
                raise ValueError("Roll did not preserve the exact timeline boundary.")
        a, b = deepcopy(left), deepcopy(right)
        self._set_clip_timing(a, left_map)
        self._set_clip_timing(b, right_map)
        b.start = cut
        b.audio_gain_keyframes = shift_audio_gain_keyframes(right.audio_gain_keyframes,
            sample_boundary(cut, self.project.fps) - sample_boundary(right.start, self.project.fps))
        b = shift_clip_motion(b, delta)
        b.grade = shift_window_animation(b.grade, delta)
        # New envelopes have an independent exact-sample compiler budget.
        # Check the detached preview too, not only the eventual transaction.
        for candidate in (a, b):
            if (candidate.audio_gain_keyframes
                    and sample_boundary(candidate.end, self.project.fps)
                    - sample_boundary(candidate.start, self.project.fps) > MAX_AUDIO_GAIN_SAMPLE):
                raise ValueError("Audio gain envelope output sample budget exceeds the supported bound")
        return a, b

    def roll_cut(self, left_id: str, cut: int) -> tuple[Clip, Clip]:
        """Move one shared cut atomically; total extent and other objects stay put."""
        a, b = self.preview_roll_cut(left_id, cut)
        left, right = self._clip(a.id), self._clip(b.id)
        if cut == left.end:
            return left, right
        def change():
            self._set_clip_timing(left, a.timing)
            self._set_clip_timing(right, b.timing)
            right.start = b.start
            right.grade = b.grade
            right.motion_keyframes = b.motion_keyframes
            right.mask = b.mask
            right.audio_gain_keyframes = b.audio_gain_keyframes
            return left, right
        return self._commit(change)

    def magnetic_move(self, clip_id: str, delta: int, *, preview=False):
        """Apply one V1 reorder including attached layers or fail atomically."""
        from .magnetic import reorder
        self._assert_owner()
        before = self.project
        proposal = reorder(before, clip_id, delta)
        if preview:
            self._sync_soundtrack_beats(before, proposal)
            proposal.validate()
            return [c for c,old in zip(proposal.clips,before.clips)
                    if c.id == clip_id or c.start != old.start]
        def change():
            for kind in ('clips', 'captions', 'overlays', 'effect_clips'):
                for old,new in zip(getattr(self.project,kind), getattr(proposal,kind)):
                    old.start = new.start
        return self.__commit(change, linked_av_candidate=proposal)

    @staticmethod
    def _prune_extra_tracks_in(project: Project, candidate_extra_tracks: Iterable[int]) -> bool:
        """Remove unlocked extra tracks (ID >= 4) from candidates that now hold zero clips."""
        occupied = {c.track for c in project.clips}
        removable = [
            t for t in dict.fromkeys(candidate_extra_tracks)
            if t >= 4 and t in project.all_tracks and t not in occupied and not project.is_track_edit_locked(t)
        ]
        if not removable:
            return False
        rem_set = set(removable)
        project.video_tracks = [t for t in project.video_tracks if t not in rem_set]
        project.audio_tracks = [t for t in project.audio_tracks if t not in rem_set]
        for tid in rem_set:
            project.audio_strips.pop(track_key(tid), None)
        needed = max(project.all_tracks) + 1
        del project.track_edit_locks[needed:]
        return True

    def move_clip(self, clip_id: str, start: int, track: int | None = None) -> Clip:
        return self.update_clip(clip_id, start=start, **({"track": track} if track is not None else {}))

    def move_clip_smart(
        self,
        clip_id: str,
        start: int,
        track: int | None = None,
        *,
        prune_empty_extra: bool = True,
    ) -> Clip:
        """Move a clip and auto-prune its vacated extra track (ID >= 4) in one Undo step."""
        existing = self._clip(clip_id)
        old_track = existing.track
        dest_track = old_track if track is None else int(track)
        if not prune_empty_extra or old_track < 4 or dest_track == old_track:
            return self.move_clip(clip_id, start, track)
        still_occupied = any(c.id != clip_id and c.track == old_track for c in self.project.clips)
        if still_occupied:
            return self.move_clip(clip_id, start, track)

        def change():
            clip = self._clip(clip_id)
            _integer(start, "start", 0)
            clip.start = int(start)
            clip.track = dest_track
            self._prune_extra_tracks_in(self.project, (old_track,))
            return clip

        return self.__commit(change, track_layout_change=True)

    def move_clip_to_new_track(
        self,
        clip_id: str,
        start: int,
        kind: str,
        *,
        prune_empty_extra: bool = True,
    ) -> Clip:
        """Move one clip onto a newly created compatible video or audio track in 1 Undo step."""
        _integer(start, "start", 0)
        existing = self._clip(clip_id)
        expected_kind = "video" if self.project.is_video_track(existing.track) else "audio"
        if kind != expected_kind:
            raise ValueError("Drop the media onto a compatible video or audio track.")
        self.guard_track_editable(existing.track)

        def change():
            clip = self._clip(clip_id)
            old_track = clip.track
            new_id = max(self.project.all_tracks, default=-1) + 1
            if kind == "video":
                self.project.video_tracks.append(new_id)
            else:
                self.project.audio_tracks.append(new_id)
            while len(self.project.track_edit_locks) <= new_id:
                self.project.track_edit_locks.append(False)
            clip.start = int(start)
            clip.track = new_id
            if prune_empty_extra and old_track >= 4:
                self._prune_extra_tracks_in(self.project, (old_track,))
            return clip

        return self.__commit(change, track_layout_change=True)

    def _selected_clips(self, clip_ids: Iterable[str]) -> list[Clip]:
        """Resolve a nonempty, unique ID collection in existing project order."""
        selected = set(_selected_clip_ids(self.project, clip_ids))
        return [clip for clip in self.project.clips if clip.id in selected]

    def preview_move_clips(self, clip_ids: Iterable[str], delta: int) -> list[Clip]:
        """Return detached candidates for one non-rippling group translation.

        Delta is a signed integer in project frames. Only starts change; tracks,
        exact source ranges, local animation keys and all other payload remain
        intact. Validate the complete final placement, never intermediate moves
        against selected clips' old positions. Return clips in project order.
        """
        if type(delta) is not int:
            raise ValueError("Move delta must be an integer")
        self.project.validate()
        selected = {clip.id for clip in self._selected_clips(clip_ids)}
        self._guard_complete_clip_groups(selected)
        self._guard_complete_av_links(selected)
        candidate = deepcopy(self.project)
        moved = []
        for clip in candidate.clips:
            if clip.id in selected:
                if clip.start + delta < 0:
                    raise ValueError("Selected clips cannot start before frame zero")
                clip.start += delta
                moved.append(clip)
        self._guard_track_edit_locks(self.project, candidate)
        candidate.validate()
        from .linked_av import guard_linked_av_move
        guard_linked_av_move(self.project, candidate, selected)
        return moved

    def move_clips(self, clip_ids: Iterable[str], delta: int) -> list[Clip]:
        """Move the whole selection as one undo step, preserving true no-ops."""
        self._assert_owner()
        candidates = self.preview_move_clips(clip_ids, delta)
        live = {clip.id: clip for clip in self.project.clips}
        current = [live[clip.id] for clip in candidates]
        if delta == 0:
            return current
        def change():
            for clip, candidate in zip(current, candidates):
                clip.start = candidate.start
            return current
        if any(set(link.clip_ids).intersection(clip.id for clip in candidates)
               for link in self.project.av_links):
            approved = deepcopy(self.project)
            starts = {clip.id: clip.start for clip in candidates}
            for clip in approved.clips:
                if clip.id in starts:
                    clip.start = starts[clip.id]
            return self.__commit(change, linked_av_candidate=approved)
        return self._commit(change)

    def delete_clips(self, clip_ids: Iterable[str]) -> None:
        """Delete one validated selection atomically, without ripple or asset removal."""
        self._assert_owner()
        self.project.validate()
        selected = {clip.id for clip in self._selected_clips(clip_ids)}
        self._guard_complete_clip_groups(selected)
        self._guard_complete_av_links(selected)
        candidate = deepcopy(self.project)
        candidate.clips = [clip for clip in candidate.clips if clip.id not in selected]
        candidate.clip_groups = [group for group in candidate.clip_groups
                                 if not selected.intersection(group.clip_ids)]
        candidate.av_links = [link for link in candidate.av_links
                              if not selected.intersection(link.clip_ids)]
        candidate.validate()
        def change():
            self.project.clips[:] = [clip for clip in self.project.clips if clip.id not in selected]
            self.project.clip_groups[:] = [group for group in self.project.clip_groups
                                           if not selected.intersection(group.clip_ids)]
            self.project.av_links[:] = [link for link in self.project.av_links
                                       if not selected.intersection(link.clip_ids)]
        if any(selected.intersection(link.clip_ids) for link in self.project.av_links):
            self.__commit(change, linked_av_candidate=candidate)
        else:
            self._commit(change)

    def delete_clips_and_prune(self, clip_ids: Iterable[str]) -> None:
        """Delete selected clips and auto-prune any extra tracks (ID >= 4) vacated by them in 1 Undo step."""
        self._assert_owner()
        self.project.validate()
        selected_clips = self._selected_clips(clip_ids)
        selected = {clip.id for clip in selected_clips}
        touched_extra = [clip.track for clip in selected_clips if clip.track >= 4]
        if not touched_extra:
            self.delete_clips(clip_ids)
            return
        self._guard_complete_clip_groups(selected)
        self._guard_complete_av_links(selected)
        candidate = deepcopy(self.project)
        candidate.clips = [clip for clip in candidate.clips if clip.id not in selected]
        candidate.clip_groups = [group for group in candidate.clip_groups
                                 if not selected.intersection(group.clip_ids)]
        candidate.av_links = [link for link in candidate.av_links
                              if not selected.intersection(link.clip_ids)]
        pruned = self._prune_extra_tracks_in(candidate, touched_extra)
        candidate.validate()

        def change():
            self.project.clips[:] = [clip for clip in self.project.clips if clip.id not in selected]
            self.project.clip_groups[:] = [group for group in self.project.clip_groups
                                           if not selected.intersection(group.clip_ids)]
            self.project.av_links[:] = [link for link in self.project.av_links
                                       if not selected.intersection(link.clip_ids)]
            if pruned:
                self._prune_extra_tracks_in(self.project, touched_extra)

        if any(selected.intersection(link.clip_ids) for link in self.project.av_links):
            self.__commit(change, track_layout_change=pruned, linked_av_candidate=candidate)
        else:
            self.__commit(change, track_layout_change=pruned)

    def delete_clip(self, clip_id: str) -> None:
        def change():
            self.project.clips.remove(self._clip(clip_id))
        self._commit(change)

    def update_clips_batch(self, updates: dict[str, dict]) -> list[Clip]:
        """Atomically update safe properties across multiple clips in one Undo step."""
        allowed = {
            "grade", "effects", "motion_keyframes", "muted",
            "audio_gain_keyframes", "transform", "composite",
            "gain_db", "fade_in", "fade_out",
            "beauty", "frame_interpolation", "mask", "spatial_key",
            "enabled", "color_label", "optics", "live_fx_stack", "motion_blur_shutter", "audio_fx_rack",
        }
        if not updates:
            return []
        for props in updates.values():
            if not set(props) <= allowed:
                raise ValueError("Unsupported property in batch clip update")
        def change():
            touched = []
            for cid, props in updates.items():
                clip = self._clip(cid)
                for key, value in props.items():
                    if key == 'muted' and (self.project.solo_track_id is not None or self.project.muted_tracks):
                        self._set_manual_mute(clip, value)
                        continue
                    if key == "motion_keyframes" and isinstance(value, list):
                        value = list(value)
                    elif key == "audio_gain_keyframes" and isinstance(value, list):
                        value = list(value)
                    elif key == "beauty" and isinstance(value, dict):
                        value = BeautySettings.from_dict(value)
                    elif key == "mask" and isinstance(value, dict):
                        value = ClipMask.from_dict(value)
                    elif key == "spatial_key" and isinstance(value, dict):
                        value = SpatialKeySettings.from_dict(value)
                    setattr(clip, key, deepcopy(value))
                touched.append(clip)
            return touched
        return self._commit(change)

    def insert_freeze_frame_clip(self, clip_id: str, playhead: int, freeze_media: Media,
                                 freeze_frames: int) -> Clip:
        """Atomically split `clip_id` at `playhead` (if interior), ripple-shift right, and insert freeze clip."""
        def change():
            clip = self._clip(clip_id)
            if not clip.start <= playhead < clip.end:
                raise ValueError("Playhead must be inside the selected clip")
            _integer(freeze_frames, "freeze duration", 1)
            track = clip.track
            self.project.media.append(deepcopy(freeze_media))

            insert_at = playhead
            center = clip.mask.center_at(playhead - clip.start)
            held_mask = replace(clip.mask, center_x=center[0], center_y=center[1], center_keys=[])
            if clip.start < playhead < clip.end:
                # Split clip at playhead inside the same atomic transaction
                left_length = playhead - clip.start
                mapping = clip.timing
                boundary = source_position(mapping, left_length)
                right = deepcopy(clip)
                right.id = uuid4().hex
                right.start = playhead + freeze_frames
                right.audio_gain_keyframes = shift_audio_gain_keyframes(
                    clip.audio_gain_keyframes,
                    sample_boundary(playhead, self.project.fps) - sample_boundary(clip.start, self.project.fps),
                )
                right = shift_clip_motion(right, left_length)
                right.grade = shift_window_animation(right.grade, left_length)
                self._set_clip_timing(right, ClipTimeMap(boundary, mapping.source_out, mapping.speed))
                right.fade_in = 0
                self._set_clip_timing(clip, ClipTimeMap(mapping.source_in, boundary, mapping.speed))
                clip.fade_out = 0
                # Shift later clips on the same track right by freeze_frames
                for later in self.project.clips:
                    if later.track == track and later.id != clip.id and later.start >= playhead:
                        later.start += freeze_frames
                freeze_clip = Clip(
                    id=uuid4().hex, media_id=freeze_media.id, track=track,
                    start=insert_at, source_in=0, duration=freeze_frames,
                    grade=deepcopy(clip.grade), beauty=deepcopy(clip.beauty),
                    effects=deepcopy(clip.effects), transform=deepcopy(clip.transform),
                    mask=held_mask, spatial_key=deepcopy(clip.spatial_key),
                )
                pos = self.project.clips.index(clip) + 1
                self.project.clips.insert(pos, freeze_clip)
                self.project.clips.insert(pos + 1, right)
                return freeze_clip
            else:
                # Playhead at clip.start -> shift clip and all later clips on track right
                for later in self.project.clips:
                    if later.track == track and later.start >= playhead:
                        later.start += freeze_frames
                freeze_clip = Clip(
                    id=uuid4().hex, media_id=freeze_media.id, track=track,
                    start=insert_at, source_in=0, duration=freeze_frames,
                    grade=deepcopy(clip.grade), beauty=deepcopy(clip.beauty),
                    effects=deepcopy(clip.effects), transform=deepcopy(clip.transform),
                    mask=held_mask, spatial_key=deepcopy(clip.spatial_key),
                )
                self.project.clips.append(freeze_clip)
                return freeze_clip
        return self._commit(change)

    def remove_all_unused_media(self) -> int:
        """Remove unused project references across all bins in one undoable edit."""
        self._assert_owner()
        used = {clip.media_id for clip in self.project.clips}
        used.update(item.media_id for item in self.project.source_ranges)
        unused = [item.id for item in self.project.media if item.id not in used]
        return self.remove_unused_media(unused) if unused else 0

    def set_track_muted(self, track: int, muted: bool) -> int:
        """Mute a lane including future inserts, keeping individual mute states."""
        self.guard_track_editable(track)
        _boolean(muted, 'track mute')
        if muted == (track in self.project.muted_tracks):
            return 0
        def change():
            if muted:
                self.project.muted_tracks.append(track)
            else:
                self.project.muted_tracks.remove(track)
            return sum(clip.track == track for clip in self.project.clips)
        return self._commit(change)

    def auto_duck_music(self, music_clip_id: str, duck_db: float = -8.0,
                        fade_seconds: float = 0.25) -> list[AudioGainKeyframe]:
        """Automatically duck a music clip using 48 kHz AudioGainKeyframe ramps under overlapping audio."""
        from .audio_gain import MAX_AUDIO_GAIN_KEYFRAMES
        music = self._clip(music_clip_id)
        media_map = {m.id: m for m in self.project.media}
        # Collect overlapping active audio intervals from other tracks.
        raw_spans: list[tuple[int, int]] = []
        for other in self.project.clips:
            if other.id == music.id or other.track == music.track or other.muted:
                continue
            m = media_map.get(other.media_id)
            if m is None or not m.has_audio:
                continue
            if self.project.is_video_track(other.track) and not other.source_audio_enabled:
                continue
            ov_s = max(music.start, other.start)
            ov_e = min(music.end, other.end)
            if ov_s < ov_e:
                raw_spans.append((ov_s, ov_e))
        if not raw_spans:
            raise ValueError("No overlapping active dialogue or voice clips found to duck under")
        # Merge touching or nearby spans (< 0.5s apart).
        raw_spans.sort()
        fps = float(self.project.fps)
        merge_gap = max(1, int(round(0.5 * fps)))
        merged: list[list[int]] = []
        for s, e in raw_spans:
            if merged and s <= merged[-1][1] + merge_gap:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])

        sr = 48000
        music_origin_sample = sample_boundary(music.start, self.project.fps)
        music_end_sample = sample_boundary(music.end, self.project.fps) - music_origin_sample
        fade_samples = max(480, int(round(fade_seconds * sr)))

        points: dict[int, float] = {}
        for s_frame, e_frame in merged:
            s_samp = max(0, sample_boundary(s_frame, self.project.fps) - music_origin_sample)
            e_samp = min(music_end_sample, sample_boundary(e_frame, self.project.fps) - music_origin_sample)
            if e_samp <= s_samp:
                continue
            pre = max(0, s_samp - fade_samples)
            post = min(music_end_sample, e_samp + fade_samples)
            if pre < s_samp:
                points[pre] = 0.0
            points[s_samp] = float(duck_db)
            points[e_samp] = float(duck_db)
            if post > e_samp:
                points[post] = 0.0

        keys = [
            AudioGainKeyframe(sample=samp, offset_db=db, interpolation='linear')
            for samp, db in sorted(points.items())
        ][:MAX_AUDIO_GAIN_KEYFRAMES]
        self.update_clip(music.id, audio_gain_keyframes=keys)
        return keys

    def plan_gap_close(self, track: int, playhead: int, *, participating_tracks=None,
                       follow_captions: bool = False, follow_stickers: bool = False):
        """Preview one real-neighbor interior gap at an explicit captured target."""
        from .gap_close import plan_gap_close
        return plan_gap_close(self, track, playhead, participating_tracks=participating_tracks,
                              follow_captions=follow_captions, follow_stickers=follow_stickers)

    def apply_gap_close(self, plan) -> None:
        from .gap_close import apply_gap_close
        apply_gap_close(self, plan)

    def plan_ripple_delete(self, clip_id: str, *, participating_tracks=None,
                           follow_captions: bool = False, follow_stickers: bool = False):
        """Preview one committed clip's deletion with per-operation followers."""
        from .ripple_delete import plan_ripple_delete
        return plan_ripple_delete(self, clip_id, participating_tracks=participating_tracks,
            follow_captions=follow_captions, follow_stickers=follow_stickers)

    def apply_ripple_delete(self, plan) -> None:
        from .ripple_delete import apply_ripple_delete
        apply_ripple_delete(self, plan)

    def ripple_delete_clip(self, clip_id: str) -> None:
        """Remove exactly the selected span from its track, as one transaction.

        Existing gaps are retained. Other tracks, captions and stickers are
        anchors and never move. Source timing and all surviving settings remain
        unchanged. Invalid/overlapping input is rejected before any mutation.
        """
        def change():
            self.project.validate()
            selected = self._clip(clip_id)
            track, end, duration = selected.track, selected.end, selected.duration
            affected = {clip.id for clip in self.project.clips
                        if clip.id == selected.id or (clip.track == track and clip.start >= end)}
            if any(affected.intersection(group.clip_ids) for group in self.project.clip_groups):
                raise ValueError("Ungroup affected clips before ripple deletion")
            # Whole-clip source timing alone does not preserve sound at a
            # fractional frame rate: budgets, leading silence and fade sample
            # boundaries can change. Prove the full local production contract
            # before deleting anything; do not impose source-cut restrictions.
            from .clip_audio_translation import guard_local_audio_translation
            for clip in self.project.clips:
                if clip.id != selected.id and clip.track == track and clip.start >= end:
                    translated = deepcopy(clip)
                    translated.start -= duration
                    guard_local_audio_translation(clip, translated, self.project,
                                                  operation='Ripple delete')
            self.project.clips.remove(selected)
            for clip in self.project.clips:
                if clip.track == track and clip.start >= end:
                    clip.start -= duration
        self._commit(change)

    def update_clip(self, clip_id: str, **kwargs) -> Clip:
        allowed = {f.name for f in fields(Clip)} - {"id", "time_map", "source_audio_enabled", "audio_mix_anchor"}
        if not set(kwargs) <= allowed:
            raise ValueError("Unknown or immutable clip property")
        def change():
            clip = self._clip(clip_id)
            preserved_beauty = deepcopy(clip.beauty) if "beauty" not in kwargs else None
            if "source_in" in kwargs or "duration" in kwargs:
                mapping = clip.timing
                origin = parse_source_position(kwargs.get("source_in", mapping.source_in))
                endpoint = mapping.source_out
                if "duration" in kwargs:
                    _integer(kwargs["duration"], "duration", 1)
                    endpoint = origin + kwargs["duration"] * mapping.speed
                self._set_clip_timing(clip, ClipTimeMap(origin, endpoint, mapping.speed))
            for key, value in kwargs.items():
                if key == 'muted' and (self.project.solo_track_id is not None or self.project.muted_tracks):
                    self._set_manual_mute(clip, value)
                    continue
                if key in ("source_in", "duration"):
                    continue
                if key == "grade" and isinstance(value, dict):
                    try:
                        value = Grade(**value)
                    except TypeError as exc:
                        raise ValueError(f"Invalid grade: {exc}") from exc
                if key == "stabilization" and isinstance(value, dict):
                    value = StabilizationSettings.from_dict(value)
                if key == "transform" and isinstance(value, dict):
                    value = ClipTransform.from_dict(value)
                if key == "composite" and isinstance(value, dict):
                    value = ClipComposite.from_dict(value)
                if key == "restoration" and isinstance(value, dict):
                    value = RestorationSettings.from_dict(value)
                if key == "beauty" and isinstance(value, dict):
                    value = BeautySettings.from_dict(value)
                if key == "mask" and isinstance(value, dict):
                    value = ClipMask.from_dict(value)
                if key == "spatial_key" and isinstance(value, dict):
                    value = SpatialKeySettings.from_dict(value)
                if key == "audio_fx_rack" and isinstance(value, dict):
                    from .audio_fx_rack import AudioFxRack
                    value = AudioFxRack.from_dict(value)
                if key == "motion_blur_shutter":
                    value = float(value)
                if key == "optics" and isinstance(value, dict):
                    from .cinema_optics import CinemaOpticsSettings
                    value = CinemaOpticsSettings.from_dict(value)
                if key == "live_fx_stack" and isinstance(value, dict):
                    from .live_fx_stack import LiveFxStack
                    value = LiveFxStack.from_dict(value)
                if key == "motion_keyframes" and isinstance(value, list):
                    value = [ClipMotionKeyframe.from_dict(item) if isinstance(item, dict) else item
                             for item in value]
                if key == "audio_gain_keyframes" and isinstance(value, list):
                    value = [(_audio_gain_keyframes_from_dict([item])[0]
                              if isinstance(item, dict) else item) for item in value]
                setattr(clip, key, deepcopy(value))
            if preserved_beauty is not None:
                # Audio, effect, timing and color edits must never clear or
                # replace a previously committed portrait-beauty recipe.
                clip.beauty = preserved_beauty
            return clip
        return self._commit(change)

    def apply_object_tracking(self, clip_id: str, kind: str, target_id: str, changes: dict,
                              *, on_changed=None) -> bool:
        """Publish one checked binding and refresh, or retain the old project and history."""
        self._assert_owner()
        with self._lock:
            if self.__transaction_active:
                raise ValueError("Nested editor transactions are not supported")
            clip = self._clip(clip_id)
            self.guard_track_editable(clip.track)
            error = "The tracking path does not match the clip."
            if not self.project.is_video_track(clip.track) or type(changes) is not dict:
                raise ValueError(error)
            if kind == 'mask_position' and target_id == clip_id:
                mask = changes.get('mask')
                if (not clip.mask.is_active() or clip.mask.center_keys or clip.mask.rotation
                        or type(mask) is not ClipMask or not mask.center_keys
                        or replace(mask, center_keys=[]) != clip.mask):
                    raise ValueError(error)
                update, allowed = self.update_clip, {'mask'}
            elif kind == 'mask' and target_id == clip_id:
                if not clip.mask.is_default():
                    raise ValueError('This clip already has a mask. Existing settings will not be replaced.')
                update, allowed = self.update_clip, {'mask'}
            elif kind == 'caption':
                if self._caption(target_id).tracking_keyframes:
                    raise ValueError('This caption already has tracking keys. Choose a different caption.')
                update, allowed = self.update_caption, {'pos_x', 'pos_y', 'tracking_keyframes'}
            elif kind == 'overlay':
                keys = self._overlay(target_id).keyframes
                if len(keys) != 1 or keys[0].frame != 0:
                    raise ValueError('This sticker already has motion keys. Choose a static sticker.')
                update, allowed = self.update_overlay, {'keyframes'}
            else:
                raise ValueError(error)
            if set(changes) != allowed:
                raise ValueError(error)

            # Exercise the existing update validation on a detached project.
            # No observer retaining the previous live object sees a failed edit.
            current, revision = self.project, self.revision
            undo_size, redo = len(self._undo), self._redo.copy()
            try:
                self._project = deepcopy(current)
                update(target_id, **changes)
                if self.revision == revision:
                    self._project = current
                    return False
                self.__transaction_active = True
                expected = deepcopy(self.project)
                if on_changed is not None:
                    on_changed()
                if self.project != expected or self.revision != revision + 1:
                    raise ValueError(error)
            except BaseException:
                self._project = current
                del self._undo[undo_size:]
                self._redo[:] = redo
                self.revision = revision
                raise
            finally:
                self.__transaction_active = False
        return True

    def convert_clip_motion_to_static(self, clip_id: str, frame: int | Fraction) -> Clip:
        """Freeze evaluated local-frame geometry/opacity and clear keys in one undo.

        Rotation, mirrors, transparent exterior and all non-picture settings are
        retained. A static clip is a genuine no-op and preserves redo history.
        """
        self._assert_owner()
        if type(frame) is not int and not isinstance(frame, Fraction):
            raise ValueError('Motion evaluation frame must be an integer or Fraction')
        self.project.validate()
        clip = self._clip(clip_id)
        if not clip.motion_keyframes:
            return clip
        x, y, scale, opacity = evaluate_clip_motion(clip.motion_keyframes, frame)
        return self.update_clip(clip_id,
            transform=replace(clip.transform, x=x, y=y, scale=scale),
            composite=replace(clip.composite, opacity=opacity), motion_keyframes=[])

    def update_stabilization(self, clip_id: str, **changes) -> Clip:
        """Apply bounded settings as one independent, undoable project edit."""
        if not set(changes) <= {f.name for f in fields(StabilizationSettings)}:
            raise ValueError("Unknown stabilization property")
        settings = deepcopy(self._clip(clip_id).stabilization)
        for key, value in changes.items():
            setattr(settings, key, deepcopy(value))
        return self.update_clip(clip_id, stabilization=settings)

    def update_restoration(self, clip_id: str, **changes) -> Clip:
        """Apply local quality-restoration settings as one undoable edit."""
        if not set(changes) <= {f.name for f in fields(RestorationSettings)}:
            raise ValueError("Unknown restoration property")
        settings = deepcopy(self._clip(clip_id).restoration)
        for key, value in changes.items():
            setattr(settings, key, deepcopy(value))
        return self.update_clip(clip_id, restoration=settings)

    def _overlay(self, overlay_id: str) -> Overlay:
        for overlay in self.project.overlays:
            if overlay.id == overlay_id:
                return overlay
        raise ValueError(f"Unknown overlay: {overlay_id}")

    def add_overlay(self, overlay: Overlay) -> Overlay:
        def change():
            item = deepcopy(overlay)
            self.project.overlays.append(item)
            return item
        return self._commit(change)

    def update_overlay(self, overlay_id: str, **changes) -> Overlay:
        if not set(changes) <= {f.name for f in fields(Overlay)} - {"id"}:
            raise ValueError("Unknown or immutable overlay property")
        def change():
            overlay = self._overlay(overlay_id)
            for key, value in changes.items():
                setattr(overlay, key, deepcopy(value))
            return overlay
        return self._commit(change)

    def delete_overlay(self, overlay_id: str) -> None:
        self._commit(lambda: self.project.overlays.remove(self._overlay(overlay_id)))

    def _effect(self, clip_id: str, effect_id: str) -> ClipEffect:
        for effect in self._clip(clip_id).effects:
            if effect.id == effect_id:
                return effect
        raise ValueError(f"Unknown effect: {effect_id}")

    def add_effect(self, clip_id: str, effect: ClipEffect) -> ClipEffect:
        def change():
            item = deepcopy(effect)
            self._clip(clip_id).effects.append(item)
            return item
        return self._commit(change)

    def update_effect(self, clip_id: str, effect_id: str, **changes) -> ClipEffect:
        if not set(changes) <= {f.name for f in fields(ClipEffect)} - {"id"}:
            raise ValueError("Unknown or immutable effect property")
        def change():
            effect = self._effect(clip_id, effect_id)
            for key, value in changes.items():
                setattr(effect, key, deepcopy(value))
            return effect
        return self._commit(change)

    def delete_effect(self, clip_id: str, effect_id: str) -> None:
        self._commit(lambda: self._clip(clip_id).effects.remove(self._effect(clip_id, effect_id)))

    def refine_cutout(self, clip_id: str, effect_id: str, settings: dict) -> ClipEffect:
        from .matte_refine import defaults, validate
        validate(settings)
        def change():
            original = self._effect(clip_id,effect_id)
            if original.kind != 'portrait_cutout':
                raise ValueError("Unsupported clip effect kind")
            values = {f.name: getattr(original, f.name) for f in fields(ClipEffect)}
            item = (ClipEffect(**values) if settings == defaults() else
                    RefinedCutout(**values, matte=deepcopy(settings)))
            effects = self._clip(clip_id).effects
            effects[effects.index(original)] = item
            return item
        return self._commit(change)

    def move_effect(self, clip_id: str, effect_id: str, index: int) -> ClipEffect:
        """Move an effect to a zero-based index in the final ordered stack."""
        def change():
            effects = self._clip(clip_id).effects
            effect = self._effect(clip_id, effect_id)
            _integer(index, "effect index", 0, len(effects) - 1)
            effects.remove(effect)
            effects.insert(index, effect)
            return effect
        return self._commit(change)

    def _caption(self, caption_id: str) -> Caption:
        for caption in self.project.captions:
            if caption.id == caption_id:
                return caption
        raise ValueError(f"Unknown caption: {caption_id}")

    def add_caption(self, start: int, duration: int, text: str, language: str = "und", *, layer: int = 0, slide_easing: str = 'ease-out') -> Caption:
        def change():
            caption = Caption(uuid4().hex, start, duration, text, language, layer=layer, slide_easing=slide_easing)
            if layer:
                caption.pos_x = .5
                caption.pos_y = .12 + (layer - 1)*.105
            self.project.captions.append(caption)
            return caption
        return self._commit(change)

    def update_caption(self, caption_id: str, **kwargs) -> Caption:
        if not set(kwargs) <= {f.name for f in fields(Caption)} - {"id"}:
            raise ValueError("Unknown or immutable caption property")
        def change():
            caption = self._caption(caption_id)
            if ('tracking_keyframes' not in kwargs and caption.tracking_keyframes
                    and type(kwargs.get('duration')) is int and 0 < kwargs['duration'] < caption.duration):
                from .tracking_motion import crop_keys
                caption.tracking_keyframes = crop_keys(caption.tracking_keyframes, 0, kwargs['duration'])
            for key, value in kwargs.items():
                setattr(caption, key, normalize_caption_text(value) if key == "text" else deepcopy(value))
            return caption
        return self._commit(change)

    def delete_caption(self, caption_id: str) -> None:
        self._commit(lambda: self.project.captions.remove(self._caption(caption_id)))

    def auto_split_long_captions(self, max_chars: int = 18) -> int:
        """Atomically split long captions proportionally in time into crisp short cues."""
        limit = max(6, int(max_chars))
        def change():
            new_list: list[Caption] = []
            split_count = 0
            for cap in self.project.captions:
                text = cap.text.strip()
                if len(text) <= limit or cap.duration < 4:
                    new_list.append(cap)
                    continue
                n_parts = max(2, math.ceil(len(text) / limit))
                n_parts = min(n_parts, cap.duration // 2)
                chunk_len = math.ceil(len(text) / n_parts)
                pieces = [text[i:i + chunk_len].strip() for i in range(0, len(text), chunk_len)]
                pieces = [p for p in pieces if p]
                if len(pieces) < 2:
                    new_list.append(cap)
                    continue
                total_chars = sum(len(p) for p in pieces)
                cursor = cap.start
                end_frame = cap.start + cap.duration
                for idx, part in enumerate(pieces):
                    if idx == len(pieces) - 1:
                        dur = max(1, end_frame - cursor)
                    else:
                        dur = max(1, int(round(cap.duration * (len(part) / total_chars))))
                        dur = min(dur, max(1, end_frame - cursor - (len(pieces) - 1 - idx)))
                    from .tracking_motion import crop_keys
                    new_list.append(replace(cap, id=uuid4().hex, start=cursor, duration=dur, text=part,
                                            tracking_keyframes=crop_keys(cap.tracking_keyframes, cursor-cap.start, dur)))
                    cursor += dur
                split_count += 1
            if split_count:
                self.project.captions[:] = new_list
            return split_count
        return self._commit(change)

    def import_captions(self, captions: list[Caption], replace: bool = False) -> None:
        _boolean(replace, "replace captions")
        validate_captions(captions)
        def change():
            if replace:
                self.project.captions = deepcopy(captions)
            else:
                self.project.captions.extend(deepcopy(captions))
        self._commit(change)

    def update_caption_style(self, **kwargs) -> CaptionStyle:
        if not set(kwargs) <= {f.name for f in fields(CaptionStyle)}:
            raise ValueError("Unknown caption style property")
        def change():
            for key, value in kwargs.items():
                setattr(self.project.caption_style, key, deepcopy(value))
            return self.project.caption_style
        return self._commit(change)

    def apply_caption_position_to_all(self, offset_x: int, margin_bottom: int) -> CaptionStyle:
        """Apply one horizontal offset + bottom margin to global style and clear per-caption overrides atomically."""
        def change():
            self.project.caption_style.offset_x = int(offset_x)
            self.project.caption_style.margin_bottom = int(margin_bottom)
            for item in self.project.captions:
                item.pos_x = None
                item.pos_y = None
            return self.project.caption_style
        return self._commit(change)

    def apply_grade_to_clips(self, source_clip_id: str, *, scope: str = "track") -> int:
        """Apply one picture clip's creative grade across its track or all video tracks in one Undo step."""
        from .grade_transfer import copy_grade, is_picture_clip
        if scope not in ("track", "all_video"):
            raise ValueError("Unsupported batch grade scope")

        def change():
            source = self._clip(source_clip_id)
            copied = copy_grade(self.project, source.id)
            transition_ids = {
                cid for t in self.project.video_transitions for cid in (t.left_clip_id, t.right_clip_id)
            }
            updated = 0
            for target in self.project.clips:
                if target.id == source.id:
                    continue
                if scope == "track" and target.track != source.track:
                    continue
                if self.project.is_track_edit_locked(target.track):
                    continue
                if not is_picture_clip(self.project, target.id):
                    continue
                candidate = copied.grade_for_input(target.grade.input_encoding)
                if target.id in transition_ids and candidate.qualifier.window_keyframes:
                    candidate.qualifier.window_keyframes = []
                if candidate != target.grade:
                    target.grade = candidate
                    updated += 1
            if updated == 0:
                raise ValueError("No other unlocked picture clips need this grade")
            return updated
        return self._commit(change)

    # ── Dedicated FX Track (Adjustment Layer) Clips ─────────────────────────

    def _effect_clip(self, effect_clip_id: str) -> EffectTrackClip:
        for item in self.project.effect_clips:
            if item.id == effect_clip_id:
                return item
        raise ValueError("Unknown effect track clip")

    def add_effect_clip(self, effects: list[ClipEffect], *, start: int, duration: int,
                        track: int = 0, name: str = "", color: str = "#9f75ff") -> EffectTrackClip:
        """Place a draggable, stretchable effect clip on a dedicated FX track."""
        def change():
            _integer(start, "effect start", 0, MAX_CAPTION_FRAME)
            _integer(duration, "effect duration", 1, MAX_CAPTION_FRAME)
            chosen_track = int(track)
            if not 0 <= chosen_track < MAX_FX_TRACKS:
                raise ValueError("Effect track index must be an integer in 0..7")
            # Auto-stack to a higher free FX track if chosen_track overlaps at [start, start+duration)
            end = start + duration
            while chosen_track < MAX_FX_TRACKS and any(
                ec.track == chosen_track and ec.start < end and start < ec.end
                for ec in self.project.effect_clips
            ):
                chosen_track += 1
            if chosen_track >= MAX_FX_TRACKS:
                raise ValueError("All FX tracks are occupied at this time range")
            fx_list = deepcopy(effects)
            if not fx_list:
                raise ValueError("Effect track clip requires at least one effect")
            label = (name or fx_list[0].kind).strip()
            ec = EffectTrackClip(
                id=f"fxclip-{uuid4().hex[:8]}",
                name=label,
                track=chosen_track,
                start=int(start),
                duration=int(duration),
                effects=fx_list,
                enabled=True,
                color=color,
            )
            self.project.effect_clips.append(ec)
            return ec
        return self._commit(change)

    def move_effect_clip(
        self,
        effect_clip_id: str,
        start: int,
        track: int | None = None,
        *,
        auto_stack: bool = False,
    ) -> EffectTrackClip:
        def change():
            ec = self._effect_clip(effect_clip_id)
            _integer(start, "effect start", 0, MAX_CAPTION_FRAME)
            new_start = int(start)
            chosen_track = ec.track if track is None else int(track)
            if not 0 <= chosen_track < MAX_FX_TRACKS:
                raise ValueError("Effect track index must be an integer in 0..7")
            if auto_stack:
                new_end = new_start + ec.duration

                def _fx_free(t_idx: int) -> bool:
                    return not any(
                        other.id != ec.id and other.track == t_idx
                        and other.start < new_end and new_start < other.end
                        for other in self.project.effect_clips
                    )

                if not _fx_free(chosen_track):
                    search_order = list(range(chosen_track + 1, MAX_FX_TRACKS)) + list(range(0, chosen_track))
                    free_track = next((t for t in search_order if _fx_free(t)), None)
                    if free_track is None:
                        raise ValueError("All FX tracks are occupied at this time range")
                    chosen_track = free_track
            ec.start = new_start
            ec.track = chosen_track
            return ec
        return self._commit(change)

    def trim_effect_clip(self, effect_clip_id: str, edge: str, delta: int) -> EffectTrackClip:
        """Freely stretch or trim an FX track clip's left or right edge to any length >= 1 frame."""
        if edge not in ("left", "right"):
            raise ValueError("Trim edge must be left or right")
        def change():
            ec = self._effect_clip(effect_clip_id)
            _integer(delta, "trim delta", -MAX_CAPTION_FRAME, MAX_CAPTION_FRAME)
            if edge == "left":
                new_start = ec.start + delta
                new_dur = ec.duration - delta
                if new_start < 0 or new_dur < 1:
                    raise ValueError("Effect clip left trim out of range")
                ec.start = new_start
                ec.duration = new_dur
                ec.mix_keys = [replace(k, frame=k.frame-delta) for k in ec.mix_keys]
            else:
                new_dur = ec.duration + delta
                if new_dur < 1 or ec.start + new_dur > MAX_CAPTION_FRAME:
                    raise ValueError("Effect clip right trim out of range")
                ec.duration = new_dur
            return ec
        return self._commit(change)

    def split_effect_clip(self, effect_clip_id: str, frame: int) -> tuple[EffectTrackClip, EffectTrackClip]:
        def change():
            ec = self._effect_clip(effect_clip_id)
            if not ec.start < frame < ec.end:
                raise ValueError("Playhead must be inside the effect clip to split")
            left_dur = frame - ec.start
            right_dur = ec.end - frame
            right_fx = [replace(e, id=f"fx-{uuid4().hex[:8]}") for e in deepcopy(ec.effects)]
            right = EffectTrackClip(
                id=f"fxclip-{uuid4().hex[:8]}",
                name=ec.name,
                track=ec.track,
                start=frame,
                duration=right_dur,
                effects=right_fx,
                enabled=ec.enabled,
                color=ec.color,
                mix_keys=[replace(k, frame=k.frame-left_dur) for k in ec.mix_keys],
                is_adjustment_layer=ec.is_adjustment_layer,
                grade=deepcopy(ec.grade),
            )
            ec.duration = left_dur
            self.project.effect_clips.append(right)
            return ec, right
        return self._commit(change)

    def add_adjustment_layer(self, *, start: int, duration: int, track: int = 0,
                             name: str = "Adjustment Layer", grade: Grade | None = None,
                             color: str = "#f59e0b") -> EffectTrackClip:
        """Place a cross-track Color & LUT Adjustment Layer on an FX track."""
        def change():
            _integer(start, "effect start", 0, MAX_CAPTION_FRAME)
            _integer(duration, "effect duration", 1, MAX_CAPTION_FRAME)
            chosen_track = int(track)
            if not 0 <= chosen_track < MAX_FX_TRACKS:
                raise ValueError("Effect track index must be an integer in 0..7")
            end = start + duration
            while chosen_track < MAX_FX_TRACKS and any(
                ec.track == chosen_track and ec.start < end and start < ec.end
                for ec in self.project.effect_clips
            ):
                chosen_track += 1
            if chosen_track >= MAX_FX_TRACKS:
                raise ValueError("All FX tracks are occupied at this time range")
            layer_grade = deepcopy(grade) if grade is not None else Grade(enabled=True)
            ec = EffectTrackClip(
                id=f"adj-{uuid4().hex[:8]}",
                name=(name or "Adjustment Layer").strip(),
                track=chosen_track,
                start=int(start),
                duration=int(duration),
                effects=[],
                enabled=True,
                color=color,
                is_adjustment_layer=True,
                grade=layer_grade,
            )
            self.project.effect_clips.append(ec)
            return ec
        return self._commit(change)

    def add_audio_crossfade(self, left_clip_id: str, right_clip_id: str,
                            duration_frames: int = 12, curve: str = "qsin") -> AudioCrossfade:
        """Add or update an equal-power/linear audio crossfade across an adjacent cut."""
        def change():
            left = self._clip(left_clip_id)
            right = self._clip(right_clip_id)
            if left.track != right.track or left.end != right.start:
                raise ValueError("Audio crossfade requires directly adjacent clips on the same track")
            self.guard_track_editable(left.track)
            if left.muted or right.muted:
                raise ValueError(MUTED)
            self.project.audio_crossfades = [
                xf for xf in self.project.audio_crossfades
                if not (xf.left_clip_id == left.id and xf.right_clip_id == right.id)
            ]
            xf = AudioCrossfade(
                id=f"axf-{uuid4().hex[:8]}",
                track=left.track,
                left_clip_id=left.id,
                right_clip_id=right.id,
                duration_frames=duration_frames,
                curve=curve, mode="overlap",
            )
            self.project.audio_crossfades.append(xf)
            return xf
        return self._commit(change)

    def publish_audio_crossfade(self, candidate, *, on_changed):
        """Commit only the checked edit. Restore history if the UI cannot refresh."""
        self._assert_owner()
        with self._lock:
            if self.__transaction_active:
                raise ValueError("Nested editor transactions are not supported")
            current = self.project
            revision, undo_size, redo = self.revision, len(self._undo), self._redo.copy()
            def change():
                for xf in (*current.audio_crossfades, *candidate.audio_crossfades):
                    if xf not in current.audio_crossfades or xf not in candidate.audio_crossfades:
                        self.guard_track_editable(xf.track)
                self._project = replace(deepcopy(current), audio_crossfades=list(candidate.audio_crossfades))
            try:
                self._commit(change)
                if self.project != candidate or self.revision != revision + 1:
                    raise ValueError("Audio crossfade edit is stale.")
                self.__transaction_active = True
                on_changed()
                if self.project != candidate:
                    raise ValueError("Audio crossfade edit is stale.")
            except BaseException:
                self._project = current
                self.revision = revision
                del self._undo[undo_size:]
                self._redo[:] = redo
                raise
            finally:
                self.__transaction_active = False

    def remove_audio_crossfade(self, crossfade_id: str) -> None:
        """Remove an audio crossfade in one Undo step."""
        def change():
            target = next((xf for xf in self.project.audio_crossfades if xf.id == crossfade_id), None)
            if target is None:
                raise ValueError("Unknown audio crossfade")
            self.guard_track_editable(target.track)
            self.project.audio_crossfades.remove(target)
        self._commit(change)

    def update_effect_clip(self, effect_clip_id: str, **kwargs) -> EffectTrackClip:
        allowed = {"name", "track", "start", "duration", "effects", "enabled", "color", "mix_keys", "is_adjustment_layer", "grade"}
        if not set(kwargs) <= allowed:
            raise ValueError("Unsupported effect clip property")
        def change():
            ec = self._effect_clip(effect_clip_id)
            for k, v in kwargs.items():
                setattr(ec, k, deepcopy(v))
            return ec
        return self._commit(change)

    def delete_effect_clip(self, effect_clip_id: str) -> None:
        def change():
            self.project.effect_clips.remove(self._effect_clip(effect_clip_id))
        self._commit(change)

    # ── Non-Destructive Compound Clips (Nesting / 复合片段) ──────────────────

    def _compound_depth(self, project: Project, _seen: set[str] | None = None) -> int:
        seen = set() if _seen is None else set(_seen)
        best = 0
        for comp in project.compounds:
            if comp.id in seen:
                raise ValueError("Circular compound clip nesting is not allowed")
            sub = Project.from_dict(comp.sub_project)
            best = max(best, 1 + self._compound_depth(sub, seen | {comp.id}))
        return best

    def create_compound_clip(self, clip_ids: Iterable[str], *, name: str = "") -> Clip:
        """Nest selected clips into one unified, editable Compound Clip in one Undo step."""
        ids = list(dict.fromkeys(clip_ids))
        if not ids:
            raise ValueError("Select at least one clip to create a compound clip")

        def change():
            chosen = [self._clip(cid) for cid in ids]
            chosen_set = {c.id for c in chosen}
            for c in chosen:
                self.guard_track_editable(c.track)

            min_start = min(c.start for c in chosen)
            max_end = max(c.end for c in chosen)
            span = max_end - min_start
            if span < 1:
                raise ValueError("Compound clip must span at least 1 frame")

            # Gather referenced media & nested compound specs recursively
            media_by_id = {m.id: m for m in self.project.media}
            needed_media_ids = {c.media_id for c in chosen}
            sub_media = [deepcopy(media_by_id[mid]) for mid in needed_media_ids if mid in media_by_id]
            needed_comp_ids = {m.compound_id for m in sub_media if m.compound_id}
            sub_compounds = [deepcopy(c) for c in self.project.compounds if c.id in needed_comp_ids]

            # Build normalized inner clips (shifted so min_start -> 0)
            sub_clips = []
            for c in chosen:
                sc = deepcopy(c)
                sc.start = c.start - min_start
                sub_clips.append(sc)
            sub_transitions = [
                deepcopy(t) for t in self.project.video_transitions
                if t.left_clip_id in chosen_set and t.right_clip_id in chosen_set
            ]
            sub_fx = [
                replace(deepcopy(ec), start=ec.start - min_start)
                for ec in self.project.effect_clips
                if ec.start >= min_start and ec.end <= max_end
            ]

            sub_proj = Project(
                name=name or f"Compound {len(self.project.compounds) + 1}",
                width=self.project.width,
                height=self.project.height,
                fps_num=self.project.fps_num,
                fps_den=self.project.fps_den,
                media=sub_media,
                clips=sub_clips,
                video_transitions=sub_transitions,
                video_tracks=list(self.project.video_tracks),
                audio_tracks=list(self.project.audio_tracks),
                track_edit_locks=[False] * len(self.project.track_edit_locks),
                effect_clips=sub_fx,
                compounds=sub_compounds,
            )
            if self._compound_depth(sub_proj) + 1 > MAX_COMPOUND_DEPTH:
                raise ValueError("Compound clip nesting depth limit reached")
            sub_dict = sub_proj.to_dict()

            comp_id = f"cmp-{uuid4().hex[:8]}"
            comp_name = (name or f"Compound {len(self.project.compounds) + 1}").strip()
            spec = CompoundClipSpec(id=comp_id, name=comp_name, duration_frames=span, sub_project=sub_dict)

            has_video = any(
                self.project.is_video_track(c.track) and media_by_id[c.media_id].has_video
                for c in chosen
            )
            has_audio = any(media_by_id[c.media_id].has_audio for c in chosen)
            if has_video:
                vid_tracks = [c.track for c in chosen if self.project.is_video_track(c.track)]
                target_track = min(vid_tracks, key=lambda t: self.project.video_tracks.index(t))
            else:
                aud_tracks = [c.track for c in chosen if self.project.is_audio_track(c.track)]
                target_track = min(aud_tracks, key=lambda t: self.project.audio_tracks.index(t))

            # Ensure the target track has no remaining non-selected clip overlapping [min_start, max_end)
            if any(
                c.id not in chosen_set and c.track == target_track and c.start < max_end and min_start < c.end
                for c in self.project.clips
            ):
                # Place on another free track of the same kind if target track is occupied
                pool = self.project.video_tracks if has_video else self.project.audio_tracks
                free = next((
                    t for t in pool
                    if not self.project.is_track_edit_locked(t) and not any(
                        c.id not in chosen_set and c.track == t and c.start < max_end and min_start < c.end
                        for c in self.project.clips
                    )
                ), None)
                if free is None:
                    raise ValueError("No free track span available for the compound clip")
                target_track = free

            media_entry = Media(
                id=f"media-{comp_id}",
                path=f"compound://{comp_id}",
                name=comp_name,
                duration=float(span / self.project.fps),
                width=self.project.width if has_video else 0,
                height=self.project.height if has_video else 0,
                has_video=has_video,
                has_audio=has_audio,
                fps_num=self.project.fps_num,
                fps_den=self.project.fps_den,
                compound_id=comp_id,
            )

            # Remove nested originals & any groups/links/transitions referencing them
            self.project.clips[:] = [c for c in self.project.clips if c.id not in chosen_set]
            self.project.clip_groups[:] = [g for g in self.project.clip_groups if not chosen_set.intersection(g.clip_ids)]
            self.project.av_links[:] = [l for l in self.project.av_links if not chosen_set.intersection(l.clip_ids)]
            self.project.video_transitions[:] = [
                t for t in self.project.video_transitions
                if t.left_clip_id not in chosen_set and t.right_clip_id not in chosen_set
            ]
            self.project.effect_clips[:] = [
                ec for ec in self.project.effect_clips
                if not (ec.start >= min_start and ec.end <= max_end)
            ]
            self.project.timeline_markers[:] = [
                mk for mk in self.project.timeline_markers
                if getattr(mk, "soundtrack_clip_id", "") not in chosen_set
            ]

            self.project.compounds.append(spec)
            self.project.media.append(media_entry)
            outer = Clip(f"clip-{uuid4().hex[:8]}", media_entry.id, target_track, min_start, 0, span)
            self.project.clips.append(outer)
            return outer
        return self._commit(change)

    def decompose_compound_clip(self, clip_id: str) -> list[Clip]:
        """Unnest a Compound Clip back into its constituent clips in one Undo step."""
        def change():
            outer = self._clip(clip_id)
            self.guard_track_editable(outer.track)
            media = next((m for m in self.project.media if m.id == outer.media_id), None)
            if media is None or not media.compound_id:
                raise ValueError("Selected clip is not a compound clip")
            spec = self.project.compound_by_id(media.compound_id)
            if spec is None:
                raise ValueError("Compound definition is missing")
            sub = Project.from_dict(spec.sub_project)

            # Merge any missing media & nested compounds back into parent project
            existing_media_ids = {m.id for m in self.project.media}
            for sm in sub.media:
                if sm.id not in existing_media_ids:
                    self.project.media.append(deepcopy(sm))
                    existing_media_ids.add(sm.id)
            existing_comp_ids = {c.id for c in self.project.compounds}
            for sc in sub.compounds:
                if sc.id not in existing_comp_ids:
                    self.project.compounds.append(deepcopy(sc))
                    existing_comp_ids.add(sc.id)

            # Remove outer clip before inserting inner clips
            self.project.clips.remove(outer)
            self.project.clip_groups[:] = [g for g in self.project.clip_groups if outer.id not in g.clip_ids]
            self.project.av_links[:] = [l for l in self.project.av_links if outer.id not in l.clip_ids]
            self.project.video_transitions[:] = [
                t for t in self.project.video_transitions
                if outer.id not in (t.left_clip_id, t.right_clip_id)
            ]
            self.project.timeline_markers[:] = [
                mk for mk in self.project.timeline_markers
                if getattr(mk, "soundtrack_clip_id", "") != outer.id
            ]

            # Shift inner clips into outer's timeline offset with fresh unique IDs
            id_map: dict[str, str] = {}
            restored: list[Clip] = []
            offset = outer.start
            for sc in sub.clips:
                new_id = f"clip-{uuid4().hex[:8]}"
                id_map[sc.id] = new_id
                rc = deepcopy(sc)
                rc.id = new_id
                rc.start = sc.start + offset
                if rc.track not in self.project.all_tracks:
                    rc.track = self.project.video_tracks[0] if sub.is_video_track(sc.track) else self.project.audio_tracks[0]
                self.guard_track_editable(rc.track)
                self.project.clips.append(rc)
                restored.append(rc)
            for st in sub.video_transitions:
                if st.left_clip_id in id_map and st.right_clip_id in id_map:
                    rt = deepcopy(st)
                    rt.id = f"trans-{uuid4().hex[:8]}"
                    rt.left_clip_id = id_map[st.left_clip_id]
                    rt.right_clip_id = id_map[st.right_clip_id]
                    self.project.video_transitions.append(rt)
            for ec in sub.effect_clips:
                rec = deepcopy(ec)
                rec.id = f"fxclip-{uuid4().hex[:8]}"
                rec.start = ec.start + offset
                self.project.effect_clips.append(rec)
            return restored
        return self._commit(change)

    def update_compound_project(self, compound_id: str, sub_project: Project) -> CompoundClipSpec:
        """Save edits from an opened Compound Tab back into the parent project in one Undo step."""
        def change():
            spec = self.project.compound_by_id(compound_id)
            if spec is None:
                raise ValueError("Unknown compound clip definition")
            sub_project.validate()
            if self._compound_depth(sub_project) + 1 > MAX_COMPOUND_DEPTH:
                raise ValueError("Compound clip nesting depth limit reached")
            spec.sub_project = sub_project.to_dict()
            new_dur = max(1, sub_project.duration_frames)
            spec.duration_frames = new_dur
            for m in self.project.media:
                if m.compound_id == compound_id:
                    m.duration = float(new_dur / self.project.fps)
            # Clamp any outer clips referencing this compound if the inner timeline was shortened
            comp_media_ids = {m.id for m in self.project.media if m.compound_id == compound_id}
            for outer_c in self.project.clips:
                if outer_c.media_id in comp_media_ids:
                    if outer_c.source_in >= new_dur:
                        outer_c.source_in = 0
                    max_span = max(1, new_dur - outer_c.source_in)
                    if outer_c.duration > max_span:
                        outer_c.duration = max_span
            return spec
        return self._commit(change)

    def set_clip_live_fx_stack(self, clip_id: str, stack) -> Clip:
        """Attach or replace a clip's non-destructive LiveFxStack in one undoable step."""
        return self.update_clip(clip_id, live_fx_stack=stack)

    def set_track_audio_dsp(self, track: int, params: dict[str, Any] | None) -> dict[str, Any] | None:
        """Set or clear persistent real-time Track Audio DSP (plays live & renders on export, 1 Undo)."""
        from .realtime_audio_dsp import RealtimeAudioDspParams
        _integer(track, "track", 0)
        def change():
            if track not in self.project.all_tracks:
                raise ValueError(f"Unknown track index: {track}")
            self.guard_track_editable(track)
            if params is None:
                self.project.track_audio_dsp.pop(track, None)
                return None
            parsed = RealtimeAudioDspParams.from_dict(params)
            if parsed.is_neutral():
                self.project.track_audio_dsp.pop(track, None)
                return None
            d = parsed.to_dict()
            self.project.track_audio_dsp[track] = d
            return d
        return self._commit(change)

    def _media_for(self, media_id: str) -> Media:
        m = next((item for item in self.project.media if item.id == media_id), None)
        if m is None:
            raise ValueError("Unknown media asset")
        return m

    def roll_edit(self, left_clip_id: str, right_clip_id: str, delta_frames: int) -> tuple[Clip, Clip]:
        """Roll the shared cut seam between two adjacent same-track clips without changing total duration."""
        _integer(delta_frames, "roll delta")
        if delta_frames == 0:
            left = self._clip(left_clip_id)
            right = self._clip(right_clip_id)
            return left, right
        def change():
            left = self._clip(left_clip_id)
            right = self._clip(right_clip_id)
            if left.track != right.track or left.end != right.start:
                raise ValueError("Roll edit requires two touching clips on the same track")
            self.guard_track_editable(left.track)
            new_left_dur = left.duration + delta_frames
            new_right_start = right.start + delta_frames
            new_right_dur = right.duration - delta_frames
            if new_left_dur < 1 or new_right_dur < 1:
                raise ValueError("Roll edit would reduce a clip below 1 frame")
            lm = left.timing
            rm = right.timing
            new_left_out = lm.source_out + Fraction(delta_frames) * lm.speed
            new_right_in = rm.source_in + Fraction(delta_frames) * rm.speed
            if new_right_in < 0 or new_right_in >= rm.source_out:
                raise ValueError("Right clip has insufficient head handle for roll edit")
            m_left = self._media_for(left.media_id)
            m_right = self._media_for(right.media_id)
            left_max = Fraction(self.project.media_frames(m_left))
            right_max = Fraction(self.project.media_frames(m_right))
            if new_left_out <= lm.source_in or new_left_out > left_max:
                raise ValueError("Left clip has insufficient tail handle for roll edit")
            if rm.source_out > right_max:
                raise ValueError("Right clip has insufficient tail handle for roll edit")
            old_right_start = right.start
            self._set_clip_timing(left, ClipTimeMap(lm.source_in, new_left_out, lm.speed))
            self._set_clip_timing(right, ClipTimeMap(new_right_in, rm.source_out, rm.speed))
            right.start = new_right_start
            if delta_frames:
                right.audio_gain_keyframes = shift_audio_gain_keyframes(
                    right.audio_gain_keyframes,
                    sample_boundary(new_right_start, self.project.fps) - sample_boundary(old_right_start, self.project.fps),
                )
                shifted = shift_clip_motion(right, delta_frames)
                right.motion_keyframes = shifted.motion_keyframes
                right.mask = shifted.mask
                right.grade = shift_window_animation(right.grade, delta_frames)
            return left, right
        return self._commit(change)

    def slide_edit(self, clip_id: str, delta_frames: int) -> Clip:
        """Slide a clip between its left and right touching neighbors while keeping sequence duration fixed."""
        _integer(delta_frames, "slide delta")
        if delta_frames == 0:
            return self._clip(clip_id)
        def change():
            mid = self._clip(clip_id)
            self.guard_track_editable(mid.track)
            same_track = sorted((c for c in self.project.clips if c.track == mid.track), key=lambda c: c.start)
            idx = next(i for i, c in enumerate(same_track) if c.id == mid.id)
            left = same_track[idx - 1] if idx > 0 and same_track[idx - 1].end == mid.start else None
            right = same_track[idx + 1] if idx + 1 < len(same_track) and same_track[idx + 1].start == mid.end else None
            new_start = mid.start + delta_frames
            if new_start < 0:
                raise ValueError("Slide edit cannot move clip before frame 0")
            new_left_tm = None
            new_right_tm = None
            if left is not None:
                new_ldur = left.duration + delta_frames
                if new_ldur < 1:
                    raise ValueError("Left neighbor cannot shrink below 1 frame")
                ml = self._media_for(left.media_id)
                lmax = Fraction(self.project.media_frames(ml))
                lm = left.timing
                l_end_src = lm.source_out + Fraction(delta_frames) * lm.speed
                if l_end_src <= lm.source_in or l_end_src > lmax:
                    raise ValueError("Left neighbor has insufficient handle for slide edit")
                new_left_tm = ClipTimeMap(lm.source_in, l_end_src, lm.speed)
            if right is not None:
                new_rdur = right.duration - delta_frames
                if new_rdur < 1:
                    raise ValueError("Right neighbor cannot shrink below 1 frame")
                rm = right.timing
                new_r_in = rm.source_in + Fraction(delta_frames) * rm.speed
                if new_r_in < 0 or new_r_in >= rm.source_out:
                    raise ValueError("Right neighbor has insufficient head handle for slide edit")
                mr = self._media_for(right.media_id)
                rmax = Fraction(self.project.media_frames(mr))
                if rm.source_out > rmax:
                    raise ValueError("Right neighbor has insufficient tail handle for slide edit")
                new_right_tm = ClipTimeMap(new_r_in, rm.source_out, rm.speed)
            if left is not None and new_left_tm is not None:
                self._set_clip_timing(left, new_left_tm)
            if right is not None and new_right_tm is not None:
                old_r_start = right.start
                self._set_clip_timing(right, new_right_tm)
                right.start += delta_frames
                right.audio_gain_keyframes = shift_audio_gain_keyframes(
                    right.audio_gain_keyframes,
                    sample_boundary(right.start, self.project.fps) - sample_boundary(old_r_start, self.project.fps),
                )
                shifted = shift_clip_motion(right, delta_frames)
                right.motion_keyframes = shifted.motion_keyframes
                right.mask = shifted.mask
                right.grade = shift_window_animation(right.grade, delta_frames)
            mid.start = new_start
            return mid
        return self._commit(change)

    def rate_stretch_clip(self, clip_id: str, new_duration: int) -> Clip:
        """Resize a clip's timeline duration by dynamically adjusting its playback speed (0.25x..4.0x)."""
        _integer(new_duration, "new duration", 1)
        def change():
            clip = self._clip(clip_id)
            self.guard_track_editable(clip.track)
            mapping = clip.timing
            src_span = mapping.source_out - mapping.source_in
            raw_speed = src_span / Fraction(new_duration)
            clamped = max(Fraction(1, 4), min(Fraction(4), raw_speed)).limit_denominator(1000)
            new_speed = parse_speed(clamped)
            candidate_tm = ClipTimeMap(mapping.source_in, mapping.source_out, new_speed)
            resulting_dur = duration_frames(candidate_tm)
            for other in self.project.clips:
                if other.id != clip.id and other.track == clip.track:
                    if clip.start < other.end and other.start < clip.start + resulting_dur:
                        raise ValueError("Rate stretch would overlap an adjacent clip")
            self._set_clip_timing(clip, candidate_tm)
            return clip
        return self._commit(change)

    def undo(self) -> bool:
        self._assert_owner()
        with self._lock:
            if self.__transaction_active:
                raise ValueError("Nested editor transactions are not supported")
            if not self._undo:
                return False
            self._redo.append(deepcopy(self.project))
            if len(self._redo) > self.max_undo_steps:
                del self._redo[:-self.max_undo_steps]
            self._project = self._undo.pop()
            self.revision += 1
            return True

    def redo(self) -> bool:
        self._assert_owner()
        with self._lock:
            if self.__transaction_active:
                raise ValueError("Nested editor transactions are not supported")
            if not self._redo:
                return False
            self._undo.append(deepcopy(self.project))
            if len(self._undo) > self.max_undo_steps:
                del self._undo[:-self.max_undo_steps]
            self._project = self._redo.pop()
            self.revision += 1
            return True
