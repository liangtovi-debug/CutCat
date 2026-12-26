"""Local portrait adjustments anchored to five tracked landmarks.

Architecture inspired by studio portrait DAG pipelines:
  Face Detect/Track (YuNet 5-point + EMA 0.60 + 3-frame coasting)
  -> Bounded geometry warp in the face's local axes
  -> Soft geometric masks with protected feature holes
  -> Denoise -> Bilateral + Normalized Skin Smooth -> LAB L-Channel Even Tone
  -> Under-Eye Lift -> Filmic Skin Whiten -> Detail Recovery
  -> Apple-Cheek Blush -> Mouth-Locked Lip Tint -> Inner-Mouth Teeth Whiten
  -> Eye/Iris Sparkle -> 3D Face Relight & Contour -> Protected HD Sharpen -> Water Glow

Still and scrub views use individual detections. Sequential rendering smooths
landmarks over time. Brow and crown regions are geometric estimates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import json
import math
import os
from pathlib import Path
import re
import uuid

import numpy as np

from .face_detect import DetectedFace, FaceTrackSmoother, _get_cv2, detect_faces_rgb_u8


BEAUTY_ALGORITHM = 'cutcat-portrait-local-v7'

BEAUTY_FIELDS = (
    # Skin (皮肤)
    'smooth', 'whiten', 'even_tone', 'dark_circles', 'clarity', 'glow',
    # Face Reshape (面部重塑)
    'slim_face', 'slim_cheekbone', 'small_face', 'big_eyes', 'bright_eyes', 'slim_nose',
    'eye_height', 'eye_length', 'eye_distance', 'brow_high', 'nose_shrink', 'nose_bridge',
    'nose_mountain', 'mouth_width',
    # Makeup & Teeth (美妆美牙)
    'rosy', 'rouge', 'lip_tint', 'lip_plump', 'whiten_teeth', 'contour',
    'eyebrow', 'eyeliner', 'eyeshadow', 'eyelash', 'eye_pupil', 'hair_volume',
    # Light & HD (补光/画质)
    'relight', 'hd_sharpen', 'denoise',
)

# Keep the original 35 public preset controls separate from optional local
# corrections. Signed side trims are additive in the person's own axes.
DETAIL_FIELDS = ('oil_control', 'blemish_repair', 'pore_refine', 'eye_bags', 'tear_trough', 'smile_lines') + ('forehead_fill', 'cheek_fill', 'chin_fill', 'eye_socket_fill')
BODY_FIELDS = ('body_slim', 'leg_length', 'shoulder_shape', 'neck_length')
SIDE_CONTROLS = ('eye_size', 'eye_height', 'eye_length', 'brow_lift', 'cheek_slim', 'jaw_slim', 'mouth_lift')
SIDE_FIELDS = tuple(side+'_'+key for key in SIDE_CONTROLS for side in ('left','right'))
ADVANCED_FIELDS = DETAIL_FIELDS + BODY_FIELDS + SIDE_FIELDS + ('teeth_guard',)
ALL_CONTROLS = BEAUTY_FIELDS + ADVANCED_FIELDS


@dataclass
class BeautySettings:
    enabled: bool = False
    master_strength: float = 1.0
    distinguish_faces: bool = True
    target_face_index: int = -1  # -1 = all detected faces, >=0 = specific person index
    # Skin (皮肤) 0.0 .. 1.0
    smooth: float = 0.0
    whiten: float = 0.0
    rosy: float = 0.0
    even_tone: float = 0.0
    clarity: float = 0.0
    contour: float = 0.0
    # Face Reshape & Features (面部重塑/五官) 0.0 .. 1.0
    slim_face: float = 0.0
    slim_cheekbone: float = 0.0
    small_face: float = 0.0
    big_eyes: float = 0.0
    bright_eyes: float = 0.0
    slim_nose: float = 0.0
    eye_height: float = 0.0
    eye_length: float = 0.0
    eye_distance: float = 0.0
    brow_high: float = 0.0
    nose_shrink: float = 0.0
    nose_bridge: float = 0.0
    nose_mountain: float = 0.0
    mouth_width: float = 0.0
    whiten_teeth: float = 0.0
    dark_circles: float = 0.0
    lip_tint: float = 0.0
    lip_plump: float = 0.0
    rouge: float = 0.0
    eyebrow: float = 0.0
    eyeliner: float = 0.0
    eyeshadow: float = 0.0
    eyelash: float = 0.0
    eye_pupil: float = 0.0
    hair_volume: float = 0.0
    # Studio Relight & HD Restore (补光/画质) 0.0 .. 1.0
    relight: float = 0.0
    hd_sharpen: float = 0.0
    denoise: float = 0.0
    glow: float = 0.0
    # Optional verified model tools live separately from the 35 offline sliders.
    use_face_mesh: bool = False
    waist_slim: float = 0.
    use_selfie_mask: bool = False
    use_feature_mask: bool = False
    tint_region: str = 'hair'
    tint_rgb: str = '#8b527c'
    tint_mix: float = 0.
    oil_control: float = 0.
    blemish_repair: float = 0.
    pore_refine: float = 0.
    eye_bags: float = 0.
    tear_trough: float = 0.
    smile_lines: float = 0.
    forehead_fill: float = 0.
    cheek_fill: float = 0.
    chin_fill: float = 0.
    eye_socket_fill: float = 0.
    left_eye_size: float = 0.
    right_eye_size: float = 0.
    left_eye_height: float = 0.
    right_eye_height: float = 0.
    left_eye_length: float = 0.
    right_eye_length: float = 0.
    left_brow_lift: float = 0.
    right_brow_lift: float = 0.
    left_cheek_slim: float = 0.
    right_cheek_slim: float = 0.
    left_jaw_slim: float = 0.
    right_jaw_slim: float = 0.
    left_mouth_lift: float = 0.
    right_mouth_lift: float = 0.
    body_slim: float = 0.
    leg_length: float = 0.
    shoulder_shape: float = 0.
    neck_length: float = 0.
    teeth_guard: float = 0.
    retouch_strokes: list[dict] = field(default_factory=list)

    def needs_detail(self) -> bool:
        return bool(self.retouch_strokes or any(getattr(self,k) for k in DETAIL_FIELDS))

    def needs_body(self) -> bool:
        return bool(self.waist_slim or any(getattr(self,k) for k in BODY_FIELDS))

    def is_active(self) -> bool:
        return bool(
            self.enabled
            and self.master_strength > 0.0
            and (self.waist_slim > 0. or (self.use_selfie_mask and self.tint_mix > 0.)
                 or self.retouch_strokes or any(getattr(self, name) != 0 for name in ALL_CONTROLS if name!='teeth_guard'))
        )

    def is_default(self) -> bool:
        return (
            not self.enabled
            and self.master_strength == 1.0
            and self.distinguish_faces
            and self.target_face_index == -1
            and not self.use_face_mesh and self.waist_slim == 0.
            and not self.use_selfie_mask and not self.use_feature_mask
            and not self.tint_mix and self.tint_region == 'hair' and self.tint_rgb == '#8b527c'
            and not self.retouch_strokes and all(getattr(self, name) == 0.0 for name in ALL_CONTROLS)
        )

    def to_dict(self) -> dict:
        data=asdict(self)
        for name in (*ADVANCED_FIELDS,'retouch_strokes'):
            if not data[name]:
                del data[name]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> BeautySettings:
        if not isinstance(data, dict):
            raise ValueError('Beauty settings must be a mapping')
        valid_keys = {f.name for f in fields(cls)}
        if not set(data) <= valid_keys:
            raise ValueError('Unknown beauty settings field')
        obj = cls(**data)
        validate_beauty_settings(obj)
        return obj


def validate_beauty_settings(settings: BeautySettings) -> None:
    if not isinstance(settings, BeautySettings):
        raise ValueError('Invalid beauty settings')
    if type(settings.enabled) is not bool:
        raise ValueError('Beauty enabled flag must be a boolean')
    if type(settings.use_face_mesh) is not bool:
        raise ValueError('Face mesh toggle must be a boolean.')
    if (type(settings.use_selfie_mask) is not bool or type(settings.use_feature_mask) is not bool
            or settings.tint_region not in ('background', 'hair', 'body_skin', 'face_skin', 'clothes', 'accessories')
            or not isinstance(settings.tint_rgb, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', settings.tint_rgb)):
        raise ValueError('Invalid portrait segmentation settings.')
    if type(settings.distinguish_faces) is not bool:
        raise ValueError('Beauty distinguish_faces flag must be a boolean')
    if type(settings.target_face_index) is not int or not -1 <= settings.target_face_index <= 15:
        raise ValueError('Beauty target_face_index must be an integer in -1..15')
    ms = settings.master_strength
    if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not math.isfinite(ms) or not 0.0 <= float(ms) <= 1.0:
        raise ValueError('Beauty parameter "master_strength" must be finite and in 0.0..1.0')
    from .beauty_brush import validate_strokes
    validate_strokes(settings.retouch_strokes)
    for name in (*ALL_CONTROLS, 'waist_slim', 'tint_mix'):
        val = getattr(settings, name)
        if name in SIDE_FIELDS:
            if type(val) not in (float,int) or not -1.<=val<=1.:
                raise ValueError('Face side adjustments must be in -1..1.')
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not 0.0 <= float(val) <= 1.0:
            raise ValueError(f'Beauty parameter "{name}" must be finite and in 0.0..1.0')


WINK_BEAUTY_PRESETS: dict[str, dict[str, float | bool | int]] = {
    'natural_clear': dict(
        enabled=True, master_strength=1.0,
        smooth=0.48, whiten=0.28, rosy=0.24, even_tone=0.32,
        clarity=0.28, bright_eyes=0.34, dark_circles=0.32, relight=0.26, hd_sharpen=0.22,
    ),
    'peach_vitality': dict(
        enabled=True, master_strength=1.0,
        smooth=0.56, whiten=0.36, rosy=0.45, even_tone=0.34,
        clarity=0.24, big_eyes=0.26, bright_eyes=0.38,
        lip_tint=0.48, relight=0.34, glow=0.28,
    ),
    'korean_cool': dict(
        enabled=True, master_strength=1.0,
        smooth=0.62, whiten=0.58, rosy=0.20, even_tone=0.48,
        clarity=0.28, slim_face=0.32, slim_cheekbone=0.22, small_face=0.14,
        bright_eyes=0.40, whiten_teeth=0.35, dark_circles=0.44,
        lip_tint=0.32, relight=0.38, glow=0.28,
    ),
    'pure_allure': dict(
        enabled=True, master_strength=1.0,
        smooth=0.58, whiten=0.44, rosy=0.42, even_tone=0.38,
        slim_face=0.26, big_eyes=0.30, bright_eyes=0.46, slim_nose=0.20,
        dark_circles=0.40, lip_tint=0.52, relight=0.42, glow=0.38, clarity=0.22,
    ),
    'editorial_sculpt': dict(
        enabled=True, master_strength=1.0,
        smooth=0.40, whiten=0.18, rosy=0.18, clarity=0.50,
        contour=0.52, slim_face=0.28, slim_cheekbone=0.26, slim_nose=0.22,
        bright_eyes=0.46, relight=0.24, hd_sharpen=0.48, denoise=0.28,
    ),
    'anime_glow': dict(
        enabled=True, master_strength=1.0,
        smooth=0.48, whiten=0.34, rosy=0.26, clarity=0.44,
        big_eyes=0.24, bright_eyes=0.48, hd_sharpen=0.50,
        denoise=0.34, relight=0.30, glow=0.52,
    ),
    'reset': dict(enabled=False),
}


def has_active_beauty(clip) -> bool:
    beauty = getattr(clip, 'beauty', None)
    return bool(isinstance(beauty, BeautySettings) and beauty.is_active())


# ---------------------------------------------------------------------------
# Local Persistent Custom Beauty Recipes (Wink "保存美容配方")
# ---------------------------------------------------------------------------

def default_beauty_recipes_path() -> Path:
    try:
        from PySide6.QtCore import QStandardPaths
        base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppConfigLocation)
        if base:
            return Path(base) / 'cutcat-beauty-recipes.json'
    except Exception:
        pass
    return Path.home() / '.cutcat' / 'cutcat-beauty-recipes.json'


def load_custom_beauty_recipes(path: Path | None = None) -> list[dict]:
    target = Path(path) if path is not None else default_beauty_recipes_path()
    if not target.is_file():
        return []
    try:
        raw = json.loads(target.read_text(encoding='utf-8'))
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    out: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        rid = str(item.get('id', '')).strip()
        name = str(item.get('name', '')).strip()
        spec = item.get('settings')
        if not rid or not name or not isinstance(spec, dict):
            continue
        try:
            validated = BeautySettings.from_dict(spec)
        except Exception:
            continue
        out.append({'id': rid, 'name': name[:40], 'settings': validated.to_dict()})
    return out


def _write_custom_beauty_recipes(recipes: list[dict], path: Path | None = None) -> None:
    target = Path(path) if path is not None else default_beauty_recipes_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f'.{target.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp')
    tmp.write_text(json.dumps(recipes, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(target)


def save_custom_beauty_recipe(name: str, settings: BeautySettings, path: Path | None = None) -> dict:
    clean = str(name or '').strip()[:40]
    if not clean:
        raise ValueError('Beauty recipe name cannot be empty')
    validate_beauty_settings(settings)
    recipes = load_custom_beauty_recipes(path)
    # Overwrite same name if user updates an existing recipe; else append
    existing = next((r for r in recipes if r['name'] == clean), None)
    spec = settings.to_dict()
    spec['enabled'] = True
    if existing is not None:
        existing['settings'] = spec
        entry = existing
    else:
        entry = {'id': f'recipe_{uuid.uuid4().hex[:8]}', 'name': clean, 'settings': spec}
        recipes.append(entry)
    _write_custom_beauty_recipes(recipes, path)
    return entry


def delete_custom_beauty_recipe(recipe_id: str, path: Path | None = None) -> bool:
    recipes = load_custom_beauty_recipes(path)
    kept = [r for r in recipes if r.get('id') != recipe_id]
    if len(kept) == len(recipes):
        return False
    _write_custom_beauty_recipes(kept, path)
    return True


# ---------------------------------------------------------------------------
# OpenCV C++ SIMD + Pillow Fallback Primitives
# ---------------------------------------------------------------------------

def _float_box(image, sigma):
    """Separable float fallback. Avoid the 8-bit Pillow box-filter boundary."""
    radius = max(1, round(sigma))
    size = 2 * radius + 1
    result = image
    for axis in (0, 1):
        source = np.moveaxis(result, axis, 0)
        padding = [(radius + 1, radius)] + [(0, 0)] * (source.ndim - 1)
        # Wider running sums prevent cancellation far from the leading edge.
        sums = np.cumsum(np.pad(source, padding, mode='edge'), axis=0, dtype=np.float64)
        values = ((sums[size:] - sums[:-size]) / size).astype(np.float32)
        result = np.moveaxis(values, 0, axis)
    return result


def _portrait_support(rgb, active, current, masks):
    """Compact portrait support in current-frame coordinates, before smoothing.

    Broad Gaussian landmark masks have nonzero tails. Clip those tails at
    the *observed* ellipse even when the tracker lags behind a moving subject.
    Never assign a shared region of another person's face to a selected face.
    """
    from .beauty_brush import _distance
    from .beauty_detail import _guard_occluders, _ramp

    h, w = rgb.shape[:2]
    gate = np.zeros((h, w), np.float32)
    features = np.zeros_like(gate)
    selected = {f.index for f in active}
    for f in current:
        if f.index not in selected or min(f.w, f.h) < 4:
            continue
        x0, y0 = max(0, math.floor(f.cx - .5*f.w)), max(0, math.floor(f.cy - .5*f.h))
        x1, y1 = min(w, math.ceil(f.cx + .5*f.w)), min(h, math.ceil(f.cy + .5*f.h))
        if x1 <= x0 or y1 <= y0:
            continue
        area = np.s_[y0:y1, x0:x1]
        x = np.arange(x0, x1, dtype=np.float32)[None, :]
        y = np.arange(y0, y1, dtype=np.float32)[:, None]
        radius = _distance(f, x, y)
        soft = 1. - _ramp(radius, .70, 1.)
        for other in current:
            if other.index not in selected and min(other.w, other.h) >= 4:
                soft[_distance(other, x, y) <= 1.] = 0.
        for key in ('occlusion', 'glasses', 'hair', 'accessories'):
            if key in masks:
                soft *= 1. - _ramp(masks[key][area], .05, .5)
        # Keep neutral sclera and dark pupils independent of skin colour.
        # Suppress saturated cool props, very dark hair and clipped highlights.
        r, g, b = np.moveaxis(rgb[area], -1, 0)
        visible = soft * (1. - _ramp(np.maximum(g, b) - r, .045, .19))
        visible *= _ramp(np.maximum(np.maximum(r, g), b), .06, .085)
        visible *= 1. - _ramp(np.minimum(np.minimum(r, g), b), .84, .92)
        np.maximum(features[area], visible, out=features[area])
        # Require additional full-resolution skin evidence for tone changes.
        soft *= _ramp(r - b, .012, .072)
        soft *= _ramp(r - g, -.015, .04)
        soft *= _ramp(r, .10, .20)
        _guard_occluders(soft, (r, g, b))
        np.maximum(gate[area], soft, out=gate[area])
    return gate, features


def _even_skin(rgb, skin, midtones, strength, radius, ds_mid, ds_low, cv2):
    """Apply a *delta* in working RGB. Zero weight is an exact identity.

    OpenCV float Lab has L* in [0, 100] and signed a*, b*. Use linear
    Rec.709-primary RGB rather than OpenCV's quantized sRGB lookup path.
    The unedited inverse is subtracted before blending, so even an arbitrarily
    small strength cannot introduce a fixed round-trip error.
    """
    from .color import linear_to_rec709, rec709_to_linear

    rows = np.flatnonzero(skin.any(axis=1))
    if not len(rows):
        return
    cols = np.flatnonzero(skin.any(axis=0))
    area = np.s_[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    pixels = rgb[area]
    weights = skin[area]

    def mean(light, sigma, step):
        count = _blur_gray(weights, sigma, downscale=step)
        total = _blur_gray(light * weights, sigma, downscale=step)
        return np.divide(total, count, out=light.copy(), where=count > 1.e-5)

    if cv2 is not None:
        lab = cv2.cvtColor(rec709_to_linear(pixels), cv2.COLOR_LRGB2LAB)
        reference = linear_to_rec709(cv2.cvtColor(lab, cv2.COLOR_LAB2LRGB))
        light = lab[..., 0] * np.float32(.01)
    else:
        light = _rgb_luma(pixels)
    near = mean(light, max(1., radius/3.), ds_mid)
    broad = mean(light, radius, ds_low)
    even = near + (broad - near) * np.float32(.45 * strength)
    shine = np.maximum(light - broad - np.float32(14./255.), 0.)
    shine *= np.clip((light - .62) * 3.5, 0., 1.) * light / (light + .10)
    even -= shine * np.float32(.45 * strength)
    if cv2 is not None:
        lab[..., 0] = even * 100.
        lab[..., 2] -= np.maximum(lab[..., 2] - 6., 0.) * .32
        delta = linear_to_rec709(cv2.cvtColor(lab, cv2.COLOR_LAB2LRGB)) - reference
    else:
        delta = (even - light)[..., None]
    lift = np.array([.035, .035, .045], np.float32)
    pixels += (delta + midtones[area][..., None] * lift) * (weights * strength)[..., None]
    np.clip(pixels, 0., 1., out=pixels)


def _blur_rgb(arr_f32: np.ndarray, sigma: float, downscale: int = 1) -> np.ndarray:
    h, w = arr_f32.shape[:2]
    if sigma < 0.35 or h < 4 or w < 4:
        return arr_f32
    cv2 = _get_cv2()
    if cv2 is not None:
        if downscale > 1 and w >= downscale * 8 and h >= downscale * 8:
            small = cv2.resize(arr_f32, (max(4, w // downscale), max(4, h // downscale)), interpolation=cv2.INTER_AREA)
            bl = cv2.GaussianBlur(small, (0, 0), max(0.5, sigma / downscale))
            return cv2.resize(bl, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(arr_f32, (0, 0), sigma)
    return _float_box(arr_f32, sigma)


def _blur_gray(arr_f32: np.ndarray, sigma: float, downscale: int = 2) -> np.ndarray:
    h, w = arr_f32.shape[:2]
    if sigma < 0.35 or h < 4 or w < 4:
        return arr_f32
    cv2 = _get_cv2()
    if cv2 is not None:
        if downscale > 1 and w >= downscale * 8 and h >= downscale * 8:
            small = cv2.resize(arr_f32, (max(4, w // downscale), max(4, h // downscale)), interpolation=cv2.INTER_AREA)
            bl = cv2.GaussianBlur(small, (0, 0), max(0.5, sigma / downscale))
            return cv2.resize(bl, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(arr_f32, (0, 0), sigma)
    return _float_box(arr_f32, sigma)


def _skin_matte(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Multi-lighting human skin probability matte in [0, 1]."""
    h, w = rgb.shape[:2]
    min_dim = float(min(h, w))
    # For portrait guides (e.g. 512x288) and HD/4K frames, downsample to <=160px
    # minor edge before the wide Gaussian skin blur (sigma ~ 0.024 * min_dim).
    # Keep <=272px inputs at step=1 so small unit-test fixtures stay bit-exact.
    step = max(2, int(min_dim // 160)) if min_dim > 272 else max(1, int(min_dim // 180))
    q = rgb[::step, ::step]
    r, g, b = q[..., 0], q[..., 1], q[..., 2]
    y = np.float32(0.299) * r + np.float32(0.587) * g + np.float32(0.114) * b
    cb = np.float32(-0.168736) * r - np.float32(0.331264) * g + np.float32(0.5) * b + np.float32(0.5)
    cr = np.float32(0.5) * r - np.float32(0.418688) * g - np.float32(0.081312) * b + np.float32(0.5)

    d_cb = (cb - np.float32(0.435)) * np.float32(1.0 / 0.088)
    d_cr = (cr - np.float32(0.585)) * np.float32(1.0 / 0.088)
    d2 = d_cb * d_cb
    d2 += d_cr * d_cr
    chroma_p = np.float32(1.0) / (np.float32(1.0) + d2 * np.sqrt(d2 + np.float32(1e-6)))
    warm_p = np.clip((r - b + np.float32(0.015)) * np.float32(12.0), np.float32(0.0), np.float32(1.0))
    warm_p *= np.clip((r - g + np.float32(0.035)) * np.float32(12.0), np.float32(0.0), np.float32(1.0))
    luma_p = np.clip((y - np.float32(0.07)) * np.float32(9.0), np.float32(0.0), np.float32(1.0))
    luma_p *= np.clip((np.float32(0.995) - y) * np.float32(16.0), np.float32(0.0), np.float32(1.0))
    skin_q = chroma_p
    skin_q *= warm_p
    skin_q *= luma_p
    skin_q *= np.float32(1.55)
    np.clip(skin_q, np.float32(0.0), np.float32(1.0), out=skin_q)
    coverage = float(skin_q.mean())

    sigma_q = max(0.8, min(skin_q.shape[0], skin_q.shape[1]) * 0.024)
    cv2 = _get_cv2()
    if cv2 is not None:
        skin_q = cv2.GaussianBlur(skin_q, (0, 0), sigma_q)
        skin_full = cv2.resize(skin_q, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        blurred = _float_box(skin_q, sigma_q)
        skin_full = blurred.repeat(step, axis=0).repeat(step, axis=1)[:h, :w]
    np.clip(skin_full, np.float32(0.0), np.float32(1.0), out=skin_full)
    return skin_full, coverage


# ---------------------------------------------------------------------------
# Bounded Face-ROI Geometric Deformation (Single-pass OpenCV C++ cv2.remap!)
# ---------------------------------------------------------------------------

_RESHAPE_FIELDS = ('slim_face', 'slim_cheekbone', 'small_face', 'big_eyes', 'slim_nose',
                   'eye_height', 'eye_length', 'eye_distance', 'brow_high', 'nose_shrink',
                   'mouth_width', 'lip_plump', 'hair_volume') + SIDE_FIELDS
_SKIN_AND_MAKEUP = tuple(k for k in BEAUTY_FIELDS
                         if k not in _RESHAPE_FIELDS and k not in ('nose_bridge', 'nose_mountain'))


def _deform_face_roi(img: np.ndarray, face: DetectedFace, settings: BeautySettings) -> np.ndarray:
    """Combine the inverse displacement fields, then resample each face once."""
    ms = settings.master_strength
    slim_face = settings.slim_face * ms
    slim_cheekbone = settings.slim_cheekbone * ms
    small_face = settings.small_face * ms
    big_eyes = settings.big_eyes * ms
    slim_nose = settings.slim_nose * ms

    h, w = img.shape[:2]
    pad_x = max(14.0, face.w * 0.45)
    pad_y = max(14.0, face.h * 0.40)
    x0 = max(0, int(math.floor(face.x - pad_x)))
    y0 = max(0, int(math.floor(face.y - pad_y)))
    x1 = min(w, int(math.ceil(face.x + face.w + pad_x)))
    y1 = min(h, int(math.ceil(face.y + face.h + pad_y)))
    rw, rh = x1 - x0, y1 - y0
    if rw < 12 or rh < 12:
        return img

    # Compute smooth warp field on a compact grid inside the ROI, then upsample
    gw = max(24, min(rw, 96))
    gh = max(24, min(rh, 96))
    xs = np.linspace(float(x0), float(x1 - 1), gw, dtype=np.float32)
    ys = np.linspace(float(y0), float(y1 - 1), gh, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    dx = np.zeros_like(gx)
    dy = np.zeros_like(gy)

    # Rotated face-local basis aligned to eye axis (handles tilted heads cleanly!)
    theta = face.roll_rad
    cos_t = np.float32(math.cos(theta))
    sin_t = np.float32(math.sin(theta))
    # Axis vector pointing from right_eye -> left_eye (unit u) and down face (unit v)
    ux, uy = cos_t, sin_t
    vx, vy = -sin_t, cos_t

    cx = np.float32(face.cx)
    cy = np.float32(face.cy)
    bw = np.float32(max(12.0, face.w))
    bh = np.float32(max(14.0, face.h))
    iod = np.float32(max(6.0, face.iod))

    # Estimate face yaw (0=frontal, >0=3/4 profile) to smoothly attenuate the foreshortened
    # far side all the way to 0 on steep profile turns (prevents far-eye/brow/cheek pull-out).
    nose_u = ((face.nose[0] - face.cx) * float(ux) + (face.nose[1] - face.cy) * float(uy)) / max(1.0, float(bw) * 0.5)

    def _yaw_fade(far_amount: float) -> float:
        # Full strength up to 0.25 yaw; smooth cubic taper down to 0.0 by 0.85 steep profile
        t = max(0.0, min(1.0, (far_amount - 0.25) / 0.60))
        return 1.0 - t * t * (3.0 - 2.0 * t)

    yaw_left_side = _yaw_fade(max(0.0, float(nose_u)))    # +u side
    yaw_right_side = _yaw_fade(max(0.0, -float(nose_u)))  # -u side

    # Gentle face-to-frame scale adaptation: keep 1.0x for normal medium/close-up framing,
    # restrain micro-warp on tiny distant faces (<0.08) and extreme macro close-ups (>0.68).
    rel_face = max(float(bw) / max(1.0, float(w)), float(bh) / max(1.0, float(h)))
    if rel_face < 0.08:
        t_sm = max(0.0, min(1.0, rel_face / 0.08))
        scale_gain = 0.65 + 0.35 * (t_sm * t_sm * (3.0 - 2.0 * t_sm))
    elif rel_face > 0.68:
        t_lg = max(0.0, min(1.0, (rel_face - 0.68) / 0.32))
        scale_gain = 1.0 - 0.15 * (t_lg * t_lg * (3.0 - 2.0 * t_lg))
    else:
        scale_gain = 1.0
    ms_eff = ms * scale_gain

    def local_field(center, radius_u, radius_v):
        x = gx - np.float32(center[0])
        y = gy - np.float32(center[1])
        u, v = x * ux + y * uy, x * vx + y * vy
        d2 = (u / radius_u) ** 2 + (v / radius_v) ** 2
        # Compact support with zero derivative at the edge. Outside these
        # ellipses the sampling coordinates remain unchanged.
        return u, v, np.maximum(0., 1. - d2) ** 2

    def displace(u, v, weight):
        dx[:] += (u * ux + v * vx) * (weight * ms_eff)
        dy[:] += (u * uy + v * vy) * (weight * ms_eff)

    def trim(side, name, common=0.):
        # The detector labels the subject's left eye on the right of a
        # frontal, unmirrored picture. Editing uses pre-transform axes.
        value = getattr(settings,('left_' if side>0 else 'right_')+name)
        return max(-1.,min(1.,common+value))

    # The two axes change aperture and length independently. Moving eye
    # centers apart is a translation, so it also works with Big Eyes active.
    if (settings.eye_height or settings.eye_length or settings.eye_distance or settings.brow_high
            or any(getattr(settings,name) for name in SIDE_FIELDS)):
        for side, eye, yaw_w in ((-1., face.right_eye, yaw_right_side), (1., face.left_eye, yaw_left_side)):
            if yaw_w <= 1e-4:
                continue
            u, v, fall = local_field(eye, .48 * iod, .29 * iod)
            outward = side * .050 * iod * settings.eye_distance
            length=trim(side,'eye_length',settings.eye_length)
            aperture=trim(side,'eye_height',settings.eye_height)
            displace((-.24 * length * u - outward) * yaw_w, (-.30 * aperture * v) * yaw_w, fall)
            brow_amount=trim(side,'brow_lift',settings.brow_high)
            if brow_amount:
                brow = (eye[0] - .25 * iod * vx, eye[1] - .25 * iod * vy)
                _, _, fall = local_field(brow, .48 * iod, .22 * iod)
                displace(0., .063 * iod * brow_amount * yaw_w, fall)

    for side, corner, yaw_w in ((-1., face.right_mouth, yaw_right_side), (1., face.left_mouth, yaw_left_side)):
        lift=trim(side,'mouth_lift')
        if lift and yaw_w > 1e-4:
            _,_,fall=local_field(corner,.32*iod,.24*iod)
            displace(0.,.083*iod*lift*yaw_w,fall)

    if settings.mouth_width or settings.lip_plump:
        left, right = face.left_mouth, face.right_mouth
        mouth = ((left[0] + right[0]) * .5, (left[1] + right[1]) * .5)
        span = max(6., math.dist(left, right))
        u, v, fall = local_field(mouth, span, .42 * span)
        # A horizontal stretch anchored between lip corners, plus a
        # vertical expansion that preserves the mouth's center line.
        displace(-.20 * settings.mouth_width * u, -.25 * settings.lip_plump * v, fall)

    if settings.nose_shrink:
        u, v, fall = local_field(face.nose, .38 * iod, .34 * iod)
        displace(.20 * settings.nose_shrink * u, .14 * settings.nose_shrink * v, fall)

    if settings.hair_volume:
        # Estimate the crown relative to the head tilt. This models volume
        # by lifting the silhouette, without modifying face lighting or
        # depending on any particular hair color. It is not hair segmentation.
        crown = (cx - vx * .55 * bh, cy - vy * .55 * bh)
        u, _, fall = local_field(crown, .78 * bw, .31 * bh)
        displace(-.085 * u * settings.hair_volume, .065 * bh * settings.hair_volume, fall)

    # 1. Big Eyes (yaw-aware radial magnification centered on BOTH detected eyes!)
    if big_eyes > 1e-5 or settings.left_eye_size or settings.right_eye_size:
        eye_rad2 = np.float32(max(16.0, (float(iod) * 0.52) ** 2))
        for side, (ex, ey), yaw_w in ((-1., face.right_eye, yaw_right_side), (1., face.left_eye, yaw_left_side)):
            if yaw_w <= 1e-4:
                continue
            eye_scale = np.float32(.26 * trim(side, 'eye_size', settings.big_eyes) * ms_eff * yaw_w)
            ox = gx - np.float32(ex)
            oy = gy - np.float32(ey)
            r2 = ox * ox + oy * oy
            fall = np.maximum(np.float32(0.0), np.float32(1.0) - r2 / eye_rad2) ** 2
            # Sample slightly closer to eye center -> smoothly magnifies eye
            dx -= ox * eye_scale * fall
            dy -= oy * eye_scale * fall

    # 2. Slim Face (yaw-aware symmetric inward pull along rotated lower jaw/cheek contour)
    if slim_face > 1e-5 or settings.left_jaw_slim or settings.right_jaw_slim:
        jaw_rad2 = np.float32(max(25.0, (float(bw) * 0.44) ** 2))
        for side, yaw_w in ((-1.0, yaw_right_side), (1.0, yaw_left_side)):
            if yaw_w <= 1e-4:
                continue
            s = np.float32(side)
            px = cx + s * np.float32(0.46) * bw * ux + np.float32(0.24) * bh * vx
            py = cy + s * np.float32(0.46) * bw * uy + np.float32(0.24) * bh * vy
            rx_d = (gx - px) * ux + (gy - py) * uy
            ry_d = ((gx - px) * vx + (gy - py) * vy) * (bw / bh)
            r2 = rx_d * rx_d + ry_d * ry_d
            fall = np.maximum(np.float32(0.0), np.float32(1.0) - r2 / jaw_rad2) ** 2
            # Sample outward along +s*u -> pulls jawline inward toward face center
            jaw_pull_base=np.float32(.135*float(bw)*trim(side,'jaw_slim',settings.slim_face)*ms_eff)
            pull = jaw_pull_base * np.float32(yaw_w)
            dx += s * pull * fall * ux
            dy += s * pull * fall * uy

    # 3. Slim Cheekbone (yaw-aware outer mid-face cheekbone refinement beside eyes/nose)
    if slim_cheekbone > 1e-5 or settings.left_cheek_slim or settings.right_cheek_slim:
        chk_rad2 = np.float32(max(20.0, (float(bw) * 0.34) ** 2))
        for side, yaw_w in ((-1.0, yaw_right_side), (1.0, yaw_left_side)):
            if yaw_w <= 1e-4:
                continue
            s = np.float32(side)
            px = cx + s * np.float32(0.48) * bw * ux - np.float32(0.02) * bh * vx
            py = cy + s * np.float32(0.48) * bw * uy - np.float32(0.02) * bh * vy
            r2 = (gx - px) ** 2 + (gy - py) ** 2
            fall = np.maximum(np.float32(0.0), np.float32(1.0) - r2 / chk_rad2) ** 2
            chk_pull_base=np.float32(.10*float(bw)*trim(side,'cheek_slim',settings.slim_cheekbone)*ms_eff)
            pull = chk_pull_base * np.float32(yaw_w)
            dx += s * pull * fall * ux
            dy += s * pull * fall * uy

    # 4. Slim Nose (delicate inward pinch on left & right nose alae beside nose tip)
    if slim_nose > 1e-5:
        nx_p, ny_p = np.float32(face.nose[0]), np.float32(face.nose[1])
        nose_rad2 = np.float32(max(12.0, (float(iod) * 0.34) ** 2))
        nose_pull = np.float32(0.10 * float(iod) * slim_nose)
        for side in (-1.0, 1.0):
            s = np.float32(side)
            px = nx_p + s * np.float32(0.22) * iod * ux
            py = ny_p + s * np.float32(0.22) * iod * uy
            r2 = (gx - px) ** 2 + (gy - py) ** 2
            fall = np.maximum(np.float32(0.0), np.float32(1.0) - r2 / nose_rad2) ** 2
            dx += s * nose_pull * fall * ux
            dy += s * nose_pull * fall * uy

    # 5. Small Face (gentle radial contraction across the whole face oval)
    if small_face > 1e-5:
        sf_rx = max(12.0, float(bw) * 0.70)
        sf_ry = max(14.0, float(bh) * 0.72)
        ox = gx - cx
        oy = gy - (cy + np.float32(0.04) * bh)
        r2 = (ox / np.float32(sf_rx)) ** 2 + (oy / np.float32(sf_ry)) ** 2
        fall = np.maximum(np.float32(0.0), np.float32(1.0) - r2) ** 2
        # Sample slightly outward from face center -> gently contracts face contour
        sf_s = np.float32(0.105 * small_face)
        dx += ox * sf_s * fall
        dy += oy * sf_s * fall

    # Smooth boundary fade near ROI edges so patch boundary is 100% seamless
    bx = np.minimum(xs - x0, (x1 - 1) - xs) / max(1.0, min(rw * 0.18, 12.0))
    by = np.minimum(ys - y0, (y1 - 1) - ys) / max(1.0, min(rh * 0.18, 12.0))
    edge_fade = np.clip(by[:, None], 0.0, 1.0) * np.clip(bx[None, :], 0.0, 1.0)
    dx *= edge_fade
    dy *= edge_fade

    cv2 = _get_cv2()
    patch = img[y0:y1, x0:x1]
    if cv2 is not None:
        dx_full = cv2.resize(dx, (rw, rh), interpolation=cv2.INTER_CUBIC)
        dy_full = cv2.resize(dy, (rw, rh), interpolation=cv2.INTER_CUBIC)
        base_x = np.arange(rw, dtype=np.float32)[None, :]
        base_y = np.arange(rh, dtype=np.float32)[:, None]
        map_x = np.clip(base_x + dx_full, 0.0, float(rw - 1))
        map_y = np.clip(base_y + dy_full, 0.0, float(rh - 1))
        # Catmull-Rom / bicubic 4x4 resampling keeps eyelashes, eyes & jawline crisp
        warped = np.clip(
            cv2.remap(patch, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101),
            0.0,
            1.0,
        )
    else:
        from PIL import Image
        dx_full = np.asarray(Image.fromarray(dx, mode='F').resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float32)
        dy_full = np.asarray(Image.fromarray(dy, mode='F').resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float32)
        sx = np.clip(np.arange(rw, dtype=np.float32)[None, :] + dx_full, 0.0, rw - 1.001)
        sy = np.clip(np.arange(rh, dtype=np.float32)[:, None] + dy_full, 0.0, rh - 1.001)
        ix0 = sx.astype(np.int32); iy0 = sy.astype(np.int32)
        fx = (sx - ix0)[..., None]; fy = (sy - iy0)[..., None]
        warped = (
            (patch[iy0, ix0] * (1.0 - fx) + patch[iy0, ix0 + 1] * fx) * (1.0 - fy)
            + (patch[iy0 + 1, ix0] * (1.0 - fx) + patch[iy0 + 1, ix0 + 1] * fx) * fy
        )
    out = img.copy()
    out[y0:y1, x0:x1] = warped
    return out


# ---------------------------------------------------------------------------
# Landmark Semantic Masks (with Protected Eyes / Brows / Lips Holes)
# ---------------------------------------------------------------------------

def _ellipse_stamp(canvas: np.ndarray, cx: float, cy: float, rx: float, ry: float, angle_rad: float = 0.0, power: float = 2.0) -> None:
    """Accumulate a soft rotated Gaussian-like ellipse [0..1] into `canvas` in-place."""
    h, w = canvas.shape
    rx = max(2.0, float(rx))
    ry = max(2.0, float(ry))
    rad = max(rx, ry) * 1.45
    x0 = max(0, int(math.floor(cx - rad)))
    y0 = max(0, int(math.floor(cy - rad)))
    x1 = min(w, int(math.ceil(cx + rad)))
    y1 = min(h, int(math.ceil(cy + rad)))
    rw, rh = x1 - x0, y1 - y0
    if rw <= 0 or rh <= 0:
        return
    cv2 = _get_cv2()
    use_coarse = cv2 is not None and max(rw, rh) > 256
    if use_coarse:
        scale = 256.0 / float(max(rw, rh))
        gw = max(64, round(rw * scale))
        gh = max(64, round(rh * scale))
        xs = x0 + (np.arange(gw, dtype=np.float32) + np.float32(0.5)) * np.float32(rw / gw) - np.float32(0.5)
        ys = y0 + (np.arange(gh, dtype=np.float32) + np.float32(0.5)) * np.float32(rh / gh) - np.float32(0.5)
    else:
        xs = np.arange(x0, x1, dtype=np.float32)
        ys = np.arange(y0, y1, dtype=np.float32)
    ox = (xs - np.float32(cx))[None, :]
    oy = (ys - np.float32(cy))[:, None]
    inv_rx = np.float32(1.0 / rx)
    inv_ry = np.float32(1.0 / ry)
    if abs(angle_rad) > 1e-3:
        c = np.float32(math.cos(angle_rad))
        s = np.float32(math.sin(angle_rad))
        u = (ox * c + oy * s) * inv_rx
        v = (oy * c - ox * s) * inv_ry
        d2 = u * u
        d2 += v * v
    else:
        ux = ox * inv_rx
        vy = oy * inv_ry
        d2 = (ux * ux) + (vy * vy)
    if abs(power - 2.0) < 1e-6:
        d2 *= np.float32(-1.35)
    else:
        np.power(d2, np.float32(power * 0.5), out=d2)
        d2 *= np.float32(-1.35)
    val = np.exp(d2, out=d2)
    if use_coarse:
        val = cv2.resize(val, (rw, rh), interpolation=cv2.INTER_LINEAR)
    np.maximum(canvas[y0:y1, x0:x1], val, out=canvas[y0:y1, x0:x1])


def _shape_nose_light(output: np.ndarray, face: DetectedFace, settings: BeautySettings) -> None:
    """Shade the root and lower bridge separately along the eye-to-tip axis."""
    h, w = output.shape[:2]
    mid = (np.asarray(face.left_eye) + np.asarray(face.right_eye)) * .5
    axis = np.asarray(face.nose) - mid
    length = float(np.linalg.norm(axis))
    if length < max(2., .12 * face.iod):
        return
    radius = .34 * face.iod
    x0, y0 = np.floor(np.minimum(mid, face.nose) - radius).astype(int).clip(0, (w, h))
    x1, y1 = np.ceil(np.maximum(mid, face.nose) + radius).astype(int).clip(0, (w, h))
    if x1 <= x0 or y1 <= y0:
        return
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    x -= mid[0]
    y -= mid[1]
    vx, vy = (axis / length).astype(np.float32)
    along = (x * vx + y * vy) / length
    lateral = (x * vy - y * vx) / face.iod

    def relief(center, height, width):
        u2 = (lateral / width) ** 2
        v2 = ((along - center) / height) ** 2
        # Central light and softer paired side shadows taper to zero.
        return np.maximum(0., 1. - u2 - v2) ** 2 * (1. - 5. * u2)

    detail = (settings.nose_mountain * relief(.08, .48, .29)
              + settings.nose_bridge * relief(.68, .54, .235))
    region = output[y0:y1, x0:x1]
    region += region * (1. - region) * (detail * (.40 * settings.master_strength))[..., None]


def _build_landmark_masks(
    h: int,
    w: int,
    faces: tuple[DetectedFace, ...],
    *,
    needed: set[str] | frozenset[str] | None = None,
) -> dict[str, np.ndarray]:
    """Build exact per-feature float32 masks [0..1] anchored to detected face landmarks."""
    want_all = needed is None
    want = (lambda k: True) if want_all else (lambda k: k in needed)
    want_prot = want('protected')
    face_oval = np.zeros((h, w), dtype=np.float32) if want('face_oval') else None
    face_neck = np.zeros((h, w), dtype=np.float32) if want('face_neck') else None
    eyes = np.zeros((h, w), dtype=np.float32) if (want('eyes') or want_prot) else None
    brows = np.zeros((h, w), dtype=np.float32) if (want('brows') or want_prot) else None
    undereye = np.zeros((h, w), dtype=np.float32) if want('undereye') else None
    mouth = np.zeros((h, w), dtype=np.float32) if (want('mouth') or want_prot) else None
    inner_mouth = np.zeros((h, w), dtype=np.float32) if want('inner_mouth') else None
    cheeks = np.zeros((h, w), dtype=np.float32) if want('cheeks') else None
    relight = np.zeros((h, w), dtype=np.float32) if want('relight') else None
    t_zone = np.zeros((h, w), dtype=np.float32) if want('t_zone') else None
    jaw_shade = np.zeros((h, w), dtype=np.float32) if want('jaw_shade') else None

    for f in faces:
        ang = f.roll_rad
        cos_t, sin_t = math.cos(ang), math.sin(ang)
        ux, uy = cos_t, sin_t
        vx, vy = -sin_t, cos_t
        bw, bh, iod = max(12.0, f.w), max(14.0, f.h), max(6.0, f.iod)

        # Face oval + continuous neck region
        if face_oval is not None:
            _ellipse_stamp(face_oval, f.cx, f.cy + bh * 0.02, bw * 0.62, bh * 0.64, ang, power=2.6)
        if face_neck is not None:
            _ellipse_stamp(face_neck, f.cx, f.cy + bh * 0.14, bw * 0.78, bh * 0.92, ang, power=2.2)

        # Eyes, Brows & Under-Eye crescents (protected from skin blur!)
        if eyes is not None or brows is not None or undereye is not None:
            for ex, ey in (f.right_eye, f.left_eye):
                if eyes is not None:
                    _ellipse_stamp(eyes, ex, ey, iod * 0.30, iod * 0.19, ang, power=2.8)
                if brows is not None:
                    _ellipse_stamp(brows, ex + vx * (-iod * 0.25), ey + vy * (-iod * 0.25), iod * 0.36, iod * 0.13, ang, power=2.4)
                if undereye is not None:
                    _ellipse_stamp(undereye, ex + vx * (iod * 0.26), ey + vy * (iod * 0.26), iod * 0.34, iod * 0.16, ang, power=2.2)

        # Exact mouth ellipse (strictly between right_mouth and left_mouth — ZERO red-prop leak!)
        if mouth is not None or inner_mouth is not None:
            mcx = (f.right_mouth[0] + f.left_mouth[0]) * 0.5
            mcy = (f.right_mouth[1] + f.left_mouth[1]) * 0.5
            mw = max(6.0, math.hypot(f.left_mouth[0] - f.right_mouth[0], f.left_mouth[1] - f.right_mouth[1]))
            if mouth is not None:
                _ellipse_stamp(mouth, mcx, mcy, mw * 0.64, mw * 0.34, ang, power=2.6)
            if inner_mouth is not None:
                _ellipse_stamp(inner_mouth, mcx, mcy, mw * 0.44, mw * 0.18, ang, power=2.8)

        # Apple cheeks (Wink peach blush anchors!)
        if cheeks is not None:
            for side, (ex, ey) in ((-1.0, f.right_eye), (1.0, f.left_eye)):
                chx = ex + side * ux * (iod * 0.14) + vx * (iod * 0.55)
                chy = ey + side * uy * (iod * 0.14) + vy * (iod * 0.55)
                _ellipse_stamp(cheeks, chx, chy, iod * 0.42, iod * 0.30, ang, power=2.0)

        # Studio 3D Portrait Relight softbox centered on upper face / nose bridge
        if relight is not None:
            _ellipse_stamp(relight, f.cx - vx * (bh * 0.05), f.cy - vy * (bh * 0.05), bw * 0.90, bh * 1.05, ang, power=1.8)

        # 3D Contour: forehead + nose bridge highlight & outer cheekbone/jawline shade
        if t_zone is not None:
            _ellipse_stamp(t_zone, f.nose[0] - vx * (bh * 0.12), f.nose[1] - vy * (bh * 0.12), bw * 0.18, bh * 0.34, ang, power=2.0)
        if jaw_shade is not None:
            for side in (-1.0, 1.0):
                jx = f.cx + side * ux * (bw * 0.46) + vx * (bh * 0.18)
                jy = f.cy + side * uy * (bw * 0.46) + vy * (bh * 0.18)
                _ellipse_stamp(jaw_shade, jx, jy, bw * 0.19, bh * 0.34, ang, power=2.0)

    out_masks: dict[str, np.ndarray] = {}
    for k, arr in (
        ('face_oval', face_oval),
        ('face_neck', face_neck),
        ('eyes', eyes),
        ('brows', brows),
        ('undereye', undereye),
        ('mouth', mouth),
        ('inner_mouth', inner_mouth),
        ('cheeks', cheeks),
        ('relight', relight),
        ('t_zone', t_zone),
        ('jaw_shade', jaw_shade),
    ):
        if arr is not None:
            out_masks[k] = arr
    if want_prot:
        out_masks['protected'] = np.clip(np.maximum.reduce([eyes, brows * 0.85, mouth]), 0.0, 1.0)
    return out_masks


# ---------------------------------------------------------------------------
# Unified Wink v3 Float32 Portrait Beauty Pipeline
# ---------------------------------------------------------------------------

def _rgb_luma(arr: np.ndarray, cv2_mod=None) -> np.ndarray:
    """Rec.601 luma for float32 RGB using OpenCV SIMD when available."""
    if cv2_mod is not None and arr.dtype == np.float32 and arr.flags.c_contiguous:
        return cv2_mod.cvtColor(arr, cv2_mod.COLOR_RGB2GRAY)
    return (
        np.float32(0.299) * arr[..., 0]
        + np.float32(0.587) * arr[..., 1]
        + np.float32(0.114) * arr[..., 2]
    )


def apply_beauty_rgb(
    rgb: np.ndarray,
    settings: BeautySettings,
    *,
    faces: tuple[DetectedFace, ...] | None = None,
    tracker: FaceTrackSmoother | None = None,
    detail_analysis_limit: int | None = None,
    _owned_f32: bool = False,
) -> np.ndarray:
    """Apply Wink v3 landmark-anchored portrait beauty to float32 RGB `[0, 1]` `(H, W, 3)`."""
    validate_beauty_settings(settings)
    if tracker is not None:
        from .beauty_detail import begin_detail_frame
        begin_detail_frame(tracker)
    if not settings.is_active():
        return rgb
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('apply_beauty_rgb expects an (H, W, 3) RGB array')

    h, w = rgb.shape[:2]
    if h < 4 or w < 4:
        return rgb

    protection = []
    other_faces = []
    single = settings.distinguish_faces and settings.target_face_index >= 0
    result = _apply_portrait(rgb, settings, faces, tracker, protection, other_faces,
                             detail_analysis_limit=detail_analysis_limit,
                             _owned_f32=(_owned_f32 and not settings.use_selfie_mask and not single))
    if settings.use_selfie_mask:
        from .semantic_portrait import selfie, region_weight, apply_tint
        planes = selfie(rgb)
        # Keep even the global clarity, retouch and glow passes off the
        # background, clothing and hair. Geometry needs its own subject gate.
        scores = planes[..., 2] + planes[..., 3]
        if settings.hair_volume:
            scores += planes[..., 1]
        if settings.needs_body():
            scores += planes[..., 4]
        weight = region_weight(scores, rgb.shape)
        result = rgb + (result - rgb) * weight[...,None]
        if settings.tint_mix:
            result = apply_tint(result, planes, settings)
        if protection:
            # Protect the post-geometry original even after semantic tint.
            from .beauty_brush import paint
            source, marks, selected, skin, masks, visible = protection[0]
            source = rgb + (source - rgb) * weight[..., None]
            result = paint(source, result, marks, selected, skin, masks, settings.master_strength,
                           visible_faces=visible)
    # An unselected person's current detection takes precedence even
    # where a wider geometry warp or brush overlaps it. Use the original
    # pixels, not the (possibly already warped) skin/retouch input.
    for face in other_faces:
        x0, y0 = max(0, math.floor(face.x)), max(0, math.floor(face.y))
        x1, y1 = min(w, math.ceil(face.x + face.w)), min(h, math.ceil(face.y + face.h))
        if x0 < x1 and y0 < y1:
            result[y0:y1, x0:x1] = rgb[y0:y1, x0:x1]
    return result


def _precision_window(settings, faces, width, height):
    """Exact-resolution crop for strictly local changes on large canvases."""
    if (width*height < 288*512 or not faces or settings.use_face_mesh
            or settings.use_feature_mask or settings.use_selfie_mask
            or not settings.needs_detail() or any(getattr(settings,k) for k in _SKIN_AND_MAKEUP)):
        return None
    # Keep the entire support of a rolled face. A stroke can reach .85 of
    # each face axis plus two radii of filter padding on either side.
    scale = 1.85 if settings.retouch_strokes else .65
    boxes = [(f.cx,f.cy,math.ceil(scale*max(f.w,f.h))+12) for f in faces]
    x0 = max(0, math.floor(min(x-r for x,y,r in boxes)))
    y0 = max(0, math.floor(min(y-r for x,y,r in boxes)))
    x1 = min(width, math.ceil(max(x+r for x,y,r in boxes)))
    y1 = min(height, math.ceil(max(y+r for x,y,r in boxes)))
    if x0>=x1 or y0>=y1 or (x1-x0)*(y1-y0) >= .8*width*height:
        return None
    return x0,y0,x1,y1


def _tone_window(settings, current, active, width, height):
    """Crop only ordinary tone masks, on a fixed grid for the blur pyramid."""
    if (width*height < 288*512 or settings.retouch_strokes or settings.use_face_mesh
            or settings.use_feature_mask or settings.use_selfie_mask):
        return None
    selected = {face.index for face in active}
    seen = [face for face in current if face.index in selected]
    if not seen:
        return None
    # Include the full observed gate even if the smoothed landmarks lag.
    # Leave extra context for neighbourhood operations and for bloom.
    pad = max(12, math.ceil(.10 * min(width, height)))
    left = max(0, 12 * math.floor((min(f.x for f in seen) - pad)/12))
    top = max(0, 12 * math.floor((min(f.y for f in seen) - pad)/12))
    right = min(width, 12 * math.ceil((max(f.x + f.w for f in seen) + pad)/12))
    bottom = min(height, 12 * math.ceil((max(f.y + f.h for f in seen) + pad)/12))
    if min(right-left, bottom-top) < 24 or (right-left)*(bottom-top) >= .8*width*height:
        return None
    return left, top, right, bottom


def _relative_faces(faces, x0, y0):
    locations = ('right_eye','left_eye','nose','right_mouth','left_mouth')
    return tuple(replace(f,x=f.x-x0,y=f.y-y0,
                         **{key:(getattr(f,key)[0]-x0,getattr(f,key)[1]-y0)
                            for key in locations}) for f in faces)


def _apply_portrait(rgb, settings, faces, tracker, protection, other_faces, *, detail_analysis_limit=None, _owned_f32=False):
    h, w = rgb.shape[:2]

    ms = float(settings.master_strength)
    s_smooth = settings.smooth * ms
    s_whiten = settings.whiten * ms
    s_rosy = settings.rosy * ms
    s_even = settings.even_tone * ms
    s_clarity = settings.clarity * ms
    s_contour = settings.contour * ms
    s_bright_eyes = settings.bright_eyes * ms
    s_teeth = settings.whiten_teeth * ms
    s_dark_c = settings.dark_circles * ms
    s_lip = settings.lip_tint * ms
    s_relight = settings.relight * ms
    s_hd = settings.hd_sharpen * ms
    s_denoise = settings.denoise * ms
    s_glow = settings.glow * ms

    if _owned_f32 and isinstance(rgb, np.ndarray) and rgb.dtype == np.float32 and rgb.flags.writeable:
        out = rgb
    else:
        src_f32 = rgb if (isinstance(rgb, np.ndarray) and rgb.dtype == np.float32) else np.asarray(rgb, dtype=np.float32)
        out = np.clip(src_f32, np.float32(0.0), np.float32(1.0))
    min_dim = float(min(h, w))
    ds_fine = 2 if min_dim >= 720 else 1
    ds_mid = 4 if min_dim >= 720 else 2
    ds_low = 6 if min_dim >= 720 else (3 if min_dim >= 300 else 1)

    # 1. Real-time YuNet 5-point face detection (+ optional EMA 0.60 temporal tracking)
    if faces is None:
        u8_det = np.clip(out * np.float32(255.0), 0.0, 255.0).astype(np.uint8)
        detected = detect_faces_rgb_u8(u8_det, score_threshold=0.42, max_side=640)
    else:
        detected = tuple(faces)

    if settings.waist_slim > 0 and len(detected) <= 1:
        from .portrait_models import slim_waist
        out = slim_waist(out, settings.waist_slim * ms)
    if any(getattr(settings,k) for k in BODY_FIELDS):
        from .beauty_body import apply_body
        out = apply_body(out, settings, tuple(detected), tracker=tracker)
    if not settings.retouch_strokes and not any(getattr(settings,k) for k in BEAUTY_FIELDS + DETAIL_FIELDS + SIDE_FIELDS):
        return out
    observed = bool(detected)
    current = detected
    if tracker is not None:
        detected = tracker.update(detected)
        # update preserves observation order but assigns stable slot IDs.
        current = tuple(replace(f, index=t.index) for f, t in zip(current, detected))
    # Keep geometry-only coasting. Do not apply a skin treatment to an
    # empty observation or use stale positions as evidence of skin.
    if not detected or (not observed and any(getattr(settings, k) for k in _SKIN_AND_MAKEUP)):
        return out

    if settings.retouch_strokes:
        from .beauty_brush import bind_strokes
        strokes = settings.retouch_strokes
        target = settings.target_face_index
        if settings.distinguish_faces and target>=0:
            strokes = [s for s in strokes if s['face']==target]
            anchored = [s for s in strokes if 'anchor' in s]
            if anchored:
                # A chosen slot is relative to the frame on which the marks
                # were drawn. The sequential tracker may number it differently.
                matches = {s['face'] for s in bind_strokes(anchored, detected, rgb.shape)}
                if not observed or len(matches)!=1:
                    return out
                target = matches.pop()
        marks = bind_strokes(strokes, detected, rgb.shape) if observed else []
        settings = replace(settings, retouch_strokes=marks, target_face_index=target)
        if not settings.is_active():
            return out

    # Select target faces when "区分人像" picks a specific person index
    if settings.distinguish_faces and settings.target_face_index >= 0:
        other_faces.extend(f for f in current if f.index != settings.target_face_index)
        active_faces = tuple(f for f in detected if f.index == settings.target_face_index)
        if not active_faces:
            # Never transfer an absent person's adjustments to another subject.
            return out
    else:
        active_faces = detected

    meshes = []
    if settings.use_face_mesh:
        from .portrait_models import face_mesh, refine_face, mesh_masks
        refined = []
        for face in active_faces:
            mesh = face_mesh(out, face)
            if mesh is not None:
                if tracker is not None:
                    mesh = tracker.stabilize_mesh(face.index, mesh)
                meshes.append(mesh)
                refined.append(refine_face(face, mesh))
        if not meshes:
            # Never project eye, brow or lip shapes onto an undetected face.
            return out
        active_faces = tuple(refined)

    if not observed and any(getattr(settings,k) for k in SIDE_FIELDS):
        settings=replace(settings,**dict.fromkeys(SIDE_FIELDS,0.))
    # 2. Bounded face geometry before the skin and feature masks.
    need_warp = any(abs(getattr(settings, key)) * ms > 1e-5 for key in _RESHAPE_FIELDS)
    if need_warp and active_faces:
        for f in active_faces:
            out = _deform_face_roi(out, f, settings)

    if settings.nose_bridge or settings.nose_mountain:
        for face in active_faces:
            _shape_nose_light(out, face, settings)
    if not settings.needs_detail() and not any(getattr(settings, k) for k in _SKIN_AND_MAKEUP):
        # Pure reshape edits can skip the dozen full-frame skin masks.
        return out

    skin_mask, _ = _skin_matte(out)

    # Keep skin sampling, tracker poses and output geometry in canvas space.
    # Restrict the large stack of full-precision masks to its actual support.
    window = _precision_window(settings,active_faces,w,h) if observed else None
    detail_only = window is not None
    if not detail_only:
        window = _tone_window(settings, current, active_faces, w, h)
    full_faces = active_faces
    if window is not None:
        x0,y0,x1,y1 = window
        region = np.s_[y0:y1,x0:x1]
        canvas = out
        out = canvas[region]
        h,w = out.shape[:2]
        skin_mask = skin_mask[region]
        active_faces = _relative_faces(active_faces,x0,y0)
        detected = _relative_faces(detected,x0,y0)
        current = _relative_faces(current,x0,y0)

    # 3. Build Landmark Semantic Masks WITH Protected Eyes/Brows/Lips Holes
    if detail_only:
        mask_needed = {'face_oval', 'face_neck', 'eyes', 'brows', 'mouth', 'inner_mouth', 'protected'}
    else:
        mask_needed = {'face_oval', 'face_neck', 'eyes', 'brows', 'mouth', 'protected'}
        if s_dark_c > 1e-5:
            mask_needed.add('undereye')
        if s_teeth > 1e-5 or settings.needs_detail() or meshes or settings.use_feature_mask:
            mask_needed.add('inner_mouth')
        if s_rosy > 1e-5 or settings.rouge > 1e-5:
            mask_needed.add('cheeks')
        if s_relight > 1e-5:
            mask_needed.add('relight')
        if s_contour > 1e-5:
            mask_needed.update(('t_zone', 'jaw_shade'))
    masks = _build_landmark_masks(h, w, active_faces, needed=mask_needed)
    if meshes:
        mesh_masks(masks, meshes)
    if settings.use_feature_mask:
        from .semantic_portrait import parse_features
        parse_features(out, active_faces, masks)
    cv2 = _get_cv2()
    if not detail_only:
        y_luma = _rgb_luma(out, cv2)
        luma_guard = np.clip((y_luma - .05) * 9., 0., 1.)
        midtone_mask = np.clip(4. * y_luma * (1. - y_luma), 0., 1.)

    from .beauty_detail import _ramp
    local, features = _portrait_support(out, active_faces, current, masks)
    eff_skin = skin_mask * local
    # Explicit feature holes, including the centre of each brow.
    protected_skin = eff_skin * (1. - _ramp(masks['protected'], .20, .66))

    brush_source = None
    if observed and settings.retouch_strokes:
        brush_source=out.copy()
    if observed and any(getattr(settings,k) for k in DETAIL_FIELDS):
        from .beauty_detail import apply_detail
        offset = (x0,y0,canvas.shape,full_faces) if window is not None else None
        extra = {'analysis_limit': detail_analysis_limit} if detail_analysis_limit is not None else {}
        out = apply_detail(out, settings, tuple(active_faces), protected_skin, masks,
                           tracker=tracker, canvas=offset,
                           in_place=(brush_source is None and window is None and len(active_faces) == 1),
                           **extra)
    if detail_only:
        if brush_source is not None:
            from .beauty_brush import paint
            out = paint(brush_source, out, settings.retouch_strokes, active_faces,
                        protected_skin, masks, ms, visible_faces=tuple(detected))
        canvas[region] = out
        return canvas
    # 4. Spatial Chroma + Edge-Preserving Denoise
    if s_denoise > 1e-5:
        dn = np.float32(s_denoise) * local
        dn_blur = _blur_rgb(out, max(1.4, min_dim * (0.005 + 0.007 * s_denoise)), downscale=ds_mid)
        y_src = _rgb_luma(out, cv2)[..., None]
        y_blr = _rgb_luma(dn_blur, cv2)[..., None]
        chroma_clean = y_src + (dn_blur - y_blr)
        out = out + (chroma_clean - out) * (dn * np.float32(0.82))[..., None]
        diff_dn = np.mean(np.abs(out - dn_blur), axis=-1)
        sig_dn = np.float32(0.055 + 0.085 * s_denoise)
        ep_dn = np.float32(1.0) / (np.float32(1.0) + (diff_dn / sig_dn) ** 2)
        out = out + (dn_blur - out) * (ep_dn * dn * np.float32(0.75))[..., None]

    # 5. Two-scale bilateral pyramid and normalized skin blur.
    pre_skin = out.copy() if (s_smooth > 1e-5 or s_clarity > 1e-5) else None
    smooth_eff = min(1.0, s_smooth + s_dark_c * 0.22)
    smoothed_skin_mask = np.zeros((h, w), dtype=np.float32)
    cv2 = _get_cv2()
    if smooth_eff > 1e-5:
        sm = np.float32(smooth_eff)
        # Normalize the two Gaussian scales by the local skin support.
        r_fine = max(1.6, min_dim * (0.007 + 0.010 * smooth_eff))
        r_med = max(3.0, min_dim * (0.015 + 0.020 * smooth_eff))
        skin_w3 = protected_skin[..., None]
        weighted_in = out * skin_w3
        den_f = np.maximum(_blur_gray(protected_skin, r_fine, downscale=ds_fine), np.float32(1e-3))[..., None]
        blur_f = np.clip(_blur_rgb(weighted_in, r_fine, downscale=ds_fine) / den_f, 0.0, 1.0)
        den_m = np.maximum(_blur_gray(protected_skin, r_med, downscale=ds_mid), np.float32(1e-3))[..., None]
        blur_m = np.clip(_blur_rgb(weighted_in, r_med, downscale=ds_mid) / den_m, 0.0, 1.0)
        norm_skin = blur_f * np.float32(0.42) + blur_m * np.float32(0.58)
        smooth_target = norm_skin
        if cv2 is not None:
            # Keep filter input and both pyramid levels in normalized RGB.
            # Fill holes from skin neighbours before downsampling, so hair,
            # clothing and eye colours are not averaged into the skin.
            scale = min(1., 448. / max(h, w))
            small = weighted_in + (1. - skin_w3) * norm_skin
            if scale < 1.:
                size = (max(8, round(w*scale)), max(8, round(h*scale)))
                small = cv2.resize(small, size, interpolation=cv2.INTER_AREA)
            fine = cv2.bilateralFilter(small, 5, (20. + 26.*sm)/255., 6. + 7.*sm)
            wide = cv2.bilateralFilter(fine, 9, (30. + 38.*sm)/255., 10. + 12.*sm)
            bilateral = .42 * fine + .58 * wide
            if scale < 1.:
                bilateral = cv2.resize(bilateral, (w, h), interpolation=cv2.INTER_LINEAR)
            smooth_target = .55 * bilateral + .45 * norm_skin

        # Luminance-adaptive edge-preserving dual-frequency blend (avoids muddy shadows & waxy skin)
        diff_l1 = np.mean(np.abs(out - smooth_target), axis=-1)
        range_sigma = np.float32(0.11 + 0.16 * smooth_eff)
        ep = np.float32(1.0) / (np.float32(1.0) + (diff_l1 / range_sigma) ** 2)
        # Dual-Light inspired scalar tonal modulation (strongest in skin midtones, gentle in deep shadows)
        r_ch, g_ch, b_ch = smooth_target[..., 0], smooth_target[..., 1], smooth_target[..., 2]
        dl_scalar = np.clip(
            np.maximum.reduce([
                r_ch * np.float32(0.95) * (np.float32(1.0) - b_ch * np.float32(0.35)),
                g_ch * np.float32(0.92),
                np.float32(0.55) + midtone_mask * np.float32(0.45),
            ]),
            0.55,
            1.0,
        )
        w_sm = protected_skin * ep * dl_scalar * (np.float32(0.95) * sm)
        smoothed_skin_mask = w_sm
        out = out + (smooth_target - out) * w_sm[..., None]

    # Compute union ROI slice covering all active faces for ultra-fast face-local passes!
    def _face_roi_slice(scale_pad: float = 1.25) -> tuple[int, int, int, int]:
        if not active_faces:
            return 0, 0, w, h
        rx0, ry0, rx1, ry1 = w, h, 0, 0
        for f in active_faces:
            pad_x = max(12.0, f.w * scale_pad)
            pad_y = max(12.0, f.h * scale_pad)
            rx0 = min(rx0, max(0, int(math.floor(f.x - pad_x))))
            ry0 = min(ry0, max(0, int(math.floor(f.y - pad_y))))
            rx1 = max(rx1, min(w, int(math.ceil(f.x + f.w + pad_x))))
            ry1 = max(ry1, min(h, int(math.ceil(f.y + f.h + pad_y))))
        return (rx0, ry0, rx1, ry1) if (rx1 > rx0 + 4 and ry1 > ry0 + 4) else (0, 0, w, h)

    fx0, fy0, fx1, fy1 = _face_roi_slice(1.30)

    # Step 5c: Under-Eye Dark Circles Lift (bounded strictly to face ROI!)
    if s_dark_c > 1e-5:
        dc = np.float32(s_dark_c)
        o_roi = out[fy0:fy1, fx0:fx1]
        ps_roi = protected_skin[fy0:fy1, fx0:fx1]
        mt_roi = midtone_mask[fy0:fy1, fx0:fx1]
        ue_roi = masks['undereye'][fy0:fy1, fx0:fx1]
        r_large = max(4.0, min_dim * 0.035)
        den_l = np.maximum(_blur_gray(ps_roi, r_large, downscale=2), np.float32(1e-3))[..., None]
        blur_l = np.clip(_blur_rgb(o_roi * ps_roi[..., None], r_large, downscale=2) / den_l, 0.0, 1.0)
        y_cur = np.float32(0.299) * o_roi[..., 0] + np.float32(0.587) * o_roi[..., 1] + np.float32(0.114) * o_roi[..., 2]
        y_ref = np.float32(0.299) * blur_l[..., 0] + np.float32(0.587) * blur_l[..., 1] + np.float32(0.114) * blur_l[..., 2]
        shadow_def = np.maximum(y_ref - y_cur, np.float32(0.0))
        w_dc = ps_roi * ue_roi * dc
        lift = (shadow_def * np.float32(1.15) + np.float32(0.10) * mt_roi) * w_dc
        o_roi[..., 0] = np.clip(o_roi[..., 0] + lift * np.float32(1.08), 0.0, 1.0)
        o_roi[..., 1] = np.clip(o_roi[..., 1] + lift * np.float32(1.02), 0.0, 1.0)
        o_roi[..., 2] = np.clip(o_roi[..., 2] + lift * np.float32(0.94), 0.0, 1.0)

    # Step 5d: LAB L-Channel Local Luminance Compression + Oil-Shine Suppression (Even Tone)
    if s_even > 0.:
        _even_skin(out, protected_skin, midtone_mask, np.float32(s_even),
                   max(3., min_dim * .038), ds_mid, ds_low, cv2)

    # 6. Skin-Targeted Filmic Porcelain Whitening (whiten)
    if s_whiten > 1e-5:
        wh = np.float32(s_whiten)
        y_now = _rgb_luma(out, cv2)
        lg = np.clip((y_now - np.float32(0.04)) * np.float32(8.5), np.float32(0.0), np.float32(1.0))
        w_wh = (.88 * protected_skin + .12 * lg * local) * lg
        lift_k = np.float32(0.88 * s_whiten)
        lifted = out + out * (np.float32(1.0) - out) * lift_k
        out = out + (lifted - out) * w_wh[..., None]
        porcelain = protected_skin * midtone_mask * wh
        out[..., 2] = np.clip(out[..., 2] + np.float32(0.042) * porcelain, 0.0, 1.0)

    # 7. Restrained High-Pass Skin Micro-Texture Recovery (clarity — keeps skin real, not plastic!)
    if pre_skin is not None and s_smooth > 1e-5:
        tiny_b = _blur_rgb(pre_skin, max(0.8, min_dim * 0.0028), downscale=1)
        micro_tex = np.clip(pre_skin - tiny_b, -0.06, 0.06)
        tex_keep = np.float32(0.12 + 0.16 * s_clarity)
        out = np.clip(out + micro_tex * (smoothed_skin_mask * tex_keep)[..., None], 0.0, 1.0)

    # 8. Wink Apple-Cheek Peach Blush & Healthy Skin Rosiness (rosy)
    if s_rosy > 1e-5:
        rs = np.float32(s_rosy)
        # Concentrate blush sweetly on detected apple cheeks + subtle overall face warmth
        cheek_boost = np.maximum(protected_skin * np.float32(0.55), protected_skin * masks['cheeks'] * np.float32(1.35))
        w_rs = np.clip(cheek_boost, 0.0, 1.25) * midtone_mask * rs
        out[..., 0] = np.clip(out[..., 0] + np.float32(0.115) * w_rs, 0.0, 1.0)
        out[..., 1] = np.clip(out[..., 1] + np.float32(0.008) * w_rs, 0.0, 1.0)
        out[..., 2] = np.clip(out[..., 2] + np.float32(0.015) * w_rs, 0.0, 1.0)
        y_r = _rgb_luma(out, cv2)[..., None]
        out = np.clip(out + (out - y_r) * (.18 * w_rs[..., None]), np.float32(0.0), np.float32(1.0))

    if settings.rouge > 1e-5:
        # Localized pigment on the cheeks, independent of overall skin rosiness.
        amount = masks['cheeks'] * protected_skin * midtone_mask * (settings.rouge * ms)
        out += (np.asarray([.98, .27, .34], np.float32) - out) * (.68 * amount[..., None])

    # 9. Mouth-locked rose-coral lip tint.
    if s_lip > 1e-5:
        lt = np.float32(s_lip)
        o_roi = out[fy0:fy1, fx0:fx1]
        m_roi = masks['mouth'][fy0:fy1, fx0:fx1]
        lg_roi = luma_guard[fy0:fy1, fx0:fx1]
        r_c, g_c, b_c = o_roi[..., 0], o_roi[..., 1], o_roi[..., 2]
        cr_c = np.float32(0.5) * r_c - np.float32(0.418688) * g_c - np.float32(0.081312) * b_c + np.float32(0.5)
        lip_chroma = (
            np.clip((r_c - g_c - np.float32(0.035)) * np.float32(9.0), 0.0, 1.0)
            * np.clip((r_c - b_c - np.float32(0.035)) * np.float32(8.0), 0.0, 1.0)
            * np.clip((cr_c - np.float32(0.545)) * np.float32(14.0), 0.0, 1.0)
            * lg_roi
        )
        lip_mask = lip_chroma * m_roi
        if float(lip_mask.max()) < 0.08:
            lip_mask = m_roi * lg_roi * np.float32(0.65)
        lip_mask = _blur_gray(lip_mask, max(0.8, min_dim * 0.003), downscale=1)
        w_lt = lip_mask * lt * features[fy0:fy1, fx0:fx1]
        o_roi[..., 0] = np.clip(o_roi[..., 0] * (np.float32(1.0) - np.float32(0.05) * w_lt) + np.float32(0.22) * w_lt, 0.0, 1.0)
        o_roi[..., 1] = np.clip(o_roi[..., 1] * (np.float32(1.0) - np.float32(0.26) * w_lt), 0.0, 1.0)
        o_roi[..., 2] = np.clip(o_roi[..., 2] * (np.float32(1.0) - np.float32(0.18) * w_lt) + np.float32(0.03) * w_lt, 0.0, 1.0)

    # 10. Inner-Mouth Conservative Teeth Whitening (bounded to face ROI!)
    if s_teeth > 1e-5:
        wt = np.float32(s_teeth)
        o_roi = out[fy0:fy1, fx0:fx1]
        im_roi = masks['inner_mouth'][fy0:fy1, fx0:fx1]
        r_c, g_c, b_c = o_roi[..., 0], o_roi[..., 1], o_roi[..., 2]
        y_t = np.float32(0.299) * r_c + np.float32(0.587) * g_c + np.float32(0.114) * b_c
        sat_t = np.maximum(np.maximum(r_c, g_c), b_c) - np.minimum(np.minimum(r_c, g_c), b_c)
        bright_p = np.clip((y_t - np.float32(0.32)) * np.float32(3.5), 0.0, 1.0)
        low_sat_p = np.clip((np.float32(0.42) - sat_t) * np.float32(3.5), 0.0, 1.0)
        teeth_w = im_roi * bright_p * low_sat_p * wt * features[fy0:fy1, fx0:fx1]
        if settings.teeth_guard:
            from .beauty_brush import enamel
            teeth_w *= (1-settings.teeth_guard) + settings.teeth_guard*enamel(o_roi)
        yellow_t = np.maximum(np.float32(0.5) * (r_c + g_c) - b_c, np.float32(0.0))
        o_roi[..., 2] = np.clip(o_roi[..., 2] + (yellow_t * np.float32(0.80) + np.float32(0.14)) * teeth_w, 0.0, 1.0)
        o_roi[..., 1] = np.clip(o_roi[..., 1] + np.float32(0.11) * teeth_w, 0.0, 1.0)
        o_roi[..., 0] = np.clip(o_roi[..., 0] + np.float32(0.08) * teeth_w, 0.0, 1.0)

    # 10b. Wink-style detail makeup controls. These stay inside the detected
    # semantic masks, so eye, brow, lash, shadow and lip adjustments never tint
    # hair, clothes, props, or the background.
    makeup_strength = max(settings.eyebrow, settings.eyeliner, settings.eyeshadow,
                          settings.eyelash, settings.eye_pupil) * ms
    if makeup_strength > 1e-5:
        eye = masks['eyes'] * features
        brow = masks['brows'] * features
        if settings.eyeshadow > 1e-5:
            shadow = _blur_gray(eye, max(1.0, min_dim * 0.006), downscale=1) * features
            out[..., 0] = np.clip(out[..., 0] * (1.0 - shadow * settings.eyeshadow * ms * 0.08)
                                  + shadow * settings.eyeshadow * ms * 0.06, 0.0, 1.0)
            out[..., 1] = np.clip(out[..., 1] * (1.0 - shadow * settings.eyeshadow * ms * 0.14), 0.0, 1.0)
            out[..., 2] = np.clip(out[..., 2] + shadow * settings.eyeshadow * ms * 0.11, 0.0, 1.0)
        if settings.eyebrow > 1e-5:
            out *= (1.0 - brow[..., None] * settings.eyebrow * ms * 0.07)
        if settings.eyeliner > 1e-5:
            edge = np.clip(brow * 0.35 + eye * 0.50, 0.0, 1.0)
            out *= (1.0 - edge[..., None] * settings.eyeliner * ms * 0.10)
        if settings.eyelash > 1e-5:
            lash = np.clip(brow * 0.45 + eye * 0.38, 0.0, 1.0)
            out *= (1.0 - lash[..., None] * settings.eyelash * ms * 0.14)
        if settings.eye_pupil > 1e-5:
            pupil = masks.get('iris', masks['eyes']) * features * settings.eye_pupil * ms
            out = np.clip(out + (1.0 - out) * pupil[..., None] * 0.08, 0.0, 1.0)

    # 11. 3D Studio Face Fill Light with Temporal Slew-Rate Gate (prevents backlit breathing/flicker!)
    if s_relight > 1e-5:
        relight_scale = 1.0
        if tracker is not None:
            from .beauty_detail_temporal import _RELIGHT_KEY
            from .portrait_adaptive_tone import TemporalGainLimiter, estimate_backlit_fill_factor
            tdict = getattr(tracker, '__dict__', None)
            if tdict is not None:
                lim = tdict.get(_RELIGHT_KEY)
                is_first = lim is None
                if lim is None:
                    lim = TemporalGainLimiter(max_step=0.055, deadband=0.028, shot_cut_luma_jump=0.18)
                    tdict[_RELIGHT_KEY] = lim
                relight_scale = estimate_backlit_fill_factor(out, active_faces, limiter=lim, is_first_frame=is_first)
        s_relight_eff = min(1.25, s_relight * relight_scale)
        rl = np.float32(s_relight_eff)
        rx0, ry0, rx1, ry1 = _face_roi_slice(1.65)
        o_rl = out[ry0:ry1, rx0:rx1]
        m_rl = masks['relight'][ry0:ry1, rx0:rx1]
        es_rl = eff_skin[ry0:ry1, rx0:rx1]
        mt_rl = midtone_mask[ry0:ry1, rx0:rx1]
        y_rl = np.float32(0.299) * o_rl[..., 0] + np.float32(0.587) * o_rl[..., 1] + np.float32(0.114) * o_rl[..., 2]
        lg_rl = np.clip((y_rl - np.float32(0.03)) * np.float32(10.0), 0.0, 1.0)
        face_light = np.clip(m_rl * (np.float32(0.65) + np.float32(0.45) * es_rl), 0.0, 1.0) * lg_rl * rl * local[ry0:ry1, rx0:rx1]
        lit_k = np.float32(0.84 * s_relight_eff)
        lit = o_rl + o_rl * (np.float32(1.0) - o_rl) * lit_k
        o_rl[:] = o_rl + (lit - o_rl) * face_light[..., None]
        o_rl[..., 0] = np.clip(o_rl[..., 0] + np.float32(0.020) * face_light * mt_rl, 0.0, 1.0)
        o_rl[..., 1] = np.clip(o_rl[..., 1] + np.float32(0.015) * face_light * mt_rl, 0.0, 1.0)

    # 12. 3D Facial Sculpting & Dimensional Contour (contour)
    if s_contour > 1e-5:
        ct = np.float32(s_contour)
        s_delta = (out - np.float32(0.5)) * (np.float32(1.0) - np.abs(np.float32(2.0) * out - np.float32(1.0)))
        out = np.clip(out + s_delta * (ct * np.float32(0.26) * local)[..., None], 0.0, 1.0)
        sculpt = (masks['t_zone'] * np.float32(0.11) - masks['jaw_shade'] * np.float32(0.10)) * eff_skin * ct
        out = np.clip(out + sculpt[..., None], 0.0, 1.0)

    # 13. Eye/Brow Sparkle & Skin-Protected HD Clarity (bright_eyes, clarity, hd_sharpen)
    if s_clarity > 1e-5 or s_hd > 1e-5 or s_bright_eyes > 1e-5:
        blur_d = _blur_rgb(out, max(1.0, min_dim * 0.0045), downscale=1 if min_dim < 720 else 2)
        high_pass = np.clip(out - blur_d, -0.22, 0.22)
        skin_shield = np.clip(np.float32(1.0) - smoothed_skin_mask * np.float32(0.88), 0.12, 1.0)

        sharp_amt = np.float32(s_clarity * 0.60 + s_hd * 1.15)
        if sharp_amt > 1e-5:
            out = np.clip(out + high_pass * (sharp_amt * skin_shield * local)[..., None], 0.0, 1.0)

        if s_bright_eyes > 1e-5:
            be = np.float32(s_bright_eyes)
            eye_brow = np.clip(masks['eyes'] * np.float32(1.0) + masks['brows'] * np.float32(0.45), 0.0, 1.0)
            out = np.clip(out + high_pass * (be * np.float32(1.55) * eye_brow * features)[..., None], 0.0, 1.0)
            # Contrast-preserving dual quadratic tone curve strictly inside detected eyes:
            # deepens dark lashes/pupils (never milky gray) while lifting bright iris & catchlights!
            eye_luma = _rgb_luma(out, cv2)
            bright_curve = np.clip(out * (np.float32(1.34) - np.float32(0.34) * out), 0.0, 1.0)
            dark_curve = np.clip(out * (np.float32(0.72) + np.float32(0.28) * out), 0.0, 1.0)
            bright_mix = np.clip((eye_luma - np.float32(0.18)) * np.float32(4.2), 0.0, 1.0)[..., None]
            eye_toned = dark_curve * (np.float32(1.0) - bright_mix) + bright_curve * bright_mix
            eye_w = (masks['eyes'] * features * be * np.float32(0.78))[..., None]
            out = np.clip(out + (eye_toned - out) * eye_w, 0.0, 1.0)

    # 14. Pearlescent Water-Gloss Skin Radiance (glow)
    if s_glow > 1e-5:
        gl = np.float32(s_glow)
        glow_w = np.float32(0.75) * eff_skin + np.float32(0.25) * luma_guard * masks['face_neck']
        glow_src = np.maximum(out - np.float32(0.18), np.float32(0.0)) * glow_w[..., None]
        bloom = _blur_rgb(glow_src, max(4.5, min_dim * (0.022 + 0.028 * s_glow)), downscale=ds_low)
        opacity = np.float32(min(0.60, s_glow * 0.54))
        out = out + (1. - out) * bloom * opacity * local[..., None]

    if brush_source is not None:
        from .beauty_brush import paint
        strokes = settings.retouch_strokes
        if settings.use_selfie_mask:
            guards = [s for s in strokes if s['tool']=='protect']
            if guards:
                protection.append((brush_source, guards, active_faces, protected_skin, masks, tuple(detected)))
                strokes = [s for s in strokes if s['tool']!='protect']
        if strokes:
            out = paint(brush_source, out, strokes, active_faces, protected_skin, masks, ms,
                        visible_faces=tuple(detected))
    if window is not None:
        canvas[region] = out
        out = canvas
    if out.dtype == np.float32 and out.flags.writeable:
        np.clip(out, np.float32(0.0), np.float32(1.0), out=out)
        return out
    return np.clip(out, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)


def apply_beauty_rgb24(
    pixels: bytes,
    width: int,
    height: int,
    settings: BeautySettings,
    *,
    faces: tuple[DetectedFace, ...] | None = None,
) -> bytes:
    """Fast RGB24 bytes wrapper for live scrub monitor preview."""
    validate_beauty_settings(settings)
    if not settings.is_active():
        return pixels
    arr = np.frombuffer(pixels, dtype=np.uint8).reshape((height, width, 3))
    f32 = arr.astype(np.float32)
    f32 *= np.float32(1.0 / 255.0)
    styled = apply_beauty_rgb(f32, settings, faces=faces, _owned_f32=True)
    out = np.clip(np.rint(styled * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
    return out.tobytes()


def beauty_filters(settings: BeautySettings, *, pad_prefix: str = '', has_alpha: bool = False) -> list[str]:
    """Legacy FFmpeg filter representation retained for backwards compatibility."""
    validate_beauty_settings(settings)
    if not settings.is_active():
        return []
    ms = float(settings.master_strength)
    filters: list[str] = ['format=gbrap' if has_alpha else 'format=gbrp']
    if settings.denoise * ms > 0:
        d = settings.denoise * ms
        filters.append(f'hqdn3d=luma_spatial={max(1.0, d*9.0):.3f}:chroma_spatial={max(0.8, d*7.5):.3f}:luma_tmp={max(1.0, d*6.5):.3f}:chroma_tmp={max(0.8, d*7.5):.3f}')
    smooth_eff = min(1.0, (settings.smooth + settings.dark_circles * 0.35) * ms)
    if smooth_eff > 0:
        filters.append(f'bilateral=sigmaS={2.0 + smooth_eff * 8.5:.4f}:sigmaR={0.06 + smooth_eff * 0.16:.4f}:planes=7')
    if settings.glow * ms > 0.01:
        tag = re.sub(r'[^a-zA-Z0-9]', '', pad_prefix) or 'bt'
        g = settings.glow * ms
        op = min(0.55, g * 0.48)
        blend_expr = (
            f'blend=c0_mode=screen:c1_mode=screen:c2_mode=screen:c3_mode=normal:c0_opacity={op:.4f}:c1_opacity={op:.4f}:c2_opacity={op:.4f}'
            if has_alpha else f'blend=all_mode=screen:all_opacity={op:.4f}'
        )
        filters.append(f'split[ba_{tag}][bb_{tag}];[bb_{tag}]gblur=sigma={6.0 + g * 14.0:.4f}:steps=3[bg_{tag}];[ba_{tag}][bg_{tag}]{blend_expr}')
    filters.append('format=gbrap' if has_alpha else 'format=gbrp')
    return filters
