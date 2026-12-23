"""After Effects (.aex / .ffx / .ccfx.json / .cube) plugin discovery & compatibility bridge.

Engineering boundary (kept explicit and honest):
- Built-in AE-style presets and imported ``.ccfx.json`` plugin packs / ``.cube``
  LUT presets execute natively inside CutCat's FFmpeg render graph (preview +
  H.264/HEVC export) in a single undoable edit.
- Standard Windows Adobe After Effects ``.aex`` binaries and ``.ffx`` presets
  are safely inspected (header-only; never loaded via LoadLibrary in-process).
  Recognized AE plugin families can apply CutCat's built-in real-time native
  equivalent filter chain; proprietary binary ``.aex`` / ``.aep`` templates
  without a native equivalent can render externally via an installed local
  Adobe ``aerender.exe`` (zero console popup).
"""
from __future__ import annotations

from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
import struct
from uuid import uuid4

from . import media_process as subprocess
from .model import ClipEffect


DEFAULT_USER_PLUGIN_DIR = Path.home() / '.cutcat' / 'ae_plugins'

SUPPORTED_PLUGIN_EXTENSIONS = frozenset({'.ccfx.json', '.aex', '.ffx', '.cube'})


@dataclass(frozen=True)
class AEPluginEntry:
    id: str
    name_en: str
    name_zh: str
    vendor: str
    kind: str  # 'ccfx' | 'aex' | 'ffx' | 'cube'
    mode: str  # 'native' | 'native_equiv' | 'aerender'
    path: str = ''
    arch: str = ''  # 'x64' | 'x86' | ''
    effects: tuple[dict, ...] = ()
    lut_path: str = ''
    note_en: str = ''
    note_zh: str = ''


BUILTIN_AE_PLUGINS: tuple[AEPluginEntry, ...] = (
    AEPluginEntry(
        id='ae_deep_glow',
        name_en='AE Deep Glow',
        name_zh='AE 强辉光',
        vendor='CutCat AE Bridge',
        kind='ccfx',
        mode='native',
        effects=(
            {'kind': 'dream_glow', 'amount': 0.62, 'radius': 1.35, 'feather': 1.45},
        ),
        note_en='AE Deep Glow style multi-radius optical bloom (native real-time engine).',
        note_zh='类 AE Deep Glow 多级物理辉光扩散（剪辑猫原生实时引擎）。',
    ),
    AEPluginEntry(
        id='ae_sapphire_shake',
        name_en='AE S_Shake',
        name_zh='AE 甩屏震动',
        vendor='CutCat AE Bridge',
        kind='ccfx',
        mode='native',
        effects=(
            {'kind': 'directional_blur', 'amount': 0.42, 'radius': 1.05, 'feather': 1.35},
            {'kind': 'rgb_split', 'amount': 0.22, 'radius': 1.10, 'feather': 1.00},
        ),
        note_en='AE Sapphire S_Shake / kinetic pan look combining directional streaks and subtle RGB split.',
        note_zh='类 AE Sapphire 蓝宝石甩屏动感模糊与微色散组合（原生实时引擎）。',
    ),
    AEPluginEntry(
        id='ae_twitch_glitch',
        name_en='AE Twitch',
        name_zh='AE 故障色散',
        vendor='CutCat AE Bridge',
        kind='ccfx',
        mode='native',
        effects=(
            {'kind': 'rgb_split', 'amount': 0.52, 'radius': 1.35, 'feather': 1.40},
            {'kind': 'vhs_retro', 'amount': 0.35, 'radius': 1.00, 'feather': 1.15},
        ),
        note_en='AE Video Copilot Twitch style chromatic split and analog glitch.',
        note_zh='类 AE Twitch 故障色散与模拟信号撕裂效果（原生实时引擎）。',
    ),
    AEPluginEntry(
        id='ae_universe_vhs',
        name_en='AE VHS Retro',
        name_zh='AE 复古磁带',
        vendor='CutCat AE Bridge',
        kind='ccfx',
        mode='native',
        effects=(
            {'kind': 'vhs_retro', 'amount': 0.55, 'radius': 1.25, 'feather': 1.30},
            {'kind': 'vignette', 'amount': 0.32, 'radius': 1.00, 'feather': 1.00},
        ),
        note_en='AE Red Giant Universe VHS style tape bleed, CRT scanlines and vignette.',
        note_zh='类 AE Red Giant Universe VHS 磁带色偏、扫描线与复古暗角。',
    ),
    AEPluginEntry(
        id='ae_rsmb_trail',
        name_en='AE RSMB Trail',
        name_zh='AE 运动拖尾',
        vendor='CutCat AE Bridge',
        kind='ccfx',
        mode='native',
        effects=(
            {'kind': 'ghost_trail', 'amount': 0.55, 'radius': 1.00, 'feather': 1.20},
        ),
        note_en='AE RSMB / Echo style temporal motion trail for anime and dance cuts.',
        note_zh='类 AE RSMB / Echo 帧间运动残影拖尾，适合漫剪与高帧率舞蹈。',
    ),
    AEPluginEntry(
        id='ae_magic_bullet_dream',
        name_en='AE Film Dream',
        name_zh='AE 胶片柔焦',
        vendor='CutCat AE Bridge',
        kind='ccfx',
        mode='native',
        effects=(
            {'kind': 'portrait_glow', 'amount': 0.42, 'radius': 1.20, 'feather': 1.35},
            {'kind': 'film_grain', 'amount': 0.22, 'radius': 0.85, 'feather': 1.10},
        ),
        note_en='AE Magic Bullet Looks style halation glow + 35mm film grain.',
        note_zh='类 AE Magic Bullet 电影柔焦光晕与 35mm 胶片质感。',
    ),
)


# Keyword rules mapping well-known third-party Adobe .aex plugin names to CutCat's
# real-time native equivalent chains (always clearly disclosed as 'native_equiv').
_KNOWN_AEX_MAPPINGS: tuple[tuple[tuple[str, ...], str, tuple[dict, ...]], ...] = (
    (('deepglow', 'deep_glow', 's_glow', 'realglow', 'opticalglow', 'glow', 'shine', 'halation'),
     'Deep Glow / Optical Bloom',
     ({'kind': 'dream_glow', 'amount': 0.58, 'radius': 1.30, 'feather': 1.35},)),
    (('s_shake', 's_blurmocurves', 's_directionalblur', 'directional', 'motionblur', 's_blur'),
     'Motion Shake / Blur',
     ({'kind': 'directional_blur', 'amount': 0.40, 'radius': 1.05, 'feather': 1.30},)),
    (('twitch', 'glitch', 'chromatic', 'rgb_split', 'rgbsplit', 's_rgb'),
     'Chromatic Glitch / Twitch',
     ({'kind': 'rgb_split', 'amount': 0.45, 'radius': 1.25, 'feather': 1.25},)),
    (('vhs', 'crt', 'scanline', 'retro', 'holomatrix', 'badtv'),
     'VHS / Retro CRT',
     ({'kind': 'vhs_retro', 'amount': 0.50, 'radius': 1.15, 'feather': 1.20},)),
    (('rsmb', 'reelsmart', 'echo', 'trail', 'force_motion'),
     'Motion Trail / Echo',
     ({'kind': 'ghost_trail', 'amount': 0.52, 'radius': 1.00, 'feather': 1.15},)),
    (('keylight', 'primatte', 'keycorrect', 'chromakey', 'spill'),
     'Chroma Key / Keylight',
     ({'kind': 'chroma_key_green', 'amount': 0.35, 'radius': 1.00, 'feather': 1.25},)),
    (('beautybox', 'beauty', 'cosmo', 'skin', 'portrait', 'retouch'),
     'Portrait Beauty / Skin Soften',
     ({'kind': 'portrait_soften', 'amount': 0.48, 'radius': 1.05, 'feather': 1.15},)),
    (('film', 'grain', 'looks', 'mojo', '35mm', 'halation'),
     'Film Grain / Looks',
     ({'kind': 'film_grain', 'amount': 0.28, 'radius': 0.90, 'feather': 1.10},)),
    (('vignette', 's_vignette'),
     'Cinema Vignette',
     ({'kind': 'vignette', 'amount': 0.42, 'radius': 1.00, 'feather': 1.00},)),
    (('mosaic', 'pixel', 'block'),
     'Pixel Mosaic',
     ({'kind': 'pixel_mosaic', 'amount': 0.38, 'radius': 1.00, 'feather': 1.00},)),
    (('fisheye', 'optics', 'warp', 'lens'),
     'Lens / Fisheye Warp',
     ({'kind': 'fisheye_lens', 'amount': 0.42, 'radius': 1.20, 'feather': 1.00},)),
    (('edge', 'cartoon', 'sketch', 'findedges', 'neon'),
     'Neon / Edge Stylize',
     ({'kind': 'neon_edge', 'amount': 0.55, 'radius': 1.00, 'feather': 1.15},)),
    (('mirror', 'kaleid', 'reflect'),
     'Mirror / Kaleidoscope',
     ({'kind': 'mirror_split', 'amount': 1.00, 'radius': 1.00, 'feather': 1.00},)),
    (('sharpen', 'unsharp', 'detail', 'clarity'),
     'Clarity / Unsharp Detail',
     ({'kind': 'face_clarity', 'amount': 0.48, 'radius': 1.00, 'feather': 1.05},)),
)


def default_windows_ae_plugin_dirs() -> list[Path]:
    """Return existing standard Adobe AE, OpenFX, and CutCat plugin directories."""
    candidates: list[Path] = [DEFAULT_USER_PLUGIN_DIR]
    if os.name == 'nt':
        prog = os.environ.get('ProgramFiles', r'C:\Program Files')
        candidates.append(Path(prog) / 'Adobe' / 'Common' / 'Plug-ins' / '7.0' / 'MediaCore')
        candidates.append(Path(prog) / 'Common Files' / 'OFX' / 'Plugins')
        for match in sorted(glob.glob(str(Path(prog) / 'Adobe' / 'Adobe After Effects*' / 'Support Files' / 'Plug-ins'))):
            candidates.append(Path(match))
    seen: set[str] = set()
    found: list[Path] = []
    for path in candidates:
        key = str(path).lower()
        if key not in seen and path.is_dir():
            seen.add(key)
            found.append(path)
    return found


def detect_aerender_executable(extra_paths: tuple[str, ...] = ()) -> Path | None:
    """Locate a local Adobe After Effects ``aerender.exe`` if installed."""
    candidates: list[Path] = [Path(p) for p in extra_paths if p]
    if os.name == 'nt':
        prog = os.environ.get('ProgramFiles', r'C:\Program Files')
        for match in sorted(
            glob.glob(str(Path(prog) / 'Adobe' / 'Adobe After Effects*' / 'Support Files' / 'aerender.exe')),
            reverse=True,
        ):
            candidates.append(Path(match))
    for path in candidates:
        if path.is_file() and path.name.lower().startswith('aerender'):
            return path
    return None


def inspect_pe_architecture(path: Path) -> str:
    """Safely inspect Windows PE header architecture ('x64'/'x86'/'') without loading DLLs."""
    try:
        with path.open('rb') as fh:
            dos = fh.read(64)
            if len(dos) < 64 or dos[:2] != b'MZ':
                return ''
            pe_offset = struct.unpack_from('<I', dos, 60)[0]
            if pe_offset > 16 * 1024 * 1024:
                return ''
            fh.seek(pe_offset)
            pe_hdr = fh.read(6)
            if len(pe_hdr) < 6 or pe_hdr[:4] != b'PE\x00\x00':
                return ''
            machine = struct.unpack_from('<H', pe_hdr, 4)[0]
            if machine == 0x8664:
                return 'x64'
            if machine == 0x014C:
                return 'x86'
            if machine == 0xAA64:
                return 'ARM64'
    except OSError:
        return ''
    return ''


def _match_known_aex(stem: str) -> tuple[str, tuple[dict, ...]] | None:
    normalized = stem.lower().replace('-', '').replace(' ', '')
    for keywords, label, effects in _KNOWN_AEX_MAPPINGS:
        if any(kw in normalized for kw in keywords):
            return label, effects
    return None


def load_ccfx_plugin(path: Path) -> AEPluginEntry:
    """Parse and validate a CutCat AE-compatible ``.ccfx.json`` plugin preset."""
    raw = path.read_text(encoding='utf-8')
    if len(raw) > 256 * 1024:
        raise ValueError('Plugin manifest exceeds 256 KiB limit.')
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError('Plugin manifest must be a JSON object.')
    pid = str(data.get('id') or path.stem).strip()
    name_en = str(data.get('name') or pid).strip()
    name_zh = str(data.get('name_zh') or name_en).strip()
    vendor = str(data.get('vendor') or 'Custom AE Pack').strip()
    raw_effects = data.get('effects') or []
    if not isinstance(raw_effects, list):
        raise ValueError('Plugin manifest "effects" must be a list.')
    validated_effects: list[dict] = []
    for item in raw_effects:
        if not isinstance(item, dict) or not isinstance(item.get('kind'), str):
            raise ValueError('Each plugin effect must specify a string "kind".')
        amount = float(item.get('amount', 0.4))
        radius = float(item.get('radius', 1.0))
        feather = float(item.get('feather', 1.0))
        # Validate against CutCat's canonical effect schema immediately.
        probe = ClipEffect(id='probe', kind=item['kind'], amount=amount, enabled=True, radius=radius, feather=feather)
        from .model import validate_clip_effects
        validate_clip_effects([probe], track=0)
        validated_effects.append({
            'kind': probe.kind,
            'amount': probe.amount,
            'radius': probe.radius,
            'feather': probe.feather,
        })
    lut_rel = str(data.get('lut_file') or '').strip()
    lut_path = ''
    if lut_rel:
        candidate = (path.parent / lut_rel).resolve()
        if candidate.is_file() and candidate.suffix.lower() == '.cube':
            lut_path = str(candidate)
    if not validated_effects and not lut_path:
        raise ValueError('Plugin manifest must define at least one effect or .cube LUT.')
    return AEPluginEntry(
        id=f'ccfx:{pid}',
        name_en=name_en,
        name_zh=name_zh,
        vendor=vendor,
        kind='ccfx',
        mode='native',
        path=str(path),
        effects=tuple(validated_effects),
        lut_path=lut_path,
        note_en=str(data.get('description') or f'CutCat AE-compatible plugin pack ({path.name})'),
        note_zh=str(data.get('description_zh') or data.get('description') or f'剪辑猫 AE 兼容插件包（{path.name}）'),
    )


def scan_ae_plugins(
    extra_dirs: tuple[str, ...] = (),
    *,
    include_defaults: bool = True,
    max_entries: int = 200,
) -> list[AEPluginEntry]:
    """Scan built-in + user/Windows AE directories for compatible plugins & presets."""
    entries: list[AEPluginEntry] = list(BUILTIN_AE_PLUGINS)
    dirs: list[Path] = []
    if include_defaults:
        dirs.extend(default_windows_ae_plugin_dirs())
    for raw in extra_dirs:
        p = Path(raw).expanduser()
        if p.is_dir() and p not in dirs:
            dirs.append(p)

    seen_paths: set[str] = set()
    for root in dirs:
        try:
            iterator = root.rglob('*')
        except OSError:
            continue
        for path in iterator:
            if len(entries) >= max_entries:
                return entries
            if not path.is_file():
                continue
            low_name = path.name.lower()
            key = str(path.resolve()).lower()
            if key in seen_paths:
                continue
            if low_name.endswith('.ccfx.json'):
                try:
                    entries.append(load_ccfx_plugin(path))
                    seen_paths.add(key)
                except (OSError, ValueError, json.JSONDecodeError):
                    continue
            elif low_name.endswith('.cube'):
                seen_paths.add(key)
                entries.append(AEPluginEntry(
                    id=f'cube:{path.stem}',
                    name_en=f'{path.stem} (LUT)',
                    name_zh=f'{path.stem}（AE 调色 LUT）',
                    vendor='AE Lumetri / .cube',
                    kind='cube',
                    mode='native',
                    path=str(path),
                    lut_path=str(path),
                    note_en=f'External .cube 3D LUT file ({path.name}); applies natively to selected clip grade.',
                    note_zh=f'外部 .cube 3D LUT 文件（{path.name}），原生应用到当前片段调色。',
                ))
            elif low_name.endswith('.aex'):
                seen_paths.add(key)
                arch = inspect_pe_architecture(path)
                matched = _match_known_aex(path.stem)
                if matched is not None:
                    label, mapped_effects = matched
                    entries.append(AEPluginEntry(
                        id=f'aex:{path.stem.lower()}',
                        name_en=f'{path.stem} (.aex)',
                        name_zh=f'{path.stem}（AE 插件）',
                        vendor=f'Adobe AE .aex ({arch or "binary"})',
                        kind='aex',
                        mode='native_equiv',
                        path=str(path),
                        arch=arch,
                        effects=mapped_effects,
                        note_en=(
                            f'Detected Adobe AE plugin {path.name} ({arch or "unknown arch"}). '
                            f'Applies CutCat real-time native equivalent ({label}) without requiring Adobe AE runtime.'
                        ),
                        note_zh=(
                            f'已检测到 Adobe AE 插件 {path.name}（{arch or "二进制"}）。'
                            f'支持通过剪辑猫「原生等效引擎（{label}）」直接实时预览与导出。'
                        ),
                    ))
                else:
                    entries.append(AEPluginEntry(
                        id=f'aex:{path.stem.lower()}',
                        name_en=f'{path.stem} (.aex)',
                        name_zh=f'{path.stem}（AE 插件）',
                        vendor=f'Adobe AE .aex ({arch or "binary"})',
                        kind='aex',
                        mode='aerender',
                        path=str(path),
                        arch=arch,
                        note_en=(
                            f'Detected proprietary Adobe AE binary {path.name} ({arch or "unknown arch"}). '
                            'Direct in-process .aex ABI is not emulated; use Adobe aerender.exe bridge or a .ccfx.json preset.'
                        ),
                        note_zh=(
                            f'已扫描到 Adobe 私有二进制插件 {path.name}（{arch or "未知架构"}）。'
                            '该插件无内置等效映射，请使用本机 Adobe aerender.exe 桥接渲染或导入 .ccfx.json 预设包。'
                        ),
                    ))
            elif low_name.endswith('.ffx'):
                seen_paths.add(key)
                matched = _match_known_aex(path.stem)
                if matched is not None:
                    label, mapped_effects = matched
                    entries.append(AEPluginEntry(
                        id=f'ffx:{path.stem.lower()}',
                        name_en=f'{path.stem} (.ffx)',
                        name_zh=f'{path.stem}（AE 预设）',
                        vendor='Adobe AE Preset (.ffx)',
                        kind='ffx',
                        mode='native_equiv',
                        path=str(path),
                        effects=mapped_effects,
                        note_en=f'AE animation preset {path.name}; mapped to CutCat native equivalent ({label}).',
                        note_zh=f'已识别 AE 预设 {path.name}，已映射至剪辑猫原生等效引擎（{label}）。',
                    ))
                else:
                    entries.append(AEPluginEntry(
                        id=f'ffx:{path.stem.lower()}',
                        name_en=f'{path.stem} (.ffx)',
                        name_zh=f'{path.stem}（AE 预设）',
                        vendor='Adobe AE Preset (.ffx)',
                        kind='ffx',
                        mode='aerender',
                        path=str(path),
                        note_en=f'AE preset {path.name}; render via installed Adobe After Effects aerender.exe bridge.',
                        note_zh=f'AE 预设文件 {path.name}，需配合本机 Adobe After Effects（aerender.exe）桥接渲染。',
                    ))
    return entries


def build_clip_effects_for_plugin(entry: AEPluginEntry) -> list[ClipEffect]:
    """Instantiate fresh ClipEffect objects for a native or native-equivalent AE plugin."""
    return [
        ClipEffect(
            id=uuid4().hex,
            kind=item['kind'],
            amount=float(item.get('amount', 0.4)),
            enabled=True,
            radius=float(item.get('radius', 1.0)),
            feather=float(item.get('feather', 1.0)),
        )
        for item in entry.effects
    ]


def render_aep_via_aerender(
    aerender_path: Path,
    project_path: Path,
    comp_name: str,
    output_path: Path,
    *,
    timeout: float = 3600.0, cancel=None,
) -> Path:
    """Use the separately installed Adobe renderer and publish a new verified movie."""
    from tempfile import TemporaryDirectory
    from .media import probe
    def check():
        if cancel is not None and cancel.is_set():
            raise InterruptedError('After Effects render cancelled.')
    check()
    aerender = Path(aerender_path).resolve(strict=True)
    aep = Path(project_path).resolve(strict=True)
    out = Path(output_path).absolute()
    if (not aerender.is_file() or aerender.name.lower() not in ('aerender.exe','aerender')
            or not aep.is_file() or aep.suffix.lower() != '.aep'
            or not comp_name.strip() or comp_name.lstrip().startswith('-')
            or any(ord(ch)<32 for ch in comp_name) or out.suffix.lower() != '.mov'):
        raise ValueError('Select a local aerender executable, AEP project, composition and new MOV file.')
    if out.exists():
        raise FileExistsError('Output already exists. Choose a new filename; overwriting is disabled.')
    with TemporaryDirectory(prefix='.cutcat-ae-',dir=out.parent) as work:
        staged=Path(work)/'result.mov'
        cmd = [str(aerender), '-project', str(aep), '-comp', comp_name, '-output', str(staged)]
        with (Path(work)/'render.log').open('w+b') as log:
            proc = subprocess.run_cancellable(cmd, check_cancel=check, timeout=timeout,
                                              stdout=log,stderr=subprocess.STDOUT)
        check()
        if proc.returncode or not staged.is_file() or staged.is_symlink() or not probe(staged).has_video:
            raise RuntimeError('After Effects did not produce a readable MOV. Check the composition and output module.')
        check()
        # No overwrite even if another program created the file during rendering.
        if os.name=='nt':
            staged.rename(out)
        else:
            os.link(staged,out)
        return out
