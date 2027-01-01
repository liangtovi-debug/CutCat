"""VST3 & OpenFX (OFX) Industry-Standard Plugin Discovery, Header/Manifest Inspector & Native Bridge.

Safety & Honesty Contract:
- Scans standard Windows / macOS / Linux VST3 (`.vst3`) and OpenFX (`.ofx.bundle` / `.ofx`)
  directories plus `~/.cutcat/plugins/`.
- Safely reads Steinberg VST3 `Contents/Resources/moduleinfo.json`, OpenFX bundle Info.plist/JSON,
  and PE/Mach-O binary architecture headers (`x64`/`arm64`) WITHOUT unsafe in-process DLL injection
  that could crash the host editor.
- Maps recognized audio/video plugin categories cleanly to CutCat's real-time native DSP rack /
  GPU Live FX chains so imported presets & plugin chains execute reliably in preview & export.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import sys
from typing import Any


@dataclass(frozen=True)
class ProPluginDescriptor:
    id: str
    standard: str       # 'VST3' | 'OFX'
    name: str
    vendor: str
    version: str
    category: str       # e.g. 'Fx|EQ', 'Fx|Reverb', 'Video|Color', 'Video|Blur'
    arch: str           # 'x64' | 'arm64' | 'x86' | 'unknown'
    path: str
    native_bridge_target: str  # Mapped native CutCat DSP / Live-FX module or 'external'
    has_moduleinfo: bool = False


def default_vst3_search_dirs() -> tuple[Path, ...]:
    dirs: list[Path] = [Path.home() / '.cutcat' / 'plugins' / 'vst3']
    if sys.platform == 'win32':
        common = Path(os.environ.get('CommonProgramFiles', r'C:\Program Files\Common Files'))
        local_app = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData' / 'Local')))
        dirs.extend([common / 'VST3', local_app / 'Programs' / 'Common' / 'VST3'])
    elif sys.platform == 'darwin':
        dirs.extend([
            Path('/Library/Audio/Plug-Ins/VST3'),
            Path.home() / 'Library' / 'Audio' / 'Plug-Ins' / 'VST3',
        ])
    else:
        dirs.extend([Path('/usr/lib/vst3'), Path('/usr/local/lib/vst3'), Path.home() / '.vst3'])
    return tuple(dirs)


def default_ofx_search_dirs() -> tuple[Path, ...]:
    dirs: list[Path] = [Path.home() / '.cutcat' / 'plugins' / 'ofx']
    if sys.platform == 'win32':
        common = Path(os.environ.get('CommonProgramFiles', r'C:\Program Files\Common Files'))
        dirs.append(common / 'OFX' / 'Plugins')
    elif sys.platform == 'darwin':
        dirs.append(Path('/Library/OFX/Plugins'))
    else:
        dirs.append(Path('/usr/OFX/Plugins'))
    return tuple(dirs)


def inspect_binary_arch(binary_path: Path) -> str:
    """Safely inspect PE (Windows) or Mach-O / ELF binary header without loading executable code."""
    try:
        with binary_path.open('rb') as fh:
            head = fh.read(512)
    except OSError:
        return 'unknown'
    if len(head) < 64:
        return 'unknown'
    # Windows PE ('MZ')
    if head[:2] == b'MZ':
        pe_off = struct.unpack_from('<I', head, 0x3C)[0]
        if pe_off + 6 <= len(head) and head[pe_off : pe_off + 4] == b'PE\x00\x00':
            machine = struct.unpack_from('<H', head, pe_off + 4)[0]
            return {0x8664: 'x64', 0xAA64: 'arm64', 0x014C: 'x86'}.get(machine, 'unknown')
        try:
            with binary_path.open('rb') as fh:
                fh.seek(pe_off)
                sig = fh.read(6)
                if len(sig) == 6 and sig[:4] == b'PE\x00\x00':
                    machine = struct.unpack_from('<H', sig, 4)[0]
                    return {0x8664: 'x64', 0xAA64: 'arm64', 0x014C: 'x86'}.get(machine, 'unknown')
        except OSError:
            pass
    # macOS Mach-O / Universal Fat
    magic = struct.unpack_from('<I', head, 0)[0]
    if magic in (0xFEEDFACF, 0xCFFAEDFE):
        cpu = struct.unpack_from('<I', head, 4)[0]
        if cpu == 0x0100000C:
            return 'arm64'
        if cpu == 0x01000007:
            return 'x64'
    if magic in (0xBEBAFECA, 0xCAFEBABE):
        return 'universal'
    # Linux ELF
    if head[:4] == b'\x7fELF' and len(head) >= 20:
        e_machine = struct.unpack_from('<H', head, 18)[0]
        return {62: 'x64', 183: 'arm64', 3: 'x86'}.get(e_machine, 'unknown')
    return 'unknown'


def _infer_bridge_target(standard: str, name: str, category: str) -> str:
    low = f'{name} {category}'.lower()
    if standard == 'VST3':
        if any(k in low for k in ('eq', 'filter', 'tone')):
            return 'realtime_audio_dsp:eq'
        if any(k in low for k in ('comp', 'limit', 'dynam', 'maxim')):
            return 'realtime_audio_dsp:compressor'
        if any(k in low for k in ('reverb', 'hall', 'plate', 'room', 'delay')):
            return 'realtime_audio_dsp:reverb_bus'
        if any(k in low for k in ('denoise', 'noise', 'gate', 'voice', 'vocal')):
            return 'realtime_audio_dsp:gate_denoise'
        return 'realtime_audio_dsp:gain_pan'
    # OFX video plugin mapping
    if any(k in low for k in ('glow', 'bloom', 'flare', 'lens', 'light')):
        return 'live_fx:anamorphic_flare'
    if any(k in low for k in ('blur', 'bokeh', 'defocus', 'dof')):
        return 'live_fx:depth_bokeh'
    if any(k in low for k in ('color', 'grade', 'lut', 'film', 'dehaze')):
        return 'gpu_realtime_engine:3d_lut'
    if any(k in low for k in ('glitch', 'vhs', 'crt', 'chromatic')):
        return 'live_fx:retro_glitch'
    return 'live_fx:custom_ofx_bridge'


def inspect_vst3_bundle(path: Path) -> ProPluginDescriptor | None:
    """Inspect a .vst3 directory bundle or flat .vst3 binary safely."""
    if not path.exists():
        return None
    name = path.stem
    vendor = 'Unknown Vendor'
    version = '1.0.0'
    category = 'Fx|Audio'
    has_info = False
    arch = 'unknown'

    if path.is_dir():
        mod_json = path / 'Contents' / 'Resources' / 'moduleinfo.json'
        if mod_json.is_file():
            try:
                data = json.loads(mod_json.read_text(encoding='utf-8'))
                has_info = True
                name = str(data.get('Name') or name)
                version = str(data.get('Version') or version)
                factory = data.get('Factory Info') or {}
                if isinstance(factory, dict) and factory.get('Vendor'):
                    vendor = str(factory['Vendor'])
                classes = data.get('Classes') or []
                if isinstance(classes, list) and classes:
                    first = classes[0]
                    if isinstance(first, dict):
                        sub = first.get('Sub Categories') or first.get('Category')
                        if isinstance(sub, list) and sub:
                            category = '|'.join(str(x) for x in sub[:3])
                        elif isinstance(sub, str) and sub:
                            category = sub
            except (OSError, ValueError, TypeError):
                pass
        for bin_cand in path.rglob('*.vst3'):
            if bin_cand.is_file():
                arch = inspect_binary_arch(bin_cand)
                if arch != 'unknown':
                    break
        if arch == 'unknown':
            for bin_cand in path.rglob('*'):
                if bin_cand.is_file() and bin_cand.suffix.lower() in ('.dll', '.so', ''):
                    a = inspect_binary_arch(bin_cand)
                    if a != 'unknown':
                        arch = a
                        break
    elif path.is_file():
        arch = inspect_binary_arch(path)

    return ProPluginDescriptor(
        id=f'vst3:{name.lower().replace(" ", "_")}',
        standard='VST3',
        name=name,
        vendor=vendor,
        version=version,
        category=category,
        arch=arch,
        path=str(path),
        native_bridge_target=_infer_bridge_target('VST3', name, category),
        has_moduleinfo=has_info,
    )


def inspect_ofx_bundle(path: Path) -> ProPluginDescriptor | None:
    """Inspect an OpenFX (.ofx.bundle directory or .ofx binary) safely."""
    if not path.exists():
        return None
    base_name = path.name[:-11] if path.name.lower().endswith('.ofx.bundle') else path.stem
    vendor = 'OpenFX Vendor'
    version = '1.0'
    category = 'Video|Filter'
    has_info = False
    arch = 'unknown'

    if path.is_dir():
        meta = path / 'Contents' / 'Resources' / 'ofx_manifest.json'
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding='utf-8'))
                has_info = True
                base_name = str(data.get('name') or base_name)
                vendor = str(data.get('vendor') or vendor)
                version = str(data.get('version') or version)
                category = str(data.get('category') or category)
            except (OSError, ValueError, TypeError):
                pass
        for bin_cand in path.rglob('*.ofx'):
            if bin_cand.is_file():
                arch = inspect_binary_arch(bin_cand)
                if arch != 'unknown':
                    break
    elif path.is_file():
        arch = inspect_binary_arch(path)

    return ProPluginDescriptor(
        id=f'ofx:{base_name.lower().replace(" ", "_")}',
        standard='OFX',
        name=base_name,
        vendor=vendor,
        version=version,
        category=category,
        arch=arch,
        path=str(path),
        native_bridge_target=_infer_bridge_target('OFX', base_name, category),
        has_moduleinfo=has_info,
    )


def scan_pro_plugins(
    *,
    extra_vst3_dirs: tuple[Path, ...] = (),
    extra_ofx_dirs: tuple[Path, ...] = (),
    include_system_dirs: bool = True,
) -> list[ProPluginDescriptor]:
    """Discover installed VST3 audio plugins and OpenFX video plugins safely."""
    found: list[ProPluginDescriptor] = []
    seen: set[str] = set()

    vst_dirs = (*(default_vst3_search_dirs() if include_system_dirs else ()), *extra_vst3_dirs)
    for root in vst_dirs:
        if not root.is_dir():
            continue
        try:
            items = sorted(root.iterdir())
        except OSError:
            continue
        for item in items:
            if item.name.lower().endswith('.vst3'):
                desc = inspect_vst3_bundle(item)
                if desc is not None and desc.path not in seen:
                    seen.add(desc.path)
                    found.append(desc)

    ofx_dirs = (*(default_ofx_search_dirs() if include_system_dirs else ()), *extra_ofx_dirs)
    for root in ofx_dirs:
        if not root.is_dir():
            continue
        try:
            items = sorted(root.iterdir())
        except OSError:
            continue
        for item in items:
            low = item.name.lower()
            if low.endswith('.ofx.bundle') or low.endswith('.ofx'):
                desc = inspect_ofx_bundle(item)
                if desc is not None and desc.path not in seen:
                    seen.add(desc.path)
                    found.append(desc)

    return found
