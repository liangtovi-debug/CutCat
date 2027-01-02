"""Build native/cutcat_native_graph.c into cutcat_native_graph.dll using Zig 0.13.0.

Links dynamically against Qt 6.8.3's bundled FFmpeg 7.1.1 DLLs (avutil-59,
avcodec-61, avformat-61) plus Windows system d3d11/opengl32/dxguid — zero second
FFmpeg runtime copied, zero network access during compilation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'native' / 'cutcat_native_graph.c'
ARCHIVE_SHA256 = '733984395e0dbbe5c046abda2dc49a5544e7e0e1e2366bba849222ae9e3a03b1'
DLL = 'cutcat_native_graph.dll'

LIBS = {
    'avutil-59': '''avutil_version av_mallocz av_free av_dict_set av_dict_free
        av_frame_alloc av_frame_free av_frame_clone av_frame_unref av_frame_is_writable
        av_buffer_ref av_buffer_unref av_hwdevice_ctx_create av_hwframe_transfer_data''',
    'avcodec-61': '''avcodec_version avcodec_free_context avcodec_find_decoder
        avcodec_alloc_context3 avcodec_parameters_to_context avcodec_open2 avcodec_send_packet
        avcodec_receive_frame avcodec_flush_buffers
        av_packet_alloc av_packet_free av_packet_unref''',
    'avformat-61': '''avformat_version avformat_open_input avformat_find_stream_info
        avformat_close_input av_seek_frame av_read_frame''',
}


def sha256_file(path: Path) -> str:
    with path.open('rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def build(zig: Path, archive: Path, output: Path) -> dict:
    if sys.platform != 'win32' or sys.maxsize != 2**63 - 1:
        raise ValueError('cutcat_native_graph.dll targets Windows x64')
    if sha256_file(archive) != ARCHIVE_SHA256:
        raise ValueError('Unexpected FFmpeg 7.1.1 header archive SHA-256')
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as td:
        temp = Path(td)
        include = temp / 'ffmpeg-7.1.1'
        with tarfile.open(archive) as t:
            headers = [
                m for m in t
                if m.isfile() and m.name.endswith('.h')
                and m.name.startswith((
                    'ffmpeg-7.1.1/libavcodec/',
                    'ffmpeg-7.1.1/libavutil/',
                    'ffmpeg-7.1.1/libavformat/',
                ))
            ]
            t.extractall(temp, members=headers, filter='data')
        (include / 'libavutil' / 'avconfig.h').write_text(
            '#define AV_HAVE_BIGENDIAN 0\n#define AV_HAVE_FAST_UNALIGNED 1\n',
            encoding='ascii',
        )
        imports = []
        for base, names in LIBS.items():
            definition = temp / (base + '.def')
            definition.write_text(
                'LIBRARY ' + base + '.dll\nEXPORTS\n' + '\n'.join(names.split()) + '\n',
                encoding='ascii',
            )
            lib = temp / (base + '.lib')
            subprocess.run([str(zig), 'dlltool', '-m', 'i386:x86-64', '-d', str(definition), '-l', str(lib)], check=True)
            imports.append(lib)
        target = temp / DLL
        cmd = [
            str(zig), 'cc', '-target', 'x86_64-windows-gnu', '-shared', '-O2', '-s',
            '-Wall', '-Wextra', '-Werror',
            '-I', str(include),
            str(SOURCE),
            *[str(x) for x in imports],
            '-ld3d11', '-ldxguid', '-lopengl32',
            '-o', str(target),
        ]
        subprocess.run(cmd, cwd=temp, check=True)
        receipt = {
            'abi': 100,
            'source': sha256_file(SOURCE),
            'dll': sha256_file(target),
            'headers': ARCHIVE_SHA256,
        }
        target.replace(output / DLL)
        (output / 'native_graph.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='ascii')
    return receipt


def bundle_args(staging: Path, platform_name: str, environment: dict) -> list[str]:
    """Bundle prebuilt or freshly compiled cutcat_native_graph.dll into PyInstaller builds."""
    if platform_name != 'win32':
        return []
    prebuilt = ROOT / 'build' / 'native_graph'
    zig = environment.get('CUTCAT_QTAV_ZIG')
    archive = environment.get('CUTCAT_QTAV_HEADERS')
    if zig and archive:
        build(Path(zig).resolve(strict=True), Path(archive).resolve(strict=True), staging)
        src_dir = staging
    elif (prebuilt / DLL).is_file() and (prebuilt / 'native_graph.json').is_file():
        src_dir = prebuilt
    else:
        return []
    return [
        arg for name in (DLL, 'native_graph.json')
        for arg in ('--add-data', str(src_dir / name) + ';lumen/native_graph')
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zig', type=Path, required=True)
    parser.add_argument('--headers', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'build' / 'native_graph')
    args = parser.parse_args()
    print(json.dumps(build(args.zig.resolve(), args.headers.resolve(), args.output.resolve()), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
