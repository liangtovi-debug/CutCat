"""Prepare a pinned Windows-only PyAV payload for isolated decoder QA.

The wheel contains its own FFmpeg shared objects. The license assessment for
this combination is unresolved. Never publish a build carrying the QA marker.
"""
from __future__ import annotations

import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import sysconfig


ROOT = Path(__file__).resolve().parents[1]
WHEEL = 'av-19.1.0-cp312-abi3-win_amd64.whl'
WHEEL_SHA256 = '08f65c244f6101d295d0562d7fccec842322c6835559054408d5a07a47b85bd7'
# Derived from the exact PyPI wheel above, independent of local RECORD files.
# Only package initializers, the fixed ABI extension and its runtime closure
# are needed. No bundled command-line entry points or example downloaders.
_FILES = {
    'av-19.1.0.dist-info/licenses/AUTHORS.rst': (6847, 'af46bf9a4c63b655f18ece68a76beded79a24a7bae4f137b41ed57face281edc'),
    'av-19.1.0.dist-info/licenses/LICENSE.txt': (1528, 'f32ebcb6007dcc05eea369b3820e6391b0a7ef1ed763f30f1aca15dfdbacbe96'),
    'av.libs/avcodec-63-251c7aada62e1dd0afeb0443db3533af.dll': (19792896, '30d94bad23ebcdd726bf1cd62e5d92752c95a6b76b4c742d7be0cd9d44de1113'),
    'av.libs/avdevice-63-e8a23dc28ecec7c13f392ee94eea143e.dll': (151552, '5c01ba127a8f5159bb4aff211dce4b3955c5b60f7db51e1d77d293179a9c40c7'),
    'av.libs/avfilter-12-1333108996337a07e804cb9c80d8e2b2.dll': (6342144, '7a25442d653469c09fc277f1125c27c2c079a736cc026be201bb06486d1051d0'),
    'av.libs/avformat-63-75f9cc2cce28377129c69547aedfd9e7.dll': (2953216, 'd4e4e566890adcb54ad1f48023f1fd304447724d6d8cfcf282077922bbf38ea7'),
    'av.libs/avutil-61-d8393545a3386f1ec403fd360938bbc2.dll': (1169920, '7718a0448231a5d63a64fc1a66717be726e6bd9cdaa6ce40199eb6f6742770c7'),
    'av.libs/libSvtAv1Enc-799656d927b95334753e70f40f8de9f6.dll': (8161792, '799656d927b95334753e70f40f8de9f60446de940de9632989d8b87dc3d1ba7c'),
    'av.libs/libdav1d-24f1241a0ee54d2000b3110fbbd7f0fa.dll': (2199552, '24f1241a0ee54d2000b3110fbbd7f0fa1d6360c478b47b2d6fc3380bc7a58cb1'),
    'av.libs/libfreetype-89a3dcc5a78de2c8fe336149957b28d2.dll': (961536, '89a3dcc5a78de2c8fe336149957b28d23d3b651b56ee9649711cacf30241edfc'),
    'av.libs/libfribidi-0-ea97fc562b20d7e86ef1f5da42eb4d5a.dll': (155648, 'ea97fc562b20d7e86ef1f5da42eb4d5ade58d4091cd663aaede24624da66810a'),
    'av.libs/libgcc_s_seh-1-52bbf827c72889c7a9558ca412395cee.dll': (147968, '95f2e4500b5f2cee78981b192f474f35a8b6ce2f225f1f5dbd74cf798984a22f'),
    'av.libs/libharfbuzz-0-7ec9b2bd025f55e8d59421e83c169737.dll': (2180096, '99cf2fbf05d7abd05259a0990ddbe3271ffa1cc55c3b7f9dc18a14de596c0209'),
    'av.libs/libiconv-2-7804f97767ef6038d70778b837971b2a.dll': (1139200, '7804f97767ef6038d70778b837971b2aa80c0bc043950b4bf6d9197b35774328'),
    'av.libs/libopus-0-c2bd8d81f45bd5e3c5a21a9271c4ffdb.dll': (479744, 'c2bd8d81f45bd5e3c5a21a9271c4ffdb70e22ff08e2d9bc5028b98575392f871'),
    'av.libs/libsharpyuv-4ab8c1a64b3188706ce380d1516ddd28.dll': (48640, '4ab8c1a64b3188706ce380d1516ddd28be7c15e8435d4c90dad424826ab3f255'),
    'av.libs/libstdc++-6-5c01b80734d44988f72668507b9028e0.dll': (2652160, '824947d3350557213234a7217654a4d35d9a1e9b6764f6b0092ed4a0240ae8b0'),
    'av.libs/libunibreak-8-bebba5d07f24484fd1af3ba9061a67ea.dll': (152064, 'bebba5d07f24484fd1af3ba9061a67eaf83ab159644fe00f9373239d95e36848'),
    'av.libs/libvmaf-00fba204674ee3eb82dbe0d97207c926.dll': (1637376, '392d5923f02d820ba0ea4077e862150fa58672361cff9719b2faa0826b520ab9'),
    'av.libs/libvpl-e594364518723c8a3e1e742d72784995.dll': (442368, 'd2a5a9f76181647b19e51c1c23d1c8e878146ca7cc14af42d73483c0426f91b7'),
    'av.libs/libvpx-1-2d59c8afe47c0100cca97440eadef2ba.dll': (2580480, '924f8cd1e3de965cccf9bba2cbe3e82efcee79989700ebd63a9a4b6817104cbe'),
    'av.libs/libwebp-9f913b3abc40788e9028d75fc2f96f4d.dll': (754688, 'fd9fcca3eaae45ac66d819ed77bc2a321b63a48f09806a630ba2eebee3263b9d'),
    'av.libs/libwebpmux-6dc32796af1ede542ebcc707e76fc3ed.dll': (74752, 'e688db6c5f4e85cc66ad811359fe8ad969eaa1de6e82c333023e56f82ddb09f3'),
    'av.libs/libwinpthread-1-2563ec9690e91111d7b5d9db5f397727.dll': (69632, '2563ec9690e91111d7b5d9db5f3977273b2f2f2f9ac383bb5dd7eb658275fcb4'),
    'av.libs/libx264-165-c7e23393c28c2687d94852ea95e77377.dll': (2264064, 'c7e23393c28c2687d94852ea95e7737704eef47c104497b3e601b67b7dcdd0ef'),
    'av.libs/libx265-b6ce589a9447a92f155b07deef386dbb.dll': (22465536, '59961e76ccead5b870fbdfbacde2baec04728e4c9531420c8fd7508086487302'),
    'av.libs/libz-1-5652c521083567dd5806967f6a916539.dll': (146944, '5652c521083567dd5806967f6a916539b9cc2c6a8605270b164c59fafcc9b6f2'),
    'av.libs/swresample-7-2149a69dcc46352b585b3ab323279d76.dll': (182784, 'ec5531b63a0eaf85666c8e6ffbc2f0838eac28c1b56164146c181fd0e5c17f07'),
    'av.libs/swscale-10-b473d540f4391023891690b1fac8d86d.dll': (2191360, '9b72c1780065bbcd779345ba079672e52166941c35132bd7fd533d794d2ef9ae'),
    'av/__init__.py': (3884, '5d137d21fc1df9ab0e8a4614581cd2e223beb36045606f2b62d3836963ae5ae9'),
    'av/_bundle.pyd': (1794560, '5d5ba88d0bb96dafdf5f05b5700514368cb24c73939f5d1fe2380b709b9c6e2c'),
    'av/about.py': (24, '8fd1c31284eb671ca34d54ce4e24aa002a4de7e22883efbf1857fcf08df22e02'),
    'av/audio/__init__.py': (93, 'd70804891a6ee90e373107625c044a349dd47f8702687174f9e209e70c90a3e2'),
    'av/codec/__init__.py': (351, 'a38d3b98b5792eafaa2e1698148f2d060a06c361318dd51c8593b4050c13ccec'),
    'av/container/__init__.py': (151, '904581607af75e0742c85fe90f4f40439d5be6a1949010dddbf2ca45ee671fb3'),
    'av/filter/__init__.py': (120, '5bc038cae2d83eb29ce8fda87ac98e9e7d61271221d8cab5d5556b2a4e262989'),
    'av/sidedata/__init__.py': (0, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
    'av/subtitles/__init__.py': (0, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
    'av/video/__init__.py': (93, '221a68c0fbb27f27de71dc9aa99d96bf1e67fa58a41aa9afac940f4a346764c7'),
}
_DOCUMENT = 'PYAV_QA.zh-CN.md'
_NOTICE_DIR = 'lumen/assets/licenses/pyav'
_MARKER = 'PYAV-QA-ONLY.txt'
_WARNING = b'Local PyAV decoder QA only. Do not distribute this build. See lumen/assets/licenses/pyav.\n'


def _destination(relative):
    if '/licenses/' in relative:
        return _NOTICE_DIR + '/' + Path(relative).name
    return relative


def _read(path, key):
    size, expected = _FILES[key]
    if (not path.is_file() or path.is_symlink() or path.stat().st_size != size
            or path.resolve(strict=True) != path.absolute()):
        raise ValueError(f'Missing or unexpected PyAV input: {key}')
    with path.open('rb') as stream:
        data = stream.read(size+1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Unexpected PyAV component digest: {key}')
    return data


def _notices():
    receipt = {'wheel': WHEEL, 'wheel_sha256': WHEEL_SHA256, 'local_qa_only': True,
               'verified_inputs': {name: {'bytes': size, 'sha256': sha}
                                   for name, (size, sha) in _FILES.items()}}
    return {_NOTICE_DIR + '/' + _DOCUMENT: (ROOT/'docs'/_DOCUMENT).read_bytes(),
            _NOTICE_DIR + '/verified-inputs.json': (json.dumps(receipt, indent=2)+'\n').encode('utf8'),
            _MARKER: _WARNING}


def pyav_bundle_args(staging: Path, platform_name: str) -> list[str]:
    if os.environ.get('CUTCAT_BUNDLE_PYAV') != '1':
        return ['--exclude-module', 'av']
    if (platform_name != 'win32' or sysconfig.get_platform() != 'win-amd64'
            or sys.implementation.name != 'cpython' or sys.version_info[:2] != (3, 12)):
        raise ValueError('PyAV QA requires the pinned Windows x64 CPython 3.12 build.')
    raw = os.environ.get('CUTCAT_PYAV_SITE')
    if not raw or not Path(raw).is_absolute() or raw.startswith(('\\\\', '//')):
        raise ValueError('Set CUTCAT_PYAV_SITE to the absolute local, isolated PyAV directory.')
    if find_spec('av') is not None:
        raise ValueError('Remove ambient av from the build import path. Use only CUTCAT_PYAV_SITE.')
    if any(staging.iterdir()):
        raise ValueError('PyAV staging directory must be empty')
    site = Path(raw)
    args = []
    # Load the original verified on-disk av package using the frozen
    # importer's FileFinder fallback. av._bundle installs the finder for its
    # compiled submodules. Never add the supplied site or its hooks to sys.path.
    for module in ('importlib.abc', 'importlib.machinery', 'fractions', 'logging', 'dataclasses'):
        args.extend(['--hidden-import', module])
    for index, relative in enumerate(_FILES):
        data = _read(site/relative, relative)
        destination = Path(_destination(relative))
        binary = destination.suffix in ('.dll', '.pyd')
        # Isolate individual PE sources: PyInstaller 6.12 would otherwise
        # resolve siblings twice and put duplicate DLLs at the bundle root.
        staged = staging / str(index) / destination.name
        staged.parent.mkdir()
        staged.write_bytes(data)
        args.extend(['--add-binary' if binary else '--add-data',
                     str(staged)+';'+destination.parent.as_posix()])
    for name, data in _notices().items():
        staged = staging / name
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(data)
        args.extend(['--add-data', str(staged)+';'+Path(name).parent.as_posix()])
    return args


def verify_pyav_payload(internal: Path) -> None:
    """Verify the actual on-disk files before running a frozen QA probe."""
    native = {Path(name).name.casefold() for name in _FILES if name.endswith('.dll')}
    expected = {name for name in _FILES if name.startswith(('av/', 'av.libs/'))}
    present = set()
    for path in internal.rglob('*'):
        relative = path.relative_to(internal)
        if (relative.parts[0].casefold() in ('av', 'av.libs') or path.name.casefold() in native):
            if path.is_file():
                present.add(relative.as_posix())
    if present != expected:
        raise ValueError(f'Unexpected PyAV payload: {sorted(present ^ expected)}')
    for key in _FILES:
        _read(internal/_destination(key), key)
    for name, data in _notices().items():
        if (internal/name).read_bytes() != data:
            raise ValueError(f'Unexpected PyAV QA notice or receipt: {name}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('internal', type=Path, help='PyInstaller onedir _internal directory')
    verify_pyav_payload(parser.parse_args().internal)
    print('Verified the pinned PyAV payload for local QA only.')
