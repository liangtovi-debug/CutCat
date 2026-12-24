"""Optional, hash-checked manufacturer downloads. No footage is sent."""
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile


@dataclass(frozen=True)
class CameraLUT:
    name: str
    url: str
    sha256: str
    member: str

    @property
    def filename(self):
        return Path(self.member).name if self.member else 'DJI-Osmo-Pocket3-DLogM-Rec709-v1.cube'


_FUJI = 'https://dl.fujifilm-x.com/lut/x-h2s-3d-lut-v100.zip'
_FUJI_HASH = 'f08865b9014e0a7622c5a0f3933507774d76aba5cfcfd8e3e43a15ec5a2a0480'
CATALOG = (
    CameraLUT('DJI Osmo Pocket 3 · D-Log M → Rec.709',
              'https://www-dl.djicdn.com/5e45168b46b342d5b88f72c458ba6e79/OP3%20LUT%E6%96%87%E4%BB%B6%E7%89%B9%E6%AE%8A%E5%A4%84%E7%90%86/DJI%20OSMO%20Pocket%203%20D-Log%20M%20to%20Rec.709%20V1.cube',
              'b18162854ab47702068410c33afa98a8cb6eef159fc5a04ce0e65fad0fd8947e', ''),
    CameraLUT('Panasonic · V-Log → V-709 (legal)',
              'https://av.jpn.support.panasonic.com/support/share2/eww/en/dsc/lut/VLog_to_V709_forV35_EN.zip',
              '840396c64506090c0458f24d278e7a1b8d528dccf3b53eab77bee1b10c8d5513',
              'VLog_to_V709_forV35_EN/VLog_to_V709_forV35_ver100.cube'),
    *(CameraLUT(f'FUJIFILM X-H2S · {mode} → {look} BT.709', _FUJI, _FUJI_HASH,
                f'x-h2s-3d-lut-v100/{mode}/XH2S_{mode.replace("-", "")}_{gamut}_to_{look}_BT.709_33grid_V.1.00.cube')
      for mode,gamut in (('F-Log','FGamut'),('F-Log2','FGamut'),('F-Log2C','FGamutC'))
      for look in ('WDR','ETERNA','ETERNA-BB')),
)
VENDORS = (
    ('Sony · S-Log3', 'https://pro.sony/ue_US/technology/professional-video-lut-look-up-table'),
    ('ARRI · LogC3 / LogC4', 'https://www.arri.com/en/learn/image-science/log-c'),
    ('Nikon · N-Log', 'https://downloadcenter.nikonimglib.com/en/download/sw/258.html'),
    ('Fujifilm', 'https://www.fujifilm-x.com/global/support/download/lut/'),
    ('DJI', 'https://www.dji.com/osmo-pocket-3/downloads'),
    ('Panasonic', 'https://av.jpn.support.panasonic.com/support/global/cs/dsc/download/lut/'),
)


def directory():
    return Path.home() / 'CutCat' / 'camera-luts'


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def install(item, root, cancel, progress):
    if item not in CATALOG:
        raise ValueError('Unknown camera LUT.')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cache = root / (item.sha256 + '.data')
    with TemporaryDirectory(dir=root) as work:
        if cache.is_file() and cache.stat().st_size <= 32*1024**2:
            data = cache.read_bytes()
        else:
            data = b''
        if hashlib.sha256(data).hexdigest() != item.sha256:
            request = Request(item.url,headers={'User-Agent':'CutCat/0.9'})
            with build_opener(_NoRedirect()).open(request, timeout=20) as response:
                buf = BytesIO()
                while not cancel.is_set():
                    chunk = response.read(256*1024)
                    if not chunk:
                        break
                    if buf.tell()+len(chunk) > 32*1024**2:
                        raise ValueError('Camera LUT download exceeds the size limit.')
                    buf.write(chunk)
                data = buf.getvalue()
            if cancel.is_set():
                return None
            if hashlib.sha256(data).hexdigest() != item.sha256:
                raise ValueError('Camera LUT checksum mismatch. Get the current version from the manufacturer.')
            temp = Path(work) / 'package'
            temp.write_bytes(data)
            temp.replace(cache)
        progress(.65)
        if item.member:
            with ZipFile(BytesIO(data)) as z:
                if z.getinfo(item.member).file_size > 16*1024**2:
                    raise ValueError('Camera LUT download exceeds the size limit.')
                data = z.read(item.member)
        from .color import _load_cube
        _load_cube(data)
        if cancel.is_set():
            return None
        target = root / item.filename
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError('Existing LUT has changed. Choose a different folder.')
        else:
            temp = Path(work) / 'validated.cube'
            temp.write_bytes(data)
            import os
            os.link(temp, target)
        progress(1.)
        return target
