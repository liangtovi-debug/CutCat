"""Zero-Cloud Local Wi-Fi Mobile-to-Desktop Media Drop with Pure-Python Scannable QR Code (Alan §3.3).

Allows iPhone/Android devices on the same Wi-Fi LAN to scan a QR code and upload
photos/videos/voice memos directly into CutCat Studio's Media Bin over local HTTP:
  - 100% local LAN only (zero cloud upload, zero accounts)
  - Guarded by a random 6-digit session PIN + 500 MB per-file ceiling + safe path sanitization
  - Pure-Python ISO/IEC 18004 QR Code (Version 3-L / 4-L Byte-mode) matrix encoder -> crisp QImage
"""
from __future__ import annotations

from dataclasses import dataclass
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import secrets
import socket
import threading
import urllib.parse
from typing import Callable

from PySide6.QtGui import QColor, QImage

MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB safety cap
ALLOWED_EXTENSIONS = {
    '.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v', '.mts', '.ts',
    '.wav', '.mp3', '.m4a', '.aac', '.flac', '.ogg',
    '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.heic',
}


def detect_lan_ip() -> str:
    """Detect the active local Wi-Fi/Ethernet IPv4 address without sending external traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(('10.255.255.255', 1))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith('127.'):
            return ip
    except OSError:
        pass
    finally:
        sock.close()
    return '127.0.0.1'


# --- Pure-Python ISO/IEC 18004 QR Code Encoder (Byte Mode, ECC Level L, Versions 1..6) ---
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_gen_poly(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        nxt = [0] * (len(poly) + 1)
        root = _GF_EXP[i]
        for j, coeff in enumerate(poly):
            nxt[j] ^= coeff
            nxt[j + 1] ^= _gf_mul(coeff, root)
        poly = nxt
    return poly


def _rs_encode(data: list[int], ecc_len: int) -> list[int]:
    gen = _rs_gen_poly(ecc_len)
    res = list(data) + [0] * ecc_len
    for i in range(len(data)):
        factor = res[i]
        if factor != 0:
            for j in range(1, len(gen)):
                res[i + j] ^= _gf_mul(gen[j], factor)
    return res[len(data):]


# (version, size, total_data_bytes, ecc_bytes_per_block, num_blocks, align_coords)
_QR_VERSIONS = (
    (1, 21, 19, 7, 1, ()),
    (2, 25, 34, 10, 1, (6, 18)),
    (3, 29, 55, 15, 1, (6, 22)),
    (4, 33, 80, 20, 1, (6, 26)),
    (5, 37, 108, 26, 1, (6, 30)),
    (6, 41, 136, 18, 2, (6, 34)),
)


def encode_qr_matrix(text: str) -> list[list[bool]]:
    """Encode short UTF-8 URL into a true ISO/IEC 18004 scannable QR boolean matrix (ECC-L)."""
    payload = text.encode('utf-8')
    spec = None
    for v in _QR_VERSIONS:
        if len(payload) + 3 <= v[2]:
            spec = v
            break
    if spec is None:
        payload = payload[:130]
        spec = _QR_VERSIONS[-1]
    ver, size, data_cap, ecc_per_blk, n_blks, align_coords = spec

    bits: list[int] = []
    def _push(val: int, width: int) -> None:
        for b in range(width - 1, -1, -1):
            bits.append((val >> b) & 1)

    _push(0b0100, 4)  # Byte mode
    _push(len(payload), 8)
    for byte in payload:
        _push(byte, 8)
    _push(0, min(4, data_cap * 8 - len(bits)))
    while len(bits) % 8 != 0:
        bits.append(0)
    data_bytes = [sum(bits[i + k] << (7 - k) for k in range(8)) for i in range(0, len(bits), 8)]
    pad_toggle = 0
    while len(data_bytes) < data_cap:
        data_bytes.append(0xEC if pad_toggle == 0 else 0x11)
        pad_toggle ^= 1

    blk_size = data_cap // n_blks
    blocks = [data_bytes[i * blk_size:(i + 1) * blk_size] for i in range(n_blks)]
    ecc_blocks = [_rs_encode(blk, ecc_per_blk) for blk in blocks]
    codewords: list[int] = []
    for i in range(blk_size):
        for blk in blocks:
            codewords.append(blk[i])
    for i in range(ecc_per_blk):
        for eblk in ecc_blocks:
            codewords.append(eblk[i])
    cw_bits = [(b >> k) & 1 for b in codewords for k in range(7, -1, -1)]

    mat = [[False] * size for _ in range(size)]
    reserved = [[False] * size for _ in range(size)]

    def _set(r: int, c: int, val: bool, res: bool = True) -> None:
        if 0 <= r < size and 0 <= c < size:
            mat[r][c] = val
            if res:
                reserved[r][c] = True

    # Finder patterns + separators
    for fr, fc in ((0, 0), (0, size - 7), (size - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = fr + dr, fc + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_border = dr in (0, 6) or dc in (0, 6)
                    in_center = 2 <= dr <= 4 and 2 <= dc <= 4
                    _set(r, c, in_outer and (on_border or in_center))

    # Alignment patterns
    for ar in align_coords:
        for ac in align_coords:
            if reserved[ar][ac]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    _set(ar + dr, ac + dc, max(abs(dr), abs(dc)) in (0, 2))

    # Timing patterns & dark module
    for i in range(8, size - 8):
        _set(6, i, (i % 2) == 0)
        _set(i, 6, (i % 2) == 0)
    _set(4 * ver + 9, 8, True)

    # Reserve format info cells
    for i in range(9):
        reserved[8][i] = True
        reserved[i][8] = True
    for i in range(size - 8, size):
        reserved[8][i] = True
        reserved[i][8] = True

    # Place data bits zigzag with mask 0 ((r + c) % 2 == 0)
    bit_i = 0
    up = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if up else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not reserved[r][c]:
                    b = bool(cw_bits[bit_i]) if bit_i < len(cw_bits) else False
                    bit_i += 1
                    if (r + c) % 2 == 0:
                        b = not b
                    mat[r][c] = b
        up = not up
        col -= 2

    # Format info for ECC-L (01) + Mask 0 (000) -> 15-bit BCH + mask 101010000010010 = 0x77C4
    fmt = 0x77C4
    for i in range(6):
        mat[8][i] = bool((fmt >> (14 - i)) & 1)
    mat[8][7] = bool((fmt >> 8) & 1)
    mat[8][8] = bool((fmt >> 7) & 1)
    mat[7][8] = bool((fmt >> 6) & 1)
    for i in range(6):
        mat[5 - i][8] = bool((fmt >> (5 - i)) & 1)
    for i in range(8):
        mat[8][size - 1 - i] = bool((fmt >> i) & 1)
    for i in range(7):
        mat[size - 7 + i][8] = bool((fmt >> (14 - i)) & 1)
    return mat


def qr_matrix_to_qimage(text: str, *, scale: int = 6, border: int = 3) -> QImage:
    mat = encode_qr_matrix(text)
    n = len(mat)
    dim = (n + 2 * border) * scale
    img = QImage(dim, dim, QImage.Format.Format_RGB32)
    img.fill(QColor('#FFFFFF'))
    dark = QColor('#120E24').rgb()
    for r in range(n):
        for c in range(n):
            if mat[r][c]:
                y0 = (r + border) * scale
                x0 = (c + border) * scale
                for dy in range(scale):
                    for dx in range(scale):
                        img.setPixel(x0 + dx, y0 + dy, dark)
    return img


def _safe_filename(name: str) -> str:
    base = Path(str(name or 'mobile_clip.mp4')).name
    clean = re.sub(r'[^a-zA-Z0-9._\-\u4e00-\u9fff]+', '_', base).strip('._')
    if not clean:
        clean = 'mobile_clip.mp4'
    return clean[:120]


@dataclass
class LanDropServer:
    """Ephemeral local Wi-Fi HTTP media receiver guarded by a 6-digit session PIN."""

    inbox_dir: Path
    on_file_received: Callable[[Path], None] | None = None
    host: str = '0.0.0.0'
    port: int = 0

    def __post_init__(self) -> None:
        self.inbox_dir = Path(self.inbox_dir)
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.pin: str = f'{secrets.randbelow(900000) + 100000}'
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.received_files: list[Path] = []
        self.lan_ip: str = detect_lan_ip()
        self.bound_port: int = 0

    @property
    def url(self) -> str:
        return f'http://{self.lan_ip}:{self.bound_port}/?pin={self.pin}'

    @property
    def is_running(self) -> bool:
        return self._server is not None

    def start(self) -> str:
        if self._server is not None:
            return self.url
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                parsed = urllib.parse.urlsplit(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                pin_val = html.escape((qs.get('pin') or [''])[0])
                page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>剪辑猫 Studio · 局域网传素材</title>
<style>
body{{margin:0;padding:20px;font-family:-apple-system,BlinkMacSystemFont,sans-serif;background:#100E1C;color:#F3F1FC;}}
.card{{max-width:460px;margin:24px auto;background:#1A1730;border:1px solid #342E5C;border-radius:16px;padding:22px;}}
h1{{margin:0 0 8px;font-size:20px;color:#C4B5FD;}}
p{{color:#A8A1D1;font-size:13px;line-height:1.5;}}
input,button{{width:100%;box-sizing:border-box;margin-top:10px;padding:12px;border-radius:10px;font-size:15px;}}
input{{background:#110F22;color:#FFF;border:1px solid #3B3466;}}
button{{background:#7C5CFF;color:#FFF;border:none;font-weight:700;cursor:pointer;}}
#msg{{margin-top:12px;font-size:13px;color:#6EE7B7;}}
</style></head><body><div class="card">
<h1>🐱 剪辑猫 · 手机素材直传</h1>
<p>纯本地 Wi-Fi 直传至电脑素材库，零云端上传、零压缩。</p>
<input id="pin" type="text" placeholder="6位安全 PIN" value="{pin_val}" />
<input id="files" type="file" multiple accept="video/*,audio/*,image/*" />
<button onclick="uploadAll()">一键发送到剪辑猫桌面</button>
<div id="msg"></div></div>
<script>
async function uploadAll(){{
  const pin=document.getElementById('pin').value.trim();
  const files=document.getElementById('files').files;
  const msg=document.getElementById('msg');
  if(!files.length){{msg.textContent='请先选择手机相册视频/照片/录音';return;}}
  for(let i=0;i<files.length;i++){{
    const f=files[i];
    msg.textContent='正在传输 ('+(i+1)+'/'+files.length+'): '+f.name;
    const res=await fetch('/upload?pin='+encodeURIComponent(pin)+'&name='+encodeURIComponent(f.name),{{method:'POST',body:f}});
    if(!res.ok){{msg.textContent='传输失败: '+(await res.text());return;}}
  }}
  msg.textContent='✅ 全部 '+files.length+' 个素材已直传至剪辑猫桌面素材库！';
}}
</script></body></html>"""
                raw = page.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path != '/upload':
                    self.send_error(404)
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                pin = (qs.get('pin') or [''])[0].strip()
                if not secrets.compare_digest(pin, owner.pin):
                    self.send_response(403)
                    self.end_headers()
                    self.wfile.write(b'Invalid PIN')
                    return
                length = int(self.headers.get('Content-Length') or '0')
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    self.send_response(413)
                    self.end_headers()
                    self.wfile.write(b'Invalid file size')
                    return
                fname = _safe_filename((qs.get('name') or ['mobile_clip.mp4'])[0])
                ext = Path(fname).suffix.lower()
                if ext not in ALLOWED_EXTENSIONS:
                    self.send_response(415)
                    self.end_headers()
                    self.wfile.write(b'Unsupported media extension')
                    return
                dest = owner.inbox_dir / fname
                idx = 1
                while dest.exists():
                    dest = owner.inbox_dir / f'{Path(fname).stem}_{idx}{ext}'
                    idx += 1
                remaining = length
                with dest.open('wb') as fh:
                    while remaining > 0:
                        chunk = self.rfile.read(min(256 * 1024, remaining))
                        if not chunk:
                            break
                        fh.write(chunk)
                        remaining -= len(chunk)
                owner.received_files.append(dest)
                if owner.on_file_received is not None:
                    try:
                        owner.on_file_received(dest)
                    except Exception:
                        pass
                resp = f'{{"ok":true,"file":"{dest.name}"}}'.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
        self.bound_port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name='cutcat-lan-drop')
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        self._thread = None
