"""Local CPU segmentation. The only IPC payload is a fixed-size RGB tile."""
from __future__ import annotations

import atexit
import os
from pathlib import Path
from queue import Empty, Queue
import threading

import cv2
import numpy as np

from . import media_process
from . import portrait_models as models


REGIONS = ('background', 'hair', 'body_skin', 'face_skin', 'clothes', 'accessories')
_LOCK = threading.RLock()
_runtime = None
_process = None
_cache = None
_TILE = 256
_N_BYTES = _TILE * _TILE * len(REGIONS)


# Executed only in an explicitly selected virtual environment. No user text,
# source paths, model-supplied instructions or commands are interpolated.
_WORKER = """
import hashlib, sys
import numpy as np
from ai_edge_litert.interpreter import Interpreter
reader, writer = sys.stdin.buffer, sys.stdout.buffer
with open(sys.argv[1], 'rb') as stream:
    raw = stream.read(16371838)
if hashlib.sha256(raw).hexdigest() != sys.argv[2]:
    sys.exit(2)
engine = Interpreter(model_content=raw, num_threads=3)
engine.allocate_tensors()
source = engine.get_input_details()[0]['index']
target = engine.get_output_details()[0]['index']
writer.write(b'READY')
writer.flush()
while True:
    data = reader.read(256*256*3)
    if len(data) != 256*256*3:
        break
    tile = np.frombuffer(data, np.uint8).reshape(1,256,256,3)
    # Embedded TFLite NormalizationOptions specify mean and std of 127.5.
    engine.set_tensor(source, tile.astype(np.float32)/127.5-1.)
    engine.invoke()
    logits = engine.get_tensor(target)[0]
    if logits.shape != (256,256,6) or not np.isfinite(logits).all():
        sys.exit(3)
    conf = np.exp(logits-logits.max(-1,keepdims=True))
    conf /= conf.sum(-1,keepdims=True)
    writer.write(np.rint(conf*255).astype(np.uint8).tobytes())
    writer.flush()
"""


def close_worker():
    global _process, _cache
    with _LOCK:
        child, _process = _process, None
        _cache = None
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=4)
            child.stdin.close()
            child.stdout.close()


atexit.register(close_worker)


def _exchange(payload, size, timeout):
    child = _process
    result = Queue(maxsize=1)

    def transact():
        try:
            if payload:
                child.stdin.write(payload)
                child.stdin.flush()
            result.put(child.stdout.read(size))
        except (OSError, ValueError):
            result.put(b'')

    threading.Thread(target=transact, daemon=True).start()
    try:
        response = result.get(timeout=timeout)
    except Empty:
        response = b''
    if len(response) != size:
        close_worker()
        raise ValueError('LiteRT did not return a valid portrait mask.')
    return response


def _start():
    global _process
    if _runtime is None:
        raise ValueError('Choose an isolated LiteRT runtime in Beauty for this session.')
    if _process is not None and _process.poll() is None:
        return
    name, _, sha = models.MODELS['selfie']
    target = models.model_root() / name
    models._verified('selfie', target)
    env = {k:v for k,v in os.environ.items() if k.upper() in
           ('SYSTEMROOT','WINDIR','TEMP','TMP','TMPDIR','LANG','LC_ALL','PATH')}
    _process = media_process.Popen([str(_runtime), '-I', '-B', '-u', '-c', _WORKER, str(target), sha],
                                   stdin=media_process.PIPE, stdout=media_process.PIPE,
                                   stderr=media_process.DEVNULL, cwd=_runtime.parent, env=env)
    if _exchange(None, 5, 20) != b'READY':
        close_worker()
        raise ValueError('LiteRT did not return a valid portrait mask.')


def choose_runtime(path):
    """Session-only trust. Opening a project cannot select an executable."""
    global _runtime
    binary = Path(path).expanduser().absolute()
    if (str(binary).startswith(('//', '\\\\')) or not binary.is_file()
            or binary.name.lower() not in ('python.exe', 'python', 'python3', 'python3.12')
            or not (binary.parent.parent / 'pyvenv.cfg').is_file()):
        raise ValueError('Choose the Python interpreter of a trusted local LiteRT virtual environment.')
    with _LOCK:
        close_worker()
        _runtime = binary
        try:
            _start()
        except Exception:
            _runtime = None
            raise


def runtime_selected():
    return _runtime is not None


def selfie(rgb):
    """Return six low-resolution probabilities. Keep only one tile in RAM."""
    global _cache
    raw = cv2.resize(rgb, (_TILE, _TILE), interpolation=cv2.INTER_AREA)
    data = np.rint(np.clip(raw, 0., 1.) * 255).astype(np.uint8).tobytes()
    with _LOCK:
        _start()
        if _cache is None or data != _cache[0]:
            result = _exchange(data, _N_BYTES, 8)
            planes = np.frombuffer(result, np.uint8).reshape(_TILE,_TILE,len(REGIONS))
            _cache = data, planes.astype(np.float32) / 255.
        return _cache[1]


def region_weight(plane, shape):
    h,w = shape[:2]
    score = cv2.resize(plane, (w,h), interpolation=cv2.INTER_LINEAR)
    # Suppress low-confidence color spill at object boundaries.
    v = np.clip((score - .35) / .50, 0., 1.)
    return v*v*(3.-2.*v)


def apply_tint(rgb, planes, settings):
    index = REGIONS.index(settings.tint_region)
    mask = region_weight(planes[...,index], rgb.shape)
    weight = mask * settings.tint_mix * settings.master_strength
    color = np.frombuffer(bytes.fromhex(settings.tint_rgb[1:]),np.uint8).astype(np.float32)/255.
    luma = np.array([.2126,.7152,.0722],np.float32)
    light = rgb @ luma
    # Preserve local texture by modulating chroma around each pixel's luma.
    target = np.clip(light[...,None]+(color-color@luma)*.65,0.,1.)
    return rgb + weight[...,None]*(target-rgb)


def parse_features(rgb, faces, masks):
    """Local EasyPortrait 8-class semantic parsing per selected face."""
    h,w = rgb.shape[:2]
    for region in ('eyes','brows','mouth','inner_mouth'):
        masks[region].fill(0.)
    for face in faces:
        r = max(face.w, face.h)*.90
        x0,y0 = max(0,int(face.cx-r)),max(0,int(face.cy-r))
        x1,y1 = min(w,int(face.cx+r)),min(h,int(face.cy+r))
        if min(x1-x0,y1-y0) < 16:
            continue
        crop = cv2.resize(rgb[y0:y1,x0:x1], (512,512))[:,:,::-1].copy() * 255.
        crop -= (143.55267075,132.96705975,126.94924335)
        crop /= (60.2625333,60.32740275,59.30988645)
        logits = models._predict('features', cv2.dnn.blobFromImage(crop))[0][0]
        if logits.shape != (8,512,512) or not np.isfinite(logits).all():
            raise ValueError('Invalid face parsing output.')
        p = np.exp(logits-logits.max(0))
        p /= p.sum(0)
        for key, plane in (('eyes',p[4]+p[5]), ('brows',p[2]+p[3]), ('mouth',p[6]), ('inner_mouth',p[7])):
            roi = masks[key][y0:y1,x0:x1]
            np.maximum(roi,region_weight(plane,roi.shape),out=roi)
    if 'iris' in masks:
        masks['iris'] *= masks['eyes']
    masks['protected'] = np.maximum.reduce([masks[k] for k in ('eyes','brows','mouth','inner_mouth')])
