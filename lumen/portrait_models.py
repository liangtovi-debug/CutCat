"""Optional local MediaPipe inference with immutable model identities."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import hashlib
import io
import os
from pathlib import Path
import tempfile
import threading
import zipfile

import cv2
import numpy as np


MODELS = {
    'selfie': ('selfie_multiclass_256x256.tflite', 16371837, 'c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0'),
    'features': ('segformer_b0_fp_512.onnx', 15181982, '6be671f5cd146ecaebc982d6f2598889e804bb3cb90a619fb95842afb7d22d0b'),
    'face': ('face_landmarker.task', 3758596, '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'),
    'body': ('pose_estimation_mediapipe_2023mar.onnx', 5557238, '9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f'),
}
_LOCK = threading.RLock()


def model_root():
    return Path.home() / 'CutCat' / 'portrait-models'


def _verified(kind, path):
    _, size, digest = MODELS[kind]
    p = Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size != size:
        raise ValueError('Import the matching portrait model in Beauty.')
    with p.open('rb') as f:
        raw = f.read(size + 1)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('Portrait model checksum mismatch.')
    return raw


def install(kind, source):
    raw = _verified(kind, source)
    folder = model_root()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp) / 'checked'
        stage.write_bytes(raw)
        os.replace(stage, folder / MODELS[kind][0])
    if kind == 'selfie':
        from .semantic_portrait import close_worker
        close_worker()
        return
    with _LOCK:
        _network.cache_clear()
        _network(kind)


@lru_cache(maxsize=2)
def _network(kind):
    raw = _verified(kind, model_root() / MODELS[kind][0])
    if kind == 'face':
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            model = z.read('face_landmarks_detector.tflite')
        return cv2.dnn.readNetFromTFLite(np.frombuffer(model, np.uint8))
    return cv2.dnn.readNetFromONNX(np.frombuffer(raw, np.uint8))


def _predict(kind, tensor):
    with _LOCK:
        net = _network(kind)
        net.setInput(tensor)
        return net.forward(net.getUnconnectedOutLayersNames())


def face_mesh(rgb, face):
    """Run the official 478-point regression on a square, roll-normalized crop."""
    scale = 256. / (max(face.w, face.h) * 1.5)
    center = (float(face.cx), float(face.cy))
    matrix = cv2.getRotationMatrix2D(center, np.degrees(face.roll_rad), scale)
    matrix[:, 2] += 128. - np.asarray(center)
    crop = cv2.warpAffine(rgb, matrix, (256, 256))
    points, logit, _ = _predict('face', cv2.dnn.blobFromImage(crop))
    if float(logit.item()) < 0. or not np.isfinite(points).all():
        return None
    coords = points.reshape(478, 3)[:, :2].copy()
    return cv2.transform(coords[None], cv2.invertAffineTransform(matrix))[0]


def refine_face(face, mesh):
    return replace(face, right_eye=tuple(mesh[468]), left_eye=tuple(mesh[473]),
                   nose=tuple(mesh[1]), right_mouth=tuple(mesh[61]), left_mouth=tuple(mesh[291]))


_REGIONS = {
    'eyes': ((33,160,158,133,153,144), (362,385,387,263,373,380)),
    'brows': ((70,63,105,66,107,55,65,52,53,46), (336,296,334,293,300,276,283,282,295,285)),
    'mouth': ((61,37,0,267,291,314,17,84),),
    'inner_mouth': ((78,82,13,312,308,317,14,87),),
    'iris': ((469,470,471,472), (474,475,476,477)),
}


def mesh_masks(masks, meshes):
    """Feather landmark polygons inside their own small bounding rectangles."""
    h, w = masks['eyes'].shape
    for region, polygons in _REGIONS.items():
        target = np.zeros((h,w), np.float32)
        for mesh in meshes:
            sigma = max(.55, float(np.linalg.norm(mesh[468]-mesh[473])) * .022)
            pad = int(4*sigma) + 1
            for indices in polygons:
                points = np.rint(mesh[list(indices)]).astype(np.int32)
                x, y, width, height = cv2.boundingRect(points)
                a, b = max(0,x-pad), max(0,y-pad)
                c, d = min(w,x+width+pad), min(h,y+height+pad)
                if a >= c or b >= d:
                    continue
                patch = np.zeros((d-b,c-a),np.float32)
                cv2.fillPoly(patch, [points-[a,b]], 1.)
                dest = target[b:d,a:c]
                np.maximum(dest, cv2.GaussianBlur(patch,(0,0),sigma), out=dest)
        masks[region] = target
    masks['protected'] = np.maximum.reduce([masks['eyes'],masks['brows'],masks['mouth']])


def estimate_pose(rgb, *, with_visibility=False):
    """Return subject landmarks and matte, optionally with per-point reliability.

    The MediaPipe visibility and presence columns are logits. For body edits
    both must be trustworthy. Preserve the original two-value waist API.
    """
    h,w = rgb.shape[:2]
    scale = 256. / max(h,w)
    matrix = np.array([[scale,0,128-w*scale/2],[0,scale,128-h*scale/2]],np.float32)
    crop = cv2.warpAffine(rgb, matrix, (256,256))
    landmarks, confidence, mask, _, _ = _predict('body', crop[None])
    data = landmarks.reshape(39,5)[:33]
    torso = data[[11,12,23,24]]
    if confidence.item() < .65 or not np.isfinite(data).all() or np.min(torso[:,3:]) < 0:
        return None
    inv = cv2.invertAffineTransform(matrix)
    coords = cv2.transform(data[None,:,:2].copy(),inv)[0]
    if with_visibility and not (np.isfinite(confidence.item()) and np.isfinite(mask).all()):
        return None
    probability = 1. / (1. + np.exp(-np.clip(mask.reshape(256,256),-20.,20.)))
    matte = cv2.warpAffine(probability,inv,(w,h))
    if with_visibility:
        weakest = np.min(data[:,3:5], axis=1)
        quality = 1. / (1. + np.exp(-np.clip(weakest,-20.,20.)))
        return coords, matte, np.minimum(quality,confidence.item()).astype(np.float32)
    return coords, matte


def slim_waist(rgb, amount):
    pose = estimate_pose(rgb)
    if pose is None:
        return rgb
    points, mask = pose
    top = points[[11,12]].mean(axis=0)
    bottom = points[[23,24]].mean(axis=0)
    length = float(np.linalg.norm(bottom-top))
    width = float(np.linalg.norm(points[23]-points[24]))
    if width < 10 or length < 20 or bottom[1] <= top[1]:
        return rgb
    vx,vy = (bottom-top) / length
    cx,cy = top + .72*(bottom-top)
    radius = int(max(width*1.6, length*.55))
    h,w = mask.shape
    x0,x1 = max(0,int(cx)-radius), min(w,int(cx)+radius)
    y0,y1 = max(0,int(cy)-radius), min(h,int(cy)+radius)
    if x1<=x0 or y1<=y0:
        return rgb
    y,x = np.mgrid[y0:y1,x0:x1].astype(np.float32)
    across = (x-cx)*vy - (y-cy)*vx
    along = (x-cx)*vx + (y-cy)*vy
    weight = np.maximum(0.,1.-(along/(.37*length))**2)**2
    weight *= np.clip((1.4 - np.abs(across)/width)*2.,0.,1.)
    weight *= np.clip(mask[y0:y1,x0:x1]*1.5,0.,1.)
    shift = across * weight * (.115*amount)
    result = rgb.copy()
    result[y0:y1,x0:x1] = cv2.remap(rgb,x+shift*vy,y-shift*vx,cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT101)
    return result
