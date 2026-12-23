"""Editable camera scene sidecars and bounded, silent SDR composites.

The selected local source supplies a normalized frame grid. Descriptions contain
only numeric keys, embedded PNG textures, and a digest of the actual plate.
Reading a sidecar never resolves a file, script or module named by its contents.
"""
from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache, partial
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import cv2 as cv
import numpy as np
from PIL import Image

from . import media_process as subprocess
from .camera_tracking import Pose, Plane, composite, solve
from .color import linear_to_rec709, rec709_to_linear, srgb_to_linear
from .color_media import read_source_color, source_rgb_filters
from .media import ffmpeg_binary, ffprobe_binary, probe
from .movie_model_plan import _object_no_duplicates
from .render import ExportCancellation, _cancel_check

MAX_FRAMES = 60
MAX_LAYERS = 3
MAX_BYTES = 4 * 1024 * 1024
MAX_FILE = 18 * 1024 * 1024
INVALID = 'Invalid camera scene, frame range or layer settings.'
SOURCE = 'Choose a local Rec.709 video with at least two frames.'
FAILED = 'The source range could not be decoded. Try a shorter range.'
BAD_TEXTURE = 'Use a single PNG up to 2048 pixels per side and 4 MiB.'
MISMATCH = 'Scene source mismatch. Open the same video, frame range and project rate.'
EXPORT = 'Camera scene export failed verification. No output was published.'
COLLISION = 'Output already exists. Choose a new filename; overwriting is disabled.'


@dataclass(frozen=True)
class Plate:
    frames: np.ndarray
    fps: Fraction
    start: int
    digest: str

    @classmethod
    def capture(cls, frames, fps, start):
        if (type(start) is not int or start < 0 or not 1 <= fps <= 120 or frames.dtype != np.uint8
                or frames.ndim != 4 or frames.shape[-1] != 3 or not 2 <= len(frames) <= MAX_FRAMES
                or min(frames.shape[1:3]) < 32 or max(frames.shape[1:3]) > 960
                or any(n % 2 for n in frames.shape[1:3]) or frames.shape[1]*frames.shape[2] > 960*540):
            raise ValueError(INVALID)
        frames = np.ascontiguousarray(frames)
        frames.setflags(write=False)
        return cls(frames, Fraction(fps), start, hashlib.sha256(frames).hexdigest())

    def metadata(self):
        return dict(sha256=self.digest, start=self.start, shape=list(self.frames.shape), fps=str(self.fps))


def decode_plate(media, fps, first, count, cancel=None):
    """Read raw media, display-oriented and time-sampled at the project rate."""
    if (not media.has_video or media.compound_id or media.path.startswith(('//', chr(92)*2))
            or not Path(media.path).is_absolute() or media.input_encoding != 'rec709'
            or type(first) is not int or first < 0 or type(count) is not int
            or not 2 <= count <= MAX_FRAMES or not 1 <= fps <= 120):
        raise ValueError(SOURCE)
    run = partial(subprocess.run_cancellable, check_cancel=_cancel_check(cancel))
    info = read_source_color(media.path, 15, ValueError, run_process=run)
    if (info.needs_tonemap or info.primaries_zscale != '709'
            or info.color_transfer not in ('bt709', 'unknown', 'unspecified')):
        raise ValueError(SOURCE)
    w, h = media.width, media.height
    if min(w, h) < 32:
        raise ValueError(SOURCE)
    scale = min(1., 960/max(w,h), math.sqrt((960*540)/(w*h)))
    w, h = (int(v*scale)//2*2 for v in (w,h))
    if min(w,h) < 32:
        raise ValueError(SOURCE)
    # Decode from origin to maintain the same project-frame grid after trim.
    filters = ['setpts=PTS-STARTPTS', f'fps={fps}:start_time=0',
               f'trim=start_frame={first}:end_frame={first+count}', 'setpts=PTS-STARTPTS',
               *source_rgb_filters(media.path,15,ValueError,info),
               f'scale={w}:{h}:flags=lanczos', 'format=rgb24']
    result = run([ffmpeg_binary(), '-v','error','-nostdin','-threads','2','-protocol_whitelist','file,pipe',
                  '-i',media.path,'-map','0:V:0','-an','-vf',','.join(filters),'-frames:v',str(count),
                  '-pix_fmt','rgb24','-threads','1','-f','rawvideo','pipe:1'],timeout=90,capture_output=True)
    if result.returncode or len(result.stdout) != count*w*h*3:
        raise ValueError(FAILED)
    frames = np.frombuffer(result.stdout,dtype=np.uint8).reshape(count,h,w,3)
    return Plate.capture(frames, fps, first)


@dataclass(frozen=True)
class Key:
    frame: int
    position: tuple[float, float, float]
    rotation: tuple[float, float, float] = (0., 0., 0.)  # Axis-angle vector in degrees.
    width: float = 2.
    opacity: float = 1.

    def __post_init__(self):
        def valid(x, lo, hi):
            return type(x) in (int,float) and lo <= x <= hi
        if (type(self.frame) is not int or self.frame < 0
                or any(type(v) is not tuple or len(v)!=3 for v in (self.position,self.rotation))
                or not all(valid(x,-1000.,1000.) for x in self.position)
                or not all(valid(x,-360.,360.) for x in self.rotation)
                or not valid(self.width,.01,100.) or not valid(self.opacity,0.,1.)):
            raise ValueError(INVALID)

    def matrix(self):
        return cv.Rodrigues(np.radians(self.rotation))[0]


@dataclass(frozen=True)
class Layer:
    keys: tuple[Key, ...]
    png: bytes = b''


@dataclass(frozen=True)
class Scene:
    focal: float
    camera: tuple[Key, ...]
    layers: tuple[Layer, ...]

    def check(self, count):
        if (type(self.focal) not in (int,float) or not 10. <= self.focal <= 10000.
                or not 1 <= len(self.layers) <= MAX_LAYERS):
            raise ValueError(INVALID)
        for keys in (self.camera, *(layer.keys for layer in self.layers)):
            if not keys or keys[-1].frame >= count or any(a.frame>=b.frame for a,b in zip(keys,keys[1:])):
                raise ValueError(INVALID)
        for layer in self.layers:
            texture(layer.png)

    def intrinsics(self, plate):
        h,w = plate.frames.shape[1:3]
        return np.array([[self.focal,0,w/2],[0,self.focal,h/2],[0,0,1.]],np.float64)


def initial_scene(plate):
    focal = float(max(plate.frames.shape[1:3]))
    return Scene(focal,(Key(0,(0.,0.,0.)),),(Layer((Key(0,(0.,0.,6.)),)),))


def camera_solve(plate, scene, cancel=None, progress=None):
    result = solve(plate.frames, scene.intrinsics(plate), cancel=cancel, progress=progress)
    keys = tuple(Key(frame, tuple(map(float,pose.center())),
                     tuple(map(float,np.degrees(cv.Rodrigues(pose.R)[0].ravel()))))
                 for frame,pose in enumerate(result.poses))
    updated = replace(scene,camera=keys)
    updated.check(len(plate.frames))
    return updated, result.diagnostics


def interpolate(keys, frame):
    if frame <= keys[0].frame:
        return replace(keys[0],frame=frame)
    for a,b in zip(keys,keys[1:]):
        if frame == b.frame:
            return b
        if a.frame < frame < b.frame:
            factor = (frame-a.frame)/(b.frame-a.frame)
            def mix(x,y):
                return x + (y-x)*factor
            # Rotations take the shortest path on SO(3), not independent Euler ramps.
            start = a.matrix()
            delta = cv.Rodrigues(start.T @ b.matrix())[0]
            rotation = cv.Rodrigues(start @ cv.Rodrigues(delta*factor)[0])[0].ravel()
            return Key(frame, tuple(mix(x,y) for x,y in zip(a.position,b.position)),
                       tuple(map(float,np.degrees(rotation))),mix(a.width,b.width),mix(a.opacity,b.opacity))
    return replace(keys[-1],frame=frame)


@lru_cache(maxsize=4)
def texture(png):
    if not png:
        y,x = np.indices((128,192))
        rgba = np.ones((128,192,4),np.float32)
        rgba[:,:,:3] = np.where(((y//16+x//16)%2)[:,:,None], [0.08,.65,.57],[.04,.11,.17])
    else:
        if type(png) is not bytes or len(png) > MAX_BYTES:
            raise ValueError(BAD_TEXTURE)
        try:
            with Image.open(io.BytesIO(png),formats=('PNG',)) as image:
                if min(image.size)<2 or max(image.size)>2048 or image.n_frames != 1:
                    raise ValueError(BAD_TEXTURE)
                rgba = np.asarray(image.convert('RGBA'),dtype=np.float32)/255
                rgba[:,:,:3] = srgb_to_linear(rgba[:,:,:3])
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            raise ValueError(BAD_TEXTURE) from None
    rgba.setflags(write=False)
    return rgba


def render_frame(plate, scene, frame):
    scene.check(len(plate.frames))
    if type(frame) is not int or not 0 <= frame < len(plate.frames):
        raise ValueError(INVALID)
    camera = interpolate(scene.camera,frame)
    rotation = camera.matrix()
    pose = Pose(rotation,-rotation @ np.array(camera.position))
    planes = []
    for layer in scene.layers:
        key = interpolate(layer.keys, frame)
        if key.opacity == 0:
            continue
        tex = texture(layer.png).copy()
        tex[:,:,3] *= key.opacity
        axes = key.matrix()
        planes.append(Plane(np.array(key.position),axes[:,0]*key.width,
                            axes[:,1]*key.width*tex.shape[0]/tex.shape[1],tex))
    if not planes:
        return plate.frames[frame].copy()
    background = rec709_to_linear(plate.frames[frame].astype(np.float32)/255)
    picture = composite(background,planes,scene.intrinsics(plate),pose)
    return np.rint(np.clip(linear_to_rec709(picture),0.,1.)*255).astype(np.uint8)


def encode_scene(plate, scene):
    scene.check(len(plate.frames))
    payload = dict(schema='cutcat-camera-v1',plate=plate.metadata(),focal=scene.focal,
                   camera=[asdict(k) for k in scene.camera],
                   layers=[dict(keys=[asdict(k) for k in layer.keys],
                                png=base64.b64encode(layer.png).decode('ascii')) for layer in scene.layers])
    return json.dumps(payload,allow_nan=False,indent=2)+'\n'


def decode_scene(plate, raw):
    if len(raw)>MAX_FILE:
        raise ValueError(INVALID)
    try:
        payload=json.loads(raw,object_pairs_hook=_object_no_duplicates)
        if (set(payload) != {'schema','plate','focal','camera','layers'}
                or payload['schema'] != 'cutcat-camera-v1'
                or type(payload['layers']) is not list or not 1 <= len(payload['layers']) <= MAX_LAYERS):
            raise ValueError(INVALID)
        def keys(rows):
            if type(rows) is not list or len(rows)>MAX_FRAMES:
                raise ValueError(INVALID)
            result=[]
            for row in rows:
                if set(row) != {'frame','position','rotation','width','opacity'}:
                    raise ValueError(INVALID)
                result.append(Key(row['frame'],tuple(row['position']),tuple(row['rotation']),row['width'],row['opacity']))
            return tuple(result)
        layers=[]
        for layer in payload['layers']:
            if set(layer) != {'keys','png'}:
                raise ValueError(INVALID)
            layers.append(Layer(keys(layer['keys']),base64.b64decode(layer['png'],validate=True)))
        scene=Scene(payload['focal'],keys(payload['camera']),tuple(layers))
        scene.check(len(plate.frames))
    except (KeyError,TypeError,AttributeError,RecursionError,ValueError):
        raise ValueError(INVALID) from None
    if payload['plate'] != plate.metadata():
        raise ValueError(MISMATCH)
    return scene


def export_scene(plate, scene, path, *, cancel=None, progress=None):
    check = _cancel_check(cancel)
    check()
    path = Path(path).expanduser().absolute()
    if path.suffix.lower() != '.mp4' or os.path.lexists(path):
        raise ValueError(COLLISION)
    count,h,w = plate.frames.shape[:3]
    run = partial(subprocess.run_cancellable, check_cancel=check)
    with tempfile.TemporaryDirectory(dir=path.parent,prefix='.camera-') as root:
        raw, movie = Path(root)/'raw.rgb',Path(root)/'staged.mp4'
        with raw.open('xb') as stream:
            for frame in range(count):
                check()
                stream.write(render_frame(plate,scene,frame).tobytes())
                if progress:
                    progress(.8*(frame+1)/count)
        result = run([ffmpeg_binary(),'-v','error','-nostdin','-n','-protocol_whitelist','file,pipe',
                      '-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}',
                      '-framerate',str(plate.fps),'-i',str(raw),'-an','-vf',
                      'scale=out_color_matrix=bt709:in_range=full:out_range=tv,format=yuv420p',
                      '-c:v','libx264','-threads','2','-crf','12','-preset','fast','-color_range','tv',
                      '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',str(movie)],
                     capture_output=True,timeout=120)
        if result.returncode:
            raise ValueError(EXPORT)
        result=run([ffprobe_binary(),'-v','error','-protocol_whitelist','file,pipe','-count_frames',
                    '-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(movie)],
                    capture_output=True,timeout=30)
        media = probe(movie,run_process=run)
        if (result.returncode or result.stdout.strip()!=str(count).encode() or media.has_audio
                or not media.has_video or (media.width,media.height)!=(w,h)
                or Fraction(media.fps_num,media.fps_den)!=plate.fps):
            raise ValueError(EXPORT)
        if isinstance(cancel, ExportCancellation):
            cancel.begin_publication()
        else:
            check()
        if os.name == 'nt':
            os.rename(movie,path)
        else:
            os.link(movie,path)
    media.path = str(path)
    media.name = path.name
    return media
