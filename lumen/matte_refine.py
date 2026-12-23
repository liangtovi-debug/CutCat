"""Reversible portrait matte corrections in the fitted source's coordinate system."""
from __future__ import annotations

from fractions import Fraction
import math

import cv2
import numpy as np


MAX_STROKES = 128
MAX_POINTS = 512
MAX_TRACK_FRAMES = 60


def defaults():
    return dict(edge=0, softness=0., despill=0., strokes=[])


def _number(v, low, high):
    return type(v) in (int, float) and low <= v <= high and math.isfinite(v)


def _clock(value):
    if type(value) is not str or not 1 <= len(value) <= 64:
        raise ValueError('Invalid portrait brush interval.')
    import re
    if not re.fullmatch(r'[0-9]+(?:/[1-9][0-9]*)?', value):
        raise ValueError('Invalid portrait brush interval.')
    return Fraction(value)


def validate(data):
    if (type(data) is not dict or set(data) != set(defaults())
            or type(data['edge']) is not int or not -32 <= data['edge'] <= 32
            or not _number(data['softness'], 0, 16) or not _number(data['despill'], 0, 1)
            or type(data['strokes']) is not list or len(data['strokes']) > MAX_STROKES):
        raise ValueError('Invalid portrait matte controls.')
    for brush in data['strokes']:
        if (type(brush) is not dict or set(brush) != {'keep','radius','first','end','points'}
                or type(brush['keep']) is not bool or not _number(brush['radius'], .00001, .25)
                or _clock(brush['first']) >= _clock(brush['end'])
                or type(brush['points']) is not list or not 1 <= len(brush['points']) <= MAX_POINTS
                or any(type(p) is not list or len(p) != 2 or not all(_number(x, 0, 1) for x in p)
                       for p in brush['points'])):
            raise ValueError('Invalid portrait brush stroke.')


def make_stroke(clip, first, end, keep, radius, points):
    """Anchor half-open output frames to exact source time for trims and splits."""
    if not 0 <= first < end <= clip.duration:
        raise ValueError('Invalid portrait brush interval.')
    origin, speed = clip.timing.source_in, clip.speed
    result = dict(first=str(origin + first*speed), end=str(origin + end*speed),
                  keep=keep, radius=radius, points=points)
    validate(dict(defaults(), strokes=[result]))
    return result


def local_settings(data, clip):
    validate(data)
    origin, speed = clip.timing.source_in, clip.speed
    strokes = []
    for brush in data['strokes']:
        first = max(0, math.ceil((_clock(brush['first']) - origin) / speed))
        end = min(clip.duration, math.ceil((_clock(brush['end']) - origin) / speed))
        if end > first:
            strokes.append(dict(brush, first=first, end=end))
    return dict(data, strokes=strokes)


def active_strokes(data, clip, frame):
    """Unfiltered source indices for the strokes visible on one clip frame."""
    validate(data)
    if type(frame) is not int or not 0 <= frame < clip.duration:
        return []
    source = clip.timing.source_in + frame * clip.speed
    return [(i, stroke) for i, stroke in enumerate(data['strokes'])
            if _clock(stroke['first']) <= source < _clock(stroke['end'])]


def _paint(alpha, brush):
    h,w = alpha.shape
    points = np.rint(np.asarray(brush['points']) * [w - 1, h - 1]).astype(np.int32)
    radius = max(1, round(brush['radius'] * min(w,h)))
    x,y,width,height = cv2.boundingRect(points)
    pad = radius + 3
    x0, y0 = max(0,x-pad), max(0,y-pad)
    target = alpha[y0:min(h,y+height+pad), x0:min(w,x+width+pad)]
    coverage = np.zeros(target.shape, np.uint8)
    points -= (x0,y0)
    if len(points) == 1:
        cv2.circle(coverage, tuple(points[0]), radius, 255, -1, cv2.LINE_AA)
    else:
        cv2.polylines(coverage, [points], False, 255, 2*radius, cv2.LINE_AA)
    target += (float(brush['keep']) - target) * (coverage.astype(np.float32) / 255.)


def refine_alpha(alpha, data, frame):
    result = alpha.copy()
    edge = data['edge']
    if edge:
        size = 2*abs(edge)+1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size,size))
        result = (cv2.erode if edge < 0 else cv2.dilate)(result, kernel)
    for brush in data['strokes']:
        if brush['first'] <= frame < brush['end']:
            _paint(result, brush)
    if data['softness']:
        result = cv2.GaussianBlur(result,(0,0),max(.1,data['softness']))
    return np.clip(result,0.,1.)


def despill_rgb16(rgb16, alpha, amount):
    """Subtract only chroma projected toward the local background color.

    No change to fully transparent RGB or the opaque core. Work in strips
    including the filter halo, keeping scratch storage bounded for 4K.
    """
    if not amount:
        return
    h, w = alpha.shape
    source = rgb16.copy()
    for begin in range(0,h,128):
        y0, y1 = max(0,begin-6), min(h,begin+128)
        end = min(h,y1+6)
        a = alpha[begin:y1]
        if not np.any((a>0.) & (a<1.)):
            continue
        subset = slice(begin-y0,y1-y0)
        weight = np.maximum(0., 1.-alpha[y0:end]*2.)
        src = source[y0:end].astype(np.float32)/65535.
        divisor = cv2.blur(weight,(13,13))[subset]
        bg = cv2.blur(src*weight[...,None],(13,13))[subset] / np.maximum(divisor[...,None],1e-5)
        hue = bg - bg.mean(axis=-1,keepdims=True)
        vec = src[subset]
        projection = np.sum(vec*hue,axis=-1)/np.maximum(.005,np.sum(hue*hue,axis=-1))
        mix = np.clip(projection,0.,1.) * (4*a*(1.-a)) * amount * np.clip(divisor*8,0.,1.)
        rgb16[begin:y1] = np.rint(np.clip(vec - hue*mix[...,None],0.,1.)*65535.).astype('<u2')
