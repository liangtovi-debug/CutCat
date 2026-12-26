"""Freeform Bezier Pen / Polygon Rotoscope Mask with per-vertex keyframe interpolation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


MAX_BEZIER_POINTS = 128
MAX_BEZIER_KEYFRAMES = 128


@dataclass(frozen=True)
class BezierMaskPoint:
    """Normalized [0, 1] spline vertex with incoming/outgoing cubic Bezier control handles."""
    x: float
    y: float
    in_x: float | None = None
    in_y: float | None = None
    out_x: float | None = None
    out_y: float | None = None

    def resolved(self) -> tuple[float, float, float, float, float, float]:
        ix = self.x if self.in_x is None else self.in_x
        iy = self.y if self.in_y is None else self.in_y
        ox = self.x if self.out_x is None else self.out_x
        oy = self.y if self.out_y is None else self.out_y
        return float(self.x), float(self.y), float(ix), float(iy), float(ox), float(oy)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {'x': float(self.x), 'y': float(self.y)}
        if self.in_x is not None and self.in_y is not None:
            d['in_x'] = float(self.in_x)
            d['in_y'] = float(self.in_y)
        if self.out_x is not None and self.out_y is not None:
            d['out_x'] = float(self.out_x)
            d['out_y'] = float(self.out_y)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BezierMaskPoint:
        if not isinstance(data, dict) or 'x' not in data or 'y' not in data:
            raise ValueError('Invalid Bezier mask point')
        return cls(
            x=float(data['x']),
            y=float(data['y']),
            in_x=None if data.get('in_x') is None else float(data['in_x']),
            in_y=None if data.get('in_y') is None else float(data['in_y']),
            out_x=None if data.get('out_x') is None else float(data['out_x']),
            out_y=None if data.get('out_y') is None else float(data['out_y']),
        )


@dataclass(frozen=True)
class BezierMaskKeyframe:
    """Clip-local frame storing a complete Bezier spline vertex list for rotoscoping."""
    frame: int
    points: tuple[BezierMaskPoint, ...]

    def to_dict(self) -> dict[str, Any]:
        return {'frame': int(self.frame), 'points': [p.to_dict() for p in self.points]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BezierMaskKeyframe:
        if not isinstance(data, dict) or 'frame' not in data or 'points' not in data:
            raise ValueError('Invalid Bezier mask keyframe')
        pts = tuple(BezierMaskPoint.from_dict(p) for p in data['points'])
        return cls(frame=int(data['frame']), points=pts)


def validate_bezier_points(points: list | tuple) -> None:
    if not isinstance(points, (list, tuple)) or len(points) > MAX_BEZIER_POINTS:
        raise ValueError('Invalid Bezier mask points')
    for pt in points:
        if not isinstance(pt, BezierMaskPoint):
            raise ValueError('Invalid Bezier mask point')
        for v in pt.resolved():
            if not math.isfinite(v) or not -0.5 <= v <= 1.5:
                raise ValueError('Bezier mask coordinates out of range')


def validate_bezier_keyframes(keys: list | tuple) -> None:
    if not isinstance(keys, (list, tuple)) or len(keys) > MAX_BEZIER_KEYFRAMES:
        raise ValueError('Invalid Bezier mask keyframes')
    prev = -(2**53)
    for k in keys:
        if not isinstance(k, BezierMaskKeyframe) or type(k.frame) is not int or k.frame <= prev:
            raise ValueError('Bezier mask keyframes must have strictly increasing integer frames')
        if len(k.points) < 3:
            raise ValueError('Bezier mask keyframe requires at least 3 vertices')
        validate_bezier_points(k.points)
        prev = k.frame


def evaluate_bezier_points_at(
    base_points: list[BezierMaskPoint] | tuple[BezierMaskPoint, ...],
    keyframes: list[BezierMaskKeyframe] | tuple[BezierMaskKeyframe, ...],
    local_frame: int,
) -> tuple[BezierMaskPoint, ...]:
    """Interpolate Bezier mask vertices at ``local_frame`` across rotoscope keyframes."""
    if not keyframes:
        return tuple(base_points)
    if local_frame <= keyframes[0].frame:
        return keyframes[0].points
    for left, right in zip(keyframes, keyframes[1:]):
        if local_frame <= right.frame:
            span = max(1, right.frame - left.frame)
            t = float(local_frame - left.frame) / float(span)
            if len(left.points) != len(right.points):
                return left.points if t < 0.5 else right.points
            out = []
            for a, b in zip(left.points, right.points):
                ax, ay, aix, aiy, aox, aoy = a.resolved()
                bx, by, bix, biy, box, boy = b.resolved()
                out.append(BezierMaskPoint(
                    x=ax + (bx - ax) * t,
                    y=ay + (by - ay) * t,
                    in_x=aix + (bix - aix) * t,
                    in_y=aiy + (biy - aiy) * t,
                    out_x=aox + (box - aox) * t,
                    out_y=aoy + (boy - aoy) * t,
                ))
            return tuple(out)
    return keyframes[-1].points


def sample_bezier_polygon(
    points: list[BezierMaskPoint] | tuple[BezierMaskPoint, ...],
    width: int,
    height: int,
    *,
    subdivisions: int = 16,
) -> np.ndarray:
    """Sample a closed cubic Bezier spline into pixel polygon vertices ``(N, 2)`` float32."""
    n = len(points)
    if n < 3:
        return np.zeros((0, 2), dtype=np.float32)
    ts = np.linspace(0.0, 1.0, max(2, int(subdivisions)), endpoint=False, dtype=np.float32)
    u = 1.0 - ts
    b0 = (u ** 3)[:, None]
    b1 = (3.0 * (u ** 2) * ts)[:, None]
    b2 = (3.0 * u * (ts ** 2))[:, None]
    b3 = (ts ** 3)[:, None]
    segs = []
    for i in range(n):
        p0 = points[i].resolved()
        p1 = points[(i + 1) % n].resolved()
        c0 = np.array([p0[0] * width, p0[1] * height], dtype=np.float32)
        c1 = np.array([p0[4] * width, p0[5] * height], dtype=np.float32)
        c2 = np.array([p1[2] * width, p1[3] * height], dtype=np.float32)
        c3 = np.array([p1[0] * width, p1[1] * height], dtype=np.float32)
        segs.append(b0 * c0 + b1 * c1 + b2 * c2 + b3 * c3)
    return np.concatenate(segs, axis=0)


def rasterize_bezier_mask(mask, width: int, height: int, *, local_frame: int = 0) -> np.ndarray:
    """Rasterize a ClipMask's Bezier path at ``local_frame`` to float32 alpha in ``[0, 1]``."""
    import cv2
    pts = evaluate_bezier_points_at(
        getattr(mask, 'bezier_points', ()),
        getattr(mask, 'bezier_keys', ()),
        local_frame,
    )
    alpha = np.zeros((height, width), dtype=np.float32)
    if len(pts) >= 3:
        poly = sample_bezier_polygon(pts, width, height, subdivisions=16)
        cv2.fillPoly(alpha, [np.round(poly).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
    feather = float(getattr(mask, 'feather', 0.05))
    if feather > 1e-4:
        sigma = max(0.5, feather * min(width, height) * 0.12)
        k = max(3, int(round(sigma * 6)) | 1)
        alpha = cv2.GaussianBlur(alpha, (k, k), sigmaX=sigma, sigmaY=sigma)
    if getattr(mask, 'invert', False):
        alpha = 1.0 - alpha
    return np.clip(alpha, 0.0, 1.0)
