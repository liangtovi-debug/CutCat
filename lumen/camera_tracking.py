"""Calibrated short-shot geometry for the experimental camera scene tool.

World is the first camera's coordinate frame: right, down, forward. Xcam=R X+t.
Provide calibrated K and undistorted RGB uint8 images. A monocular solve knows
no metric scale: baseline is the externally known first-to-last distance or
one arbitrary unit. Reject unreliable tracks instead of fabricating motion.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np


class Unreliable(ValueError):
    """No published path or partial fallback when a gate fails."""
    def __init__(self, reason, **data):
        super().__init__(reason)
        self.reason = reason
        self.data = data


@dataclass(frozen=True)
class Pose:
    R: np.ndarray
    t: np.ndarray

    def camera(self, points):
        return points @ self.R.T + self.t

    def center(self):
        return -self.R.T @ self.t

    def project(self, points, K):
        p = self.camera(points) @ K.T
        if not np.isfinite(p).all() or (p[:, 2] <= 0).any():
            raise Unreliable('near_plane')
        return p[:, :2] / p[:, 2:]


@dataclass(frozen=True)
class Track:
    poses: tuple[Pose, ...]
    diagnostics: dict


def _features(frame):
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError('Expected RGB uint8 array')
    gray = cv.cvtColor(frame, cv.COLOR_RGB2GRAY)
    points, vectors = cv.SIFT_create(nfeatures=2200).detectAndCompute(gray, None)
    if vectors is None or len(points) < 40:
        raise Unreliable('insufficient_features', count=len(points))
    return np.array([k.pt for k in points], np.float64), vectors


def _matches(ref, image):
    (u, a), (v, b) = ref, image
    bf = cv.BFMatcher(cv.NORM_L2)

    def unique(x, y):
        return {p.queryIdx: p.trainIdx for p,q in bf.knnMatch(x,y,k=2)
                if p.distance < .74*q.distance}

    back = unique(b,a)
    grid = set()
    pairs = []
    for i, j in unique(a,b).items():
        # Multiple SIFT orientations of a single corner are not independent.
        cell = tuple(np.floor(u[i] / 4))
        if back.get(j) == i and cell not in grid:
            pairs.append((i, j))
            grid.add(cell)
    if len(pairs) < 40:
        raise Unreliable('insufficient_matches', count=len(pairs))
    i, j = np.array(pairs).T
    return i, u[i], v[j]


def _check_spread(points, shape):
    h, w = shape[:2]
    coverage = cv.contourArea(cv.convexHull(points.astype(np.float32))) / (h*w)
    cells = np.floor(points * (4/w, 3/h)).astype(int)
    if coverage < .18 or np.unique(cells,axis=0).shape[0] < 6:
        raise Unreliable('localized_support', area=float(coverage))


def _rays(points, K):
    q = np.column_stack((points, np.ones(len(points)))) @ np.linalg.inv(K).T
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _refine(a, b, K, R, axis):
    """Robust five-parameter Sampson refinement of RANSAC inliers.

    Keep translation on the unit sphere. Never optimize using the synthetic
    truth. Each increment is accepted only when the robust cost decreases.
    """
    inv = np.linalg.inv(K)
    src = np.column_stack((a, np.ones(len(a))))
    dst = np.column_stack((b, np.ones(len(b))))

    def error(rotation, t):
        x, y, z = t
        skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        F = inv.T @ skew @ rotation @ inv
        l2, l1 = src @ F.T, dst @ F
        denom = np.sqrt(np.sum(l2[:,:2]**2 + l1[:,:2]**2, axis=1))
        if np.any(denom < 1e-10):
            raise Unreliable('singular_epipolar_jacobian')
        return np.sum(l2 * dst, axis=1)/denom

    def cost(r):
        return np.sum(np.log1p((r/.2)**2))

    oldR, oldaxis = R, axis
    residual = error(R,axis)
    for _ in range(10):
        basis = np.linalg.svd(axis.reshape(1,3))[2][1:]

        def step(delta):
            newaxis = axis + delta[3:] @ basis
            return cv.Rodrigues(delta[:3])[0] @ R, newaxis/np.linalg.norm(newaxis)

        h = 1e-6
        jac = np.column_stack([(error(*step(d)) - error(*step(-d)))/(2*h)
                               for d in np.eye(5)*h])
        weight = 1./np.sqrt(1.+(residual/.2)**2)
        delta, _, rank, sv = np.linalg.lstsq(jac*weight[:,None], -residual*weight, rcond=None)
        if rank < 5 or sv[-1] < sv[0]*1e-6:
            raise Unreliable('singular_epipolar_jacobian')
        candidate = step(delta)
        new = error(*candidate)
        if cost(new) >= cost(residual):
            break
        R, axis = candidate
        residual = new
        if np.linalg.norm(delta) < 1.e-8:
            break
    if (np.dot(axis, oldaxis) < np.cos(np.radians(5.))
            or (np.trace(R @ oldR.T)-1)/2 < np.cos(np.radians(2.))):
        raise Unreliable('unstable_refinement')
    return R, axis


def _bootstrap(ref, target, K, shape, baseline):
    i, a, b = _matches(ref, target)
    H, m = cv.findHomography(a, b, cv.RANSAC, 1.6, maxIters=4000, confidence=.999)
    if H is None:
        raise Unreliable('no_stable_homography')
    # Polar decomposition of K^-1 H K: for a pure rotation all three
    # singular values agree up to homogeneous scale.
    U, _, Vt = np.linalg.svd(np.linalg.inv(K) @ H @ K)
    rot = U @ Vt
    if np.linalg.det(rot) < 0:
        rot = -rot
    rotated = _rays(a,K) @ rot.T @ K.T
    err = np.linalg.norm(rotated[:,:2]/rotated[:,2:] - b, axis=1)
    rotation_fraction = float((err < 2.).mean())
    planar_fraction = float(m.mean())
    if rotation_fraction >= .82:
        raise Unreliable('rotation_or_negligible_parallax', fraction=rotation_fraction)
    if planar_fraction >= .85:
        raise Unreliable('single_plane_dominates', fraction=planar_fraction)

    E, mask = cv.findEssentialMat(a,b,K,method=cv.RANSAC,prob=.999,threshold=.8,maxIters=5000)
    if E is None or E.shape != (3,3):
        raise Unreliable('essential_matrix_ambiguous')
    count, R, axis, mask = cv.recoverPose(E,a,b,K,mask=mask)
    if count < 32 or count < .55*len(a):
        raise Unreliable('weak_cheirality', positive=int(count), pairs=len(a))
    valid = mask.ravel() != 0
    i, a, b = i[valid], a[valid], b[valid]
    R, axis = _refine(a, b, K, R, axis.ravel())
    t = axis * baseline
    pose = Pose(R, t)
    # Compare rays in the first camera's basis, excluding angular rotation.
    cos_angle = (_rays(a,K)*(_rays(b,K) @ R)).sum(axis=1)
    angles = np.degrees(np.arccos(np.clip(cos_angle,-1,1)))
    median_angle = float(np.median(angles))
    if median_angle < 1.5:
        raise Unreliable('weak_triangulation_angle', degrees=median_angle)

    P0 = K @ np.eye(3,4)
    P1 = K @ np.column_stack((R,t))
    hom = cv.triangulatePoints(P0, P1, a.T, b.T).T
    xyz = hom[:,:3]/hom[:,3:]
    keep = ((xyz[:,2] > 0) & (pose.camera(xyz)[:,2] > 0)
            & np.isfinite(xyz).all(axis=1) & (angles > 1.))
    i, a, b, xyz = i[keep], a[keep], b[keep], xyz[keep]
    initial = Pose(np.eye(3),np.zeros(3))
    errors = np.maximum(np.linalg.norm(initial.project(xyz,K)-a,axis=1),
                        np.linalg.norm(pose.project(xyz,K)-b,axis=1))
    good = errors < 1.5
    if int(good.sum()) < 32:
        raise Unreliable('insufficient_3d_points')
    _check_spread(a[good],shape)
    _check_spread(b[good],shape)
    return pose, dict(zip(i[good],xyz[good])), {
        'inliers':int(good.sum()), 'median_parallax_deg':median_angle,
        'homography_fraction':planar_fraction, 'rotation_fraction':rotation_fraction,
        'p90_px':float(np.quantile(errors[good],.90))}


def _interior(ref, current, cloud, K, shape):
    i, _, b = _matches(ref,current)
    observed = np.array([n in cloud for n in i])
    points = np.array([cloud[n] for n in i[observed]])
    xy = b[observed]
    if len(points) < 28:
        raise Unreliable('insufficient_3d_matches', count=len(points))
    ok, r, t, indices = cv.solvePnPRansac(points,xy,K,None,iterationsCount=500,
                                          reprojectionError=1.8,confidence=.999,
                                          flags=cv.SOLVEPNP_EPNP)
    if not ok or len(indices) < max(24,.55*len(xy)):
        raise Unreliable('pnp_support')
    kept = indices.ravel()
    _check_spread(xy[kept],shape)
    r, t = cv.solvePnPRefineLM(points[kept],xy[kept],K,None,r,t)
    R, _ = cv.Rodrigues(r)
    pose = Pose(R, t.ravel())
    residual = np.linalg.norm(pose.project(points[kept],K)-xy[kept],axis=1)
    p90 = float(np.quantile(residual,.90))
    if not np.isfinite(p90) or p90 > 1.5:
        raise Unreliable('pnp_residual', p90_px=p90)
    return pose, {'inliers':len(kept), 'p90_px':p90}


def solve(frames, K, baseline=1., *, cancel=None, progress=None):
    def check():
        if cancel is not None and cancel.is_set():
            raise InterruptedError
    check()
    K = np.asarray(K,dtype=np.float64)
    if (K.shape != (3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1]) <= 0
            or K[0,1] or K[1,0] or not np.array_equal(K[2],[0,0,1])
            or not np.isfinite(baseline) or baseline <= 0):
        raise ValueError('Require calibrated K and positive scale')
    if not 2 <= len(frames) <= 120 or any(x.shape != frames[0].shape for x in frames):
        raise ValueError('Require 2 to 120 equal-size frames')
    shape = frames[0].shape
    a, b = _features(frames[0]), _features(frames[-1])
    check()
    last, cloud, diagnostics = _bootstrap(a,b,K,shape,baseline)
    poses = [Pose(np.eye(3),np.zeros(3))]
    stats = []
    for frame in frames[1:-1]:
        check()
        pose, quality = _interior(a, _features(frame), cloud, K, shape)
        poses.append(pose)
        stats.append(quality)
        if progress:
            progress(len(poses) / len(frames))
    check()
    poses.append(last)
    if progress:
        progress(1.)
    return Track(tuple(poses), {'anchors':diagnostics, 'between':stats})


@dataclass(frozen=True)
class Plane:
    """World-space quad with two independent edge vectors and linear RGBA texture."""
    center: np.ndarray
    horizontal: np.ndarray
    vertical: np.ndarray
    rgba: np.ndarray

    def corners(self):
        u, v = self.horizontal * .5, self.vertical * .5
        return self.center + np.array([-u-v, u-v, u+v, -u+v])


def _raster(plane, pose, K, w, h, rays):
    xyz = plane.corners()
    xy = pose.project(xyz, K).astype(np.float32)
    tex = np.array(plane.rgba, dtype=np.float32, copy=True)
    if (tex.ndim != 3 or tex.shape[-1] != 4 or min(tex.shape[:2]) < 2
            or not np.isfinite(tex).all() or tex.min() < 0 or tex.max() > 1):
        raise ValueError('Expected linear RGBA [0,1]')
    if cv.contourArea(xy, oriented=True) <= 1.:
        raise Unreliable('backface_or_degenerate_quad')
    th, tw = tex.shape[:2]
    source = np.float32([[0,0], [tw-1,0], [tw-1,th-1], [0,th-1]])
    H = cv.getPerspectiveTransform(source, xy)
    tex[:,:,:3] *= tex[:,:,3:]
    pixels = cv.warpPerspective(tex, H, (w,h), flags=cv.INTER_LINEAR,
                                borderMode=cv.BORDER_CONSTANT, borderValue=(0,0,0,0))
    normal = pose.R @ np.cross(plane.horizontal, plane.vertical)
    denom = rays @ normal
    d = normal @ pose.camera(plane.center)
    depth = np.divide(d,denom,out=np.full((h,w),np.inf),where=np.abs(denom)>1e-10)
    valid = (depth > 0) & np.isfinite(depth) & (pixels[:,:,3]>0)
    pixels[~valid] = 0
    depth[~valid] = np.inf
    return depth,pixels


def composite(background, planes, K, pose):
    """Far to near per-pixel sort, so two crossing transparent 3D planes can interleave."""
    if not 1 <= len(planes) <= 8:
        raise ValueError('Require 1 to 8 layers')
    h, w = background.shape[:2]
    y, x = np.indices((h,w))
    rays = np.stack((x,y,np.ones_like(x)),axis=-1) @ np.linalg.inv(K).T
    samples = [_raster(layer,pose,K,w,h,rays) for layer in planes]
    order = np.argsort(np.stack([d for d,_ in samples]),axis=0,kind='stable')[::-1]
    pixels = np.stack([p for _,p in samples])
    out = np.array(background, dtype=np.float32, copy=True)
    for idx in order:
        rgba = pixels[idx,y,x]
        out = rgba[:,:,:3] + out * (1-rgba[:,:,3:])
    return out
