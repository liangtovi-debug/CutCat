"""Conservative local body shaping from the optional, verified pose model.

Displacements are inverse sampling offsets in the original image. The head
and pixels outside a confident body matte stay untouched. All four edits
share one pose estimate and a single resampling of each affected pixel.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np

from . import portrait_models

_FIELDS = ('body_slim', 'leg_length', 'shoulder_shape', 'neck_length')
_TORSO = [11, 12, 23, 24]  # shoulders, hips
_LEGS = [25, 26, 27, 28]   # knees, ankles
_BLOCK_ROWS = 128


def _ramp_inplace(buf):
    np.clip(buf, np.float32(0.), np.float32(1.), out=buf)
    u2 = buf * buf
    buf *= np.float32(-2.)
    buf += np.float32(3.)
    buf *= u2
    return buf


def _ramp(value):
    u = np.clip(value, 0., 1.)
    return u*u*(3.-2.*u)


def _inside(points, width, height, margin):
    x, y = points.T
    return (x.min() >= margin and x.max() < width-margin
            and y.min() >= margin and y.max() < height-margin)


def _supported(mask, points):
    """Reject a joint or a torso segment contradicted by the foreground."""
    x, y = np.rint(points).astype(np.int32).T
    return np.min(mask[y, x]) >= .55


def _isolated(mask, center):
    """Use a small occupancy map to reject a second substantial silhouette."""
    h, w = mask.shape
    scale = min(1., 320./max(w, h))
    width, height = max(1, round(w*scale)), max(1, round(h*scale))
    small = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((small >= .55).astype(np.uint8))
    label = labels[int(center[1]*height/h), int(center[0]*width/w)]
    if not label:
        return None
    area = stats[label, cv2.CC_STAT_AREA]
    if not 16 <= area < .90*labels.size:
        return None
    if any(k != label and stats[k, cv2.CC_STAT_AREA] >= max(.08*area, 8)
           for k in range(1, count)):
        return None
    # Small disconnected false-positive islands need not veto the entire
    # pose, but must never move along with the selected component.
    return labels == label


def _leg_values(xy, quality, mask, length, width):
    """Require both feet supported and both legs upright and uncrossed."""
    h, w = mask.shape
    legs = xy[_LEGS]
    if (min(quality[_LEGS]) < .60 or not _inside(legs, w, h, max(2., length*.08))
            or not _supported(mask, legs)):
        return None
    hips, knees, ankles = xy[23:25], xy[25:27], xy[27:29]
    sign = np.sign(hips[0, 0]-hips[1, 0])
    for upper, lower in ((hips, knees), (knees, ankles)):
        dy = lower[:, 1]-upper[:, 1]
        if (dy.min() < length*.28 or dy.max() > length*1.55
                or np.max(np.abs(lower[:, 0]-upper[:, 0])) > width*.7
                or not .10*width < (lower[0, 0]-lower[1, 0])*sign < 1.9*width
                or abs(lower[0, 1]-lower[1, 1]) > length*.36
                or not _supported(mask, (upper+lower)*.5)):
            return None
    end = float(min(ankles[:, 1]))
    if end - hips[:, 1].mean() < .9*length:
        return None
    return end


def _geometry(xy, quality, mask, face):
    h, w = mask.shape
    torso = xy[_TORSO]
    if (min(quality[_TORSO]) < .72 or not _inside(torso, w, h, 3)
            or not _supported(mask, torso)):
        return None
    shoulders, hips = torso[:2], torso[2:]
    top, bottom = shoulders.mean(axis=0), hips.mean(axis=0)
    length = float(bottom[1]-top[1])
    width = float(abs(shoulders[0, 0]-shoulders[1, 0]))
    hip_width = float(abs(hips[0, 0]-hips[1, 0]))
    if (length < 24 or width < 12 or not .34*length <= width <= 1.45*length
            or not .30*width <= hip_width <= 1.18*width
            or np.sign(shoulders[0, 0]-shoulders[1, 0]) != np.sign(hips[0, 0]-hips[1, 0])
            or abs(top[0]-bottom[0]) > .44*length
            or abs(shoulders[0, 1]-shoulders[1, 1]) > .35*width
            or abs(hips[0, 1]-hips[1, 1]) > .30*width
            or min(torso[:, 0]) < .14*width or max(torso[:, 0]) >= w-.14*width
            or bottom[1]+.12*length >= h):
        return None
    if not _supported(mask, np.linspace(top,bottom,9)):
        return None
    component = _isolated(mask, (top+bottom)*.5)
    if component is None:
        return None
    # Do not attach a single detected face to a different person's torso.
    nose = xy[0]
    if (quality[0] < .72 or not _inside(xy[:1],w,h,3)
            or abs(nose[0]-top[0]) > .62*width
            or not .15*length < top[1]-nose[1] < .95*length):
        return None
    guard = max(float(nose[1])+.13*length, float(min(shoulders[:,1]))-.16*length)
    if face is not None:
        if (not np.isfinite([face.x, face.y, face.w, face.h, face.score]).all()
                or face.score < .50 or min(face.w,face.h) <= 0
                or min(face.x,face.y) < 0 or face.x+face.w >= w or face.y+face.h >= h
                or abs(face.cx-nose[0]) > .65*face.w
                or abs(face.cy-nose[1]) > .65*face.h):
            return None
        guard = max(guard, face.y+face.h+.04*length)
    else:
        # A small full-body shot can lack a separate face detection. Require
        # independently visible head anchors in the same silhouette.
        if (min(quality[[0,2,5,9,10]]) < .88 or not _inside(xy[[0,2,5,9,10]],w,h,3)
                or not _supported(mask,xy[[0,2,5,9,10]]) or nose[1] < .25*length):
            return None
        guard = max(guard,float(max(xy[[9,10],1]))+.10*length)
    if guard >= top[1]+.10*length:
        return None
    return top, bottom, length, width, hip_width, component, guard


def _forearms(xy, quality, mask, width):
    """Keep a visible hand or forearm crossing the body anchored in place."""
    h, w = mask.shape
    segments = []
    for side in (0, 1):
        elbow, wrist = 13+side, 15+side
        if (min(quality[[elbow, wrist]]) < .75
                or not _inside(xy[[elbow, wrist]], w, h, 2)
                or not _supported(mask, xy[[elbow, wrist]])):
            continue
        a, b = xy[[elbow, wrist]]
        direction = b-a
        length = float(np.linalg.norm(direction))
        if .16*width < length < 1.5*width:
            # Continue beyond the wrist to include a grasping hand. Do not
            # rely on a precise fingertip when small fingers are occluded.
            segments.append((a, direction, length))
    return segments


@dataclass(frozen=True)
class _BodyState:
    """Small history owned by one clip's tracker. No source frames or mattes."""
    key: tuple
    colors: np.ndarray
    anchors: np.ndarray
    torso: np.ndarray
    legs: np.ndarray | None
    length: float
    amount: float
    leg_amount: float


def _stable_pose(rgb, key, previous, xy, quality, mask, face, shape, end, amount, leg_amount):
    """Smooth joint jitter relative to observed motion, never old image pixels."""
    top, bottom, length, width, _, component, guard = shape
    h, w = rgb.shape[:2]
    # Retain only coarse colour statistics to detect cuts even when two
    # people occupy similar screen coordinates. No temporal mask blending.
    def signature(image):
        step = max(1, min(image.shape[0] // 64, image.shape[1] // 64))
        src = image[::step, ::step] if step > 1 else image
        return cv2.resize(cv2.resize(src,(64,48)),(8,6),interpolation=cv2.INTER_AREA)

    # Compare both scene and clothing. A cut can replace a small subject
    # in front of an unchanged wall with very little global colour change.
    x0, x1 = int(min(top[0],bottom[0])-.18*width), int(max(top[0],bottom[0])+.18*width)
    y0, y1 = int(top[1]+.1*length), int(bottom[1]-.1*length)
    colors = np.stack((signature(rgb),signature(rgb[y0:y1,max(0,x0):x1])))
    mass = cv2.moments(component.view(np.uint8), binaryImage=True)
    center = ((mass['m10']/mass['m00']+.5)*w/component.shape[1],
              (mass['m01']/mass['m00']+.5)*h/component.shape[0])
    anchors = np.array(((face.cx, face.cy), (top+bottom)*.5, center), np.float32)
    current = _BodyState(key, colors, anchors, xy[_TORSO], xy[_LEGS] if end is not None else None,
                         length, amount, leg_amount)
    raw = xy, shape, end, current
    if (previous is None or previous.key != key
            or abs(previous.length-length) > length*.15
            or np.max(np.abs(colors-previous.colors).mean(axis=(1,2))) > .16):
        return raw
    motion = anchors-previous.anchors
    # A rigid translation shared by face, torso and silhouette should pass
    # immediately. An isolated detector wobble should not move the warp.
    shift = np.median(motion, axis=0)
    if (np.linalg.norm(shift) > length*.32
            or np.max(np.linalg.norm(motion-shift, axis=1)) > length*.16):
        return raw
    residual = previous.torso+shift-current.torso
    distance = np.linalg.norm(residual, axis=1)
    if distance.max() > length*.18:
        return raw
    candidate = xy.copy()
    candidate[_TORSO] += residual * (.65*_ramp(1.-distance/(length*.15)))[:, None]
    corrected = _geometry(candidate, quality, mask, face)
    if corrected is None:
        return raw
    # Use the more protective current-frame chin and ankle limits. Forearms,
    # confidence gates and the hard matte boundary are always live.
    corrected = (*corrected[:-1], max(guard, corrected[-1]))
    if end is not None:
        if previous.legs is not None:
            delta = previous.legs+shift-current.legs
            distance = np.linalg.norm(delta, axis=1)
            if distance.max() > length*.22:
                return raw
            candidate[_LEGS] += delta * (.60*_ramp(1.-distance/(length*.16)))[:, None]
        checked = _leg_values(candidate, quality, mask, corrected[2], corrected[3])
        if checked is None:
            return raw
        end = min(end, checked)
        # Dampen only rising confidence. Never retain more correction than
        # the current frame permits, or coast over a lost joint.
        if previous.legs is not None:
            leg_amount = min(leg_amount, .55*previous.leg_amount+.45*leg_amount)
    amount = min(amount, .55*previous.amount+.45*amount)
    state = _BodyState(key, colors, anchors, candidate[_TORSO],
                       candidate[_LEGS] if end is not None else None, length, amount, leg_amount)
    return candidate, corrected, end, state


def apply_body(rgb, settings, faces, tracker=None):
    """Return float32 RGB. Only sequential callers pass a clip-local tracker."""
    previous = None
    if tracker is not None:
        previous = getattr(tracker, '_cutcat_body', None)
        # Every early exit, including model failure or multiple people,
        # invalidates history without touching any existing face state.
        tracker._cutcat_body = None
    rgb = np.asarray(rgb,dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1]!=3:
        raise ValueError('apply_body expects an (H, W, 3) RGB array')
    h,w = rgb.shape[:2]
    master = float(settings.master_strength)
    values = tuple(float(getattr(settings,k,0.)) for k in _FIELDS)
    faces = tuple(faces) if faces is not None else ()
    if (not settings.enabled or not 0. < master <= 1. or not any(values)
            or not all(0. <= v <= 1. for v in values) or len(faces)>1
            or min(h,w)<32 or max(h,w)>=32767):
        return rgb
    face = faces[0] if faces else None
    if (getattr(settings,'distinguish_faces',True) and getattr(settings,'target_face_index',-1)>=0
            and (face is None or face.index!=settings.target_face_index)):
        return rgb
    try:
        pose = portrait_models.estimate_pose(rgb,with_visibility=True)
    except (ValueError, OSError, cv2.error):
        # An absent or incompatible optional model must never trigger a
        # geometric guess. Other independently enabled edits can continue.
        return rgb
    if pose is None:
        return rgb
    xy,mask,quality = pose
    if (xy.shape!=(33,2) or mask.shape!=(h,w) or quality.shape!=(33,)
            or not np.isfinite(xy).all() or not np.isfinite(quality).all()
            or min(quality)<0. or max(quality)>1.):
        return rgb
    # NumPy min/max propagate NaN and +/-inf, avoiding an extra 4K isfinite pass.
    mask_min, mask_max = float(mask.min()), float(mask.max())
    if not (0. <= mask_min and mask_max <= 1.):
        return rgb
    shape = _geometry(xy,quality,mask,face)
    if shape is None:
        return rgb
    top,bottom,length,width,hip_width,component,guard = shape
    # Taper marginal detections to zero instead of snapping to full strength
    # when a single joint moves just above the reliability threshold.
    confidence = float(_ramp((min(quality[[0,*_TORSO]])-.72)/.15))
    end = _leg_values(xy,quality,mask,length,width) if values[1] else None
    leg_factor = float(_ramp((min(quality[_LEGS])-.60)/.11)) if end is not None else 0.
    state = None
    if tracker is not None and face is not None and confidence:
        key = h,w,face.index,values,master
        xy,shape,end,state = _stable_pose(rgb,key,previous,xy,quality,mask,face,shape,end,
                                          confidence,leg_factor)
        top,bottom,length,width,hip_width,component,guard = shape
        confidence,leg_factor = state.amount,state.leg_amount
    slim,legs,shoulder,neck = (v*master*confidence for v in values)
    legs *= leg_factor
    neck_room = float(top[1])-guard
    if neck_room < .04*length:
        neck = shoulder = 0.
    if not (slim or neck or shoulder or end is not None):
        return rgb
    # Work in short strips so larger frames never allocate full-canvas
    # coordinate grids. Source RGB is immutable throughout the pass.
    x0 = max(0,math.floor(min(top[0],bottom[0])-width))
    x1 = min(w,math.ceil(max(top[0],bottom[0])+width))
    y0 = math.ceil(guard)
    y1 = min(h,math.ceil(end if end is not None else bottom[1]+.20*length))
    if end is not None:
        x0 = min(x0,max(0,math.floor(min(xy[_LEGS,0])-.45*width)))
        x1 = max(x1,min(w,math.ceil(max(xy[_LEGS,0])+.45*width)))
    # Restrict strip work to the active silhouette component's horizontal & vertical
    # extent (outside `component`, gate is strictly zero so pixels stay untouched).
    comp_rows, comp_cols = np.nonzero(component)
    if comp_rows.size == 0:
        if tracker is not None:
            tracker._cutcat_body = state
        return rgb
    ch, cw = component.shape
    cx0 = max(0, math.floor(int(comp_cols.min()) * w / cw) - 2)
    cx1 = min(w, math.ceil((int(comp_cols.max()) + 1) * w / cw) + 2)
    cy0 = max(0, math.floor(int(comp_rows.min()) * h / ch) - 2)
    cy1 = min(h, math.ceil((int(comp_rows.max()) + 1) * h / ch) + 2)
    x0 = max(x0, cx0)
    x1 = min(x1, cx1)
    y0 = max(y0, cy0)
    y1 = min(y1, cy1)
    if x1 <= x0 or y1 <= y0:
        if tracker is not None:
            tracker._cutcat_body = state
        return rgb
    arms = _forearms(xy, quality, mask, width)
    result = rgb.copy()
    strip_w = x1 - x0
    x_full = np.arange(x0,x1,dtype=np.float32)[None,:]
    use_coarse_warp = strip_w > 384
    if use_coarse_warp:
        gw = (strip_w + 1) // 2
        x_grid = (x0 + (np.arange(gw, dtype=np.float32) + np.float32(.5)) * np.float32(strip_w / gw) - np.float32(.5))[None, :]
    else:
        x_grid = x_full
    cols = np.arange(x0,x1)*component.shape[1]//w
    inv_width = np.float32(1. / width)
    inv_length = np.float32(1. / length)
    slim_denom = np.float32(1. / max(hip_width, width * .72))
    for first in range(y0,y1,_BLOCK_ROWS):
        last = min(first+_BLOCK_ROWS,y1)
        strip_h = last - first
        gate = mask[first:last,x0:x1] - np.float32(.50)
        gate *= np.float32(1./.40)
        _ramp_inplace(gate)
        rows = np.arange(first,last)*ch//h
        gate *= component[rows][:,cols]
        if not np.any(gate > 0.):
            continue
        y_full = np.arange(first,last,dtype=np.float32)[:,None]
        for anchor, delta, arm in arms:
            px, py = x_full-anchor[0], y_full-anchor[1]
            fraction = np.clip((px*delta[0]+py*delta[1])/(arm*arm),0.,1.+.19*width/arm)
            d2 = (px-fraction*delta[0])**2 + (py-fraction*delta[1])**2
            gate *= _ramp((d2*(inv_width*inv_width)-.09**2)/(.23**2-.09**2))
        if not np.any(gate > 0.):
            continue
        if use_coarse_warp and strip_h >= 16:
            gh = (strip_h + 1) // 2
            y = (first + (np.arange(gh, dtype=np.float32) + np.float32(.5)) * np.float32(strip_h / gh) - np.float32(.5))[:, None]
        else:
            y = y_full
        t = (y-top[1])*inv_length
        center = top[0]+np.clip(t,0.,1.)*(bottom[0]-top[0])
        axis = x_grid-center
        dx = np.zeros_like(axis)
        dy = np.zeros_like(axis)
        if slim:
            # Narrow from just under the armpits through both hips.
            profile = _ramp((t-.09)/.43)*_ramp((1.20-t)/.46)
            reach = _ramp((.72-np.abs(axis)*slim_denom)/.24)
            dx += np.float32(.105*slim)*axis*profile*reach
        if shoulder or neck:
            # Move the collar down to lengthen the neck. Lift both lateral
            # shoulders relative to the collar to soften their outer slope.
            side = np.abs(axis)*inv_width
            upper = _ramp((y-guard)/neck_room)
            if neck:
                dy -= np.float32(neck*min(.065*length,.36*neck_room))*upper*_ramp((.53-t)/.43)*_ramp((.74-side)/.34)
            if shoulder:
                dy += np.float32(shoulder*.053*length)*upper*_ramp((.32-t)/.30)*_ramp((side-.14)/.26)*_ramp((.85-side)/.27)
        if end is not None:
            # Both ankle contacts and the head are anchors. Raising the hip
            # and knee by different amounts lengthens the visible leg.
            span = end-bottom[1]
            lower = _ramp((t-.36)/.65)*_ramp((end-y)/span)
            distance = np.full_like(axis,np.inf)
            for side_index in (0,1):
                chain = xy[[23+side_index,25+side_index,27+side_index]]
                line = np.interp(y[:,0],chain[:,1],chain[:,0]).astype(np.float32)
                np.minimum(distance,np.abs(x_grid-line[:,None]),out=distance)
            extent = _ramp((.47-distance*inv_width)/.21)
            dy += np.float32(legs*min(.058*span,.092*length))*lower*extent
        if use_coarse_warp:
            dx = cv2.resize(dx, (strip_w, strip_h), interpolation=cv2.INTER_LINEAR)
            dy = cv2.resize(dy, (strip_w, strip_h), interpolation=cv2.INTER_LINEAR)
        # Feather the displacement, not a blend of displaced and original
        # images. This avoids duplicating fine patterns on fabric.
        dx *= gate
        dy *= gate
        map_x = x_full + dx
        map_y = np.maximum(y_full + dy, np.float32(y0))
        moved = cv2.remap(rgb,map_x,map_y,
                          cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        np.copyto(result[first:last,x0:x1],moved,where=(gate>0.)[...,None])
    if tracker is not None:
        tracker._cutcat_body = state
    return result
