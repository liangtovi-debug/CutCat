"""Face-local, non-destructive portrait strokes. No source pixels in project files."""
from __future__ import annotations

import math
import numpy as np

TOOLS = ('repair', 'smooth', 'shine', 'lighten', 'teeth', 'protect')
MAX_STROKES = 48
MAX_POINTS = 384


def _number(value, low, high):
    return type(value) in (float,int) and low <= value <= high


def validate_strokes(strokes):
    if not isinstance(strokes,list) or len(strokes)>MAX_STROKES:
        raise ValueError('Invalid portrait brush strokes.')
    for stroke in strokes:
        if (not isinstance(stroke,dict) or set(stroke)-{'anchor'}!={'face','tool','radius','strength','points'}
                or type(stroke['face']) is not int or not 0<=stroke['face']<=15
                or stroke['tool'] not in TOOLS
                or not _number(stroke['radius'],.005,.25)
                or not _number(stroke['strength'],.01,1.)
                or not isinstance(stroke['points'],list) or not 1<=len(stroke['points'])<=MAX_POINTS):
            raise ValueError('Invalid portrait brush strokes.')
        if 'anchor' in stroke:
            box = stroke['anchor']
            if (not isinstance(box,list) or len(box)!=4
                    or not all(_number(v,-.5,1.5) for v in box[:2])
                    or not all(_number(v,.00001,2.) for v in box[2:])):
                raise ValueError('Invalid portrait brush anchor.')
        for point in stroke['points']:
            if (not isinstance(point,list) or len(point)!=2 or
                    not all(_number(v,-.85,.85) for v in point)):
                raise ValueError('Invalid portrait brush coordinates.')


def face_box(face, shape):
    h,w = shape[:2]
    return [round(v,7) for v in (face.cx/w,face.cy/h,face.w/w,face.h/h)]


def bind_strokes(strokes, faces, shape):
    """Resolve strokes against the annotated area before cropping or warping.

    A still detection and a continuous track need not use the same index.
    Only normalized geometry is persisted. Ignore unmatched or ambiguous
    locations instead of falling back to a different person's numeric slot.
    """
    result = []
    candidates = [(face.index,face_box(face,shape)) for face in faces]
    for stroke in strokes:
        if 'anchor' not in stroke:
            result.append(stroke)
            continue
        x,y,w,h = stroke['anchor']
        matches = []
        for index,(cx,cy,fw,fh) in candidates:
            if not (.6*w<=fw<=1.65*w and .6*h<=fh<=1.65*h):
                continue
            distance = math.hypot((cx-x)/w,(cy-y)/h)
            if distance<=.65:
                matches.append((distance,index))
        matches.sort()
        if not matches or (len(matches)>1 and matches[1][0]-matches[0][0]<.24):
            continue
        adjusted = dict(stroke,face=matches[0][1])
        del adjusted['anchor']
        result.append(adjusted)
    return result


def local_point(face, x, y):
    a = face.roll_rad
    c,s = math.cos(a),math.sin(a)
    u,v = x-face.cx,y-face.cy
    return [round((u*c+v*s)/face.w,6),round((-u*s+v*c)/face.h,6)]


def pixel_points(face, stroke):
    c,s=math.cos(face.roll_rad),math.sin(face.roll_rad)
    return [(face.cx+x*face.w*c-y*face.h*s,face.cy+x*face.w*s+y*face.h*c)
            for x,y in stroke['points']]


def enamel(rgb):
    """Conservative highlight gate to protect pink tongues and red lip edges."""
    r,g,b=rgb[...,0],rgb[...,1],rgb[...,2]
    neutral=np.clip((.135-np.maximum(r-g,0.))/ .105,0.,1.)
    light=np.clip((np.minimum(r,g)-.37)/.2,0.,1.)
    return neutral*light*np.clip((b-.22)/.22,0.,1.)


def _stamp(face,stroke,shape):
    import cv2
    radius=max(1,round(stroke['radius']*face.w))
    points=np.array(pixel_points(face,stroke),dtype=np.float32)
    border=2*radius+3
    x0,y0=np.floor(points.min(0)).astype(int)-border
    x1,y1=np.ceil(points.max(0)).astype(int)+border+1
    x0,y0,x1,y1=max(0,x0),max(0,y0),min(shape[1],x1),min(shape[0],y1)
    if x0>=x1 or y0>=y1:
        return None
    alpha=np.zeros((y1-y0,x1-x0),np.uint8)
    poly=np.rint(points-[x0,y0]).astype(np.int32)
    if len(poly)>1:
        cv2.polylines(alpha,[poly],False,255,max(1,round(1.5*radius)),cv2.LINE_AA)
    for point in (poly[0],poly[-1]):
        cv2.circle(alpha,tuple(point),max(1,round(.75*radius)),255,-1,cv2.LINE_AA)
    alpha=cv2.GaussianBlur(alpha,(0,0),max(.5,radius*.22))
    if stroke['tool']=='protect':
        # A tiny stroke must still restore the exact pixel under its centre.
        if len(poly)>1:
            cv2.polylines(alpha,[poly],False,255,1,cv2.LINE_8)
        else:
            cv2.circle(alpha,tuple(poly[0]),0,255,-1,cv2.LINE_8)
    return np.s_[y0:y1,x0:x1],alpha.astype(np.float32)/255.,radius


def _distance(face, x, y):
    """Squared radius of this person's rolled ellipse in image coordinates."""
    c,s = math.cos(face.roll_rad),math.sin(face.roll_rad)
    dx,dy = x-face.cx, y-face.cy
    return ((c*dx+s*dy)/(.5*face.w))**2 + ((-s*dx+c*dy)/(.5*face.h))**2


def _support(face, faces, roi, masks, tool):
    """A brush belongs to one face even if landmark masks are unions."""
    y = np.arange(roi[0].start,roi[0].stop,dtype=np.float32)[:,None]
    x = np.arange(roi[1].start,roi[1].stop,dtype=np.float32)[None,:]
    r2 = _distance(face,x,y)
    if tool=='protect':
        # The edge falloff is already in the brush stamp. An additional
        # face/skin confidence here would weaken a full-strength restore.
        support = (r2<1.).astype(np.float32)
    else:
        support = np.clip((1.-r2)/.26,0.,1.)
    for other in faces:
        if other.index != face.index and other.w >= 12 and other.h >= 12:
            # Ambiguous intersections have no single trustworthy owner.
            support[_distance(other,x,y)<=r2+.035]=0.
    if tool=='protect':
        return support
    for key in ('occlusion','glasses','hair','accessories'):
        if key in masks:
            support *= 1.-np.clip(2.*masks[key][roi],0.,1.)
    if tool=='teeth' and len(faces)>1:
        # A second mouth may appear in the shared inner_mouth channel.
        a,b = face.right_mouth,face.left_mouth
        span = max(6.,math.dist(a,b))
        dx,dy = x-.5*(a[0]+b[0]),y-.5*(a[1]+b[1])
        c,s = math.cos(face.roll_rad),math.sin(face.roll_rad)
        support[((c*dx+s*dy)/(.7*span))**2+((-s*dx+c*dy)/(.46*span))**2>=1.] = 0.
    return support


def _skin_support(rgb, support, skin, masks, roi):
    from .beauty_detail import _guard_occluders, _ramp
    import cv2
    protect = np.array(masks['protected'][roi],dtype=np.float32,copy=True)
    for key in ('eyes','brows','mouth','iris'):
        if key in masks:
            np.maximum(protect,masks[key][roi],out=protect)
    support *= skin[roi] * (1.-_ramp(protect,.18,.55))
    _guard_occluders(support,cv2.split(rgb))
    return support


def _repair(rgb, weight, alpha, radius):
    """Inpaint only the marked skin, never the surrounding exclusions."""
    import cv2
    h,w = weight.shape
    # Bound the dense solver on broad strokes. A thin line spanning a big
    # face needs more samples to avoid losing the selected core. The actual
    # alpha stencil and untouched pixels always keep their original size.
    scale = min(1., max(256./max(w,h), 4./radius))
    valid = weight>=.05
    inside = (alpha>alpha.max()*.23) & valid
    known = valid & ~inside
    if not inside.any() or not known.any():
        return None
    if scale < 1.:
        size = max(1,round(w*scale)),max(1,round(h*scale))
        mask = known.astype(np.float32)
        count = cv2.resize(mask,size,interpolation=cv2.INTER_AREA)
        mean = cv2.resize(rgb*mask[...,None],size,interpolation=cv2.INTER_AREA)
        samples = mean/np.maximum(count[...,None],1.e-6)
        core = cv2.resize(inside.astype(np.float32),size,interpolation=cv2.INTER_AREA)>.25
        known = (count>.25) & ~core
        if not core.any() or not known.any():
            return None
    else:
        core, samples = inside, rgb
    pixels = np.rint(samples*255).astype(np.uint8)
    if not np.all(known|core):
        # Pad inaccessible neighbours from the closest trusted skin. Making
        # all excluded pixels part of the hole would unnecessarily inpaint
        # most of the patch whenever the brush meets a facial boundary.
        _, labels = cv2.distanceTransformWithLabels(
            (~known).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        palette = np.zeros((known.size+1,3),dtype=np.uint8)
        palette[labels[known]]=pixels[known]
        pixels=palette[labels]
    fill = cv2.inpaint(pixels,core.astype(np.uint8),min(8,max(2,radius*scale*.5)),cv2.INPAINT_NS)
    repaired = fill.astype(np.float32)/255.
    if scale < 1.:
        repaired=cv2.resize(repaired,(w,h),interpolation=cv2.INTER_LINEAR)
    # A flat patch must not gain a quantization halo from the 8-bit solver.
    return np.where(inside[...,None] & (np.abs(repaired-rgb)>.5/255.),repaired,rgb)


def paint(original, current, strokes, faces, skin, masks, master, *, visible_faces=None):
    """Dabs use the tracked roll and face dimensions on every frame.

    Only selected faces are editable. Other visible faces still shield
    the overlap. A protection stroke restores the post-geometry source.
    """
    import cv2
    validate_strokes(strokes)
    visible = faces if visible_faces is None else visible_faces
    observed = {face.index for face in visible if 0.<face.score<=1.}
    index={face.index:face for face in faces if face.index in observed}
    result=current.copy()
    for stroke in sorted(strokes,key=lambda item:item['tool']=='protect'):
        face=index.get(stroke['face'])
        if face is None or face.w<12 or face.h<12 or not (0.<face.score<=1.):
            continue
        dab=_stamp(face,stroke,result.shape)
        if dab is None:
            continue
        roi,alpha,radius=dab
        rgb=result[roi]
        tool=stroke['tool']
        alpha*=stroke['strength']
        support = _support(face, visible, roi, masks, tool)
        if not np.any(support):
            continue
        if tool=='protect':
            # The protected difference already scales with master strength.
            alpha*=support
            target=original[roi]
        elif tool=='teeth':
            alpha*=master*support*masks['inner_mouth'][roi]*enamel(rgb)
            target=rgb+(1.-rgb)*np.float32([.18,.27,.52])
        else:
            weight = _skin_support(original[roi], support, skin, masks, roi)
            alpha*=master*weight
            if not np.any(alpha>.001):
                continue
            if tool=='repair':
                target=_repair(rgb,weight,alpha,radius)
                if target is None:
                    continue
            elif tool=='smooth':
                samples=rgb
                if np.any(weight<.05):
                    mask=(weight>=.05).astype(np.float32)
                    count=cv2.blur(mask,(7,7))
                    average=cv2.blur(rgb*mask[...,None],(7,7))/np.maximum(count[...,None],1.e-6)
                    samples=np.where(mask[...,None]>0,rgb,average)
                target=cv2.bilateralFilter(samples,7,.09,max(1.,radius*.4))
            elif tool=='shine':
                light=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
                sigma=max(1.,radius*.45)
                mass=cv2.GaussianBlur(weight,(0,0),sigma)
                basis=cv2.GaussianBlur(light*weight,(0,0),sigma)/np.maximum(mass,1.e-6)
                excess=np.maximum(0.,light-basis-.025)*np.clip((light-.52)*5.,0.,1.)
                target=rgb-excess[...,None]
            else:
                target=rgb+np.float32(.145)*(1.-rgb)
        rgb+=(target-rgb)*alpha[...,None]
        if tool=='protect':
            np.copyto(rgb,target,where=(alpha==1.)[...,None])
    return np.clip(result,0.,1.)
