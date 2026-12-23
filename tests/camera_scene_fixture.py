"""Synthetic geometry QA with known intrinsics, baseline and noise."""
from __future__ import annotations


import cv2 as cv
import numpy as np

from lumen.camera_tracking import Plane, Pose, Unreliable, composite, solve

W,H=960,540
K=np.array([[760.,0,W/2],[0,760.,H/2],[0,0,1.]])
N=7


def scene(seed, flat=False):
    rng = np.random.default_rng(seed)
    patches = []
    for y in range(6):
        for x in range(10):
            uv = np.array([x*93 + 57, y*86 + 53]) + rng.integers(-5,6,2)
            z = 6.0 if flat else rng.uniform(3.5,10.5)
            uv_corners = uv + np.float32([[-36,-33],[36,-33],[36,33],[-36,33]])
            world = np.column_stack([uv_corners,np.ones(4)]) @ np.linalg.inv(K).T * z
            pattern = rng.integers(22,242,(30,33),np.uint8)
            image = cv.resize(pattern,(73,67), interpolation=cv.INTER_CUBIC)
            patches.append((z, world, image))
    return sorted(patches,key=lambda p:p[0],reverse=True)


def simulate(patches, baseline, i, seed):
    t = i/(N-1)
    R,_=cv.Rodrigues(np.array([.01*t,.048*t,-.013*t]))
    C=np.array([baseline*t, baseline*.09*np.sin(t*np.pi), baseline*.08*t])
    pose=Pose(R,-R@C)
    canvas=np.full((H,W),18,np.uint8)
    # Independent pinhole reference using OpenCV's calibrated projection.
    for _, world, tile in patches:
        coords,_=cv.projectPoints(world, R, pose.t, K, None)
        corners=coords.reshape(-1,2).astype(np.float32)
        x,y,w,h=cv.boundingRect(corners)
        source=np.float32([[0,0],[72,0],[72,66],[0,66]])
        matrix=cv.getPerspectiveTransform(source,corners-np.float32([x,y]))
        target=cv.warpPerspective(tile,matrix,(w,h))
        ix,iy=max(0,-x),max(0,-y)
        ox,oy=max(0,x),max(0,y)
        dx,dy=min(w-ix,W-ox),min(h-iy,H-oy)
        if dx>0 and dy>0:
            crop=target[iy:iy+dy,ix:ix+dx]
            area=canvas[oy:oy+dy,ox:ox+dx]
            area[crop>0]=crop[crop>0]
    rng=np.random.default_rng(seed*100+i)
    noisy=np.clip(canvas.astype(float)+rng.normal(0,1.5,canvas.shape),0,255).astype(np.uint8)
    return cv.cvtColor(noisy,cv.COLOR_GRAY2RGB), pose


def layer(color, slope, opacity):
    tex = np.zeros((120,160,4),np.float32)
    tex[:,:,:3] = np.array(color)
    tex[:,:,3] = opacity
    return Plane(np.float64([0,0,5.5]),np.float64([2.4,0,slope]),
                 np.float64([0,1.8,0]),tex)


def independent_reference(pose, layers):
    # Independent per-pixel world-space ray intersection for uniform-color
    # interiors. Check all front/back order and alpha combinations.
    bg=np.array([.08,.08,.08],np.float32)
    out=composite(np.broadcast_to(bg,(H,W,3)),layers,K,pose)
    deltas=[]
    both_orders=set()
    for y in range(170,380,11):
        for x in range(180,760,13):
            ray=pose.R.T@np.array([(x-W/2)/760,(y-H/2)/760,1])
            hits=[]
            boundary=False
            for index,l in enumerate(layers):
                depth,u,v=np.linalg.solve(np.column_stack([ray,-l.horizontal,-l.vertical]), l.center-pose.center())
                if abs(max(abs(u),abs(v))-.5)<.025:
                    boundary=True
                if depth>0 and max(abs(u),abs(v))<.5:
                    hits.append((depth,index))
            if boundary or (len(hits)==2 and abs(hits[0][0]-hits[1][0])<1e-6):
                continue
            expected=bg.copy()
            if len(hits)==2:
                both_orders.add(min(hits)[1])
            for _,idx in sorted(hits,reverse=True):
                color=layers[idx].rgba[0,0]
                expected=expected*(1-color[3])+color[:3]*color[3]
            deltas.append(float(np.max(np.abs(out[y,x]-expected))))
    assert both_orders=={0,1} and max(deltas)<1e-5
    return dict(validated_interior_pixels=len(deltas),both_depth_orders=True,
                max_rgb_error=max(deltas))


def textured_reprojection(pose, ref):
    # Perspective texture check on a solved camera, independently sampled
    # by intersecting rays from the ground-truth pinhole in world space.
    tile = layer([0,0,0],1.3,.8)
    tile.rgba[:,:,0] = np.linspace(0,1,tile.rgba.shape[1])
    tile.rgba[:,:,1] = np.linspace(0,1,tile.rgba.shape[0])[:,None]
    out=composite(np.zeros((H,W,3),np.float32),[tile],K,pose)
    errors=[]
    for y in range(120,410,9):
        for x in range(180,760,9):
            ray=ref.R.T@np.array([(x-W/2)/760,(y-H/2)/760,1])
            depth,u,v=np.linalg.solve(np.column_stack([ray,-tile.horizontal,-tile.vertical]),tile.center-ref.center())
            if depth>0 and max(abs(u),abs(v))<.45:
                expected=np.array([u+.5,v+.5,0.])*.8
                errors.append(np.max(np.abs(expected-out[y,x])))
    assert len(errors)>80 and np.max(errors)<.003
    return dict(interior_samples=len(errors), max_rgb_error=float(max(errors)))


def positive(seed):
    data=scene(seed)
    pairs=[simulate(data,.58,i,seed) for i in range(N)]
    frames,truth=zip(*pairs)
    baseline=float(np.linalg.norm(truth[-1].center()))
    result=solve(frames,K,baseline)
    plane = layer([1,0,0],1.3,.75)
    errors=[]
    for actual, ref in zip(result.poses,truth):
        angular=np.degrees(np.arccos(np.clip((np.trace(actual.R@ref.R.T)-1.)/2,-1,1)))
        delta=np.linalg.norm(actual.center()-ref.center())
        reference,_=cv.projectPoints(plane.corners(),ref.R,ref.t,K,None)
        projected=np.linalg.norm(actual.project(plane.corners(),K)-reference.reshape(-1,2),axis=1)
        errors.append([float(angular),float(delta),float(projected.max())])
    angle, center, corner=np.max(errors,axis=0)
    assert angle < .1 and center < .01 and corner < 1., errors
    return dict(seed=seed,baseline_m=baseline,rotation_max_deg=float(angle),
                center_max_m=float(center),corner_max_px=float(corner),
                per_frame_deg_m_px=errors,quality=result.diagnostics,
                textured_quad=textured_reprojection(result.poses[-1],truth[-1]))


def negatives():
    tests={}
    for label,offset,flat in [('rotation',0.,False),('subpixel',.001,False),('flat_scene',.58,True),
                              ('weak_parallax',.10,False),('unrelated',.58,False),
                              ('missing_middle',.58,False)]:
        base=scene(23,flat)
        a=simulate(base,offset,0,23)[0]
        b=simulate(scene(41) if label=='unrelated' else base,offset,N-1,23)[0]
        frames=[a,b]
        if label=='missing_middle':
            frames.insert(1,np.zeros_like(a))
        try:
            solve(frames,K)
        except Unreliable as exc:
            tests[label]=dict(reason=exc.reason,**exc.data)
        else:
            raise AssertionError(f'Unsafe acceptance: {label}')
    return tests
