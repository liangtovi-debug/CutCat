"""Offline package checks for the late beta features, using only generated media."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from threading import Event


def verify_beta5(folder, source):
    import numpy as np
    from . import media_process
    from .audio_media_import import prepare_audio_media
    from .cutcat_agent import CutCatAgent
    from .final_frame_preview import capture_final_frame_preview
    from .foreground_matting import portrait_matte_rgb_u8
    from .mcp_server import CutCatMCPHandler
    from .media import ffmpeg_binary, probe
    from .model import Editor, Project, ClipEffect
    from .proxy_media import ProxyMediaStore
    from .render import RenderEngine
    from .source_playback import capture_crisp_still_frame, capture_scrub_frame

    def require(condition, error):
        if not condition:
            raise RuntimeError(error)
    result={}
    scratch=Path(folder)/'beta5'
    scratch.mkdir()
    original=probe(source)
    audio,kind=prepare_audio_media(str(source),scratch/'audio',Event())
    require(kind=='video-extracted' and not audio.has_video and audio.has_audio,'Video audio extraction failed')
    result['extracted_audio_seconds']=audio.duration
    store=ProxyMediaStore(scratch/'proxies')
    record=store.generate(source,width=320,height=180)
    require(store.resolve(source)==Path(record.proxy) and record.width==320,'Proxy round-trip failed')
    result['proxy_width']=record.width
    editor=Editor(Project(width=320,height=180,fps_num=24,media=[original]))
    clip=editor.add_clip(original.id,0)
    editor.update_clip(clip.id,duration=8)
    p=editor.project
    before=deepcopy(p)
    editor.update_clip(clip.id,audio_preset='robot')
    require(editor.undo() and editor.project==before,'Audio preset undo failed')
    p=editor.project
    base=np.frombuffer(capture_scrub_frame(p,0)[2],np.uint8).astype(float)
    editor.add_effect_clip([ClipEffect('negative','negative',1)],start=0,duration=8)
    engine=RenderEngine(timeout=90)
    try:
        out = engine.render(p,scratch/'fx.mp4')
    finally:
        engine.close()
    exported = media_process.run([ffmpeg_binary(),'-nostdin','-v','error','-i',str(out),'-frames:v','1',
                                  '-pix_fmt','rgb24','-f','rawvideo','pipe:1'],capture_output=True,check=True,timeout=30)
    rgb=np.frombuffer(exported.stdout,np.uint8).astype(float)
    require(np.mean(abs(rgb-base))>20,'FX layer did not change the test image')
    result['export_mae']={}
    for mode, raw in [('scrub',capture_scrub_frame(p,0)[2]),
                      ('paused',capture_crisp_still_frame(p,0)[2]),
                      ('final',capture_final_frame_preview(p,0).rgb_bytes)]:
        error=float(np.abs(np.frombuffer(raw,np.uint8)-rgb).mean())
        require(error<10, f'FX preview mismatch in {mode}')
        result['export_mae'][mode]=error
    alpha=portrait_matte_rgb_u8(rgb.reshape(180,320,3).astype(np.uint8))
    require(alpha.shape==(180,320) and np.isfinite(alpha).all() and alpha.min()>=0 and alpha.max()<=1,
            'MODNet did not produce a valid alpha plane')
    result['modnet_inference']=True
    from .matte_refine import defaults, make_stroke, local_settings, refine_alpha
    brush=make_stroke(clip,0,1,True,.07,[[.5,.5]])
    correction=local_settings(dict(defaults(),strokes=[brush]),clip)
    clear=np.zeros_like(alpha,dtype=np.float32)
    require(refine_alpha(clear,correction,0)[90,160]>.99 and not refine_alpha(clear,correction,1).any(),
            'Single-frame portrait correction did not respect its range')
    result['matte_correction']=True
    from .web_delivery import export_web
    from .camera_scene import Plate, initial_scene, encode_scene, decode_scene
    plate=Plate.capture(np.stack([rgb.reshape(180,320,3).astype(np.uint8)]*2),p.fps,0)
    scene=initial_scene(plate)
    require(decode_scene(plate,encode_scene(plate,scene))==scene,'Camera sidecar round trip failed')
    result['camera_sidecar']=True
    handler=CutCatMCPHandler(lambda: editor)
    handler.call_tool('set_effect_mix',dict(effect_clip_id=p.effect_clips[0].id,
                      keys=[dict(frame=0,opacity=0),dict(frame=7,opacity=1)]))
    require(len(p.effect_clips[0].mix_keys)==2,'FX mix keys not stored')
    result['agent_mix_keys']=True
    player=export_web(p,scratch/'player.html')
    require('data:video/mp4;base64,' in player.read_text('utf8'),'Missing video from player')
    web=probe(export_web(p,scratch/'movie.webm'))
    require(web.has_audio and web.has_video, 'WebM missing media stream')
    result['web_player_and_webm']=True
    agent=CutCatAgent(handler)
    answer=agent.run_prompt('改成竖屏')
    require(answer.changed and editor.project.height>editor.project.width,'Offline edit command failed')
    result['offline_agent']=True
    import os
    if os.environ.get('CUTCAT_VERIFY_AUDIO_LINK') == '1':
        from .audio_link_smoke import verify_audio_link
        result['audio_link'] = verify_audio_link(scratch, source, audio.path)
    if os.environ.get('CUTCAT_VERIFY_LIVE') == '1':
        from .live_smoke import verify_live
        result['live'] = verify_live(scratch,original,
                                     require_dml=os.environ.get('CUTCAT_REQUIRE_DML')=='1')
    return result
