import numpy as np
from lumen.model import Editor, Project, ClipEffect
from lumen.clip_motion import ClipMotionKeyframe as Key
from lumen.media import ffmpeg_binary, probe
from lumen import media_process
from lumen.render import RenderEngine
from lumen.final_frame_preview import capture_final_frame_preview


def test_fx_mix_keys_round_trip_trim_and_split():
    ed=Editor()
    fx=ed.add_effect_clip([ClipEffect('fx','negative',1)],start=2,duration=30)
    keys=[Key(0,opacity=0),Key(20,opacity=1)]
    ed.update_effect_clip(fx.id,mix_keys=keys)
    assert Project.from_dict(ed.project.to_dict()).effect_clips[0].mix_keys==keys
    ed.trim_effect_clip(fx.id,'left',3)
    assert [k.frame for k in fx.mix_keys]==[-3,17]
    left,right=ed.split_effect_clip(fx.id,10)
    assert [k.frame for k in right.mix_keys]==[-8,12]
    ed.undo()
    ed.undo()
    assert ed.project.effect_clips[0].mix_keys==keys


def test_fx_mix_real_program_and_still_on_same_local_frame(tmp_path):
    src=tmp_path/'red.mp4'
    base=[ffmpeg_binary(),'-nostdin','-v','error']
    media_process.run([*base,'-f','lavfi','-i','color=c=red:s=96x64:r=6:d=2','-c:v','libx264',
                       '-pix_fmt','yuv420p',str(src)],check=True,timeout=30)
    m=probe(src)
    ed=Editor(Project(media=[m],width=96,height=64,fps_num=6))
    ed.add_clip(m.id,0)
    fx=ed.add_effect_clip([ClipEffect('fx','negative',1)],start=2,duration=8)
    ed.update_effect_clip(fx.id,mix_keys=[Key(0,opacity=0),Key(6,opacity=1)])
    engine=RenderEngine()
    try:
        out=engine.render(ed.project,tmp_path/'clip.mp4')
    finally:
        engine.close()
    b=media_process.run([*base,'-i',str(out),'-pix_fmt','rgb24','-f','rawvideo','pipe:1'],
                        capture_output=True,check=True,timeout=30)
    rgb=np.frombuffer(b.stdout,np.uint8).reshape(12,64,96,3).mean((1,2))
    assert rgb[2,0]>230 and rgb[8,0]<22 and rgb[11,0]>230
    assert 90<rgb[5,0]<165
    snapshot=capture_final_frame_preview(ed.project,5)
    mean=np.frombuffer(snapshot.rgb_bytes,np.uint8).reshape(-1,3).mean(0)
    np.testing.assert_allclose(mean,rgb[5],atol=9)
