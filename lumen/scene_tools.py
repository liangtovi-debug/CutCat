"""Bounded MCP motion and storyboard tools. No file paths or executable inputs."""
from .clip_motion import ClipMotionKeyframe, MOTION_FIELD_BOUNDS, validate_motion_keyframes
from .motion_plan import BrandKit, Storyboard, Shot, MAX_SHOTS, board_draft, EASINGS

_KEY_PROPERTIES = {
    'frame':{'type':'integer','minimum':0},
    **{name:{'type':'number','minimum':lo,'maximum':hi}
       for name,(lo,hi) in MOTION_FIELD_BOUNDS.items()},
    'interpolation':{'type':'string','description':'linear, hold, ease_in, ease_out, ease_in_out or bezier(x1,y1,x2,y2)'},
}


def _array(properties, required, limit):
    return {'type':'array','minItems':1,'maxItems':limit,'items':{
        'type':'object','properties':properties,'required':required,'additionalProperties':False}}


def _tool(name, description, properties, required):
    return dict(name=name,description=description,inputSchema={
        'type':'object','properties':properties,'required':required,'additionalProperties':False})


TOOLS = [
    _tool('set_layer_motion',
          'Replace motion keys on a video clip. Local frame numbers; absolute pixel offsets, scale and opacity. One undo.',
          {'clip_id':{'type':'string'},'keys':_array(_KEY_PROPERTIES,['frame','x','y','scale','opacity'],128)},
          ['clip_id','keys']),
    _tool('set_effect_mix',
          'Animate the mix of one existing FX track clip. Opacity 0 bypasses the layer and 1 applies it fully.',
          {'effect_clip_id':{'type':'string'},'keys':_array({k:_KEY_PROPERTIES[k] for k in ('frame','opacity','interpolation')},['frame','opacity'],128)},
          ['effect_clip_id','keys']),
    _tool('create_storyboard_draft',
          'Create a separate editable storyboard from one source clip. Frames are local, first inclusive and end exclusive. Does not replace the source project.',
          {'clip_id':{'type':'string'},'shots':_array({
              'first':{'type':'integer','minimum':0},'end':{'type':'integer','minimum':1},
              'title':{'type':'string','maxLength':160},'easing':{'type':'string','enum':list(EASINGS)}
          },['first','end','title'],MAX_SHOTS),
           'brand':{'type':'object','additionalProperties':False,'properties':{
               key:{'type':'string'} for key in ('name','accent','text','background')}}},
          ['clip_id','shots']),
]


def dispatch(handler, name, args):
    editor = handler._editor()
    project = editor.project
    from .cutcat_agent import _validate_argument
    schema=next(t['inputSchema'] for t in TOOLS if t['name']==name)
    _validate_argument(args,schema)
    if name=='set_effect_mix':
        layer=editor._effect_clip(args['effect_clip_id'])
    else:
        layer=editor._clip(args['clip_id'])
        if not project.is_video_track(layer.track):
            raise ValueError('Select a video clip.')
    if name=='create_storyboard_draft':
        board=Storyboard(project.fps_num,project.fps_den,BrandKit(**args.get('brand',{})),
                         tuple(Shot(**s) for s in args['shots']))
        draft=board_draft(project,layer,board)
        if handler._window is None or not hasattr(handler._window,'_open_movie_draft'):
            raise ValueError('Open the editor to create a draft.')
        handler._window._open_movie_draft(draft,label='Storyboard draft')
        return {'ok':True,'opened_new_tab':True,'shots':len(draft.clips),'frames':draft.duration_frames}
    keys=[ClipMotionKeyframe(**k) for k in args['keys']]
    validate_motion_keyframes(keys)
    if any(k.frame>=layer.duration for k in keys):
        raise ValueError('Motion key is outside the selected layer.')
    if name=='set_effect_mix':
        editor.update_effect_clip(layer.id,mix_keys=keys)
    else:
        editor.update_clip(layer.id,motion_keyframes=keys)
    handler._notify()
    return {'ok':True,'layer_id':layer.id,'keys':len(keys)}
