"""Bounded CutCat tool contracts: these are not executable model-supplied names."""
from dataclasses import dataclass, field
import json

from .movie_model_plan import MAX_VISUAL_SAMPLES, _object_no_duplicates, reviewed_sample_map

_EMPTY = {'type':'object','properties':{},'additionalProperties':False}
_CREATE = {
    'type':'object','additionalProperties':False,
    'properties':{
        'segments':{'type':'array','items':{'type':'integer','minimum':1},'minItems':1,
                    'description':'候选镜头编号，按时间线播放顺序排列，不重复。'},
        'seconds':{'type':'integer','minimum':1,'maximum':3600,'description':'AI 根据素材节奏自主决定的目标时长（秒），不限制 30 秒。'},
        'orientation':{'type':'string','enum':['keep','portrait','landscape'],'description':'保留画幅、竖屏或横屏。'},
        'captions':{'type':'boolean','description':'是否保留候选对白为字幕；画面流程必须为 false。'},
    },
    'required':['segments','seconds','orientation','captions'],
}
_PACED = {**_CREATE,
    'properties': {**_CREATE['properties'],
                   'pace': {'type':'string','enum':['build','steady','relax']}},
    'required': [*_CREATE['required'],'pace'],
}
ROUTE_TOOLS = (
    ('plan_visual_edit','按画面、情绪、动作、构图或镜头叙事进行剪辑。',_EMPTY),
    ('plan_music_edit','当用户要求用素材内音乐或所选音乐自动卡点、踩点或按音乐节拍切镜。这个工具在本机分析真实拍点，按画面选镜头后同步音乐。不要用于仅提到叙事节奏或要求保留原声。',_EMPTY),
    ('plan_spoken_edit','仅用于用户明确要求按对白、访谈或口播内容选段。',_EMPTY),
    ('unsupported_edit','要求不明确，或当前工具无法完成。不要擅自变成口播。',_EMPTY),
)
DRAFT_TOOLS = (
    ('create_edit_draft','只从所给候选编号里选择镜头并生成可编辑草稿，不能创建素材或写文件。',_CREATE),
    ('unsupported_edit','找不到符合要求的候选镜头，或不能执行指定效果。',_EMPTY),
)


@dataclass(frozen=True, repr=False)
class MovieToolSpec:
    stage: str
    context: str = field(default='',repr=False)

    @property
    def definitions(self):
        if self.stage == 'route':
            return ROUTE_TOOLS
        if self.stage == 'visual':
            context = json.loads(self.context or '{}')
            tools = (('create_paced_edit_draft',
                      '按镜头情绪顺序剪辑。build 逐步加快；steady 均衡；relax 逐步放慢。', _PACED),
                     *DRAFT_TOOLS) if 'pacing' in context else DRAFT_TOOLS
            if 'rhythm_evidence' in context:
                hint = (' 可参考音频实测起音和乐段能量的时间采样选择镜头。'
                        '同镜头两张取样图的平均色差仅表示画面变化，不能据此断定情绪或动作峰值。')
                tools = tuple((name, desc + hint if name != 'unsupported_edit' else desc, schema)
                              for name, desc, schema in tools)
            if _reviewed(context):
                return tuple((name, desc, {**schema, 'properties': {**schema['properties'],
                    'anchor_frames': {'type': 'array', 'minItems': 1, 'maxItems': MAX_VISUAL_SAMPLES,
                        'items': {'type': 'integer', 'minimum': -1},
                        'description': '可省略。与 segments 顺序逐一对应，填写该镜头已提供的取样帧号；-1 表示默认居中。'},
                    }}) if name != 'unsupported_edit' else (name, desc, schema)
                    for name, desc, schema in tools)
            return tools
        if self.stage == 'speech':
            return DRAFT_TOOLS
        raise ValueError('invalid tool stage')


def _reviewed(context):
    return reviewed_sample_map(context.get('candidates'), context.get('sample_frames'),
                               context.get('images_per_candidate'))


def movie_tool_spec(prompt, stage, *, local_rhythm=False):
    """Use only the app-generated candidate metadata, not the old prose or request wrapper."""
    data = json.loads(prompt.rpartition('\n')[2],object_pairs_hook=_object_no_duplicates)
    keys = ('fps','candidates','music_sync','music_shot_limits','pacing','images_per_candidate','sample_frames') if stage=='visual' else ('fps','transcript','sampled_source_frame_ranges','automatic')
    context = {key:data[key] for key in keys if key in data}
    if stage=='visual':
        context.setdefault('images_per_candidate',2)
        context['candidate_fields'] = ['id','source','start_frame','end_frame_exclusive']
    else:
        context['transcript_fields'] = ['id','source','start_frame','end_frame_exclusive','text']
    if local_rhythm:
        # Opt-in only for the explicitly reviewed loopback picture workflow.
        from .movie_rhythm_evidence import validate_context
        if local_rhythm is not True or stage != 'visual':
            raise ValueError()
        context['rhythm_evidence'] = data.get('rhythm_evidence')
        validate_context(context)
    return MovieToolSpec(stage,json.dumps(context,ensure_ascii=False,separators=(',',':')))


def normalize_tool_result(spec, calls):
    if len(calls)!=1:
        raise ValueError('expected exactly one tool')
    name,args = calls[0]
    schema = next((schema for tool_name, _, schema in spec.definitions if tool_name == name), None)
    if schema is None:
        raise ValueError('unavailable tool')
    if isinstance(args,str):
        if len(args)>4096:
            raise ValueError('arguments too large')
        args = json.loads(args,object_pairs_hook=_object_no_duplicates)
    if not isinstance(args,dict):
        raise ValueError('missing tool arguments')
    if spec.stage == 'route':
        if args:
            raise ValueError('unexpected routing parameters')
        return json.dumps({'route': {'plan_visual_edit':'visual','plan_spoken_edit':'speech','plan_music_edit':'music',
                                     'unsupported_edit':'unsupported'}[name]},separators=(',',':'))
    if name == 'unsupported_edit':
        if args:
            raise ValueError('unexpected refusal parameters')
        return '{"unsupported":true}'
    fields = set(schema['required'])
    if ('anchor_frames' in schema['properties'] and 'anchor_frames' in args):
        fields.add('anchor_frames')
    if set(args) != fields or ('pace' in args and args['pace'] not in ('build','steady','relax')):
        raise ValueError('unexpected draft parameters')
    # A model cannot introduce keys, filenames or actions. Timeline validation
    # checks durations, ids and ranges again from the captured project.
    segments=args['segments']
    if (not isinstance(segments,list) or not 1<=len(segments)<=120
        or any(type(n) is not int or not 1<=n<=120 for n in segments)
        or len(set(segments))!=len(segments)
        or type(args['seconds']) is not int or not 1<=args['seconds']<=3600
        or args['orientation'] not in ('keep','portrait','landscape')
        or type(args['captions']) is not bool or (spec.stage=='visual' and args['captions'])):
        raise ValueError('invalid draft parameters')
    if 'anchor_frames' in args:
        anchors = args['anchor_frames']
        reviewed = _reviewed(json.loads(spec.context))
        if (not isinstance(anchors, list) or len(anchors) != len(segments)
                or len(anchors) > MAX_VISUAL_SAMPLES
                or any(number not in reviewed or type(frame) is not int
                       or (frame != -1 and frame not in reviewed[number])
                       for number, frame in zip(segments, anchors))):
            raise ValueError('invalid draft parameters')
    return json.dumps(args,separators=(',',':'))
