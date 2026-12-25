"""Explicit, per-window image service. No model discovery, keys or fallback provider."""
from copy import deepcopy
import json
from pathlib import Path
import re
import unicodedata

from PySide6.QtWidgets import QCheckBox, QFormLayout, QLineEdit, QWidget
from .file_identity import is_plain_file, same_file_state
from .i18n import tr, tr_error
from .i18n_widgets import QLabel
from .movie_assembly import (MUSIC, STALE, UNSUPPORTED, apply_reviewed_draft, check_music_policy,
                             check_visual_request, check_visual_result)
from .movie_local_vision import LocalVisionSession, generate_local_visual_plan, validated_local_vision
from .movie_model_plan import MovieRequestUnsupported, _fingerprint, check_movie_inputs
from .movie_tools import movie_tool_spec
from .movie_visual_plan import build_visual_movie_with_timing, prepare_visual_movie
from .ui_rhythm import draft_ready, rhythm_context

VISION_DEFAULT = 'Choose pictures for an emotional montage. Set the length and pacing to suit the footage.'
LOCAL_SOURCE = 'Use self-contained local media files for local vision.'
PICK_TRACK = 'Select one separate audio file for beat editing. No soundtrack is chosen automatically.'
TRUST_NOTE = ('Only use a trusted image server. A loopback server can save or forward data. '
              'CutCat cannot verify offline operation. No API key is sent.')
DISCLOSURE = ('A random color chart is checked first. Then the server receives this request, '
              'sampled pictures including visible text, timing and tool rules. No videos, audio or '
              'file paths are attached. Canceling cannot recall data already sent.')
REPLACE = 'Replace this timeline in one edit'
LOCAL_HELP = 'Enter a trusted running server and its exact image model ID. Settings last only in this window.'
CHECKED = 'I trust this server with the request and reviewed images.'
RESULT = 'Visual draft from sampled images · {seconds}s. Review the cuts before exporting.'


def add_fields(window, choice, layout, notes, *, agent, replace):
    box = QWidget()
    form = QFormLayout(box)
    form.setContentsMargins(0, 0, 0, 0)
    help_text = QLabel(tr(LOCAL_HELP))
    help_text.setWordWrap(True)
    form.addRow(help_text)
    old = getattr(window, '_local_vision_session', None)
    url = QLineEdit(old.base_url if old else '')
    url.setObjectName('localVisionUrl')
    url.setPlaceholderText('http://127.0.0.1:8080/v1')
    model = QLineEdit(old.model if old else '')
    model.setObjectName('localVisionModel')
    form.addRow(tr('Loopback URL'), url)
    form.addRow(tr('Image model ID'), model)
    overwrite = QCheckBox(tr(REPLACE))
    overwrite.setObjectName('localVisionReplace')
    overwrite.setChecked(replace)
    overwrite.setEnabled(not agent)
    form.addRow(overwrite)
    layout.addWidget(box)

    def toggled():
        active = choice.currentData() == 'local_vision'
        box.setVisible(active)
        notes[3].setVisible(not active)
        notes[4].setVisible(not (active and overwrite.isChecked()))
    choice.currentIndexChanged.connect(toggled)
    overwrite.toggled.connect(toggled)
    toggled()
    return url, model, overwrite


def vision_context(w):
    return w._agent_context(), w._vision_epoch, w.movie_engine_choice.currentData(), rhythm_context(w)


def _files(project, ids):
    try:
        entries = {}
        for media in project.media:
            if media.id in ids:
                path = Path(media.path)
                if (not path.is_absolute() or media.path.startswith(('//', '\\\\'))
                        or not is_plain_file(info := path.lstat())):
                    raise ValueError(LOCAL_SOURCE)
                entries[media.id] = (path, info)
        if set(entries) != set(ids):
            raise ValueError(STALE)
        return entries
    except OSError:
        raise ValueError(LOCAL_SOURCE) from None


def _validate_request(w, request, ids, replace):
    from .ui_quick_movie import _explicit_speech
    if w.jobs or w.closing or not w._preview_tab_is_current():
        raise ValueError(STALE)
    if not request.strip() or len(request) > 420:
        raise ValueError('Enter a short editing request (1–420 characters).')
    if not 1 <= len(ids) <= 8:
        raise ValueError('For model editing, choose up to 8 videos.')
    if replace and (any(w.project.track_edit_locks) or w.project.muted_tracks or w.project.solo_track_id is not None):
        raise ValueError('Unlock all tracks and turn off track mute and solo before replacing the timeline.')
    text = unicodedata.normalize('NFKC', request).casefold()
    positive = re.sub(r'(?:不要|不需要|无需|不用|不是|别)\s*(?:口播|台词|语音|对白)|'
                      r'\b(?:no|without|not)\s+(?:speech|dialogue|talking)\b', ' ', text)
    if _explicit_speech(positive) or re.search(
            r'(?:创作|生成|制作|下载|搜索|寻找|编写)(?:一段|一首|背景|原创|新的)*'
            r'(?:音乐|配乐|歌曲|旋律)|\b(?:make|download|create|compose|generate|find) '
            r'(?:(?:a|new|original|background) )*(?:song|music|soundtrack)\b', text):
        raise ValueError(UNSUPPORTED)
    check_visual_request(text)
    sound = w._selected_movie_soundtrack(ids, quick=True)
    if sound and re.search(
            r'(?:保留|保持|混合|混入|叠加|不要关闭|不要去掉).{0,8}(?:环境声|现场声|同期声|原声|原音)|'
            r'(?:整首|整段|完整)(?:的)?(?:配乐|音乐|音轨|歌曲)|'
            r'\b(?:retain|keep|mix|preserve|include) (?:the )?(?:ambient|location|original|source|live) (?:audio|sound)|'
            r'\b(?:full|entire|whole) (?:song|music|track|soundtrack)\b', text):
        raise ValueError('Beat editing mutes video audio and uses a continuous track from the beginning up to the draft length.')
    policy = text if sound else re.sub(
        r'(?:不要|不加|不用|不需要|无需|无)\s*(?:加|用|添加|使用)?(?:背景|任何|额外)?(?:配乐|音乐|bgm)|'
        r'\b(?:no|without|do not add) (?:background )?(?:music|soundtrack|bgm)\b', ' ', text)
    check_music_policy(policy, sound)
    if MUSIC.search(policy) and not sound:
        raise ValueError(PICK_TRACK)
    return sound


class LocalVisionFlow:
    """Two guarded worker stages with an intervening, per-request image review."""
    def __init__(self, w, request, url, model, replace):
        self.window = w
        self.config = validated_local_vision(url, model)
        key = w.api_settings_session.api_key
        if key and any(key in field for field in (request, model, url)):
            raise ValueError('Remove the API key from your request.')
        self.ids = tuple(w._movie_media_ids())
        self.sound = _validate_request(w, request, self.ids, replace)
        self.rhythm_state = rhythm_context(w)
        self.rhythm = self.rhythm_state[0] if self.sound else None
        self.request, self.replace = request, replace
        self.source = deepcopy(w.project)
        selected = self.ids + ((self.sound,) if self.sound else ())
        self.rhythm_files = ()
        if self.rhythm:
            from .movie_rhythm import snapshot, CHANGED
            try:
                self.rhythm_files = snapshot(m for m in self.source.media if m.id in selected)
            except (ValueError, OSError):
                raise ValueError(tr(CHANGED)) from None
        self.files = _files(self.source, selected)
        self.generation = w._job_generation
        self.context = w._agent_context()
        self.invoker = w._mcp_invoker
        self.document = self._document(w)

    @staticmethod
    def _document(w):
        return (w.project_path, w.dirty, w.saved_project_fingerprint, w.recovery_identity,
                w.recovery_original_path, frozenset(w._protected_draft_projects))

    def bind(self):
        w = self.window
        w.movie_engine_choice.setCurrentIndex(w.movie_engine_choice.findData('local_vision'))
        w._local_vision_session = self.config
        self.epoch = w._vision_epoch

    def current(self):
        w = self.window
        return (not w.closing and w._preview_tab_is_current() and w._job_generation == self.generation
                and w._local_vision_session is self.config and w._vision_epoch == self.epoch
                and w.movie_engine_choice.currentData() == 'local_vision'
                and self.rhythm_state == rhythm_context(w)
                and self.document == self._document(w)
                and self.context == w._agent_context() and w.project == self.source)

    def check_files(self, visual=None):
        try:
            if self.rhythm:
                from .movie_rhythm import check_sources
                check_sources(self.rhythm_files)
            for path, old in self.files.values():
                new = path.lstat()
                if not is_plain_file(new) or not same_file_state(old, new):
                    raise ValueError(STALE)
            if visual is not None:
                check_movie_inputs(visual.plan)
                if any(_fingerprint([p.media])[0] != p.fingerprint for p in visual.music):
                    raise ValueError(STALE)
        except (OSError, ValueError):
            raise ValueError(STALE) from None

    def _ready(self, visual=None):
        w = self.window
        try:
            if w.jobs or not self.current():
                raise ValueError(STALE)
            self.check_files(visual)
            return True
        except ValueError:
            if not w.closing:
                w.statusBar().showMessage(tr(STALE), 9000)
            return False

    def _run(self, label, operation, deliver):
        w = self.window
        answers = []

        def finished(job):
            if w.closing:
                return
            if not w.jobs and not self.current():
                w._set_progress_active(False)
                w.progress_label.setText(tr(STALE))
            if not job.cancel.is_set() and self._ready() and answers:
                deliver(answers[0])

        self.generation += 1
        return w.start_job(tr(label), operation, answers.append, 'local_vision',
                           is_current=self.current,
                           before_start=lambda job: job.finished.connect(lambda: finished(job)))

    def start(self):
        if self._ready():
            return self._run('Sampling pictures locally', self.prepare, self.review)

    def prepare(self, cancel, progress):
        from .final_frame_preview import _self_contained_source, _Guard, _deadline, FinalFramePreviewError
        self.check_files()
        deadline = _deadline(30)
        try:
            for path, _ in self.files.values():
                _self_contained_source(path, _Guard(cancel, deadline), deadline)
        except FinalFramePreviewError:
            raise ValueError(LOCAL_SOURCE) from None
        visual = prepare_visual_movie(self.source, self.ids, self.request, cancel=cancel, progress=progress,
                                      music_ids=(self.sound,) if self.sound else None,
                                      **({'rhythm': self.rhythm} if self.rhythm else {}))
        if tuple(p.media.id for p in visual.music) != ((self.sound,) if self.sound else ()):
            raise ValueError(STALE)
        self.check_files(visual)
        return visual

    def review(self, visual):
        w = self.window
        if self.rhythm:
            try:
                tool = movie_tool_spec(visual.plan.prompt, 'visual', local_rhythm=True)
            except (ValueError, KeyError, TypeError, OverflowError):
                w.statusBar().showMessage(tr('Rhythm evidence could not be verified. No pictures were sent.'), 12000)
                return
        else:
            tool = movie_tool_spec(visual.plan.prompt, 'visual')
        state = w._dialog_state()
        if not w._approve_visual_movie(self.config, visual, self.request, tool, replace_timeline=self.replace):
            return
        if not self._ready(visual) or state != w._dialog_state():
            return

        def evaluate(cancel, progress):
            def still_approved():
                if cancel.is_set() or not self.invoker.invoke(self.current):
                    raise ValueError(STALE)
                self.check_files(visual)

            still_approved()
            reply = generate_local_visual_plan(self.config, self.request, images=visual.images,
                                               tool=tool, cancel=cancel, before_send=still_approved)
            still_approved()
            try:
                draft, _ = build_visual_movie_with_timing(visual, reply, cancel=cancel)
            except MovieRequestUnsupported:
                raise ValueError(UNSUPPORTED) from None
            check_visual_result(self.request, draft, source=self.source)
            seconds, _ = check_visual_request(self.request)
            if seconds and json.loads(reply).get('seconds') != seconds:
                raise ValueError(UNSUPPORTED)
            if self.sound and (not draft.timeline_markers or len(draft.clips) < 3
                               or draft.clips[-1].media_id != self.sound
                               or draft.clips[-1].start != 0 or draft.clips[-1].duration != draft.duration_frames):
                raise ValueError(UNSUPPORTED)
            progress(1.)
            return draft

        def show(draft):
            if not self._ready(visual) or (self.rhythm and not draft_ready(w, draft, self.rhythm_files)):
                return
            note = tr(RESULT, seconds=f'{float(draft.duration_frames / draft.fps):.3f}')
            if self.sound:
                note += ' ' + tr('A separate soundtrack will replace the video source audio.')
            if self.replace:
                try:
                    apply_reviewed_draft(w.editor, draft, w, w.changed)
                except Exception as exc:
                    w._agent_note(tr_error(exc))
                    return
                w._agent_note(note + ' ' + tr('Timeline replaced. Undo once to restore the complete previous edit.'))
            else:
                win = w._open_movie_draft(draft, label='Visual draft')
                win.statusBar().showMessage(note, 12000)

        self._run('Checking the local image model and planning cuts', evaluate, show)
