"""Qt presentation of a continuous, worker-produced stereo timeline."""
from collections import deque
from dataclasses import dataclass
from queue import Empty
from time import perf_counter as monotonic

from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink

from .live_stream import RATE, BYTES_PER_SAMPLE
from .live_pcm import AudioLane, RESERVE
from .i18n import tr

_QUALITY = ('auto','384','640','960','1280','native','off')
_KEY = 'monitor/liveQuality'
_DECODER = 'monitor/originalDecoder'
_MATTE = 'monitor/portraitMaskSize'


def matte_preference(window):
    settings = getattr(window,'workspace_settings',None)
    value = str(settings.value(_MATTE,'512')) if settings is not None else '512'
    return value if value in ('256','384','512') else '512'


def decoder_preference(window):
    settings=getattr(window,'workspace_settings',None)
    value=str(settings.value(_DECODER,'auto')) if settings is not None else 'auto'
    return value if value in ('auto','hardware','software') else 'auto'


def live_quality(window):
    settings = getattr(window,'workspace_settings',None)
    value = str(settings.value(_KEY,'auto')) if settings is not None else 'auto'
    return value if value in _QUALITY else 'auto'


def add_quality_menu(window, playback):
    from PySide6.QtGui import QActionGroup
    menu = playback.addMenu(tr('Live preview quality'))
    menu.setObjectName('livePreviewQuality')
    options = QActionGroup(menu)
    options.setExclusive(True)
    labels = [tr('Automatic · balance speed and quality'), tr('Fast · up to 384 px'),
              tr('Standard · up to 640 px'), tr('Detailed · up to 960 px'),
              tr('High · up to 1280 px'), tr('Original canvas · up to 4K'), tr('Use rendered ranges')]
    for key,title in zip(_QUALITY,labels):
        action = menu.addAction(title)
        action.setData(key)
        action.setCheckable(True)
        options.addAction(action)
    menu.addSeparator()
    decoding=menu.addMenu(tr('Original media decoding'))
    decoding.setObjectName('originalDecoder')
    decoders=QActionGroup(decoding)
    decoders.setExclusive(True)
    for key,label in [('auto',tr('Automatic decoder')),('hardware',tr('Prefer hardware decoding')),
                      ('software',tr('Use CPU decoding'))]:
        item=decoding.addAction(label)
        item.setData(key)
        item.setCheckable(True)
        decoders.addAction(item)
    decoding.addSeparator()
    decoding.addAction(tr('GPU compositing remains enabled.')).setEnabled(False)
    portrait=menu.addMenu(tr('Portrait mask · DirectML'))
    portrait.setObjectName('portraitMaskSize')
    sizes=QActionGroup(portrait)
    sizes.setExclusive(True)
    for key,title in (('512',tr('Fine edges · 512 px')),('384',tr('Balanced · 384 px')),
                      ('256',tr('Fast motion · 256 px'))):
        item=portrait.addAction(title)
        item.setData(key)
        item.setCheckable(True)
        sizes.addAction(item)
    portrait.addSeparator()
    portrait.addAction(tr('Smaller masks may lose fine hair during playback.')).setEnabled(False)
    menu.addAction(tr('Paused frames and exports keep original quality.')).setEnabled(False)
    status = menu.addAction(tr('No GPU preview yet'))
    status.setEnabled(False)
    detail = menu.addAction('')
    detail.setObjectName('livePreviewTiming')
    detail.setEnabled(False)

    def update():
        quality = live_quality(window)
        for action in options.actions():
            action.setChecked(action.data()==quality)
        for action in sizes.actions():
            action.setChecked(action.data()==matte_preference(window))
        for action in decoders.actions():
            action.setChecked(action.data()==decoder_preference(window))
        recent = window.quick_monitor.live_stats
        detail.setVisible(bool(recent and getattr(recent,'canvas',()) and recent.readback))
        if detail.isVisible():
            detail.setText(tr('Canvas {cw}×{ch} · output {w}×{h} · {fps} fps · longest gap {ms} ms',
                              cw=recent.canvas[0],ch=recent.canvas[1],
                              w=recent.readback[0],h=recent.readback[1],
                              fps=f'{recent.present_rate:.1f}',ms=round(1000*recent.max_gap)))
        if recent:
            status.setText(tr('Last preview switched to the render path') if recent.error else
                           tr('Last GPU preview · {frames} shown · {skipped} skipped · {waits} pauses',
                              frames=recent.frames, skipped=recent.skipped, waits=recent.starvations))

    def select(action):
        if action.actionGroup() is sizes:
            key,current=_MATTE,matte_preference
        elif action.actionGroup() is decoders:
            key,current=_DECODER,decoder_preference
        else:
            key,current=_KEY,live_quality
        if window.closing or action.data()==current(window):
            return
        window.workspace_settings.setValue(key,action.data())
        monitor = window.quick_monitor
        if monitor.live is not None:
            monitor.toggle()
        window.update_preview_play_button()

    menu.aboutToShow.connect(update)
    options.triggered.connect(select)
    decoders.triggered.connect(select)
    sizes.triggered.connect(select)
    update()
    return menu


@dataclass
class PlaybackStats:
    start: int
    end: int
    canvas: tuple = ()
    readback: tuple = ()
    decoder: str = ''
    reader: str = ''
    frames: int = 0
    skipped: int = 0
    samples: int = 0
    starvations: int = 0
    device_underruns: int = 0
    max_gap: float = 0.
    present_rate: float = 0.
    startup: float = 0.
    error: str = ''
    matte_provider: str = ''
    proxy_count: int = 0
    picture_waits: int = 0
    repositions: int = 0
    worst_render_ms: float = 0.
    worst_read_ms: float = 0.
    worst_gui_interval_ms: float = 0.
    min_audio_lead_ms: float = 0.


class LiveOutput:
    """One QAudioSink from first sample to last, including across edit cuts."""
    def __init__(self, monitor, stream):
        self.monitor = monitor
        self.window = monitor.window
        self.stream = stream
        self.stats = PlaybackStats(stream.start, stream.end)
        if not stream.done.is_set():
            stream.audio=AudioLane(stream)
        self.waiting_picture=False
        self.next_frame=stream.start
        self._head=stream.start
        self.last_stop=0
        self.sink = self.io = None
        self.pictures = deque()
        self.pending = None
        self.written = 0
        self.clock = self.last_played = 0
        self._lead_seen = False
        self.tick_at = self.last_picture = self.last_scope = self.last_ui = 0.
        self._scope_pool = None
        self._scope_job = None
        self.first_picture = None
        self._active_samples = 0
        self._idle_tail = None
        self.volume = None
        # Several consecutive lost-tracking frames may demand full segmentation.
        # Allow additional headroom before starting the real-time audio clock.
        seconds = 1.12 if stream.matting else .42
        if stream.quality=='native':
            seconds=max(seconds,.75)
        self.preroll = min(stream.end-stream.start,max(3,round(float(stream.fps)*seconds)))
        self.buffering = False
        self.last_advance = monotonic()
        self.thumbnails = [t for t in (getattr(self.window,'_media_thumbnails',None),
                                       getattr(getattr(self.window,'timeline',None),'thumbnails',None))
                           if t is not None]
        try:
            for cache in self.thumbnails:
                cache.set_transport_running(True)
        except Exception:
            self.close()
            raise

    def _volume(self):
        audio = self.window.audio
        value = 0. if audio.isMuted() else audio.volume()
        if self.volume != value:
            self.sink.setVolume(value)
            self.volume = value

    def _start(self):
        fmt = QAudioFormat()
        fmt.setChannelCount(2)
        fmt.setSampleRate(RATE)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        self.sink = QAudioSink(self.window.audio.device(), fmt, self.monitor)
        self._volume()
        controller = getattr(self.window,'_lumen_layout_controller',None)
        if controller is not None:
            controller.set_transport_running(True)
        # Keep short UI/driver stalls from interrupting sound. Pause/seek
        # uses reset() to discard queued samples immediately. Limit the
        # number of matching high-resolution frames held by the presenter.
        seconds = min(.50, max(.17, 16/float(self.stream.fps)))
        capacity=RESERVE if self.stream.audio is not None else round(RATE*seconds)
        self.sink.setBufferSize(capacity*BYTES_PER_SAMPLE)
        self.was_idle = False
        self.io = self.sink.start()
        if self.io is None:
            raise RuntimeError('Playback device unavailable')
        self.stats.startup = monotonic() - self.stream.started_at
        self.stats.proxy_count = self.stream.proxy_count
        self.last_advance = monotonic()

    def close(self):
        self.stream.cancel.set()
        if self._scope_pool is not None:
            self._scope_pool.shutdown(wait=False,cancel_futures=True)
            self._scope_pool=self._scope_job=None
        self.pictures.clear()
        self.pending = None
        # Do not let a retired Stream <-> AudioLane cycle retain a queue of
        # full-resolution frames until cyclic GC next runs.
        while True:
            try:
                self.stream.queue.get_nowait()
            except Empty:
                break
        controller = getattr(self.window,'_lumen_layout_controller',None)
        if controller is not None:
            controller.set_transport_running(False)
        if self.sink is not None:
            self.sink.reset()
            self.sink.deleteLater()
            self.sink = self.io = None
        if hasattr(self.window, 'audio_meter'):
            self.window.audio_meter.release_pcm(self)
        for cache in self.thumbnails:
            cache.set_transport_running(False)
        self.thumbnails.clear()

    def _fill(self):
        # Queue an image before writing its first corresponding audio sample.
        if self.stream.audio is not None:
            self.written=self.stream.audio.write(self.io,self.sink.bytesFree(),self.written)
            self.stats.samples=self.written//BYTES_PER_SAMPLE
            return
        room = min(self.sink.bytesFree(), 65536)
        while room >= BYTES_PER_SAMPLE:
            if self.pending is None:
                try:
                    packet = self.stream.queue.get_nowait()
                except Empty:
                    return
                if self.written != packet.first * BYTES_PER_SAMPLE:
                    raise ValueError('Discontinuous PCM')
                self.pictures.append(packet)
                self.pending = memoryview(packet.pcm)
            size = min(room - room % BYTES_PER_SAMPLE, len(self.pending))
            sent = self.io.write(bytes(self.pending[:size]))
            if sent < 0 or sent % BYTES_PER_SAMPLE:
                raise RuntimeError('PCM write failed')
            if not sent:
                break
            room -= sent
            self.written += sent
            self.stats.samples = self.written // BYTES_PER_SAMPLE
            self.pending = self.pending[sent:] if sent < len(self.pending) else None

    def _progress(self, now):
        # Qt's Windows processedUSecs counts submitted audio ahead of the
        # device. Subtract the outstanding buffer and smooth hardware periods.
        # Sample *before* writing. An idle notification may linger after the
        # device accepted a refill; it cannot prove that the refill was heard.
        queued = max(0, self.sink.bufferSize()-self.sink.bytesFree())
        buffered = (queued + BYTES_PER_SAMPLE - 1) // BYTES_PER_SAMPLE
        played = max(0, self.stats.samples-buffered)
        state = self.sink.state()
        if state == QAudio.State.ActiveState:
            self._active_samples = self.stats.samples
        # WASAPI may remain Idle with a sub-period residue in bytesFree()
        # (58 stereo samples in the field). Confirm that the final batch
        # was active, submitted completely, then idle for multiple device
        # periods with the same tiny residual. A stale refill notification,
        # a partial submission or a stopped clock must not end the stream.
        if (state == QAudio.State.IdleState and 0 < buffered <= RATE//100
                and self._active_samples == self.stats.samples == self.stream.samples
                and self.sink.processedUSecs()*RATE >= (self.stats.samples-1)*1_000_000):
            if self._idle_tail is None or self._idle_tail[0] != buffered:
                self._idle_tail = buffered,now
            elif now-self._idle_tail[1] >= .080:
                played = self.stats.samples
        else:
            self._idle_tail = None
        estimate = self.clock + max(0., now-self.tick_at) * RATE if self.tick_at else 0.
        target = min(played+480, max(played-480, estimate))
        if self.tick_at:
            self.stats.worst_gui_interval_ms=max(self.stats.worst_gui_interval_ms,(now-self.tick_at)*1000)
        self.tick_at = now
        if self.last_played < played:
            self.last_played = played
            self.last_advance = now
        self.clock = min(self.stats.samples, max(self.clock,target))
        if played == self.stream.samples:
            self.clock = played
        elif now - self.last_advance > 3:
            raise RuntimeError('Audio clock stopped')

    def audible_frame(self):
        """Project position already heard, including a video supply interruption."""
        stream=self.stream
        return min(stream.end-1,max(stream.start,int((stream.offset+self.clock)*stream.fps/RATE)))

    def _advance_head(self, now, frame):
        # Fractional-rate sample rounding or the return of a late picture
        # must not move the playhead back over sound the user already heard.
        self._head = max(self._head, frame, self.audible_frame())
        self.window.display_playhead(self._head)
        self.last_ui = now

    def _present(self, now):
        stream = self.stream
        chosen = None
        dropped = False
        native = stream.native_decode and stream.audio is not None
        if stream.audio is not None:
            stream.played_samples=int(self.clock)
            meter=getattr(self.window,'audio_meter',None)
            stream.audio.meter(self.clock,(lambda pcm:meter.accept_pcm(self,pcm)) if meter else None)
        # A pre-stall GL transfer may finish seconds after its deadline.
        # Drain expired pictures immediately, even a single late ticket.
        # Retain at most one candidate and one following picture, so the
        # worker can recycle full-size slots and catch up on this same tick.
        deadline = min(self.last_played, self.clock) - RATE//4
        while True:
            if not self.pictures and stream.audio is not None:
                try:
                    self.pictures.append(stream.queue.get_nowait())
                except Empty:
                    break
            if not self.pictures or self.pictures[0].first > self.clock:
                break
            if chosen is not None:
                if native and chosen.frame == stream.start:
                    break
                # Allow one slightly late picture its own paint event. A
                # 5-ms timer can straddle two frame boundaries after a slow
                # repaint. Never build an accumulating video backlog.
                slack = min(480,(chosen.stop-chosen.first)//3)
                if self.stream.native_decode and self.stream.fps>50:
                    # Absorb a short compositor stall without discarding both
                    # pictures. Limit the extra wait to 16 milliseconds.
                    slack=max(slack,min(768,chosen.stop-chosen.first))
                if self.clock < chosen.stop+slack and self.clock < self.stream.samples:
                    break
            packet = self.pictures.popleft()
            if native and stream.start < packet.frame < stream.end-1 and packet.stop <= deadline:
                # Charge any gaps the producer skipped and this packet
                # exactly once. last_frame always denotes a real paint.
                after = packet.frame+1
                self.stats.skipped += max(0,after-self.next_frame)
                self.next_frame = max(self.next_frame,after)
                dropped = True
                del packet
                continue
            chosen = packet
            if chosen.pcm and hasattr(self.window, 'audio_meter'):
                self.window.audio_meter.accept_pcm(self,chosen.pcm)
        if chosen is None:
            if not self.waiting_picture and (dropped or (
                    not self.pictures and self.last_stop and
                    self.clock>self.last_stop+RATE/float(self.stream.fps))):
                self.waiting_picture=True
                self.stats.picture_waits+=1
            if self.waiting_picture and now-self.last_ui>=.05:
                self._advance_head(now,self._head)
            return
        self.waiting_picture=False
        self.stats.skipped+=max(0,chosen.frame-self.next_frame)
        self.next_frame=chosen.frame+1
        self.last_stop=chosen.stop
        h,w = chosen.pixels.shape[:2]
        image = getattr(chosen.pixels,'qimage',None)
        if image is None:
            image = QImage(chosen.pixels.data,w,h,4*w,QImage.Format.Format_RGBX8888).copy()
            if image.isNull():
                raise MemoryError('Cannot allocate monitor picture')
        if image.isNull():
            raise RuntimeError('Invalid live picture')
        self.stats.canvas=self.stream.canvas
        self.stats.repositions=self.stream.repositions
        self.window.video.live_canvas=self.stream.canvas
        self.stats.readback=(w,h)
        self.stats.decoder=self.stream.decoder
        self.stats.reader=self.stream.reader
        self.stats.frames += 1
        if self.first_picture is None:
            self.first_picture=now
        elif now>self.first_picture:
            self.stats.present_rate=(self.stats.frames-1)/(now-self.first_picture)
        if self.last_picture:
            self.stats.max_gap = max(self.stats.max_gap,now-self.last_picture)
        self.last_picture = now
        self.monitor.last_frame = chosen.frame
        self.stats.matte_provider = getattr(self.stream,'matte_provider','')
        self.stats.worst_render_ms = self.stream.worst_render_ms
        self.stats.worst_read_ms = self.stream.worst_read_ms
        self.window.video.set_proxy(image,chosen.frame,rendered=True,live=True)
        # A second queued update may otherwise subsume this frame while
        # scopes or waveform tiles are busy. This callback runs on the GUI
        # timer, never from paintEvent. Do not force work in a hidden tab.
        if self.window.video.isVisible():
            self.window.video.repaint()
        if now-self.last_scope >= .25 and self._scope_job is None:
            scopes=getattr(self.window,'scopes',None)
            if (scopes is not None and scopes.isVisible()
                    and self.window.video.frame_provenance is None):
                from concurrent.futures import ThreadPoolExecutor
                from .color_scopes import analyze_rgb
                # Only export a bounded copy. In particular no mapped GPU
                # memory or Qt objects are retained by an analysis worker.
                step=max(1,(max(w,h)+239)//240)
                sample=chosen.pixels[::step,::step,:3].copy(order='C')
                if self._scope_pool is None:
                    self._scope_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='cutcat-scopes')
                self._scope_job=self._scope_pool.submit(analyze_rgb,sample)
            self.last_scope = now
        if now-self.last_ui >= .05 or chosen.frame == self.stream.end-1:
            self._advance_head(now,chosen.frame)

    def tick(self):
        stream = self.stream
        now = monotonic()
        if stream.error in ('MemoryError', '_ArrayMemoryError'):
            raise MemoryError()
        if stream.error or (stream.done.is_set() and stream.produced+stream.discarded != stream.end-stream.start):
            raise RuntimeError(stream.error or 'Short playback')
        if stream.done.is_set() and stream.audio is not None and stream.audio.published != stream.samples:
            raise RuntimeError('Short playback')
        if not stream.done.is_set() and now-stream.last_progress > (20 if stream.produced else 50):
            raise RuntimeError('Decoder stalled')
        if self.sink is None or self.buffering:
            if stream.audio is not None and not stream.audio.prime():
                return False
            if not stream.done.is_set() and stream.queue.qsize() < min(self.preroll,stream.queue.maxsize):
                return False
            if self.sink is None:
                self._start()
            self.buffering = False
            self.tick_at = self.last_advance = now
        self._volume()
        self._progress(now)
        if self._scope_job is not None and self._scope_job.done():
            job,self._scope_job=self._scope_job,None
            if (self.window.scopes.isVisible() and self.window.video.frame_provenance is None
                    and not stream.cancel.is_set()):
                self.window.scopes.set_live_analysis(job.result())
        if self.stats.samples and self.stats.samples<stream.samples:
            lead=(self.stats.samples-self.last_played)*1000/RATE
            self.stats.min_audio_lead_ms=min(self.stats.min_audio_lead_ms,lead) if self._lead_seen else lead
            self._lead_seen=True
        idle = (self.stats.samples > 0 and self.last_played == self.stats.samples
                and self.sink.state() == QAudio.State.IdleState)
        if idle and not self.was_idle and 0 < self.stats.samples < stream.samples:
            self.stats.device_underruns += 1
            if stream.audio is not None and stream.audio.pending is None and stream.audio.blocks.empty():
                self.stats.starvations += 1
        self.was_idle = idle
        self._fill()
        if self.sink.error() not in (QAudio.Error.NoError,QAudio.Error.UnderrunError):
            raise RuntimeError('Audio device error')
        self._present(now)
        if (stream.audio is None and self.clock == self.stats.samples < stream.samples and not self.pending
                and stream.queue.empty() and not stream.done.is_set()):
            self.stats.starvations += 1
            self.buffering = True
        # The presentation clock can smooth up to 480 samples ahead. Closing
        # the device on that estimate would discard the tail of the final PCM.
        if self.last_played >= stream.samples and stream.done.is_set():
            if self.next_frame < stream.end and not self.pictures and stream.queue.empty():
                raise RuntimeError('Short playback')
            return self.next_frame >= stream.end
        return False
