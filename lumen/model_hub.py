"""Explicit local imports and pinned Whisper downloads. No automatic loading."""
from __future__ import annotations

from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path

from . import asr_builtin as builtin, asr_model_download as transfer
from .asr import ASRCancelled, _cancelled
from .file_identity import is_plain_file, same_file_state
from .model_storage import (
    CHANGED, INVALID, MISMATCH, MOVED, StorageIdentity, digest_file, inspect_file,
    storage_free, storage_identity, storage_required, store_file,
)

DEFAULT_MODEL_HUB_DIR = Path.home() / '.cutcat' / 'models'


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name_en: str
    name_zh: str
    category: str
    license: str
    size_hint: str
    expected_ext: tuple[str, ...]
    subdir: str
    homepage_url: str
    purpose_en: str
    purpose_zh: str


MODEL_REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        id='facemesh_478',
        name_en='MediaPipe FaceMesh (478-pt)',
        name_zh='478 点人脸密集网格（FaceMesh）',
        category='portrait',
        license='Unknown',
        size_hint='~3.8 MB',
        expected_ext=('.task', '.onnx'),
        subdir='portrait/facemesh',
        homepage_url='https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker',
        purpose_en='Face landmarks for local retouching.',
        purpose_zh='定位面部关键点，辅助人像局部精修。',
    ),
    ModelSpec(
        id='easyportrait_8cls',
        name_en='EasyPortrait Face Parsing (8-class)',
        name_zh='8 类五官语义分割（EasyPortrait）',
        category='portrait',
        license='Unknown',
        size_hint='~24 MB',
        expected_ext=('.onnx',),
        subdir='portrait/parsing',
        homepage_url='https://github.com/hukenovs/easyportrait',
        purpose_en='Segmentation of facial features, skin and hair.',
        purpose_zh='区分五官、皮肤和头发等区域。',
    ),
    ModelSpec(
        id='movenet_body',
        name_en='Body Pose Estimator (MoveNet / ONNX)',
        name_zh='人体骨架姿态估计（美体塑形）',
        category='portrait',
        license='Unknown',
        size_hint='~12 MB',
        expected_ext=('.onnx', '.tflite'),
        subdir='portrait/pose',
        homepage_url='https://github.com/tensorflow/tfjs-models/tree/master/pose-detection',
        purpose_en='Estimation of body pose and joint positions.',
        purpose_zh='估算人体姿态及关节位置。',
    ),
    ModelSpec(
        id='whisper_asr',
        name_en='whisper.cpp Offline Speech-to-Text',
        name_zh='Whisper 离线语音转字幕模型',
        category='audio',
        license='MIT',
        size_hint='59.71 MB / 190.09 MB',
        expected_ext=('.bin', '.gguf'),
        subdir='asr/whisper',
        homepage_url='https://github.com/ggml-org/whisper.cpp',
        purpose_en='Offline transcription with a trusted whisper.cpp runtime.',
        purpose_zh='配合可信的 whisper.cpp 运行时进行离线语音转录。',
    ),
    ModelSpec(
        id='kokoro_tts',
        name_en='Kokoro Local Voice Synthesis Pack',
        name_zh='Kokoro 本地离线配音语音包',
        category='audio',
        license='Unknown',
        size_hint='~320 MB',
        expected_ext=('.onnx', '.bin'),
        subdir='tts/kokoro',
        homepage_url='https://github.com/k2-fsa/sherpa-onnx',
        purpose_en='Local speech synthesis.',
        purpose_zh='本地语音合成。',
    ),
    ModelSpec(
        id='qwen_proofread',
        name_en='Qwen Local Subtitle & Plan Model (.gguf)',
        name_zh='Qwen 本地字幕校对与成片规划模型',
        category='ai',
        license='Unknown',
        size_hint='~1.8–4.5 GB',
        expected_ext=('.gguf',),
        subdir='llm/qwen',
        homepage_url='https://huggingface.co/Qwen',
        purpose_en='Offline subtitle proofreading and local AI movie draft planning.',
        purpose_zh='本地离线字幕智能校对与一键成片节奏规划。',
    ),
    ModelSpec(
        id='minilm_search',
        name_en='MiniLM Semantic Subtitle Search (.onnx)',
        name_zh='MiniLM 语义字幕检索模型',
        category='ai',
        license='Unknown',
        size_hint='~90 MB',
        expected_ext=('.onnx',),
        subdir='search/minilm',
        homepage_url='https://huggingface.co/sentence-transformers',
        purpose_en='Semantic search for subtitles.',
        purpose_zh='按语义检索字幕。',
    ),
)


def _folder(spec, root, location=None):
    if spec not in MODEL_REGISTRY:
        raise ValueError(INVALID)
    folder = DEFAULT_MODEL_HUB_DIR if root is None else Path(root).expanduser()
    if location is not None and location.root not in (folder, folder / spec.subdir):
        raise ValueError(MOVED)
    return folder / spec.subdir


def _pinned(pack):
    if (type(pack) is not transfer.Pack or transfer.PACKS.get(pack.name) != pack
            or pack.name not in builtin._MODELS):
        raise ValueError(MISMATCH)
    return builtin._MODELS[pack.name]


def library_files(spec, root=None) -> tuple[Path, ...]:
    """Inventory only. Extensions do not imply trust, configuration or runtime support."""
    folder = _folder(spec, root)
    identity = storage_identity(folder)
    if identity.ancestor != folder:
        return ()
    try:
        result = tuple(sorted(p for p in folder.iterdir() if not p.name.startswith('.')
                              and p.suffix.lower() in spec.expected_ext and is_plain_file(p.lstat())))
        identity.check()
        return result
    except OSError as exc:
        raise ValueError(MOVED) from exc


def verify_model_file(path, pack, *, cancel=None) -> str:
    _cancelled(cancel)
    expected = _pinned(pack)
    source = Path(path)
    try:
        snapshot = inspect_file(source)
        if snapshot[1].st_size != pack.size or digest_file(source, snapshot, cancel) != expected:
            raise ValueError(MISMATCH)
    except OSError as exc:
        raise ValueError(INVALID) from exc
    return expected


def installed_model_file(spec: ModelSpec, root: Path | None = None) -> Path | None:
    """Check bytes on every call. Never implies that inference can run."""
    if spec.id == 'whisper_asr':
        for pack in transfer.PACKS.values():
            path = _folder(spec, root) / pack.name
            try:
                verify_model_file(path, pack)
            except ValueError:
                continue
            return path
    return None


def import_local_model(spec: ModelSpec, source_path: Path, root: Path | None = None, *,
                       cancel=None, progress=lambda _: None, pack=None, source_snapshot=None,
                       location: StorageIdentity | None = None, verified_stat=None) -> tuple[Path, str]:
    _cancelled(cancel)
    folder = _folder(spec, root, location)
    source = Path(source_path).expanduser()
    if source.suffix.lower() not in spec.expected_ext or source.name.startswith('.'):
        raise ValueError(INVALID)
    try:
        snapshot = inspect_file(source)
    except OSError as exc:
        raise ValueError(INVALID) from exc
    if source_snapshot is not None and (source_snapshot[0] != snapshot[0]
                                        or not same_file_state(source_snapshot[1], snapshot[1])):
        raise ValueError(CHANGED)
    size = snapshot[1].st_size
    if spec.id == 'whisper_asr':
        # The pinned models have distinct lengths. A matching length selects
        # a candidate only; the full content digest still has to match.
        if pack is None:
            pack = next((p for p in transfer.PACKS.values() if p.size == size), None)
        expected = _pinned(pack)
        if size != pack.size:
            raise ValueError(MISMATCH)
    elif pack is not None:
        raise ValueError(MISMATCH)

    def copy(output, report):
        digest = digest_file(source, snapshot, cancel, output=output, report=report)
        if pack is not None and digest != expected:
            raise ValueError(MISMATCH)
        return digest

    return store_file(folder / (pack.name if pack else source.name), size, copy, cancel, progress, location, verified_stat)


def download_model(pack, root, *, cancel, progress,
                   location: StorageIdentity | None = None, verified_stat=None) -> tuple[Path, str]:
    """Download a pinned model only. Never download or run a runtime."""
    expected = _pinned(pack)
    spec = next(spec for spec in MODEL_REGISTRY if spec.id == 'whisper_asr')
    folder = _folder(spec, root, location)

    def fetch(output, report):
        try:
            transfer.fetch(pack.url, None, pack.size, expected, cancel=cancel, progress=report,
                           output_stream=output)
        except ASRCancelled:
            raise
        except (OSError, ValueError, HTTPException) as exc:
            raise ValueError('The model download failed or was blocked.') from exc
        return expected

    return store_file(folder / pack.name, pack.size, fetch, cancel, progress, location, verified_stat)
