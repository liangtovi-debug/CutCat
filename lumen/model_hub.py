"""Curated Open-Source Local Model Hub registry with explicit local import & SHA-256 verification.

Never performs silent background downloads. Users inspect licenses, sizes, and
explicitly import local verified files or open official open-source model pages.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil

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
        license='Apache-2.0',
        size_hint='~3.8 MB',
        expected_ext=('.task', '.onnx'),
        subdir='portrait/facemesh',
        homepage_url='https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker',
        purpose_en='Unlocks dense 478-point facial contours for precision eye/lip/brow retouching.',
        purpose_zh='解锁 478 点密集人脸网格，提升眼唇眉局部精修与防误伤精度。',
    ),
    ModelSpec(
        id='easyportrait_8cls',
        name_en='EasyPortrait Face Parsing (8-class)',
        name_zh='8 类五官语义分割（EasyPortrait）',
        category='portrait',
        license='Apache-2.0',
        size_hint='~24 MB',
        expected_ext=('.onnx',),
        subdir='portrait/parsing',
        homepage_url='https://github.com/hukenovs/easyportrait',
        purpose_en='Separates skin, lips, teeth, eyes, brows, hair & glasses cleanly.',
        purpose_zh='精准区分皮肤、双唇、牙齿、眼睛、眉毛与眼镜，避免美颜串色。',
    ),
    ModelSpec(
        id='movenet_body',
        name_en='Body Pose Estimator (MoveNet / ONNX)',
        name_zh='人体骨架姿态估计（美体塑形）',
        category='portrait',
        license='Apache-2.0',
        size_hint='~12 MB',
        expected_ext=('.onnx', '.tflite'),
        subdir='portrait/pose',
        homepage_url='https://github.com/tensorflow/tfjs-models/tree/master/pose-detection',
        purpose_en='Enables conservative slim / long-leg / shoulder / neck body shaping with zero head/bg warp.',
        purpose_zh='解锁保守边界美体塑形（瘦身/长腿/肩型/颈长），严格保护头部与背景零形变。',
    ),
    ModelSpec(
        id='whisper_asr',
        name_en='whisper.cpp Offline Speech-to-Text',
        name_zh='Whisper 离线语音转字幕模型',
        category='audio',
        license='MIT',
        size_hint='~140 MB–1.5 GB',
        expected_ext=('.bin', '.gguf'),
        subdir='asr/whisper',
        homepage_url='https://github.com/ggml-org/whisper.cpp',
        purpose_en='100% offline speech recognition for automatic subtitles and voice editing.',
        purpose_zh='100% 本地离线语音识别，用于一键生成时间轴字幕与语音剪片。',
    ),
    ModelSpec(
        id='kokoro_tts',
        name_en='Kokoro Local Voice Synthesis Pack',
        name_zh='Kokoro 本地离线配音语音包',
        category='audio',
        license='Apache-2.0',
        size_hint='~320 MB',
        expected_ext=('.onnx', '.bin'),
        subdir='tts/kokoro',
        homepage_url='https://github.com/k2-fsa/sherpa-onnx',
        purpose_en='Natural offline Chinese & English voiceover generation from timeline captions.',
        purpose_zh='将时间轴字幕离线合成为自然中英文配音，无需上传云端。',
    ),
    ModelSpec(
        id='qwen_proofread',
        name_en='Qwen Local Subtitle & Plan Model (.gguf)',
        name_zh='Qwen 本地字幕校对与成片规划模型',
        category='ai',
        license='Apache-2.0',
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
        license='Apache-2.0',
        size_hint='~90 MB',
        expected_ext=('.onnx',),
        subdir='search/minilm',
        homepage_url='https://huggingface.co/sentence-transformers',
        purpose_en='Search timeline subtitles by meaning even when exact words differ.',
        purpose_zh='按语义理解检索整片字幕，模糊表达也能秒级定位镜头。',
    ),
)


def installed_model_file(spec: ModelSpec, root: Path | None = None) -> Path | None:
    base = (Path(root) if root is not None else DEFAULT_MODEL_HUB_DIR) / spec.subdir
    if not base.is_dir():
        return None
    for ext in spec.expected_ext:
        matches = sorted(base.glob(f'*{ext}'))
        if matches and matches[0].is_file() and matches[0].stat().st_size > 1024:
            return matches[0]
    return None


def import_local_model(spec: ModelSpec, source_path: Path, root: Path | None = None) -> tuple[Path, str]:
    src = Path(source_path).expanduser().resolve(strict=True)
    if not src.is_file() or src.suffix.lower() not in spec.expected_ext:
        raise ValueError(f'Model file must end with {", ".join(spec.expected_ext)}.')
    dest_dir = (Path(root) if root is not None else DEFAULT_MODEL_HUB_DIR) / spec.subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if src != dest.resolve(strict=False):
        shutil.copy2(src, dest)
    with dest.open('rb') as fh:
        digest = hashlib.file_digest(fh, 'sha256').hexdigest()
    return dest, digest
